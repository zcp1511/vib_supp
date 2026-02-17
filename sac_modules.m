function varargout = sac_modules(action, varargin)
% SAC_MODULES Sensorless admittance control helper in one file.
% 中文：传感器无关导纳控制辅助模块入口，通过 action 分发各子功能。
%
% Usage examples (MATLAB script):
%   param = sac_modules('default_params');
%   state = sac_modules('init_state', param);
%   model = sac_modules('load_model', 'robust', true);
%
%   [x_ref, v_ref, a_ref] = sac_modules('traj', t, param.traj);
%   [x_cmd, v_cmd, state.adm] = sac_modules('admittance', x_ref, v_ref, a_ref, F_ext, state.adm, param.adm, dt);
%   [q_cmd, qd_cmd, state.kin] = sac_modules('kinematics', x_cmd, v_cmd, q_meas, state.kin, param.kin);
%   [tau_ext, state.gmo] = sac_modules('gmo', q_meas, qd_meas, tau_meas, model, state.gmo, param.gmo, dt);
%   [F_ext_clean, state.fm] = sac_modules('force_map', tau_ext, q_meas, model, state.fm, param.fm, dt);
%
% Notes:
% - MDH-based helpers are included for codegen-friendly Simulink blocks.
% - Run para_identification_robust_v2.m and para_identification_pinn_residual.m
%   to generate rbt_PA_ID.mat and rbt_pinn_residual.mat before load_model.

if nargin < 1
    error('sac_modules:MissingAction', 'Action is required.');
end

switch lower(action)
    case 'default_params'
        varargout{1} = sac_default_params();
    case 'init_state'
        if nargin < 2 || isempty(varargin{1})
            param = sac_default_params();
        else
            param = varargin{1};
        end
        varargout{1} = sac_init_state(param);
    case 'load_model'
        param_source = 'robust';
        use_pinn = true;
        if nargin >= 2 && ~isempty(varargin{1})
            param_source = varargin{1};
        end
        if nargin >= 3 && ~isempty(varargin{2})
            use_pinn = varargin{2};
        end
        varargout{1} = sac_load_model(param_source, use_pinn);
    case 'traj'
        [x_ref, v_ref, a_ref] = sac_traj_generator(varargin{:});
        varargout = {x_ref, v_ref, a_ref};
    case 'admittance'
        [x_cmd, v_cmd, state] = sac_admittance(varargin{:});
        varargout = {x_cmd, v_cmd, state};
    case 'kinematics'
        [q_cmd, qd_cmd, state] = sac_kinematics(varargin{:});
        varargout = {q_cmd, qd_cmd, state};
    case 'gmo'
        [tau_ext_hat, state] = sac_gmo(varargin{:});
        varargout = {tau_ext_hat, state};
    case 'force_map'
        [F_ext_clean, state] = sac_force_map(varargin{:});
        varargout = {F_ext_clean, state};
    otherwise
        error('sac_modules:UnknownAction', 'Unknown action: %s', action);
end
end

% ========================= Default params / states =========================
function param = sac_default_params()
% 中文：生成默认参数结构体（轨迹/导纳/运动学/GMO/力映射）。
param = struct();

% Trajectory (RPY in radians)
param.traj.t0 = 0.0;
param.traj.tf = 5.0;
param.traj.x0 = zeros(6,1);
param.traj.x1 = [0.3; 0.0; 0.4; 0.0; 0.0; 0.0];
param.traj.use_rpy = true;

% Admittance (tune for your task)
param.adm.Md = diag([2 2 2 0.2 0.2 0.2]);
param.adm.Dd = diag([80 80 80 5 5 5]);
param.adm.Kd = diag([200 200 200 10 10 10]);
param.adm.sat_e = [0.05 0.05 0.05 0.3 0.3 0.3]';
param.adm.sat_edot = [0.2 0.2 0.2 1 1 1]';

% Kinematics
param.kin.robot_source = 'id'; % 'id' (matches identification) or 'urdf'
param.kin.lambda = 1e-3;
param.kin.max_iter = 20;
param.kin.tol = 1e-4;
param.kin.step_max = 0.2;
param.kin.use_rpy = true;

% GMO
param.gmo.Ko = 50 * ones(6,1);
param.gmo.use_c_transpose = false;
param.gmo.cT_eps = 1e-4;
param.gmo.integrator_limit = 1e6;
param.gmo.use_pinn = false;
param.gmo.qdd_alpha = 0.9;

% Force mapping
param.fm.robot_source = 'id';
param.fm.deadzone = 1.0 * ones(6,1);
param.fm.use_lpf = true;
param.fm.lpf_cutoff = 20.0;
param.fm.map_lambda = 1e-3;
end

function state = sac_init_state(param)
% 中文：初始化各模块状态（误差、估计量、滤波器等）。
state = struct();

state.adm.e = zeros(6,1);
state.adm.edot = zeros(6,1);

state.kin.q_cmd = zeros(6,1);

state.gmo.z = zeros(6,1);
state.gmo.r = zeros(6,1);
state.gmo.qd_prev = zeros(6,1);
state.gmo.qdd_est = zeros(6,1);

state.fm.F_filt = zeros(6,1);

if nargin > 0 && isfield(param, 'init_q')
    state.kin.q_cmd = param.init_q(:);
    state.gmo.qd_prev = zeros(6,1);
end
end

% ========================= Model loading =========================
function model = sac_load_model(param_source, use_pinn)
% 中文：加载辨识模型与可选 PINN 残差模型并整理摩擦参数。
if exist('rbt_baseQR.mat','file') ~= 2
    error('sac_modules:MissingFile', 'rbt_baseQR.mat not found. Run parameter ID first.');
end
if exist('rbt_PA_ID.mat','file') ~= 2
    error('sac_modules:MissingFile', 'rbt_PA_ID.mat not found. Run para_identification_robust_v2.m.');
end

baseQR = load('rbt_baseQR.mat');
paID = load('rbt_PA_ID.mat');

E = baseQR.rbt_baseQR.permutationMatrix;
bb = baseQR.rbt_baseQR.numberOfBaseParameters;
E1 = E(:, 1:bb);

switch lower(param_source)
    case 'robust'
        if ~isfield(paID.rbt_PA_ID, 'PARobust')
            error('sac_modules:MissingParam', 'PARobust not found in rbt_PA_ID.mat.');
        end
        PA_base = paID.rbt_PA_ID.PARobust;
    case 'ls'
        if ~isfield(paID.rbt_PA_ID, 'PALS')
            error('sac_modules:MissingParam', 'PALS not found in rbt_PA_ID.mat.');
        end
        PA_base = paID.rbt_PA_ID.PALS;
    otherwise
        error('sac_modules:BadParamSource', 'Unknown param_source: %s', param_source);
end

model = struct();
model.n = 6;
model.E1 = E1;
model.PA_base = PA_base;
model.robot_source = 'id';

% Recover friction from base parameters (min-norm back substitution).
fric_viscous = zeros(model.n,1);
fric_coulomb = zeros(model.n,1);
if isfield(baseQR.rbt_baseQR, 'beta')
    beta = baseQR.rbt_baseQR.beta;
    B = [eye(bb), beta];
    PA_perm = B' * ((B * B') \ PA_base);
    PA_full = E * PA_perm;
    num_standard = size(PA_full, 1);
    num_fric = 2 * model.n;
    fric_viscous = PA_full(num_standard - num_fric + 1 : num_standard - model.n);
    fric_coulomb = PA_full(num_standard - model.n + 1 : num_standard);
else
    warning('rbt_baseQR.beta missing; friction set to zeros.');
end
model.fric_viscous = fric_viscous;
model.fric_coulomb = fric_coulomb;
model.fric_kk = 100;

model.use_pinn = false;
model.pinn = struct();

if use_pinn && exist('rbt_pinn_residual.mat','file') == 2
    pinn = load('rbt_pinn_residual.mat');
    if isfield(pinn, 'rbt_pinn')
        p = pinn.rbt_pinn;
        model.pinn.nets = p.nets;
        model.pinn.mu = p.mu;
        model.pinn.sigma = p.sigma;
        model.pinn.use_tanh_feature = p.use_tanh_feature;
        model.pinn.tanh_gain = p.tanh_gain;
        if isfield(p, 'fric_kk')
            model.fric_kk = p.fric_kk;
        end
        model.use_pinn = true;
    end
end
end

% ========================= Module 1: Trajectory =========================
function [x_ref, v_ref, a_ref] = sac_traj_generator(t, traj)
% 中文：五次多项式轨迹生成器，输出位置/速度/加速度参考。
if nargin < 2
    error('sac_modules:traj', 'Need t and traj struct.');
end
T = traj.tf - traj.t0;
if T <= 0
    error('sac_modules:traj', 'traj.tf must be greater than traj.t0.');
end

tau = (t - traj.t0) / T;
tau = max(0.0, min(1.0, tau));

s = 10*tau^3 - 15*tau^4 + 6*tau^5;
sd = (30*tau^2 - 60*tau^3 + 30*tau^4) / T;
sdd = (60*tau - 180*tau^2 + 120*tau^3) / (T*T);

dx = traj.x1(:) - traj.x0(:);
x_ref = traj.x0(:) + s * dx;
v_ref = sd * dx;
a_ref = sdd * dx;
end

% ========================= Module 2: Admittance =========================
function [x_cmd, v_cmd, state] = sac_admittance(x_ref, v_ref, a_ref, F_ext, state, adm, dt)
% 中文：离散导纳模型，根据外力更新位姿修正与速度。
if nargin < 7
    error('sac_modules:admittance', 'Need x_ref, v_ref, a_ref, F_ext, state, adm, dt.');
end
if isempty(state) || ~isfield(state, 'e') || ~isfield(state, 'edot')
    state.e = zeros(6,1);
    state.edot = zeros(6,1);
end

Md = sac_make_matrix(adm.Md, 6);
Dd = sac_make_matrix(adm.Dd, 6);
Kd = sac_make_matrix(adm.Kd, 6);

e = state.e;
edot = state.edot;

e_dd = Md \ (F_ext(:) - Dd*edot - Kd*e);
edot = edot + e_dd * dt;
e = e + edot * dt;

if isfield(adm, 'sat_edot') && ~isempty(adm.sat_edot)
    edot = sac_clamp_vec(edot, adm.sat_edot);
end
if isfield(adm, 'sat_e') && ~isempty(adm.sat_e)
    e = sac_clamp_vec(e, adm.sat_e);
end

x_cmd = x_ref(:) + e;
v_cmd = v_ref(:) + edot;

state.e = e;
state.edot = edot;
end

% ========================= Module 3: Kinematics =========================
function [q_cmd, qd_cmd, state] = sac_kinematics(x_cmd, v_cmd, q_meas, state, kin)
% 中文：基于阻尼最小二乘的迭代逆解，输出关节指令。
if nargin < 5
    error('sac_modules:kinematics', 'Need x_cmd, v_cmd, q_meas, state, kin.');
end
if isempty(state) || ~isfield(state, 'q_cmd') || isempty(state.q_cmd)
    q = q_meas(:);
else
    q = state.q_cmd(:);
end

if ~isfield(kin, 'rbt') || isempty(kin.rbt)
    error('sac_modules:MissingRbt', 'kin.rbt is required for MDH kinematics.');
end
rbt = kin.rbt;
pos_d = x_cmd(1:3);
if kin.use_rpy
    R_d = sac_rpy2rotm(x_cmd(4:6));
else
    R_d = eye(3);
end

for k = 1:kin.max_iter
    [pos, R] = sac_mdh_fk(rbt, q);
    pos_err = pos_d - pos;
    if kin.use_rpy
        rot_err = sac_rotm_err(R_d, R);
    else
        rot_err = x_cmd(4:6);
    end
    dx = [pos_err; rot_err];
    if norm(dx) < kin.tol
        break;
    end
    J = sac_mdh_jacobian(rbt, q);
    J_pinv = sac_dls_pinv(J, kin.lambda);
    dq = J_pinv * dx;
    if norm(dq) > kin.step_max
        dq = dq * (kin.step_max / max(norm(dq), 1e-9));
    end
    q = q + dq;
end

q_cmd = q(:);
J = sac_mdh_jacobian(rbt, q_cmd);
J_pinv = sac_dls_pinv(J, kin.lambda);
qd_cmd = J_pinv * v_cmd(:);

state.q_cmd = q_cmd;
end

% ========================= Module 4: GMO =========================
function [tau_ext_hat, state] = sac_gmo(q, qd, tau_meas, model, state, gmo, dt)
% 中文：广义动量观测器估计外力矩。
if nargin < 7
    error('sac_modules:gmo', 'Need q, qd, tau_meas, model, state, gmo, dt.');
end
if isempty(state) || ~isfield(state, 'z')
    state.z = zeros(6,1);
    state.r = zeros(6,1);
    state.qd_prev = qd(:);
    state.qdd_est = zeros(6,1);
end

q = q(:);
qd = qd(:);
tau_meas = tau_meas(:);

M = sac_compute_M(q, model);
p = M * qd;
g = sac_compute_g(q, model);
tau_fric = sac_friction(qd, model);
cqd = sac_compute_cqd(q, qd, model, g, tau_fric);

if gmo.use_c_transpose
    cTqd = sac_compute_cTqd(q, qd, model, M, gmo.cT_eps);
else
    cTqd = cqd;
end

tau_res = zeros(model.n,1);
if gmo.use_pinn && model.use_pinn
    [state, qdd_est] = sac_update_qdd_est(qd, state, gmo, dt);
    tau_res = sac_tau_residual(q, qd, qdd_est, model);
end

state.z = state.z + dt * (tau_meas + cTqd - g - tau_fric - tau_res + state.r);
state.z = sac_clamp_vec(state.z, gmo.integrator_limit);
state.r = sac_apply_gain(gmo.Ko, (p - state.z));

tau_ext_hat = state.r;
end

% ========================= Module 5: Force mapping =========================
function [F_ext_clean, state] = sac_force_map(tau_ext_hat, q_meas, model, state, fm, dt)
% 中文：雅可比转置伪逆映射外力矩为末端力，并进行死区/滤波。
if nargin < 6
    error('sac_modules:force_map', 'Need tau_ext_hat, q_meas, model, state, fm, dt.');
end
if isempty(state) || ~isfield(state, 'F_filt')
    state.F_filt = zeros(6,1);
end

if ~isfield(fm, 'rbt') || isempty(fm.rbt)
    error('sac_modules:MissingRbt', 'fm.rbt is required for MDH force mapping.');
end
J = sac_mdh_jacobian(fm.rbt, q_meas(:));
Jt_pinv = sac_dls_pinv(J', fm.map_lambda);
F_raw = Jt_pinv * tau_ext_hat(:);

F_dz = F_raw;
if isfield(fm, 'deadzone') && ~isempty(fm.deadzone)
    dz = fm.deadzone(:);
    F_dz(abs(F_dz) < dz) = 0;
end

if fm.use_lpf
    alpha = exp(-2*pi*fm.lpf_cutoff*dt);
    F = alpha * state.F_filt + (1 - alpha) * F_dz;
else
    F = F_dz;
end

state.F_filt = F;
F_ext_clean = F;
end

% ========================= Dynamics helpers =========================
function tau = sac_regressor_tau(q, qd, qdd, model)
% 中文：调用回归矩阵计算关节力矩。
if ~isfield(model, 'rbt') || isempty(model.rbt)
    error('sac_modules:MissingRbt', 'model.rbt is required for MDH dynamics.');
end
Y = sac_mdh_Y(model.rbt, q(:)', qd(:)', qdd(:)', [], model.fric_kk);
tau = Y * model.E1 * model.PA_base;
tau = tau(:);
end

function g = sac_compute_g(q, model)
% 中文：计算重力项力矩。
g = sac_regressor_tau(q, zeros(model.n,1), zeros(model.n,1), model);
end

function M = sac_compute_M(q, model)
% 中文：通过逐列激励计算惯量矩阵。
M = zeros(model.n, model.n);
g = sac_compute_g(q, model);
for i = 1:model.n
    qdd = zeros(model.n,1);
    qdd(i) = 1.0;
    tau = sac_regressor_tau(q, zeros(model.n,1), qdd, model);
    M(:, i) = tau - g;
end
end

function cqd = sac_compute_cqd(q, qd, model, g, tau_fric)
% 中文：计算科氏/离心项与摩擦项合成向量。
tau = sac_regressor_tau(q, qd, zeros(model.n,1), model);
cqd = tau - g - tau_fric;
end

function cTqd = sac_compute_cTqd(q, qd, model, M, eps_q)
% 中文：数值近似计算 C^T * qd，用于 GMO。
n = model.n;
dM = zeros(n, n, n);
for k = 1:n
    dq = zeros(n,1);
    dq(k) = eps_q;
    M_p = sac_compute_M(q + dq, model);
    M_m = sac_compute_M(q - dq, model);
    dM(:,:,k) = (M_p - M_m) / (2*eps_q);
end

C = zeros(n, n);
for i = 1:n
    for j = 1:n
        cij = 0;
        for k = 1:n
            cijk = 0.5 * (dM(i,j,k) + dM(i,k,j) - dM(j,k,i));
            cij = cij + cijk * qd(k);
        end
        C(i,j) = cij;
    end
end

cTqd = C' * qd;
end

function tau_f = sac_friction(qd, model)
% 中文：黏性+库仑摩擦模型。
tau_f = model.fric_viscous(:) .* qd(:) + model.fric_coulomb(:) .* tanh(model.fric_kk * qd(:));
end

function [state, qdd_est] = sac_update_qdd_est(qd, state, gmo, dt)
% 中文：一阶滤波估计关节加速度。
qd = qd(:);
if dt <= 0
    qdd_est = zeros(size(qd));
    return;
end
raw = (qd - state.qd_prev) / dt;
alpha = gmo.qdd_alpha;
state.qdd_est = alpha * state.qdd_est + (1 - alpha) * raw;
state.qd_prev = qd;
qdd_est = state.qdd_est;
end

function tau_res = sac_tau_residual(q, qd, qdd, model)
% 中文：PINN 残差模型计算未知力矩。
n = model.n;
tau_res = zeros(n,1);
if ~model.use_pinn
    return;
end

for j = 1:n
    if model.pinn.use_tanh_feature
        x = [q(j), qd(j), qdd(j), tanh(model.pinn.tanh_gain * qd(j))];
    else
        x = [q(j), qd(j), qdd(j)];
    end
    mu = model.pinn.mu(j,:);
    sigma = model.pinn.sigma(j,:);
    x_n = (x - mu) ./ sigma;
    net = model.pinn.nets{j};
    if isa(net, 'dlnetwork')
        dlX = dlarray(x_n', 'CB');
        y = predict(net, dlX);
        y = gather(extractdata(y));
    else
        y = predict(net, x_n);
    end
    tau_res(j) = y;
end
end

% ========================= Robot / math helpers =========================

function R = sac_rpy2rotm(rpy)
% 中文：将 RPY 转换为旋转矩阵。
roll = rpy(1);
pitch = rpy(2);
yaw = rpy(3);
cr = cos(roll); sr = sin(roll);
cp = cos(pitch); sp = sin(pitch);
cy = cos(yaw); sy = sin(yaw);
R = [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr; ...
     sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr; ...
     -sp,   cp*sr,            cp*cr];
end

function e = sac_rotm_err(Rd, R)
% 中文：旋转矩阵误差（小角度近似）。
Re = Rd * R';
e = 0.5 * [Re(3,2) - Re(2,3);
           Re(1,3) - Re(3,1);
           Re(2,1) - Re(1,2)];
end

function J_pinv = sac_dls_pinv(J, lambda)
% 中文：阻尼最小二乘伪逆。
if lambda > 0
    J_pinv = J' / (J*J' + (lambda^2) * eye(size(J,1)));
else
    J_pinv = pinv(J);
end
end

function M = sac_make_matrix(Min, n)
% 中文：将标量/向量转换为矩阵形式。
if isscalar(Min)
    M = eye(n) * Min;
elseif isvector(Min)
    M = diag(Min(:));
else
    M = Min;
end
end

function y = sac_apply_gain(K, x)
% 中文：根据 K 的类型应用增益。
if isscalar(K)
    y = K * x;
elseif isvector(K)
    y = K(:) .* x;
else
    y = K * x;
end
end

function v = sac_clamp_vec(v, lim)
% 中文：按限幅对向量进行饱和。
if isempty(lim)
    return;
end
if isscalar(lim)
    v = max(min(v, lim), -lim);
else
    lim = lim(:);
    v = max(min(v, lim), -lim);
end
end

