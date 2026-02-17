% ========================= Simulink block templates =========================
% 中文：以下函数为 MATLAB Function 块模板，内部用 persistent 保存状态。
% 使用方式：把某个函数及其同名前缀的辅助函数一起复制到一个 MATLAB Function 块。

function [x_ref, v_ref, a_ref] = sac_traj_block(t, traj)
% 中文：五次多项式轨迹生成（无状态），可直接放入 MATLAB Function 块。
if nargin < 2
    error('sac_traj_block:traj', 'Need t and traj struct.');
end
T = traj.tf - traj.t0;
if T <= 0
    error('sac_traj_block:traj', 'traj.tf must be greater than traj.t0.');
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

function [x_cmd, v_cmd] = sac_admittance_block(x_ref, v_ref, a_ref, F_ext, adm, dt, reset)
% 中文：导纳模块（内部 persistent 状态），无需外部 state 端口。
% reset 可选，true 时清空内部状态。
if nargin < 7 || isempty(reset)
    reset = false;
end

n = numel(x_ref);
persistent e edot initialized
if isempty(initialized) || reset || isempty(e) || numel(e) ~= n
    e = zeros(n,1);
    edot = zeros(n,1);
    initialized = true;
end

Md = sac_adm_make_matrix(adm.Md, n);
Dd = sac_adm_make_matrix(adm.Dd, n);
Kd = sac_adm_make_matrix(adm.Kd, n);

e_dd = Md \ (F_ext(:) - Dd*edot - Kd*e);
edot = edot + e_dd * dt;
e = e + edot * dt;

if isfield(adm, 'sat_edot') && ~isempty(adm.sat_edot)
    edot = sac_adm_clamp_vec(edot, adm.sat_edot);
end
if isfield(adm, 'sat_e') && ~isempty(adm.sat_e)
    e = sac_adm_clamp_vec(e, adm.sat_e);
end

x_cmd = x_ref(:) + e;
v_cmd = v_ref(:) + edot;
end

function M = sac_adm_make_matrix(Min, n)
if isscalar(Min)
    M = eye(n) * Min;
elseif isvector(Min)
    M = diag(Min(:));
else
    M = Min;
end
end

function v = sac_adm_clamp_vec(v, lim)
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

function [q_cmd, qd_cmd] = sac_kinematics_block(x_cmd, v_cmd, q_meas, kin, rbt, reset)
% Inverse kinematics block (persistent state, MDH-based, codegen-friendly).
if nargin < 6 || isempty(reset)
    reset = false;
end

q_meas_m = sac_flip_1235(q_meas(:));

persistent q_cmd_p initialized
if isempty(initialized) || reset || isempty(q_cmd_p) || numel(q_cmd_p) ~= numel(q_meas_m)
    q = q_meas_m(:);
    q_cmd_p = q;
    initialized = true;
else
    q = q_cmd_p(:);
end

pos_d = x_cmd(1:3);
if kin.use_rpy
    R_d = sac_kin_rpy2rotm(x_cmd(4:6));
else
    R_d = eye(3);
end

for k = 1:kin.max_iter
    [pos, R] = sac_mdh_fk(rbt, q);
    pos_err = pos_d - pos;
    if kin.use_rpy
        rot_err = sac_kin_rotm_err(R_d, R);
    else
        rot_err = x_cmd(4:6);
    end
    dx = [pos_err; rot_err];
    if norm(dx) < kin.tol
        break;
    end
    J = sac_mdh_jacobian(rbt, q);
    J_pinv = sac_kin_dls_pinv(J, kin.lambda);
    dq = J_pinv * dx;
    if norm(dq) > kin.step_max
        dq = dq * (kin.step_max / max(norm(dq), 1e-9));
    end
    q = q + dq;
end

q_cmd_m = q(:);
J = sac_mdh_jacobian(rbt, q_cmd_m);
J_pinv = sac_kin_dls_pinv(J, kin.lambda);
qd_cmd_m = J_pinv * v_cmd(:);

q_cmd = sac_flip_1235(q_cmd_m);
qd_cmd = sac_flip_1235(qd_cmd_m);

q_cmd_p = q_cmd_m;
end


function R = sac_kin_rpy2rotm(rpy)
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

function e = sac_kin_rotm_err(Rd, R)
Re = Rd * R';
e = 0.5 * [Re(3,2) - Re(2,3);
           Re(1,3) - Re(3,1);
           Re(2,1) - Re(1,2)];
end

function J_pinv = sac_kin_dls_pinv(J, lambda)
if lambda > 0
    J_pinv = J' / (J*J' + (lambda^2) * eye(size(J,1)));
else
    J_pinv = pinv(J);
end
end

function tau_ext_hat = sac_gmo_block(q, qd, tau_meas, model, rbt, gmo, dt, reset)
% GMO block (persistent state, MDH-based, codegen-friendly).
if nargin < 8 || isempty(reset)
    reset = false;
end

if isfield(model, 'n')
    n = model.n;
else
    n = 6;
end

q_m = sac_flip_1235(q(:));
qd_m = sac_flip_1235(qd(:));
tau_meas_m = sac_flip_1235(tau_meas(:));

persistent z r qd_prev qdd_est initialized
if isempty(initialized) || reset || isempty(z) || numel(z) ~= n
    z = zeros(n,1);
    r = zeros(n,1);
    qd_prev = qd_m;
    qdd_est = zeros(n,1);
    initialized = true;
end

[fric_viscous, fric_coulomb, fric_kk] = sac_get_friction(model, n);

M = sac_mdh_compute_M(q_m, rbt, model, fric_kk);
p = M * qd_m;
g = sac_mdh_compute_g(q_m, rbt, model, fric_kk);
tau_fric = fric_viscous(:) .* qd_m + fric_coulomb(:) .* tanh(fric_kk * qd_m);
cqd = sac_mdh_compute_cqd(q_m, qd_m, rbt, model, fric_kk, g, tau_fric);

if gmo.use_c_transpose
    cTqd = sac_mdh_compute_cTqd(q_m, qd_m, rbt, model, fric_kk, gmo.cT_eps);
else
    cTqd = cqd;
end

tau_res = zeros(n,1);
if gmo.use_pinn && isfield(model, 'use_pinn') && model.use_pinn
    if dt <= 0
        qdd_est = zeros(size(qd_m));
    else
        raw = (qd_m - qd_prev) / dt;
        alpha = gmo.qdd_alpha;
        qdd_est = alpha * qdd_est + (1 - alpha) * raw;
        qd_prev = qd_m;
    end
    tau_res = sac_gmo_tau_residual(q_m, qd_m, qdd_est, model);
end

z = z + dt * (tau_meas_m + cTqd - g - tau_fric - tau_res + r);
z = sac_gmo_clamp_vec(z, gmo.integrator_limit);
r = sac_gmo_apply_gain(gmo.Ko, (p - z));

tau_ext_hat = sac_flip_1235(r);
end

function tau = sac_gmo_regressor_tau(q, qd, qdd, model)
if ~isfield(model, 'rbt') || isempty(model.rbt)
    error('sac_modules:MissingRbt', 'model.rbt is required for MDH dynamics.');
end
Y = sac_mdh_Y(model.rbt, q(:)', qd(:)', qdd(:)', [], model.fric_kk);
tau = Y * model.E1 * model.PA_base;
tau = tau(:);
end

function g = sac_gmo_compute_g(q, model)
g = sac_gmo_regressor_tau(q, zeros(model.n,1), zeros(model.n,1), model);
end

function M = sac_gmo_compute_M(q, model)
M = zeros(model.n, model.n);
g = sac_gmo_compute_g(q, model);
for i = 1:model.n
    qdd = zeros(model.n,1);
    qdd(i) = 1.0;
    tau = sac_gmo_regressor_tau(q, zeros(model.n,1), qdd, model);
    M(:, i) = tau - g;
end
end

function cqd = sac_gmo_compute_cqd(q, qd, model, g, tau_fric)
tau = sac_gmo_regressor_tau(q, qd, zeros(model.n,1), model);
cqd = tau - g - tau_fric;
end

function cTqd = sac_gmo_compute_cTqd(q, qd, model, M, eps_q)
n = model.n;
dM = zeros(n, n, n);
for k = 1:n
    dq = zeros(n,1);
    dq(k) = eps_q;
    M_p = sac_gmo_compute_M(q + dq, model);
    M_m = sac_gmo_compute_M(q - dq, model);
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

function tau_f = sac_gmo_friction(qd, model)
tau_f = model.fric_viscous(:) .* qd(:) + model.fric_coulomb(:) .* tanh(model.fric_kk * qd(:));
end

function tau_res = sac_gmo_tau_residual(q, qd, qdd, model)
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


function y = sac_gmo_apply_gain(K, x)
if isscalar(K)
    y = K * x;
elseif isvector(K)
    y = K(:) .* x;
else
    y = K * x;
end
end

function v = sac_gmo_clamp_vec(v, lim)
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

function F_ext_clean = sac_force_map_block(tau_ext_hat, q_meas, rbt, fm, dt, reset)
% Force mapping block (persistent state, MDH-based, codegen-friendly).
if nargin < 6 || isempty(reset)
    reset = false;
end

persistent F_filt initialized
n = numel(tau_ext_hat);
if isempty(initialized) || reset || isempty(F_filt) || numel(F_filt) ~= n
    F_filt = zeros(n,1);
    initialized = true;
end

tau_ext_m = sac_flip_1235(tau_ext_hat(:));
q_meas_m = sac_flip_1235(q_meas(:));

J = sac_mdh_jacobian(rbt, q_meas_m);
Jt_pinv = sac_fm_dls_pinv(J', fm.map_lambda);
F_raw = Jt_pinv * tau_ext_m;

F_dz = F_raw;
if isfield(fm, 'deadzone') && ~isempty(fm.deadzone)
    dz = fm.deadzone(:);
    F_dz(abs(F_dz) < dz) = 0;
end

if fm.use_lpf
    alpha = exp(-2*pi*fm.lpf_cutoff*dt);
    F = alpha * F_filt + (1 - alpha) * F_dz;
else
    F = F_dz;
end

F_filt = F;
F_ext_clean = F;
end

function J_pinv = sac_fm_dls_pinv(J, lambda)
if lambda > 0
    J_pinv = J' / (J*J' + (lambda^2) * eye(size(J,1)));
else
    J_pinv = pinv(J);
end
end

function x = sac_flip_1235(x)
x = x(:);
idx = [1 2 3 5];
idx = idx(idx <= numel(x));
x(idx) = -x(idx);
end

function [fric_viscous, fric_coulomb, fric_kk] = sac_get_friction(model, n)
fric_kk = 100;
if isfield(model, 'fric_kk') && ~isempty(model.fric_kk)
    fric_kk = model.fric_kk;
end
fric_viscous = zeros(n,1);
fric_coulomb = zeros(n,1);
if isfield(model, 'fric_viscous') && ~isempty(model.fric_viscous)
    fric_viscous = model.fric_viscous(:);
end
if isfield(model, 'fric_coulomb') && ~isempty(model.fric_coulomb)
    fric_coulomb = model.fric_coulomb(:);
end
end

function [pos, R] = sac_mdh_fk(rbt, q)
n = size(rbt, 2);
T = eye(4);
for i = 1:n
    theta = q(i) + rbt(4,i);
    d = rbt(1,i);
    a = rbt(2,i);
    alpha = rbt(3,i);
    T = T * sac_mdh_T(theta, d, a, alpha);
end
pos = T(1:3,4);
R = T(1:3,1:3);
end

function J = sac_mdh_jacobian(rbt, q)
n = size(rbt, 2);
p = zeros(3, n+1);
z = zeros(3, n+1);
p(:,1) = [0;0;0];
z(:,1) = [0;0;1];
T = eye(4);
for i = 1:n
    theta = q(i) + rbt(4,i);
    d = rbt(1,i);
    a = rbt(2,i);
    alpha = rbt(3,i);
    T = T * sac_mdh_T(theta, d, a, alpha);
    p(:,i+1) = T(1:3,4);
    z(:,i+1) = T(1:3,3);
end
p_end = p(:,end);
Jv = zeros(3, n);
Jw = zeros(3, n);
for i = 1:n
    Jv(:,i) = cross(z(:,i), p_end - p(:,i));
    Jw(:,i) = z(:,i);
end
J = [Jv; Jw];
end

function tau = sac_mdh_regressor_tau(q, qd, qdd, rbt, model, fric_kk)
HG = sac_mdh_Y(rbt, q, qd, qdd, [], fric_kk);
tau = HG * model.E1 * model.PA_base;
tau = tau(:);
end

function g = sac_mdh_compute_g(q, rbt, model, fric_kk)
n = numel(q);
g = sac_mdh_regressor_tau(q, zeros(n,1), zeros(n,1), rbt, model, fric_kk);
end

function M = sac_mdh_compute_M(q, rbt, model, fric_kk)
n = numel(q);
M = zeros(n, n);
g = sac_mdh_compute_g(q, rbt, model, fric_kk);
for i = 1:n
    qdd = zeros(n,1);
    qdd(i) = 1.0;
    tau = sac_mdh_regressor_tau(q, zeros(n,1), qdd, rbt, model, fric_kk);
    M(:, i) = tau - g;
end
end

function cqd = sac_mdh_compute_cqd(q, qd, rbt, model, fric_kk, g, tau_fric)
n = numel(q);
tau = sac_mdh_regressor_tau(q, qd, zeros(n,1), rbt, model, fric_kk);
cqd = tau - g - tau_fric;
end

function cTqd = sac_mdh_compute_cTqd(q, qd, rbt, model, fric_kk, eps_q)
n = numel(q);
dM = zeros(n, n, n);
for k = 1:n
    dq = zeros(n,1);
    dq(k) = eps_q;
    M_p = sac_mdh_compute_M(q + dq, rbt, model, fric_kk);
    M_m = sac_mdh_compute_M(q - dq, rbt, model, fric_kk);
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

function HG = sac_mdh_Y(rbt, theta, theta_d, theta_dd, v00d, kk)
if nargin < 5 || isempty(v00d)
    v00d = [0; 0; 9.80665];
end
if nargin < 6 || isempty(kk)
    kk = 100;
end

number_links = size(rbt, 2);
d = rbt(1,1:number_links);
a = rbt(2,1:number_links);
alp = rbt(3,1:number_links);
offset = rbt(4,1:number_links);

theta = theta(:)' + offset;
theta_d = theta_d(:)';
theta_dd = theta_dd(:)';

T = cell(number_links,1);
for i = 1:number_links
    T{i} = sac_mdh_T(theta(i), d(i), a(i), alp(i));
end

p = cell(number_links+1,1);
for i = 1:number_links
    p{i} = T{i}(1:3,4);
end
p{number_links+1} = [0 0 0]';

R = cell(number_links+1,1);
R_t = cell(number_links+1,1);
for i = 1:number_links
    R{i} = T{i}(1:3,1:3);
    R_t{i} = R{i}';
end
R{number_links+1} = eye(3);
R_t{number_links+1} = R{number_links+1}';

Tf = cell(number_links,1);
for i = 1:number_links
    Tf{i} = [R{i} zeros(3,3); sac_mdh_cross(p{i})*R{i} R{i}];
end

w00 = [0; 0; 0];
v00 = [0; 0; 0];
w00d = [0; 0; 0];
z = [0;0;1];
Z = [0 0 0 0 0 1];

A = cell(number_links,1);
w = cell(number_links,1);
wd = cell(number_links,1);
vd = cell(number_links,1);
for i = 1:number_links
    if i == 1
        w{i} = R_t{i}*w00 + theta_d(i)*z;
        wd{i} = R_t{i}*w00d + cross(R_t{i}*w00, z*theta_d(1)) + theta_dd(1)*z;
        vd{i} = R_t{i}*(cross(w00d, p{i}) + cross(w00, cross(w00, p{i})) + v00d);
    else
        w{i} = R_t{i}*w{i-1} + theta_d(i)*z;
        wd{i} = R_t{i}*wd{i-1} + cross(R_t{i}*w{i-1}, theta_d(i).*z) + theta_dd(i).*z;
        vd{i} = R_t{i}*(cross(wd{i-1}, p{i}) + cross(w{i-1}, cross(w{i-1}, p{i})) + vd{i-1});
    end
    A{i} = [vd{i} sac_mdh_cross(wd{i}) + sac_mdh_cross(w{i})*sac_mdh_cross(w{i}) zeros(3,6);
        zeros(3,1) -sac_mdh_cross(vd{i}) sac_mdh_cross2(wd{i}) + sac_mdh_cross(w{i})*sac_mdh_cross2(w{i})];
end

Y = zeros(number_links, number_links*10);
for i = number_links:-1:1
    Y(i, (i-1)*10+1:i*10) = Z*A{i};
    for j = i+1:number_links
        T_temp = eye(6);
        for k = i+1:j
            T_temp = T_temp * Tf{k};
        end
        Y(i, (j-1)*10+1:j*10) = Z*(T_temp*A{j});
    end
end

Y_viscous = diag(theta_d);
Y_coulomb = diag(tanh(kk*theta_d));
HG = [Y, Y_viscous, Y_coulomb];
end

function outmatrix = sac_mdh_cross2(matrix)
outmatrix = [matrix(1) matrix(2) matrix(3) 0 0 0;
    0 matrix(1) 0 matrix(2) matrix(3) 0;
    0 0 matrix(1) 0 matrix(2) matrix(3)];
end

function outmatrix = sac_mdh_cross(matrix)
outmatrix = [0 -matrix(3) matrix(2);
    matrix(3) 0 -matrix(1);
    -matrix(2) matrix(1) 0];
end

function T = sac_mdh_T(theta, d, a, alpha)
alpha = alpha / pi;
T = [cos(theta), -sin(theta), 0, a;
     cospi(alpha)*sin(theta), cos(theta)*cospi(alpha), -sinpi(alpha), -d*sinpi(alpha);
     sinpi(alpha)*sin(theta), sinpi(alpha)*cos(theta),  cospi(alpha),  d*cospi(alpha);
     0, 0, 0, 1];
end
