%% ====== 广义动量观测器 / GMO ======
function tau_ext_hat = Sim_gmo_block(q, qd, tau_meas, model, rbt, gmo, dt, reset)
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
tau = sac_mdh_regressor_tau(q, qd, zeros(numel(q),1), rbt, model, fric_kk);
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

function x = sac_flip_1235(x)
x = x(:);
idx = [1 2 3 5];
idx = idx(idx <= numel(x));
x(idx) = -x(idx);
end

function tau_res = sac_gmo_tau_residual(~, ~, ~, ~)
% 如需 PINN 残差，请在仿真环境替换为网络推理版本
tau_res = zeros(6,1);
end
