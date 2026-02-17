%% ====== 力映射 / FM ======
function F_ext_clean = Sim_force_map_block(tau_ext_hat, q_meas, rbt, fm, dt, reset)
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

function T = sac_mdh_T(theta, d, a, alpha)
alpha = alpha / pi;
T = [cos(theta), -sin(theta), 0, a;
     cospi(alpha)*sin(theta), cos(theta)*cospi(alpha), -sinpi(alpha), -d*sinpi(alpha);
     sinpi(alpha)*sin(theta), sinpi(alpha)*cos(theta),  cospi(alpha),  d*cospi(alpha);
     0, 0, 0, 1];
end

function x = sac_flip_1235(x)
x = x(:);
idx = [1 2 3 5];
idx = idx(idx <= numel(x));
x(idx) = -x(idx);
end
