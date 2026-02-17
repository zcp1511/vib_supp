%% ====== 逆运动学 / IK ======
function [q_cmd, qd_cmd] = Sim_kinematics_block(x_cmd, v_cmd, q_meas, kin, rbt, reset)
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

function T = sac_mdh_T(theta, d, a, alpha)
alpha = alpha / pi;
T = [cos(theta), -sin(theta), 0, a;
     cospi(alpha)*sin(theta), cos(theta)*cospi(alpha), -sinpi(alpha), -d*sinpi(alpha);
     sinpi(alpha)*sin(theta), sinpi(alpha)*cos(theta),  cospi(alpha),  d*cospi(alpha);
     0, 0, 0, 1];
end

function R = sac_kin_rpy2rotm(rpy)
roll = rpy(1); pitch = rpy(2); yaw = rpy(3);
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

function x = sac_flip_1235(x)
x = x(:);
idx = [1 2 3 5];
idx = idx(idx <= numel(x));
x(idx) = -x(idx);
end
