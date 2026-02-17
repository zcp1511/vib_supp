%% ====== 轨迹生成 / TRAJ ======
function [x_ref, v_ref, a_ref] = Sim_traj_block(t, traj)
if nargin < 2
    error('Sim_traj_block:traj', 'Need t and traj struct.');
end
T = traj.tf - traj.t0;
if T <= 0
    error('Sim_traj_block:traj', 'traj.tf must be greater than traj.t0.');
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
