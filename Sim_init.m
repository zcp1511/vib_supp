% Sim_init.m - Initialize parameters for Simulink blocks (MDH-based).
% Run this script once before simulation.

%% ---------- Robot MDH (4x6) ----------
% rbt rows: [d; a; alpha; offset]
L(1)=Link('d',0.495,'a',0.000,'alpha', 0 ,'offset',0  ,'modified');
L(2)=Link('d',0.00,'a',0.175,'alpha', -pi/2  ,'offset',-pi/2   ,'modified');
L(3)=Link('d',0.00,'a',0.9,'alpha', 0 ,'offset',0 ,'modified');
L(4)=Link('d',0.96,'a',0.175,'alpha', -pi/2 ,'offset',0    ,'modified');
L(5)=Link('d',0.00,'a',0.00,'alpha', pi/2,'offset',-pi    ,'modified');
L(6)=Link('d',0.135,'a',0.00,'alpha', pi/2    ,'offset',0   ,'modified');
L(1).qlim = deg2rad([-180, 180]);
L(2).qlim = deg2rad([-90, 150]); 
L(3).qlim = deg2rad([-180, 75]);
L(4).qlim = deg2rad([-400, 400]);
L(5).qlim = deg2rad([-125, 120]);
L(6).qlim = deg2rad([-400, 400]);
robot=SerialLink(L,'name','WaferBot');
rbt_id=zeros(4,6);
for i=1:numb_link
    rbt_id(1,i)=robot.links(i).d;
    rbt_id(2,i)=robot.links(i).a;
    rbt_id(3,i)=robot.links(i).alpha;
    rbt_id(4,i)=robot.offset(i);
end
% rbt_id = [ ...
%     0.00, 0.00, 0.00, 0.96, 0.00, 0.135; ...
%     0.00, 0.175, 0.90, 0.175, 0.00, 0.00; ...
%     0.00, -pi/2, 0.00, -pi/2, pi/2,  pi/2; ...
%     0.00, -pi/2, 0.00, 0.00, -pi,  0.00 ];

rbt_urdf= [ ...
    0.495, 0.00, 0.00, 0.96, 0.00, 0.135; ...
    0.000, 0.175, 0.90, 0.175, 0.00, 0.00; ...
    0.00, -pi/2, 0.00, -pi/2, pi/2,  pi/2; ...
    0.00, -pi/2, 0.00, 0.00, -pi,  0.00 ];

use_urdf = false;
if use_urdf
    rbt = rbt_urdf;
else
    rbt = rbt_id;
end

%% ---------- Trajectory ----------
traj = struct();
traj.t0 = 0.0;
traj.tf = 5.0;
traj.x0 = [1.27; 0; 1.57; 0; -pi/2; 0];
traj.x1 = [1.1; 0; 1.2; 0; -pi/2; 0];
% traj.x0 = [1.; 0; 1; 0; pi/2; 0];
% traj.x1 = [1; 0.2; 1; 0; pi/2; 0];
traj.use_rpy = false;

%% ---------- Admittance ----------
adm = struct();
adm.Md = diag([2 2 2 0.2 0.2 0.2]);
adm.Dd = diag([80 80 80 5 5 5]);
adm.Kd = diag([200 200 200 10 10 10]);
adm.sat_e = [0.05 0.05 0.05 0.3 0.3 0.3]';
adm.sat_edot = [0.2 0.2 0.2 1 1 1]';

%% ---------- Kinematics ----------
kin = struct();
kin.lambda = 1e-3;
kin.max_iter = 20;
kin.tol = 1e-4;
kin.step_max = 0.2;
kin.use_rpy = false;
kin.rbt = rbt;

%% ---------- GMO ----------
gmo = struct();
gmo.Ko = 50 * ones(6,1);
gmo.use_c_transpose = false;
gmo.cT_eps = 1e-4;
gmo.integrator_limit = 1e6;
gmo.use_pinn = false;
gmo.qdd_alpha = 0.9;

%% ---------- Force mapping ----------
fm = struct();
fm.deadzone = 1.0 * ones(6,1);
fm.use_lpf = true;
fm.lpf_cutoff = 20.0;
fm.map_lambda = 1e-3;
fm.rbt = rbt;

%% ---------- Dynamic model ----------
model = struct();
model.n = 6;
model.rbt = rbt;
model.fric_kk = 100;
model.use_pinn = false;

% Load base parameter mapping and identified parameters if available
if exist('rbt_baseQR.mat', 'file') == 2
    baseQR = load('rbt_baseQR.mat');
    E = baseQR.rbt_baseQR.permutationMatrix;
    bb = baseQR.rbt_baseQR.numberOfBaseParameters;
    model.E1 = E(:, 1:bb);
else
    warning('Sim_init:MissingFile', 'rbt_baseQR.mat not found; model.E1 set empty.');
    model.E1 = [];
    E = [];
    bb = 0;
end

if exist('rbt_PA_ID.mat', 'file') == 2
    paID = load('rbt_PA_ID.mat');
    if isfield(paID.rbt_PA_ID, 'PARobust')
        model.PA_base = paID.rbt_PA_ID.PARobust;
    elseif isfield(paID.rbt_PA_ID, 'PALS')
        model.PA_base = paID.rbt_PA_ID.PALS;
    else
        warning('Sim_init:MissingParam', 'PARobust/PALS not found; model.PA_base empty.');
        model.PA_base = [];
    end
else
    warning('Sim_init:MissingFile', 'rbt_PA_ID.mat not found; model.PA_base empty.');
    model.PA_base = [];
end

% Recover friction if beta exists
model.fric_viscous = zeros(model.n,1);
model.fric_coulomb = zeros(model.n,1);
if exist('baseQR', 'var') && isfield(baseQR.rbt_baseQR, 'beta') && ~isempty(model.PA_base)
    beta = baseQR.rbt_baseQR.beta;
    B = [eye(bb), beta];
    PA_perm = B' * ((B * B') \ model.PA_base);
    PA_full = E * PA_perm;
    num_standard = size(PA_full, 1);
    num_fric = 2 * model.n;
    if num_standard >= num_fric
        model.fric_viscous = PA_full(num_standard - num_fric + 1 : num_standard - model.n);
        model.fric_coulomb = PA_full(num_standard - model.n + 1 : num_standard);
    end
else
    warning('Sim_init:MissingBeta', 'rbt_baseQR.beta missing; friction set to zeros.');
end
