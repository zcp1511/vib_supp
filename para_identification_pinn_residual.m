% para_identification_pinn_residual.m
% 在刚体参数基础上学习力矩残差（PINN式流程）
% 依赖：Robotics Toolbox（SerialLink/Y_observation）+ Deep Learning Toolbox

clear; clc;

%% 加载数据与刚体参数
load('rbt_frq');
load('rbt_baseQR.mat');
load('rbt_IDTAU.mat');
load('rbt_PA_ID.mat');

param_source = 'robust'; % 'robust' 或 'ls'

%% 轨迹（与辨识一致）
numb_link = 6;
a = rbt_frq.a; % sin coeffs
b = rbt_frq.b; % cos coeffs
c = rbt_frq.c; % p0 coeffs
Total_Time = 15;
t = 0:0.001:Total_Time;
omega = (2 * pi) / Total_Time;

q = [];
qd = [];
qdd = [];
for i = 1:numb_link
    [q(:,i), qd(:,i), qdd(:,i)] = fourier_series_traj(t, c(i), a(:,i), b(:,i), omega, 5);
end

% 前后添加静止段
 ts = 0:0.001:0.499;
 te = ts + Total_Time + 0.501;
 for i = 1:numel(ts)
     qss(i,:) = q(1,:);
     qse(i,:) = q(end,:);
     qdss(i,:) = qd(1,:);
     qdse(i,:) = qd(end,:);
     qddss(i,:) = qdd(1,:);
     qddse(i,:) = qdd(end,:);
 end

 t_all = [ts, t + 0.5, te];
 q_all = [qss; q; qse];
 qd_all = [qdss; qd; qdse];
 qdd_all = [qddss; qdd; qddse];

%% 机器人DH模型
L(1)=Link('d',0.00,'a',0.00,'alpha', 0 ,'offset',0  ,'modified');
L(2)=Link('d',0.00,'a',0.175,'alpha', -pi/2  ,'offset',-pi/2   ,'modified');
L(3)=Link('d',0.00,'a',0.9,'alpha', 0 ,'offset',0 ,'modified');
L(4)=Link('d',0.96,'a',0.175,'alpha', -pi/2 ,'offset',0    ,'modified');
L(5)=Link('d',0.00,'a',0.00,'alpha', pi/2,'offset',-pi    ,'modified');
L(6)=Link('d',0.135,'a',0.00,'alpha', pi/2    ,'offset',0   ,'modified');
robot=SerialLink(L,'name','zme');
robot.gravity = [0; 0; 9.80665];

%% 构建回归矩阵
E1 = rbt_baseQR.permutationMatrix(:,1:rbt_baseQR.numberOfBaseParameters);
num_samples = size(q_all,1);
num_base_params = size(E1, 2);
TAU_meas = rbt_IDTAU.TAU;

HG = zeros(num_samples * numb_link, num_base_params);
RTAU = zeros(num_samples * numb_link, 1);

fprintf('正在构建回归矩阵...\n');
for i = 1:num_samples
    Y_temp = Y_observation(robot, q_all(i,:), qd_all(i,:), qdd_all(i,:), [], 100);
    row_start = (i-1)*numb_link + 1;
    row_end = i*numb_link;
    HG(row_start:row_end, :) = Y_temp * E1;
    RTAU(row_start:row_end, :) = TAU_meas(i, :)';
end

%% 刚体力矩预测
switch lower(param_source)
    case 'robust'
        PA_rigid = rbt_PA_ID.PARobust;
    case 'ls'
        PA_rigid = rbt_PA_ID.PALS;
    otherwise
        error('未知的参数来源: %s', param_source);
end

tau_rigid = HG * PA_rigid;
TAU_rigid = reshape(tau_rigid, [numb_link, num_samples])';

%% 需要学习的残差
TAU_res = TAU_meas - TAU_rigid; % [num_samples x 6]

%% 从基参数还原基础摩擦（粘滞+库仑）
fric_kk = 100; % 与 Y_observation 一致
fric_viscous = zeros(numb_link,1);
fric_coulomb = zeros(numb_link,1);
if isfield(rbt_baseQR, 'beta')
    bb = rbt_baseQR.numberOfBaseParameters;
    E = rbt_baseQR.permutationMatrix;
    beta = rbt_baseQR.beta;
    % 从基参数还原标准参数向量（最小范数解）
    % PA_base = [I beta] * (E' * PA_full)  ->  P_perm = E' * PA_full
    B = [eye(bb), beta]; % size: bb x n_params
    PA_perm = B' * ((B * B') \ PA_rigid); % min-norm solution of B * x = PA_rigid
    PA_full = E * PA_perm;
    num_standard = size(PA_full, 1);
    num_fric = 2 * numb_link;
    fric_viscous = PA_full(num_standard-num_fric+1 : num_standard-numb_link);
    fric_coulomb = PA_full(num_standard-numb_link+1 : num_standard);
else
    error('缺少 rbt_baseQR.beta，无法从基参数还原摩擦系数。');
end
TAU_base_fric = qd_all .* fric_viscous' + tanh(fric_kk * qd_all) .* fric_coulomb';

%% 逐关节训练残差网络
rng(7);

use_physics = false; % 设为 false 切换为纯数据训练
max_epochs = 200;
mini_batch = 256; % only used when use_physics = false
learn_rate = 1e-3;
show_train_plot = true;
plot_every = 1; % 每个epoch更新一次曲线（更真实，但更慢）
use_gpu = true; % 是否启用GPU

if use_gpu
    try
        gpuDevice();
    catch
        warning('未检测到可用GPU，改用CPU。');
        use_gpu = false;
    end
end

% 物理约束损失权重（LuGre + 奇函数）
% 注意：刚体模型已包含库仑+粘滞摩擦（Y_observation）
% 因此 LuGre 约束以软约束形式施加在残差上
lambda_lugre = 0.2;
lambda_odd = 0.05;

% LuGre 初始化（每关节，可调；Fc 与 sigma2 固定为基础摩擦）
lugre_init = struct('Fs', 1.0, 'Fc', 0.6, 'vs', 0.05, ...
                    'sigma0', 50, 'sigma1', 1, 'sigma2', 0.1);

use_tanh_feature = true; % 是否加入 tanh(10*qd) 特征
tanh_gain = 10; % tanh 增益

dt = mean(diff(t_all));

nets = cell(numb_link,1);
lugre_params_all = cell(numb_link,1);
mu_all = zeros(numb_link, 3 + use_tanh_feature);
sigma_all = zeros(numb_link, 3 + use_tanh_feature);
TAU_res_pred = nan(num_samples, numb_link);

for j = 1:numb_link
    if use_tanh_feature
        X_full = [q_all(:,j), qd_all(:,j), qdd_all(:,j), tanh(tanh_gain * qd_all(:,j))];
    else
        X_full = [q_all(:,j), qd_all(:,j), qdd_all(:,j)];
    end
    Y_full = TAU_res(:,j);

    if use_physics
        fprintf('正在训练残差网络(物理约束) - 关节%d...\n', j);
        [net, lugre_params, mu, sigma, Y_pred_full] = trainResidualWithPhysics( ...
            X_full, Y_full, dt, max_epochs, learn_rate, lambda_lugre, lambda_odd, lugre_init, ...
            fric_viscous(j), fric_coulomb(j), fric_kk, use_tanh_feature, tanh_gain, ...
            j, show_train_plot, plot_every, use_gpu);
        TAU_res_pred(:,j) = Y_pred_full;
        lugre_params_all{j} = lugre_params;
    else
        fprintf('正在训练残差网络(纯数据) - 关节%d...\n', j);
        [net, mu, sigma, Y_pred_full] = trainResidualDataOnly( ...
            X_full, Y_full, max_epochs, mini_batch, use_gpu);
        TAU_res_pred(:,j) = Y_pred_full;
    end

    nets{j} = net;
    mu_all(j,:) = mu;
    sigma_all(j,:) = sigma;
end

%% 合并刚体与残差
TAU_pred = TAU_rigid + TAU_res_pred;

%% 指标
rms_rigid = sqrt(mean((TAU_meas - TAU_rigid).^2));
rms_total = sqrt(mean((TAU_meas - TAU_pred).^2));

fprintf('\\n=== RMSE 对比 ===\\n');
fprintf('关节\\t刚体\\t\\t刚体+PINN\\t提升\\n');
for j = 1:numb_link
    improve = (rms_rigid(j) - rms_total(j)) / rms_rigid(j) * 100;
    fprintf('J%d\t%.4f\t\t%.4f\t\t%.2f%%\n', j, rms_rigid(j), rms_total(j), improve);
end

%% 绘图：实测/刚体/刚体+PINN 以及残差
figure(1); clf;
set(gcf, 'Name', '刚体 vs 刚体+PINN 力矩跟踪', 'Color', 'w');
for j = 1:numb_link
    subplot(6,2,2*j-1);
    plot(TAU_meas(:,j), 'k', 'LineWidth', 1.2); hold on;
    plot(TAU_rigid(:,j), 'b--', 'LineWidth', 0.8);
    plot(TAU_pred(:,j), 'r-.', 'LineWidth', 1.0);
    if j == 1
        legend('实测力矩', '刚体预测', '刚体+PINN预测', 'Location', 'best');
        title('力矩跟踪');
    end
    ylabel(['J', num2str(j), ' (Nm)']);
    grid on; axis tight;

    subplot(6,2,2*j);
    plot(TAU_meas(:,j) - TAU_rigid(:,j), 'b', 'Color', [0.6 0.6 1]); hold on;
    plot(TAU_meas(:,j) - TAU_pred(:,j), 'r');
    if j == 1
        legend('刚体残差', '刚体+PINN残差');
        title('残差对比');
    end
    grid on; axis tight;
end

%% 保存结果
rbt_pinn.PA_rigid = PA_rigid;
rbt_pinn.param_source = param_source;
rbt_pinn.use_physics = use_physics;
rbt_pinn.lambda_lugre = lambda_lugre;
rbt_pinn.lambda_odd = lambda_odd;
rbt_pinn.lugre_params = lugre_params_all;
rbt_pinn.fric_viscous = fric_viscous;
rbt_pinn.fric_coulomb = fric_coulomb;
rbt_pinn.fric_kk = fric_kk;
rbt_pinn.use_tanh_feature = use_tanh_feature;
rbt_pinn.tanh_gain = tanh_gain;
rbt_pinn.nets = nets;
rbt_pinn.mu = mu_all;
rbt_pinn.sigma = sigma_all;
rbt_pinn.TAU_rigid = TAU_rigid;
rbt_pinn.TAU_res = TAU_res;
rbt_pinn.TAU_base_fric = TAU_base_fric;
rbt_pinn.TAU_res_pred = TAU_res_pred;
rbt_pinn.TAU_pred = TAU_pred;

save('rbt_pinn_residual.mat', 'rbt_pinn');
fprintf('结果已保存到 rbt_pinn_residual.mat\n');

%% 本地函数
function [net, lugre_params, mu, sigma, Y_pred_full] = trainResidualWithPhysics( ...
    X_full, Y_full, dt, max_epochs, learn_rate, lambda_lugre, lambda_odd, lugre_init, ...
    fric_b, fric_fc, fric_kk, use_tanh_feature, tanh_gain, ...
    joint_id, show_train_plot, plot_every, use_gpu)

idx = all(isfinite(X_full),2) & isfinite(Y_full);
X = X_full(idx,:);
Y = Y_full(idx,:);

if use_gpu
    X = gpuArray(X);
    Y = gpuArray(Y);
end

mu = mean(X,1);
sigma = std(X,0,1);
sigma(sigma < 1e-9) = 1;

input_dim = size(X,2);
layers = [
    featureInputLayer(input_dim,'Normalization','none')
    fullyConnectedLayer(64)
    reluLayer
    fullyConnectedLayer(64)
    reluLayer
    fullyConnectedLayer(32)
    reluLayer
    fullyConnectedLayer(1)
    ];
net = dlnetwork(layerGraph(layers));

% 用 softplus 初始化 LuGre 参数，保证为正（Fc、sigma2 固定）
if use_gpu
    to_dl = @(v) dlarray(gpuArray(v));
else
    to_dl = @(v) dlarray(v);
end
lugre_raw.Fs = to_dl(inv_softplus(lugre_init.Fs));
lugre_raw.vs = to_dl(inv_softplus(lugre_init.vs));
lugre_raw.sigma0 = to_dl(inv_softplus(lugre_init.sigma0));
lugre_raw.sigma1 = to_dl(inv_softplus(lugre_init.sigma1));
lugre_raw.Fc = to_dl(inv_softplus(fric_fc));
lugre_raw.sigma2 = to_dl(inv_softplus(fric_b));

trailingAvg = [];
trailingAvgSq = [];
z0 = to_dl(0);
lag.Fs = z0; lag.vs = z0;
lag.sigma0 = z0; lag.sigma1 = z0; lag.sigma2 = z0;
las.Fs = z0; las.vs = z0;
las.sigma0 = z0; las.sigma1 = z0; las.sigma2 = z0;

loss_hist = zeros(max_epochs,1);
if show_train_plot
    fig = figure(200 + joint_id); clf;
    set(fig, 'Name', sprintf('J%d Loss', joint_id), 'Color', 'w');
    ax = axes(fig);
    h = plot(ax, nan, nan, '-', 'LineWidth', 1.2);
    grid(ax, 'on');
    xlabel(ax, 'Epoch');
    ylabel(ax, 'Loss');
    title(ax, sprintf('J%d Loss', joint_id));
end

for epoch = 1:max_epochs
    [loss, grads, state, lugre_grads] = dlfeval(@modelGradients, ...
        net, X, Y, mu, sigma, dt, lugre_raw, lambda_lugre, lambda_odd, ...
        fric_b, fric_fc, fric_kk, use_tanh_feature, tanh_gain);
    net.State = state;

    [net, trailingAvg, trailingAvgSq] = adamupdate(net, grads, ...
        trailingAvg, trailingAvgSq, epoch, learn_rate);

    [lugre_raw.Fs, lag.Fs, las.Fs] = adamupdate(lugre_raw.Fs, lugre_grads.Fs, ...
        lag.Fs, las.Fs, epoch, learn_rate);
    [lugre_raw.vs, lag.vs, las.vs] = adamupdate(lugre_raw.vs, lugre_grads.vs, ...
        lag.vs, las.vs, epoch, learn_rate);
    [lugre_raw.sigma0, lag.sigma0, las.sigma0] = adamupdate(lugre_raw.sigma0, lugre_grads.sigma0, ...
        lag.sigma0, las.sigma0, epoch, learn_rate);
    [lugre_raw.sigma1, lag.sigma1, las.sigma1] = adamupdate(lugre_raw.sigma1, lugre_grads.sigma1, ...
        lag.sigma1, las.sigma1, epoch, learn_rate);
    % Fc 与 sigma2 为固定值，不更新

    loss_val = double(gather(extractdata(loss)));
    loss_hist(epoch) = loss_val;
    if show_train_plot && (epoch == 1 || mod(epoch, plot_every) == 0 || epoch == max_epochs)
        set(h, 'XData', 1:epoch, 'YData', loss_hist(1:epoch));
        drawnow;
    end

    if mod(epoch, 50) == 0
        fprintf('  轮次 %d，损失 %.4e\n', epoch, loss_val);
    end
end

% LuGre 摩擦力矩约束
p = unpackLugre(lugre_raw);
lugre_params.Fs = double(gather(extractdata(p.Fs)));
lugre_params.Fc = double(gather(extractdata(p.Fc)));
lugre_params.vs = double(gather(extractdata(p.vs)));
lugre_params.sigma0 = double(gather(extractdata(p.sigma0)));
lugre_params.sigma1 = double(gather(extractdata(p.sigma1)));
lugre_params.sigma2 = double(gather(extractdata(p.sigma2)));

% 基础摩擦（库仑+粘滞）来自已辨识参数
Y_pred_full = nan(size(Y_full));
Xn_full = (X_full - mu) ./ sigma;
valid = all(isfinite(Xn_full),2);
Xn_valid = Xn_full(valid,:);
dlX = dlarray(Xn_valid', 'CB');
Yp = forward(net, dlX);
Y_pred_full(valid) = extractdata(Yp)';
end

function [net, mu, sigma, Y_pred_full] = trainResidualDataOnly( ...
    X_full, Y_full, max_epochs, mini_batch, use_gpu)

idx = all(isfinite(X_full),2) & isfinite(Y_full);
X = X_full(idx,:);
Y = Y_full(idx,:);

mu = mean(X,1);
sigma = std(X,0,1);
sigma(sigma < 1e-9) = 1;
Xn = (X - mu) ./ sigma;

n = size(Xn,1);
p = randperm(n);
n_train = floor(0.8 * n);
n_val = floor(0.1 * n);
idx_train = p(1:n_train);
idx_val = p(n_train+1:n_train+n_val);

input_dim = size(X,2);
layers = [
    featureInputLayer(input_dim)
    fullyConnectedLayer(64)
    reluLayer
    fullyConnectedLayer(64)
    reluLayer
    fullyConnectedLayer(32)
    reluLayer
    fullyConnectedLayer(1)
    regressionLayer
];

options = trainingOptions('adam', ...
    'MaxEpochs', max_epochs, ...
    'MiniBatchSize', mini_batch, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', {Xn(idx_val,:), Y(idx_val,:)}, ...
    'Verbose', false, ...
    'Plots', 'training-progress', ...
    'ExecutionEnvironment', ternary(use_gpu, 'gpu', 'cpu'));

net = trainNetwork(Xn(idx_train,:), Y(idx_train,:), layers, options);

Y_pred_full = nan(size(Y_full));
Xn_full = (X_full - mu) ./ sigma;
valid = all(isfinite(Xn_full),2);
if use_gpu
    Y_pred_full(valid) = predict(net, Xn_full(valid,:), 'ExecutionEnvironment', 'gpu');
else
    Y_pred_full(valid) = predict(net, Xn_full(valid,:), 'ExecutionEnvironment', 'cpu');
end
end

function [loss, grads, state, lugre_grads] = modelGradients( ...
    net, X, Y, mu, sigma, dt, lugre_raw, lambda_lugre, lambda_odd, ...
    fric_b, fric_fc, fric_kk, use_tanh_feature, tanh_gain)

Xn = (X - mu) ./ sigma;
dlX = dlarray(Xn', 'CB');
dlY = dlarray(Y', 'CB');

Y_pred = forward(net, dlX);
state = net.State;

% 速度奇函数约束（软约束）
p = unpackLugre(lugre_raw);
qd = dlarray(X(:,2)', 'CB');
tau_lugre = lugreTorque(qd, dt, p);

% 某些 MATLAB 版本中 log1p 不支持 dlarray
tau_base = fric_b .* qd + fric_fc .* tanh(fric_kk .* qd);

% 某些 MATLAB 版本中 expm1 不支持 dlarray
X_flip = X;
X_flip(:,2) = -X_flip(:,2);
if use_tanh_feature
    X_flip(:,4) = tanh(tanh_gain * X_flip(:,2));
end
Xn_flip = (X_flip - mu) ./ sigma;
dlX_flip = dlarray(Xn_flip', 'CB');
Y_flip = forward(net, dlX_flip);

qd_flip = -qd;
tau_base_flip = fric_b .* qd_flip + fric_fc .* tanh(fric_kk .* qd_flip);

loss_data = mean((Y_pred - dlY).^2, 'all');
loss_lugre = mean((Y_pred + tau_base - tau_lugre).^2, 'all');
loss_odd = mean((Y_pred + tau_base + Y_flip + tau_base_flip).^2, 'all');

loss = loss_data + lambda_lugre * loss_lugre + lambda_odd * loss_odd;

[grads, gFs, gVs, gS0, gS1] = dlgradient(loss, net.Learnables, ...
    lugre_raw.Fs, lugre_raw.vs, lugre_raw.sigma0, lugre_raw.sigma1);

lugre_grads.Fs = gFs;
lugre_grads.vs = gVs;
lugre_grads.sigma0 = gS0;
lugre_grads.sigma1 = gS1;
end

function p = unpackLugre(lugre_raw)
p.Fs = softplus(lugre_raw.Fs);
p.Fc = softplus(lugre_raw.Fc);
p.vs = softplus(lugre_raw.vs);
p.sigma0 = softplus(lugre_raw.sigma0);
p.sigma1 = softplus(lugre_raw.sigma1);
p.sigma2 = softplus(lugre_raw.sigma2);
end

function tau = lugreTorque(qd, dt, p)
N = size(qd,2);
tau = dlarray(zeros(1, N), 'CB');
z = dlarray(0);

for k = 1:N
    v = qd(:,k);
    g = p.Fc + (p.Fs - p.Fc) .* exp(-(v ./ (p.vs + 1e-6)).^2);
    z_dot = v - (abs(v) ./ (g + 1e-6)) .* z;
    z = z + dt * z_dot;
    tau(:,k) = p.sigma0 .* z + p.sigma1 .* z_dot + p.sigma2 .* v;
end
end

function y = softplus(x)
% 某些 MATLAB 版本中 log1p 不支持 dlarray
y = log(1 + exp(x));
end

function x = inv_softplus(y)
% 某些 MATLAB 版本中 expm1 不支持 dlarray
if isa(y, 'dlarray')
    x = log(exp(y) - 1 + 1e-6);
else
    x = log(expm1(y));
end
end

function out = ternary(cond, a, b)
if cond
    out = a;
else
    out = b;
end
end
