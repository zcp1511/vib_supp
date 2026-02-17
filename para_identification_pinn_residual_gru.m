% para_identification_pinn_residual_gru.m
% 在刚体参数基础上学习力矩残差（GRU + Stribeck + 功率耗散约束）
% 依赖：Robotics Toolbox（SerialLink/Y_observation）+ Deep Learning Toolbox

clear; clc;
fprintf('开始运行 para_identification_pinn_residual_gru.m ...\n');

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

fprintf('正在构建回归矩阵... 样本数=%d\n', num_samples);
progress_step = 2000;
t_start = tic;
for i = 1:num_samples
    Y_temp = Y_observation(robot, q_all(i,:), qd_all(i,:), qdd_all(i,:), [], 100);
    row_start = (i-1)*numb_link + 1;
    row_end = i*numb_link;
    HG(row_start:row_end, :) = Y_temp * E1;
    RTAU(row_start:row_end, :) = TAU_meas(i, :)';
    if mod(i, progress_step) == 0 || i == num_samples
        fprintf('  进度: %d/%d (%.1f%%, %.1fs)\n', i, num_samples, 100*i/num_samples, toc(t_start));
        drawnow;
    end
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
    % PA_base = [I beta] * (E' * PA_full)  ->  P_perm = E' * PA_full
    B = [eye(bb), beta]; % 尺寸: bb x n_params
    PA_perm = B' * ((B * B') \ PA_rigid); % 最小范数解
    PA_full = E * PA_perm;
    num_standard = size(PA_full, 1);
    num_fric = 2 * numb_link;
    fric_viscous = PA_full(num_standard-num_fric+1 : num_standard-numb_link);
    fric_coulomb = PA_full(num_standard-numb_link+1 : num_standard);
else
    error('缺少 rbt_baseQR.beta，无法从基参数还原摩擦系数。');
end
TAU_base_fric = qd_all .* fric_viscous' + tanh(fric_kk * qd_all) .* fric_coulomb';

%% 逐关节训练残差网络（GRU + Stribeck + 功率耗散约束）
rng(7);

use_physics = false; % 设为 false 切换为纯数据训练
max_epochs = 800;
mini_batch = 32;
learn_rate = 1e-3;
show_train_plot = true;
plot_every = 1; % 每个epoch更新一次曲线（更真实，但更慢）
use_gpu = false; % AMD Windows 通常不可用

% 只训练指定关节（用于快速调参）
train_joints = 1; % 例如 [1] 或 [1 3 5]；留空表示全关节
if isempty(train_joints)
    train_joints = 1:numb_link;
end
train_joints = unique(train_joints(:))';
train_joints = train_joints(train_joints >= 1 & train_joints <= numb_link);
if isempty(train_joints)
    error('train_joints 为空或越界，请设置为 1~%d 之间的关节编号。', numb_link);
end

% 是否绘制所有关节（默认只画已训练关节）
plot_all_joints = false;
if plot_all_joints
    plot_joints = 1:numb_link;
else
    plot_joints = train_joints;
end

if use_gpu
    try
        gpuDevice();
    catch
        warning('未检测到可用GPU，改用CPU。');
        use_gpu = false;
    end
end

% 物理约束损失权重（Stribeck + 功率耗散）
lambda_stribeck = 0.05;
lambda_power = 0.01;

% 数据拟合损失（尖峰补偿可选：分段加权 / Huber / Charbonnier）
data_loss_mode = 'piecewise'; % 'weighted_mse' | 'piecewise' | 'huber' | 'charbonnier'

% 方案A：加权MSE（用于强调尖峰）
use_weighted_loss = true;
weight_alpha = 3.5;   % 权重强度（越大越强调尖峰）
weight_power = 1.0;   % 权重幂次（>1 更强调尖峰）
weight_eps = 1e-6;    % 防止除零
weight_clip = 8.0;    % 权重上限（<=0 表示不截断）

% 方案B：按残差幅值分段加权（基于 |Y| / scale）
piecewise_edges = [0.5 1.0 2.0];    % 阈值（倍数）
piecewise_weights = [1 3 6 12];      % 权重（长度=edges+1）

% 方案C：Huber 损失（delta 为 scale 倍数）
huber_delta = 1;

% 方案D：Charbonnier 损失（epsilon 为 scale 倍数）
charb_eps = 1e-2;
charb_p = 1.5;

% 抑制偏移与高频抖动的正则项
use_mean_loss = true;     % 抑制整体偏移（均值误差）
lambda_mean = 0.04;
use_smooth_loss = true;   % 抑制高频抖动（误差差分）
lambda_smooth = 0.03;

% Stribeck 初始化（学习额外摩擦）
stribeck_init = struct('Fs', 0.2, 'Fc', 0.1, 'vs', 0.05, 'B', 0.01);
stribeck_kk = 10; % sign近似

% 特征设置
use_tanh_feature = true; % 是否加入 tanh(10*qd) 特征
tanh_gain = 50;

% 序列切分
seq_len = 100;
seq_stride = 20;

% GRU 结构
dropout_rate = 0.0; % 建议先关掉抖动

dt = mean(diff(t_all));

nets = cell(numb_link,1);
stribeck_params_all = cell(numb_link,1);
mu_all = zeros(numb_link, 3 + use_tanh_feature);
sigma_all = zeros(numb_link, 3 + use_tanh_feature);
TAU_res_pred = nan(num_samples, numb_link);

for j = 1:numb_link
    if ~ismember(j, train_joints)
        TAU_res_pred(:,j) = 0; % 未训练关节：残差置零，只保留刚体
        nets{j} = [];
        mu_all(j,:) = nan;
        sigma_all(j,:) = nan;
        continue;
    end
    if use_tanh_feature
        X_full = [q_all(:,j), qd_all(:,j), qdd_all(:,j), tanh(tanh_gain * qd_all(:,j))];
    else
        X_full = [q_all(:,j), qd_all(:,j), qdd_all(:,j)];
    end
    Y_full = TAU_res(:,j);

    if use_physics
        fprintf('正在训练残差网络(GRU+物理约束) - 关节%d...\n', j);
        [net, stri_params, mu, sigma, Y_pred_full] = trainResidualGRU( ...
            X_full, Y_full, dt, max_epochs, mini_batch, learn_rate, ...
            lambda_stribeck, lambda_power, stribeck_init, stribeck_kk, ...
            data_loss_mode, use_weighted_loss, weight_alpha, weight_power, weight_eps, weight_clip, ...
            piecewise_edges, piecewise_weights, huber_delta, charb_eps, charb_p, ...
            use_mean_loss, lambda_mean, use_smooth_loss, lambda_smooth, ...
            dropout_rate, ...
            j, show_train_plot, plot_every, use_gpu, seq_len, seq_stride);
        TAU_res_pred(:,j) = Y_pred_full;
        stribeck_params_all{j} = stri_params;
    else
        fprintf('正在训练残差网络(GRU纯数据) - 关节%d...\n', j);
        [net, mu, sigma, Y_pred_full] = trainResidualGRUDataOnly( ...
            X_full, Y_full, max_epochs, mini_batch, learn_rate, ...
            data_loss_mode, use_weighted_loss, weight_alpha, weight_power, weight_eps, weight_clip, ...
            piecewise_edges, piecewise_weights, huber_delta, charb_eps, charb_p, ...
            use_mean_loss, lambda_mean, use_smooth_loss, lambda_smooth, ...
            dropout_rate, ...
            j, show_train_plot, plot_every, use_gpu, seq_len, seq_stride);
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
fprintf('关节\\t刚体\\t\\t刚体+GRU\\t提升\\n');
report_joints = plot_joints;
if numel(train_joints) == numb_link
    report_joints = 1:numb_link;
end
for j = report_joints
    improve = (rms_rigid(j) - rms_total(j)) / rms_rigid(j) * 100;
    fprintf('J%d\t%.4f\t\t%.4f\t\t%.2f%%\n', j, rms_rigid(j), rms_total(j), improve);
end

%% 绘图：实测/刚体/刚体+GRU 以及残差
figure(1); clf;
set(gcf, 'Name', '刚体 vs 刚体+GRU 力矩跟踪', 'Color', 'w');
nplot = numel(plot_joints);
for k = 1:nplot
    j = plot_joints(k);
    subplot(nplot,2,2*k-1);
    plot(TAU_meas(:,j), 'k', 'LineWidth', 1.2); hold on;
    plot(TAU_rigid(:,j), 'b--', 'LineWidth', 0.8);
    plot(TAU_pred(:,j), 'r-.', 'LineWidth', 1.0);
    if k == 1
        legend('实测力矩', '刚体预测', '刚体+GRU预测', 'Location', 'best');
        title('力矩跟踪');
    end
    ylabel(['J', num2str(j), ' (Nm)']);
    grid on; axis tight;

    subplot(nplot,2,2*k);
    plot(TAU_meas(:,j) - TAU_rigid(:,j), 'b', 'Color', [0.6 0.6 1]); hold on;
    plot(TAU_meas(:,j) - TAU_pred(:,j), 'r');
    if k == 1
        legend('刚体残差', '刚体+GRU残差');
        title('残差对比');
    end
    grid on; axis tight;
end

%% 保存结果
rbt_pinn.PA_rigid = PA_rigid;
rbt_pinn.param_source = param_source;
rbt_pinn.use_physics = use_physics;
rbt_pinn.lambda_stribeck = lambda_stribeck;
rbt_pinn.lambda_power = lambda_power;
rbt_pinn.stribeck_params = stribeck_params_all;
rbt_pinn.stribeck_kk = stribeck_kk;
rbt_pinn.fric_viscous = fric_viscous;
rbt_pinn.fric_coulomb = fric_coulomb;
rbt_pinn.fric_kk = fric_kk;
rbt_pinn.use_tanh_feature = use_tanh_feature;
rbt_pinn.tanh_gain = tanh_gain;
rbt_pinn.seq_len = seq_len;
rbt_pinn.seq_stride = seq_stride;
rbt_pinn.train_joints = train_joints;
rbt_pinn.data_loss_mode = data_loss_mode;
rbt_pinn.use_weighted_loss = use_weighted_loss;
rbt_pinn.weight_alpha = weight_alpha;
rbt_pinn.weight_power = weight_power;
rbt_pinn.weight_eps = weight_eps;
rbt_pinn.weight_clip = weight_clip;
rbt_pinn.piecewise_edges = piecewise_edges;
rbt_pinn.piecewise_weights = piecewise_weights;
rbt_pinn.huber_delta = huber_delta;
rbt_pinn.charb_eps = charb_eps;
rbt_pinn.charb_p = charb_p;
rbt_pinn.use_mean_loss = use_mean_loss;
rbt_pinn.lambda_mean = lambda_mean;
rbt_pinn.use_smooth_loss = use_smooth_loss;
rbt_pinn.lambda_smooth = lambda_smooth;
rbt_pinn.dropout_rate = dropout_rate;
rbt_pinn.nets = nets;
rbt_pinn.mu = mu_all;
rbt_pinn.sigma = sigma_all;
rbt_pinn.TAU_rigid = TAU_rigid;
rbt_pinn.TAU_res = TAU_res;
rbt_pinn.TAU_base_fric = TAU_base_fric;
rbt_pinn.TAU_res_pred = TAU_res_pred;
rbt_pinn.TAU_pred = TAU_pred;

save('rbt_pinn_residual_gru.mat', 'rbt_pinn');
fprintf('结果已保存到 rbt_pinn_residual_gru.mat\n');

%% 本地函数
function [net, stri_params, mu, sigma, Y_pred_full] = trainResidualGRU( ...
    X_full, Y_full, dt, max_epochs, mini_batch, learn_rate, ...
    lambda_stri, lambda_power, stri_init, stri_kk, ...
    data_loss_mode, use_weighted_loss, weight_alpha, weight_power, weight_eps, weight_clip, ...
    piecewise_edges, piecewise_weights, huber_delta, charb_eps, charb_p, ...
    use_mean_loss, lambda_mean, use_smooth_loss, lambda_smooth, ...
    dropout_rate, ...
    joint_id, show_train_plot, plot_every, use_gpu, seq_len, seq_stride)

idx = all(isfinite(X_full),2) & isfinite(Y_full);
X = X_full(idx,:);
Y = Y_full(idx,:);

mu = mean(X,1);
sigma = std(X,0,1);
sigma(sigma < 1e-9) = 1;
Xn = (X - mu) ./ sigma;

[Xseq, Yseq] = splitSequences(Xn, Y, seq_len, seq_stride);

input_dim = size(Xn,2);
num_hidden1 = 64;
num_hidden2 = 64;

layers = [
    sequenceInputLayer(input_dim, 'Normalization', 'none')
    gruLayer(num_hidden1, 'OutputMode', 'sequence')
    dropoutLayer(dropout_rate)
    gruLayer(num_hidden2, 'OutputMode', 'sequence')
    dropoutLayer(dropout_rate)
    fullyConnectedLayer(1)
    ];
net = dlnetwork(layerGraph(layers));

% Stribeck 参数（学习额外摩擦）
if use_gpu
    to_dl = @(v) dlarray(gpuArray(v));
else
    to_dl = @(v) dlarray(v);
end

fc0 = stri_init.Fc;
dfs0 = max(stri_init.Fs - stri_init.Fc, 1e-4);
str_raw.Fc = to_dl(inv_softplus(fc0));
str_raw.dFs = to_dl(inv_softplus(dfs0));
str_raw.vs = to_dl(inv_softplus(stri_init.vs));
str_raw.B = to_dl(inv_softplus(stri_init.B));

trailingAvg = [];
trailingAvgSq = [];
lag.Fc = to_dl(0); lag.dFs = to_dl(0); lag.vs = to_dl(0); lag.B = to_dl(0);
las.Fc = to_dl(0); las.dFs = to_dl(0); las.vs = to_dl(0); las.B = to_dl(0);

dsX = arrayDatastore(Xseq, 'IterationDimension', 1);
dsY = arrayDatastore(Yseq, 'IterationDimension', 1);
ds = combine(dsX, dsY);
mbq = minibatchqueue(ds, ...
    'MiniBatchSize', mini_batch, ...
    'MiniBatchFcn', @(x,y) preprocessMiniBatch(x, y, use_gpu), ...
    'MiniBatchFormat', {'CTB','CTB'});

loss_hist = zeros(max_epochs,1);
if show_train_plot
    fig = figure(300 + joint_id); clf;
    set(fig, 'Name', sprintf('J%d Loss', joint_id), 'Color', 'w');
    ax = axes(fig);
    h = plot(ax, nan, nan, '-', 'LineWidth', 1.2);
    grid(ax, 'on');
    xlabel(ax, 'Epoch');
    ylabel(ax, 'Loss');
    title(ax, sprintf('J%d Loss', joint_id));
end

for epoch = 1:max_epochs
    reset(mbq);
    loss_epoch = 0;
    num_batches = 0;
    while hasdata(mbq)
        [dlX, dlY] = next(mbq);
        [loss, grads, str_grads] = dlfeval(@modelGradientsGRU, ...
            net, dlX, dlY, str_raw, lambda_stri, lambda_power, stri_kk, ...
            data_loss_mode, use_weighted_loss, weight_alpha, weight_power, weight_eps, weight_clip, ...
            piecewise_edges, piecewise_weights, huber_delta, charb_eps, charb_p, ...
            use_mean_loss, lambda_mean, use_smooth_loss, lambda_smooth);

        [net, trailingAvg, trailingAvgSq] = adamupdate(net, grads, ...
            trailingAvg, trailingAvgSq, epoch, learn_rate);

        [str_raw.Fc, lag.Fc, las.Fc] = adamupdate(str_raw.Fc, str_grads.Fc, ...
            lag.Fc, las.Fc, epoch, learn_rate);
        [str_raw.dFs, lag.dFs, las.dFs] = adamupdate(str_raw.dFs, str_grads.dFs, ...
            lag.dFs, las.dFs, epoch, learn_rate);
        [str_raw.vs, lag.vs, las.vs] = adamupdate(str_raw.vs, str_grads.vs, ...
            lag.vs, las.vs, epoch, learn_rate);
        [str_raw.B, lag.B, las.B] = adamupdate(str_raw.B, str_grads.B, ...
            lag.B, las.B, epoch, learn_rate);

        loss_epoch = loss_epoch + double(gather(extractdata(loss)));
        num_batches = num_batches + 1;
    end

    loss_val = loss_epoch / max(num_batches,1);
    loss_hist(epoch) = loss_val;
    if show_train_plot && (epoch == 1 || mod(epoch, plot_every) == 0 || epoch == max_epochs)
        set(h, 'XData', 1:epoch, 'YData', loss_hist(1:epoch));
        drawnow;
    end

    if mod(epoch, 50) == 0
        fprintf('  Epoch %d, loss %.4e\n', epoch, loss_val);
    end
end

% Stribeck 曲线（额外摩擦）
p = unpackStribeck(str_raw);
stri_params.Fs = double(gather(extractdata(p.Fs)));
stri_params.Fc = double(gather(extractdata(p.Fc)));
stri_params.vs = double(gather(extractdata(p.vs)));
stri_params.B  = double(gather(extractdata(p.B)));

% 功率耗散约束：惩罚正功率
Xn_full = (X_full - mu) ./ sigma;
Xn_full = Xn_full'; % C x T
if use_gpu
    dlX_full = dlarray(gpuArray(Xn_full), 'CTB');
else
    dlX_full = dlarray(Xn_full, 'CTB');
end
Yp = forward(net, dlX_full);
Yp = squeeze(extractdata(Yp)); % [1 x T] or [T x 1]
Y_pred_full = Yp(:);

end

function [net, mu, sigma, Y_pred_full] = trainResidualGRUDataOnly( ...
    X_full, Y_full, max_epochs, mini_batch, learn_rate, ...
    data_loss_mode, use_weighted_loss, weight_alpha, weight_power, weight_eps, weight_clip, ...
    piecewise_edges, piecewise_weights, huber_delta, charb_eps, charb_p, ...
    use_mean_loss, lambda_mean, use_smooth_loss, lambda_smooth, ...
    dropout_rate, ...
    joint_id, show_train_plot, plot_every, use_gpu, seq_len, seq_stride)

idx = all(isfinite(X_full),2) & isfinite(Y_full);
X = X_full(idx,:);
Y = Y_full(idx,:);

mu = mean(X,1);
sigma = std(X,0,1);
sigma(sigma < 1e-9) = 1;
Xn = (X - mu) ./ sigma;

[Xseq, Yseq] = splitSequences(Xn, Y, seq_len, seq_stride);

input_dim = size(Xn,2);
num_hidden1 = 64;
num_hidden2 = 64;

layers = [
    sequenceInputLayer(input_dim, 'Normalization', 'none')
    gruLayer(num_hidden1, 'OutputMode', 'sequence')
    dropoutLayer(dropout_rate)
    gruLayer(num_hidden2, 'OutputMode', 'sequence')
    dropoutLayer(dropout_rate)
    fullyConnectedLayer(1)
    ];
net = dlnetwork(layerGraph(layers));

dsX = arrayDatastore(Xseq, 'IterationDimension', 1);
dsY = arrayDatastore(Yseq, 'IterationDimension', 1);
ds = combine(dsX, dsY);
mbq = minibatchqueue(ds, ...
    'MiniBatchSize', mini_batch, ...
    'MiniBatchFcn', @(x,y) preprocessMiniBatch(x, y, use_gpu), ...
    'MiniBatchFormat', {'CTB','CTB'});

trailingAvg = [];
trailingAvgSq = [];

loss_hist = zeros(max_epochs,1);
if show_train_plot
    fig = figure(350 + joint_id); clf;
    set(fig, 'Name', sprintf('J%d Loss', joint_id), 'Color', 'w');
    ax = axes(fig);
    h = plot(ax, nan, nan, '-', 'LineWidth', 1.2);
    grid(ax, 'on');
    xlabel(ax, 'Epoch');
    ylabel(ax, 'Loss');
    title(ax, sprintf('J%d Loss', joint_id));
end

for epoch = 1:max_epochs
    reset(mbq);
    loss_epoch = 0;
    num_batches = 0;
    while hasdata(mbq)
        [dlX, dlY] = next(mbq);
        [loss, grads] = dlfeval(@modelGradientsGRUData, net, dlX, dlY, ...
            data_loss_mode, use_weighted_loss, weight_alpha, weight_power, weight_eps, weight_clip, ...
            piecewise_edges, piecewise_weights, huber_delta, charb_eps, charb_p, ...
            use_mean_loss, lambda_mean, use_smooth_loss, lambda_smooth);
        [net, trailingAvg, trailingAvgSq] = adamupdate(net, grads, ...
            trailingAvg, trailingAvgSq, epoch, learn_rate);
        loss_epoch = loss_epoch + double(gather(extractdata(loss)));
        num_batches = num_batches + 1;
    end

    loss_val = loss_epoch / max(num_batches,1);
    loss_hist(epoch) = loss_val;
    if show_train_plot && (epoch == 1 || mod(epoch, plot_every) == 0 || epoch == max_epochs)
        set(h, 'XData', 1:epoch, 'YData', loss_hist(1:epoch));
        drawnow;
    end

    if mod(epoch, 50) == 0
        fprintf('  Epoch %d, loss %.4e\n', epoch, loss_val);
    end
end

% 顺序预测全序列（GRU有状态）
Xn_full = (X_full - mu) ./ sigma;
Xn_full = Xn_full';
if use_gpu
    dlX_full = dlarray(gpuArray(Xn_full), 'CTB');
else
    dlX_full = dlarray(Xn_full, 'CTB');
end
Yp = forward(net, dlX_full);
Yp = squeeze(extractdata(Yp)); % [1 x T] or [T x 1]
Y_pred_full = Yp(:);
end

function [loss, grads, str_grads] = modelGradientsGRU(net, dlX, dlY, str_raw, lambda_stri, lambda_power, stri_kk, ...
    data_loss_mode, use_weighted_loss, weight_alpha, weight_power, weight_eps, weight_clip, ...
    piecewise_edges, piecewise_weights, huber_delta, charb_eps, charb_p, ...
    use_mean_loss, lambda_mean, use_smooth_loss, lambda_smooth)

Y_pred = forward(net, dlX);

% qd 为第2个特征
qd = dlX(2,:,:);

% Stribeck params
p = unpackStribeck(str_raw);

% Stribeck 参数
tau_str = (p.Fc + (p.Fs - p.Fc) .* exp(-(qd ./ (p.vs + 1e-6)).^2)) .* tanh(stri_kk * qd) + p.B .* qd;

% 功率耗散约束：惩罚正功率
power = Y_pred .* qd;
loss_power = mean(max(power, 0).^2, 'all');

loss_data = dataLoss(Y_pred, dlY, data_loss_mode, ...
    use_weighted_loss, weight_alpha, weight_power, weight_eps, weight_clip, ...
    piecewise_edges, piecewise_weights, huber_delta, charb_eps, charb_p);
loss_mean = meanLoss(Y_pred, dlY, use_mean_loss);
loss_smooth = smoothLoss(Y_pred, dlY, use_smooth_loss);
loss_str = mean((Y_pred - tau_str).^2, 'all');

loss = loss_data + lambda_stri * loss_str + lambda_power * loss_power ...
    + lambda_mean * loss_mean + lambda_smooth * loss_smooth;

[grads, gFc, gDfs, gVs, gB] = dlgradient(loss, net.Learnables, ...
    str_raw.Fc, str_raw.dFs, str_raw.vs, str_raw.B);

str_grads.Fc = gFc;
str_grads.dFs = gDfs;
str_grads.vs = gVs;
str_grads.B = gB;
end

function [loss, grads] = modelGradientsGRUData(net, dlX, dlY, ...
    data_loss_mode, use_weighted_loss, weight_alpha, weight_power, weight_eps, weight_clip, ...
    piecewise_edges, piecewise_weights, huber_delta, charb_eps, charb_p, ...
    use_mean_loss, lambda_mean, use_smooth_loss, lambda_smooth)
Y_pred = forward(net, dlX);
loss = dataLoss(Y_pred, dlY, data_loss_mode, ...
    use_weighted_loss, weight_alpha, weight_power, weight_eps, weight_clip, ...
    piecewise_edges, piecewise_weights, huber_delta, charb_eps, charb_p);
loss = loss + lambda_mean * meanLoss(Y_pred, dlY, use_mean_loss) ...
    + lambda_smooth * smoothLoss(Y_pred, dlY, use_smooth_loss);
[grads] = dlgradient(loss, net.Learnables);
end

function [Xseq, Yseq] = splitSequences(X, Y, seq_len, seq_stride)
N = size(X,1);
if N < seq_len
    error('序列长度(%d)大于数据长度(%d)。', seq_len, N);
end
start_idx = 1:seq_stride:(N - seq_len + 1);
num_seq = numel(start_idx);
Xseq = cell(num_seq,1);
Yseq = cell(num_seq,1);
for i = 1:num_seq
    s = start_idx(i);
    e = s + seq_len - 1;
    Xseq{i} = X(s:e, :)'; % C x T
    Yseq{i} = Y(s:e, :)'; % 1 x T
end
end

function p = unpackStribeck(str_raw)
Fc = softplus(str_raw.Fc);
dFs = softplus(str_raw.dFs);
Fs = Fc + dFs;
vs = softplus(str_raw.vs);
B = softplus(str_raw.B);

p.Fs = Fs;
p.Fc = Fc;
p.vs = vs;
p.B = B;
end

function y = softplus(x)
y = log(1 + exp(x));
end

function x = inv_softplus(y)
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

function loss = dataLoss(Y_pred, Y_true, mode, ...
    use_weighted_loss, weight_alpha, weight_power, weight_eps, weight_clip, ...
    piecewise_edges, piecewise_weights, huber_delta, charb_eps, charb_p)

err = Y_pred - Y_true;
scale = mean(abs(Y_true), 'all') + weight_eps;

switch lower(mode)
    case 'weighted_mse'
        if ~use_weighted_loss
            loss = mean(err.^2, 'all');
            return;
        end
        w = 1 + weight_alpha * (abs(Y_true) ./ scale) .^ weight_power;
        if weight_clip > 0
            w = min(w, weight_clip);
        end
        loss = mean(w .* (err.^2), 'all');

    case 'piecewise'
        if numel(piecewise_weights) ~= numel(piecewise_edges) + 1
            error('piecewise_weights 长度必须等于 piecewise_edges+1。');
        end
        r = abs(Y_true) ./ scale;
        w = piecewise_weights(1) .* ones(size(r), 'like', r);
        for i = 1:numel(piecewise_edges)
            w = w + (r > piecewise_edges(i)) .* (piecewise_weights(i+1) - piecewise_weights(i));
        end
        loss = mean(w .* (err.^2), 'all');

    case 'huber'
        delta = huber_delta .* scale;
        abs_err = abs(err);
        quad = min(abs_err, delta);
        lin = abs_err - quad;
        loss = mean(0.5 * quad.^2 + delta .* lin, 'all');

    case 'charbonnier'
        epsv = charb_eps .* scale;
        loss = mean((err.^2 + epsv.^2).^(charb_p/2), 'all');

    otherwise
        error('未知的 data_loss_mode: %s', mode);
end
end

function loss = meanLoss(Y_pred, Y_true, use_mean_loss)
if ~use_mean_loss
    loss = dlarray(0);
    return;
end
err = Y_pred - Y_true;          % [C x T x B]
err_mean = mean(err, 2);        % 按时间求均值
loss = mean(err_mean.^2, 'all');
end

function loss = smoothLoss(Y_pred, Y_true, use_smooth_loss)
if ~use_smooth_loss
    loss = dlarray(0);
    return;
end
err = Y_pred - Y_true;          % [C x T x B]
% 某些 MATLAB 版本 diff 不支持 dlarray，用手动差分
err_d = err(:,2:end,:) - err(:,1:end-1,:); % 时间差分
loss = mean(err_d.^2, 'all');
end

function [dlX, dlY] = preprocessMiniBatch(Xcell, Ycell, use_gpu)
% 将 cell 序列拼接为 C x T x B，并转为 dlarray
Xcell = unwrapCells(Xcell);
Ycell = unwrapCells(Ycell);
Xcell = cellfun(@single, Xcell, 'UniformOutput', false);
Ycell = cellfun(@single, Ycell, 'UniformOutput', false);
X = cat(3, Xcell{:});
Y = cat(3, Ycell{:});
if use_gpu
    X = gpuArray(X);
    Y = gpuArray(Y);
end
dlX = dlarray(X, 'CTB');
dlY = dlarray(Y, 'CTB');
end

function c = unwrapCells(c)
% 递归解包嵌套 cell：确保最终每个元素是数值矩阵
while iscell(c) && isscalar(c) && iscell(c{1})
    c = c{1};
end
% 解包每个元素（arrayDatastore 可能把每个序列再包一层 cell）
for k = 1:numel(c)
    while iscell(c{k}) && isscalar(c{k})
        c{k} = c{k}{1};
    end
end
end
