% para_identification_pinn_residual_validation.m
% 使用 PINN 残差模型在验证轨迹上检验泛化性
% 验证轨迹

% clear; clc;

%% 加载验证轨迹参数与训练结果
load('rbt_frqyz');
load('rbt_baseQR.mat');
load('rbt_pinn_residual.mat');

if ~exist('rbt_pinn', 'var')
    error('未找到 rbt_pinn 结构，请确认 rbt_pinn_residual.mat 是否正确保存。');
end

%% 生成验证轨迹
numb_link = 6;
ayz = rbt_frqyz.a;
byz = rbt_frqyz.b;
cyz = rbt_frqyz.c;
Total_Timeyz = 15;
tyz = 0:0.001:Total_Timeyz;
wyz = (2 * pi) / Total_Timeyz;
qyz = []; qdyz = []; qddyz = [];

for i = 1:numb_link
    [qyz(:,i), qdyz(:,i), qddyz(:,i)] = fourier_series_traj(tyz, cyz(i), ayz(:,i), byz(:,i), wyz, 5);
end

% 前后添加静止段
tsyz = 0:0.001:0.499;
teyz = tsyz + Total_Timeyz + 0.501;
qss = repmat(qyz(1,:), length(tsyz), 1);
qse = repmat(qyz(end,:), length(tsyz), 1);
qdss = zeros(length(tsyz), 6); qdse = zeros(length(tsyz), 6);
qddss = zeros(length(tsyz), 6); qddse = zeros(length(tsyz), 6);

t_all = [tsyz, tyz + 0.5, teyz];
q_all = [qss; qyz; qse];
qd_all = [qdss; qdyz; qdse];
qdd_all = [qddss; qddyz; qddse];
traj_dataq = [t_all', q_all];
traj_dataqd = [t_all', qd_all];
traj_dataqdd = [t_all', qdd_all];

%% 读取验证力矩数据
    alldata_yz = out.TAUtest.Data;
    TAU_meas = alldata_yz(1:6, :)'; % [N x 6]
 
% 样本数对齐
num_samples = size(q_all, 1);
if size(TAU_meas, 1) ~= num_samples
    n = min(num_samples, size(TAU_meas, 1));
    warning('验证力矩样本数(%d)与轨迹样本数(%d)不一致，已截断到 %d。', size(TAU_meas, 1), num_samples, n);
    q_all = q_all(1:n, :);
    qd_all = qd_all(1:n, :);
    qdd_all = qdd_all(1:n, :);
    t_all = t_all(1:n);
    TAU_meas = TAU_meas(1:n, :);
    num_samples = n;
end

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
E1 = rbt_baseQR.permutationMatrix(:, 1:rbt_baseQR.numberOfBaseParameters);
HG = zeros(num_samples * numb_link, size(E1, 2));

fprintf('正在构建验证轨迹的回归矩阵...\n');
for i = 1:num_samples
    if mod(i, 2000) == 0
        fprintf('  进度: %d/%d (%.1f%%)\n', i, num_samples, 100*i/num_samples);
    end
    Y_temp = Y_observation(robot, q_all(i,:), qd_all(i,:), qdd_all(i,:), [], 100);
    row_start = (i-1)*numb_link + 1;
    row_end = i*numb_link;
    HG(row_start:row_end, :) = Y_temp * E1;
end

%% 刚体力矩预测
PA_rigid = rbt_pinn.PA_rigid;
tau_rigid = HG * PA_rigid;
TAU_rigid = reshape(tau_rigid, [numb_link, num_samples])';

%% PINN残差预测
use_tanh_feature = true;
tanh_gain = 10;
if isfield(rbt_pinn, 'use_tanh_feature')
    use_tanh_feature = rbt_pinn.use_tanh_feature;
end
if isfield(rbt_pinn, 'tanh_gain')
    tanh_gain = rbt_pinn.tanh_gain;
end

nets = rbt_pinn.nets;
mu_all = rbt_pinn.mu;
sigma_all = rbt_pinn.sigma;

use_gpu = false;
if isfield(rbt_pinn, 'use_gpu')
    use_gpu = rbt_pinn.use_gpu;
end
if use_gpu
    try
        gpuDevice();
    catch
        warning('未检测到可用GPU，改用CPU。');
        use_gpu = false;
    end
end

TAU_res_pred = zeros(num_samples, numb_link);

fprintf('正在用训练好的网络进行残差预测...\n');
for j = 1:numb_link
    if use_tanh_feature
        X_full = [q_all(:,j), qd_all(:,j), qdd_all(:,j), tanh(tanh_gain * qd_all(:,j))];
    else
        X_full = [q_all(:,j), qd_all(:,j), qdd_all(:,j)];
    end
    mu = mu_all(j, :);
    sigma = sigma_all(j, :);
    sigma(sigma < 1e-9) = 1;

    Xn = (X_full - mu) ./ sigma;
    valid = all(isfinite(Xn), 2);

    Y_pred = nan(num_samples, 1);
    if any(valid)
        Y_pred(valid) = predictResidual(nets{j}, Xn(valid, :), use_gpu);
    end
    TAU_res_pred(:, j) = Y_pred;
end

TAU_pred = TAU_rigid + TAU_res_pred;

%% 指标与绘图
rms_rigid = sqrt(mean((TAU_meas - TAU_rigid).^2));
rms_total = sqrt(mean((TAU_meas - TAU_pred).^2));

fprintf('\n=== 验证集 RMSE 对比 ===\n');
fprintf('关节\t刚体\t\t刚体+PINN\t提升\n');
for j = 1:numb_link
    improve = (rms_rigid(j) - rms_total(j)) / rms_rigid(j) * 100;
    fprintf('J%d\t%.4f\t\t%.4f\t\t%.2f%%\n', j, rms_rigid(j), rms_total(j), improve);
end

figure(1); clf;
set(gcf, 'Name', '验证轨迹：刚体 vs 刚体+PINN', 'Color', 'w');
for j = 1:numb_link
    subplot(6, 2, 2*j-1);
    plot(TAU_meas(:,j), 'k', 'LineWidth', 1.2); hold on;
    plot(TAU_rigid(:,j), 'b--', 'LineWidth', 0.9);
    plot(TAU_pred(:,j), 'r-', 'LineWidth', 1.0);
    if j == 1
        legend('实测力矩', '刚体预测', '刚体+PINN预测', 'Location', 'best');
        title('力矩跟踪');
    end
    ylabel(['J', num2str(j), ' (Nm)']);
    grid on; axis tight;

    subplot(6, 2, 2*j);
    plot(TAU_meas(:,j) - TAU_rigid(:,j), 'b', 'Color', [0.6 0.6 1]); hold on;
    plot(TAU_meas(:,j) - TAU_pred(:,j), 'r', 'LineWidth', 1.0);
    if j == 1
        legend('刚体残差', '刚体+PINN残差', 'Location', 'best');
        title('残差对比');
    end
    grid on; axis tight;
end

%% 保存验证结果（可选）
rbt_pinn_val.TAU_meas = TAU_meas;
rbt_pinn_val.TAU_rigid = TAU_rigid;
rbt_pinn_val.TAU_res_pred = TAU_res_pred;
rbt_pinn_val.TAU_pred = TAU_pred;
rbt_pinn_val.rms_rigid = rms_rigid;
rbt_pinn_val.rms_total = rms_total;
rbt_pinn_val.use_tanh_feature = use_tanh_feature;
rbt_pinn_val.tanh_gain = tanh_gain;
save('rbt_pinn_residual_validation.mat', 'rbt_pinn_val');
fprintf('验证结果已保存到 rbt_pinn_residual_validation.mat\n');

%% 本地函数
function y = predictResidual(net, Xn, use_gpu)
if isa(net, 'dlnetwork')
    if use_gpu
        Xn = gpuArray(Xn);
    end
    dlX = dlarray(Xn', 'CB');
    Yp = predict(net, dlX);
    y = extractdata(Yp)';
    if use_gpu
        y = gather(y);
    end
else
    if use_gpu
        y = predict(net, Xn, 'ExecutionEnvironment', 'gpu');
        y = gather(y);
    else
        y = predict(net, Xn, 'ExecutionEnvironment', 'cpu');
    end
end
end