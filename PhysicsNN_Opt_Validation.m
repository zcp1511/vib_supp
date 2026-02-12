%% 混合模型验证程序 (基于 PhysicsNN_Opt.m 训练结果)
% 用于验证训练好的混合模型在新轨迹上的性能

% clear; clc; close all;

%% 第1步：数据加载（与 PhysicsNN_yz.m 保持一致）
fprintf('========================================\n');
fprintf('第1步：加载验证轨迹数据\n');
fprintf('========================================\n');

load('rbt_frqyz');     % 加载验证轨迹参数
load('rbt_baseQR.mat');% 加载机器人基参数映射
load('Hybrid_Model_Params.mat');


% 生成验证轨迹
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

% 前后加静止段
tsyz = 0:0.001:0.499;
teyz = tsyz + Total_Timeyz + 0.501;
qss = repmat(qyz(1,:), length(tsyz), 1);
qse = repmat(qyz(end,:), length(tsyz), 1);
qdss = zeros(length(tsyz), 6);
qdse = zeros(length(tsyz), 6);
qddss = zeros(length(tsyz), 6);
qddse = zeros(length(tsyz), 6);

t_allyz = [tsyz, tyz+0.5, teyz];
q_yz = [qss; qyz; qse];
qd_yz = [qdss; qdyz; qdse];
qdd_yz = [qddss; qddyz; qddse];
traj_dataq = [t_allyz', q_yz];traj_dataqd = [t_allyz', qd_yz];traj_dataqdd = [t_allyz', qdd_yz];
fprintf('验证轨迹样本数: %d\n', size(q_yz, 1));

% 加载实测力矩数据
 if exist('out', 'var')
    alldata_yz = out.TAUtest.Data;
    TAU_yz = alldata_yz(1:6, :)'; % [Samples x 6]
    fprintf('实测力矩数据加载成功: [%d x %d]\n', size(TAU_yz, 1), size(TAU_yz, 2));
 else
     error('请先加载验证集的实测力矩数据 out.TAUtest');
 end

%% 第2步：构建机器人模型和回归矩阵
fprintf('\n========================================\n');
fprintf('第2步：构建回归矩阵\n');
fprintf('========================================\n');

% 建立机器人DH参数（与训练代码保持一致）
L(1) = Link('d',0.00,'a',0.00,'alpha', 0 ,'offset',0  ,'modified');
L(2) = Link('d',0.00,'a',0.175,'alpha', -pi/2  ,'offset',-pi/2   ,'modified');
L(3) = Link('d',0.00,'a',0.9,'alpha', 0 ,'offset',0 ,'modified');
L(4) = Link('d',0.96,'a',0.175,'alpha', -pi/2 ,'offset',0    ,'modified');
L(5) = Link('d',0.00,'a',0.00,'alpha', pi/2,'offset',-pi    ,'modified');
L(6) = Link('d',0.135,'a',0.00,'alpha', pi/2    ,'offset',0   ,'modified');
robot = SerialLink(L,'name','zme');
robot.gravity = [0; 0; 9.80665];

% 构建回归矩阵
E1 = rbt_baseQR.permutationMatrix(:, 1:rbt_baseQR.numberOfBaseParameters);
num_samples_yz = size(q_yz, 1);
num_base_params = size(E1, 2);
HG_yz = zeros(num_samples_yz * numb_link, num_base_params);

fprintf('正在构建验证轨迹的回归矩阵 (样本数: %d)...\n', num_samples_yz);
for i = 1:num_samples_yz
    if mod(i, 2000) == 0
        fprintf('  进度: %d/%d (%.1f%%)\n', i, num_samples_yz, 100*i/num_samples_yz);
    end
    Y_temp = Y_observation(robot, q_yz(i,:), qd_yz(i,:), qdd_yz(i,:), [], 100);
    row_start = (i-1)*numb_link + 1;
    row_end = i*numb_link;
    HG_yz(row_start:row_end, :) = Y_temp * E1;
end
fprintf('回归矩阵构建完成。\n');

%% 第3步：加载训练模型并计算刚体预测
fprintf('\n========================================\n');
fprintf('第3步：计算刚体模型预测\n');
fprintf('========================================\n');

% 加载训练好的模型参数
load('Hybrid_Model_Params.mat'); % 包含: net, theta_rigid, mu_X, sig_X
fprintf('模型参数加载成功。\n');
fprintf('  - 刚体参数维度: %d\n', length(theta_rigid));
fprintf('  - 特征归一化参数: mu_X [1 x %d], sig_X [1 x %d]\n', length(mu_X), length(sig_X));

% 计算刚体模型预测
fprintf('计算刚体模型预测...\n');
TAU_rigid_pred_vec = HG_yz * theta_rigid;
TAU_rigid_yz = reshape(TAU_rigid_pred_vec, 6, [])'; % [N x 6]
fprintf('刚体模型预测完成。\n');

%% 第4步：构建30维特征（与训练时保持一致）
fprintf('\n========================================\n');
fprintf('第4步：构建神经网络输入特征\n');
fprintf('========================================\n');

% 关键：必须与训练时完全一致
% [q(6), qd(6), qdd(6), tanh(100*qd)(6), TAU_rigid(6), abs(qd)(6)]
fprintf('构建30维特征向量...\n');
X_val_raw = [q_yz, qd_yz, qdd_yz, TAU_rigid_yz, abs(qd_yz)]; % [N x 30]
fprintf('  - 原始特征维度: [%d x %d]\n', size(X_val_raw, 1), size(X_val_raw, 2));

% 使用训练集的统计量进行归一化
X_val_norm = (X_val_raw - mu_X) ./ sig_X;
fprintf('  - 归一化完成。\n');

%% 第5步：神经网络预测残差
fprintf('\n========================================\n');
fprintf('第5步：神经网络预测残差\n');
fprintf('========================================\n');

% 转换为 dlarray 格式
X_val_dl = dlarray(X_val_norm', 'CB'); % [30 x N]

% 预测残差
fprintf('神经网络前向传播...\n');
TAU_res_pred_dl = predict(net, X_val_dl);
TAU_res_nn = extractdata(TAU_res_pred_dl)'; % [N x 6]
if exist('fric_scale', 'var')
    TAU_res_fric = tanh(100 * qd_yz) .* fric_scale';
else
    TAU_res_fric = zeros(size(TAU_res_nn));
end
TAU_res_yz = TAU_res_nn + TAU_res_fric;
fprintf('  - 残差预测维度: [%d x %d]\n', size(TAU_res_yz, 1), size(TAU_res_yz, 2));

% 合成混合模型预测
TAU_hybrid_yz = TAU_rigid_yz + TAU_res_yz;
fprintf('混合模型预测完成。\n');

%% 第6步：结果对比与绘图
fprintf('\n========================================\n');
fprintf('第6步：结果可视化\n');
fprintf('========================================\n');

figure('Name', '验证轨迹：混合模型性能', 'Color', 'w', 'Position', [50 50 1400 900]);

for i = 1:6
    mm = 2*i - 1;

    % 左列：力矩跟踪
    subplot(6, 2, mm);
    plot(TAU_yz(:, i), 'k', 'LineWidth', 1.5); hold on;
    plot(TAU_rigid_yz(:, i), 'r--', 'LineWidth', 1.0);
    plot(TAU_hybrid_yz(:, i), 'b-', 'LineWidth', 1.2);

    ylabel(['J', num2str(i), ' (Nm)']);
    xlim([0 num_samples_yz]);
    grid on;

    if i == 1
        legend('实测力矩', '刚体模型', '混合模型(刚体+NN)', ...
            'Location', 'northoutside', 'Orientation', 'horizontal');
        title('验证轨迹：力矩跟踪性能');
    end

    % 右列：残差对比
    subplot(6, 2, mm+1);
    resid_rigid = TAU_yz(:, i) - TAU_rigid_yz(:, i);
    resid_hybrid = TAU_yz(:, i) - TAU_hybrid_yz(:, i);

    plot(resid_rigid, 'r', 'LineWidth', 0.8); hold on;
    plot(resid_hybrid, 'b', 'LineWidth', 1.0);

    % 计算RMSE
    rms_rig = rms(resid_rigid);
    rms_hyb = rms(resid_hybrid);
    improve = (rms_rig - rms_hyb) / rms_rig * 100;

    title(sprintf('RMS: %.3f → %.3f (↑%.1f%%)', rms_rig, rms_hyb, improve));

    grid on;
    xlim([0 num_samples_yz]);
    ylabel('Error (Nm)');

    if i == 1
        legend('刚体模型残差', '混合模型残差', ...
            'Location', 'northoutside', 'Orientation', 'horizontal');
    end

    if i == 6
        subplot(6, 2, mm); xlabel('样本点');
        subplot(6, 2, mm+1); xlabel('样本点');
    end
end

fprintf('绘图完成。\n');

%% 第7步：打印统计结果
fprintf('\n========================================\n');
fprintf('验证轨迹性能统计\n');
fprintf('========================================\n');
fprintf('关节 | 刚体RMSE | 混合RMSE | 改进率\n');
fprintf('-----|----------|----------|--------\n');
for i = 1:6
    resid_rigid = TAU_yz(:, i) - TAU_rigid_yz(:, i);
    resid_hybrid = TAU_yz(:, i) - TAU_hybrid_yz(:, i);
    rms_rig = rms(resid_rigid);
    rms_hyb = rms(resid_hybrid);
    improve = (rms_rig - rms_hyb) / rms_rig * 100;
    fprintf('  %d  | %.4f   | %.4f   | %.1f%%\n', i, rms_rig, rms_hyb, improve);
end
fprintf('========================================\n');

% 计算平均改进率
all_rms_rig = zeros(6, 1);
all_rms_hyb = zeros(6, 1);
for i = 1:6
    resid_rigid = TAU_yz(:, i) - TAU_rigid_yz(:, i);
    resid_hybrid = TAU_yz(:, i) - TAU_hybrid_yz(:, i);
    all_rms_rig(i) = rms(resid_rigid);
    all_rms_hyb(i) = rms(resid_hybrid);
end
avg_improve = mean((all_rms_rig - all_rms_hyb) ./ all_rms_rig * 100);
fprintf('\n平均改进率: %.1f%%\n', avg_improve);
fprintf('========================================\n');
