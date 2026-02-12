%% 物理信息残差学习 (Pi-Residual Learning) 主程序
% 基于刚体动力学基准，使用神经网络学习未建模动态(摩擦、柔性)
% clear; clc; close all;

% =========================================================================
% 1. 加载数据与刚体参数 (来自 para_identification.m 的结果)
% =========================================================================
% 假设你已经运行过 para_identification.m，并且有以下变量：
% - robot: 机器人模型
% - PA_LS: 最小二乘法辨识出的标准刚体参数 (Inertia, Gravity, Fv, Fc)
% - HG: 回归矩阵
% - TAU_filt1: 实测力矩 (滤波后) [Samples x Joints]
% - q, qd, qdd: 关节位置、速度、加速度 [Samples x Joints]
% 如果没有，请先加载数据：
load('rbt_PA_ID.mat'); % 加载你之前保存的辨识结果
% 确保变量存在，如果没有请手动运行一次 para_identification.m 的前半部分

fprintf('正在计算刚体动力学基准...\n');

% =========================================================================
% 2. 计算刚体动力学基准 (Physics Baseline)
% =========================================================================
% 利用标准参数计算刚体力矩
% 注意：PA_LS 中包含了 Fc*sign(q) 和 Fv*q。
% 神经网络将学习这部分模型无法覆盖的"残差"（如Stribeck尖峰、位置相关的柔性力矩）
tau_rigid = HG * PA_LS; 

% 重塑为 [Samples x Joints]
num_joints = 6;
num_samples = length(tau_rigid) / num_joints;
TAU_rigid = reshape(tau_rigid, [num_joints, num_samples])'; 

% =========================================================================
% 3. 提取动力学残差 (Residual Extraction)
% =========================================================================
% Residual = Measured - Rigid_Model
TAU_residual = TAU_filt1 - TAU_rigid;

% 数据清洗：去除异常点 (Optional)
% 神经网络对离群点敏感，简单的限幅滤波
limit_res = 20; % 设置一个合理的残差上限 (Nm)
TAU_residual(abs(TAU_residual) > limit_res) = 0; % 或进行插值处理

% 绘图检查残差
figure(1); 
subplot(2,1,1); plot(TAU_filt1); title('实测力矩'); grid on;
subplot(2,1,2); plot(TAU_residual); title('动力学残差 (神经网络的学习目标)'); grid on;

% =========================================================================
% 4. 特征工程 (Feature Engineering) - 核心创新点
% =========================================================================
% 为了学习"柔性"和"迟滞"，仅输入当前状态是不够的，需要输入"历史窗口"
% 构建特征矩阵 X 和 标签 Y

fprintf('正在构建时序特征矩阵...\n');

window_size = 5; % 历史窗口大小 (例如过去5个采样点)
% 输入特征: [q(t), ..., q(t-k), dq(t), ..., dq(t-k), tau_rigid(t)]
% 不建议直接用 qdd (噪声大)，可以用 tau_rigid 代替 qdd 的信息量

X_data = [];
Y_data = [];

% 针对每个关节单独训练一个网络 (推荐，因为关节间耦合较弱，独立训练精度更高)
joint_idx = 1; % 以关节 1 为例，你可以加个循环做所有关节

% 准备该关节的数据
q_j = q_all(:, joint_idx); 
dq_j = qd_all(:, joint_idx); 
tau_rig_j = TAU_rigid(:, joint_idx);
tau_res_j = TAU_residual(:, joint_idx);

% 滑动窗口构建数据
start_idx = window_size + 1;
end_idx = num_samples;

for k = start_idx:end_idx
    % 提取历史窗口
    win_q  = q_j(k-window_size : k)';    % 1 x (w+1)
    win_dq = dq_j(k-window_size : k)';   % 1 x (w+1)
    
    % 当前时刻的刚体预测力矩 (作为强物理引导)
    curr_tau_rig = tau_rig_j(k);
    
    % 组合特征向量
    % Feature: [q_history, dq_history, rigid_torque_prediction]
    feat_vec = [win_q, win_dq, curr_tau_rig];
    
    X_data = [X_data; feat_vec];
    Y_data = [Y_data; tau_res_j(k)];
end

% =========================================================================
% 5. 神经网络训练 (Residual Learning)
% =========================================================================
fprintf('开始训练残差补偿网络 (Joint %d)...\n', joint_idx);

% 划分训练集与测试集 (80% / 20%)
cv = cvpartition(size(X_data,1), 'HoldOut', 0.2);
XTrain = X_data(training(cv), :);
YTrain = Y_data(training(cv), :);
XTest  = X_data(test(cv), :);
YTest  = Y_data(test(cv), :);

% 使用 fitrnet (浅层前馈网络，适合快速部署)
% 如果是 2021a 版本以前，可以用 feedforwardnet
opts = struct('Optimizer', 'lbfgs', 'MaxObjectiveEvaluations', 30);

Mdl = fitrnet(XTrain, YTrain, ...
    'LayerSizes', [20 20], ...       % 两个隐层，每层20个神经元 (轻量级)
    'Activations', 'tanh', ...       % tanh 适合动力学拟合
    'Standardize', true, ...         % 自动归一化 (非常重要!)
    'Lambda', 1e-4);                 % 正则化系数

% =========================================================================
% 6. 验证与测试
% =========================================================================
% 预测残差
YPred = predict(Mdl, XTest);

% 计算 RMSE
rmse_nn = sqrt(mean((YTest - YPred).^2));
fprintf('神经网络残差预测 RMSE: %.4f Nm\n', rmse_nn);

% 绘图对比
figure(2);
plot(YTest, 'k', 'LineWidth', 1); hold on;
plot(YPred, 'r--', 'LineWidth', 1.5);
legend('真实残差 (True Residual)', 'NN预测残差 (Learned Physics)');
title(['关节 ', num2str(joint_idx), ' 残差学习效果验证']);
grid on; xlim([1000 1500]); % 放大看局部

% =========================================================================
% 7. 最终混合模型效果 (Hybrid Model Performance)
% =========================================================================
% Hybrid = Rigid (Base) + NN (Residual)
% 在测试集上验证总力矩预测精度
tau_rigid_test = XTest(:, end); % 我们把刚体力矩放在了特征的最后一位
tau_total_pred = tau_rigid_test + YPred;
tau_total_true = tau_rigid_test + YTest; % 这等于原始测量的 tau_meas

figure(3);
plot(tau_total_true, 'k'); hold on;
plot(tau_total_pred, 'g--');
legend('实测总力矩', '混合模型预测 (Rigid+NN)');
title('最终混合动力学模型效果');
grid on;

fprintf('完成！网络 Mdl 现可用于控制器前馈补偿。\n');