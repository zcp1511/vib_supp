%% 物理信息残差学习 (Pi-Residual Learning) - 6关节全量训练版
% clear; clc; close all;

% =========================================================================
% 1. 准备数据 (假设已运行过 para_identification.m)
% =========================================================================
% 如果工作区没有数据，尝试加载
% if ~exist('TAU_filt1', 'var') || ~exist('HG', 'var')
%     try
%         load('rbt_PA_ID.mat'); % 加载辨识结果
%         % 确保 q_all, qd_all 存在 (如果 para_identification.m 没保存，需重新运行那部分)
%         if ~exist('q_all', 'var')
%              error('请先运行 para_identification.m 生成 q_all, qd_all, TAU_filt1 等变量');
%         end
%     catch
%         error('未找到数据，请先运行 para_identification.m');
%     end
% end
% 
% fprintf('正在计算刚体动力学基准...\n');

% 计算刚体基准力矩 (Rigid Baseline)
tau_rigid_vec = HG * PA_LS; 
num_joints = 6;
num_samples = length(tau_rigid_vec) / num_joints;

% 重塑为 [Samples x Joints]
% 确保实测数据长度一致
if size(TAU_filt1, 1) > num_samples
    TAU_filt1 = TAU_filt1(1:num_samples, :);
end
TAU_rigid = reshape(tau_rigid_vec, [num_joints, num_samples])'; 

% 计算原始动力学残差 (Target for NN)
TAU_residual_true = TAU_filt1 - TAU_rigid;

% =========================================================================
% 2. 循环训练 6 个关节的神经网络
% =========================================================================
Models = cell(1, 6);          % 保存 6 个模型
TAU_nn_pred = zeros(size(TAU_residual_true)); % 保存 NN 预测的残差
window_size = 5;              % 历史窗口大小

fprintf('开始训练 6 个关节的残差网络...\n');

for joint_idx = 1:6
    fprintf('>>> 正在训练关节 %d ... ', joint_idx);
    
    % --- A. 特征构建 ---
    q_j = q_all(:, joint_idx);
    dq_j = qd_all(:, joint_idx);
    tau_rig_j = TAU_rigid(:, joint_idx);
    target_res_j = TAU_residual_true(:, joint_idx);
    
    X_data = [];
    Y_data = [];
    
    % start_idx = window_size + 1;
    end_idx = num_samples;
    
    % 构建滑动窗口特征
    % 预分配内存加速
    num_pts = end_idx - start_idx + 1;
    % X_data = zeros(num_pts, (window_size+1)*2 + 1);
    Y_data = zeros(num_pts, 1);
    
    row_cnt = 1;
    for k = start_idx:end_idx
        % win_q  = q_j(k-window_size : k)';
        % win_dq = dq_j(k-window_size : k)';
        % curr_tau = tau_rig_j(k);
        % 
        % X_data(row_cnt, :) = [win_q, win_dq, curr_tau];
        % 特征 1: 关节速度 (主要影响粘滞摩擦)
        feat_vel = dq_j(k);

        % 特征 2: 速度的符号 (主要影响库伦摩擦) - 非常重要！
        % tanh 用于近似 sign 函数，避免梯度不连续，利于神经网络学习
        feat_sign = tanh(100 * dq_j(k));

        % 特征 3: 刚体模型预测的力矩 (作为参考基准)
        feat_tau_rigid = tau_rig_j(k);

        % 特征 4: 负载相关的非线性项 (可选，如 cos(q))
        feat_pos = cos(q_j(k));

        % 组合特征向量 [1 x 4]
        % 这样网络只需要学习：残差与速度、方向的关系，而不是去猜时间序列
        X_data(row_cnt, :) = [feat_vel, feat_sign, feat_tau_rigid, feat_pos];

        % Y_data 保持不变
        Y_data(row_cnt, :) = target_res_j(k);
        Y_data(row_cnt, :) = target_res_j(k);
        row_cnt = row_cnt + 1;
    end
    
    % --- B. 网络训练 ---
    % 使用所有数据训练（或自行留出验证集）
    % 为了演示效果，这里使用全部数据，实际部署建议留 20% 做 Test
    
    % 针对不同关节力矩大小，正则化系数可微调，这里统一设置
    Mdl = fitrnet(X_data, Y_data, ...
        'LayerSizes', [20 20], ...   % 轻量级 MLP
        'Activations', 'tanh', ...
        'Standardize', true, ...     % 必须标准化
        'Lambda', 1e-4);
    
    Models{joint_idx} = Mdl;
    
    % --- C. 预测回代 ---
    Y_pred = predict(Mdl, X_data);
    
    % 将预测结果填回大矩阵 (注意时间索引偏移)
    TAU_nn_pred(start_idx:end_idx, joint_idx) = Y_pred;
    
    % 计算该关节的提升效果
    res_orig = std(Y_data);
    res_new  = std(Y_data - Y_pred);
    fprintf('RMSE 降低: %.2f -> %.2f (提升 %.1f%%)\n', ...
        res_orig, res_new, (res_orig-res_new)/res_orig*100);
end
rbt_PA_NN.MD= Models;
filename = 'rbt_PA_NN.mat';
save(filename,'rbt_PA_NN');
% 计算混合模型总力矩 (Rigid + NN)
TAU_hybrid = TAU_rigid + TAU_nn_pred;

% =========================================================================
% 3. 绘图对比 (完全适配你的代码风格)
% =========================================================================
figure(1); clf;
set(gcf, 'Name', '全关节动力学模型对比', 'Color', 'w');

% 定义绘图数据
% 忽略前几个因为窗口导致的 0 值
plot_idx = (window_size+1):num_samples; 
t_axis = (plot_idx-1) * 0.001; % 假设采样周期 1ms，仅作示意

for i = 1:6
    mm = 2*i - 1;
    
    % --- 左列: 力矩跟踪对比 ---
    subplot(6, 2, mm);
    % 1. 实测力矩 (黑实线)
    plot(TAU_filt1(plot_idx, i), 'k', 'LineWidth', 1.2); hold on;
    % 2. 刚体模型预测 (蓝虚线)
    plot(TAU_rigid(plot_idx, i), 'b--', 'LineWidth', 1.0);
    % 3. 混合模型预测 (红点划线) - 这是你的新成果
    plot(TAU_hybrid(plot_idx, i), 'r-.', 'LineWidth', 1.2);
    
    ylabel(['J', num2str(i), ' (Nm)']);
    if i == 1
        legend('实测力矩', '刚体基准(LS)', '混合模型(Rigid+NN)', 'Location', 'best');
        title('关节力矩跟踪性能');
    end
    if i == 6, xlabel('Sample Points'); end
    grid on; xlim([0 length(plot_idx)]);
    
    % --- 右列: 残差对比 (重点看这里) ---
    subplot(6, 2, mm+1);
    
    % 原始刚体残差 (Real Residual)
    resid_rigid = TAU_filt1(plot_idx, i) - TAU_rigid(plot_idx, i);
    
    % 混合模型残差 (Final Residual after NN)
    resid_hybrid = TAU_filt1(plot_idx, i) - TAU_hybrid(plot_idx, i);
    
    % 绘图
    plot(resid_rigid, 'b', 'LineWidth', 0.8); hold on; % 蓝色背景
    plot(resid_hybrid, 'r', 'LineWidth', 1.0);         % 红色前景
    
    if i == 1
        legend('刚体模型残差', '混合模型残差(最终误差)');
        title('残差大幅抑制效果');
    end
    if i == 6, xlabel('Sample Points'); end
    grid on; xlim([0 length(plot_idx)]);
    
    % 在图上标注 RMSE 改善
    rmse_old = sqrt(mean(resid_rigid.^2));
    rmse_new = sqrt(mean(resid_hybrid.^2));
    title_str = sprintf('J%d RMSE: %.3f \\rightarrow \\color{red}%.3f', i, rmse_old, rmse_new);
    text(length(plot_idx)*0.05, max(resid_rigid)*0.8, title_str, 'FontWeight', 'bold');
end

fprintf('绘图完成。\n');
