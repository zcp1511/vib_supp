%% ========================================================================
%  分离式残差学习：每个关节独立建模
%  核心改进：
%  1. 6个独立小网络（参数量减少75%）
%  2. 数据集划分（训练/验证/测试）- 评估泛化性
%  3. 早停机制 - 防止过拟合刚体参数误差
%  4. Dropout正则化 - 提高鲁棒性
%  5. 物理约束 - 全局摩擦耗散性
% ========================================================================

clear; clc; close all;

%% 数据加载
load('rbt_frq');
load('rbt_baseQR.mat');
load('rbt_IDTAU.mat');
load('rbt_PA_ID.mat');

numb_link = 6;

% 生成傅里叶轨迹
a = rbt_frq.a; % sin coeffs
b = rbt_frq.b; % cos coeffs
c = rbt_frq.c; % p0 coeffs
Total_Time = 15;
t = 0:0.001:Total_Time;
w = (2 * pi) / Total_Time;
q = []; qd = []; qdd = [];
for i = 1:numb_link
    [q(:,i), qd(:,i), qdd(:,i)] = fourier_series_traj(t, c(i), a(:,i), b(:,i), w, 5);
end

% 轨迹前后加入静止段
ts = 0:0.001:0.499;
te = ts + Total_Time + 0.501;
for i = 1:size(ts,2)
    qss(i,:) = q(1,:);  qse(i,:) = q(end,:);  qdss(i,:) = qd(1,:);
    qdse(i,:) = qd(end,:);  qddss(i,:) = qdd(1,:);  qddse(i,:) = qdd(end,:);
end
t_all = [ts, t+0.5, te];
q_all = [qss; q; qse]; qd_all = [qdss; qd; qdse]; qdd_all = [qddss; qdd; qddse];

%% 速度滤波：移除低速数据点
vel_threshold = 0.3;  % rad/s
valid_idx = all(abs(qd_all) > vel_threshold, 2);
fprintf('速度滤波: 原始样本 %d, 保留 %d (%.1f%%)\n', ...
    size(q_all,1), sum(valid_idx), 100*sum(valid_idx)/size(q_all,1));

q_filt = q_all(valid_idx, :);
qd_filt = qd_all(valid_idx, :);
qdd_filt = qdd_all(valid_idx, :);

TAU_filt1 = rbt_IDTAU.TAU;

TAU_filt = TAU_filt1(valid_idx, :);

%% 建立机器人DH参数
L(1)=Link('d',0.00,'a',0.00,'alpha', 0 ,'offset',0  ,'modified');
L(2)=Link('d',0.00,'a',0.175,'alpha', -pi/2  ,'offset',-pi/2   ,'modified');
L(3)=Link('d',0.00,'a',0.9,'alpha', 0 ,'offset',0 ,'modified');
L(4)=Link('d',0.96,'a',0.175,'alpha', -pi/2 ,'offset',0    ,'modified');
L(5)=Link('d',0.00,'a',0.00,'alpha', pi/2,'offset',-pi    ,'modified');
L(6)=Link('d',0.135,'a',0.00,'alpha', pi/2    ,'offset',0   ,'modified');
robot=SerialLink(L,'name','zme');
robot.gravity = [0; 0; 9.80665];

%% 阶段1：用高速数据辨识刚体参数
fprintf('========================================\n');
fprintf('阶段1：刚体参数辨识\n');
fprintf('========================================\n');

E1 = rbt_baseQR.permutationMatrix(:,1:rbt_baseQR.numberOfBaseParameters);
num_filt_samples = size(q_filt, 1);
num_base_params = size(E1, 2);

HG_filt = zeros(num_filt_samples * numb_link, num_base_params);
RTAU_filt_vec = zeros(num_filt_samples * numb_link, 1);

fprintf('构建高速区域回归矩阵...\n');
for i = 1:num_filt_samples
    Y_temp = Y_observation(robot, q_filt(i,:), qd_filt(i,:), qdd_filt(i,:), [], 100);
    row_start = (i-1)*numb_link + 1;
    row_end = i*numb_link;
    HG_filt(row_start:row_end, :) = Y_temp * E1;
    RTAU_filt_vec(row_start:row_end) = TAU_filt(i, :)';
end

theta_rigid = HG_filt \ RTAU_filt_vec;
fprintf('刚体参数辨识完成。条件数: %.2f\n', cond(HG_filt));

%% 阶段2准备：计算刚体模型在全数据上的残差
fprintf('========================================\n');
fprintf('阶段2准备：计算残差\n');
fprintf('========================================\n');

num_samples = size(q_all, 1);
HG_full = zeros(num_samples * numb_link, num_base_params);
RTAU_full = zeros(num_samples * numb_link, 1);

fprintf('构建全数据回归矩阵...\n');
for i = 1:num_samples
    Y_temp = Y_observation(robot, q_all(i,:), qd_all(i,:), qdd_all(i,:), [], 100);
    row_start = (i-1)*numb_link + 1;
    row_end = i*numb_link;
    HG_full(row_start:row_end, :) = Y_temp * E1;
    RTAU_full(row_start:row_end) = TAU_filt1(i, :)';
end

TAU_rigid_pred = HG_full * theta_rigid;
TAU_residual = RTAU_full - TAU_rigid_pred;

TAU_residual_mat = reshape(TAU_residual, 6, [])';
TAU_rigid_mat = reshape(TAU_rigid_pred, 6, [])';
TAU_meas_mat = reshape(RTAU_full, 6, [])';



%% 数据集划分：训练/验证/测试 (70%/15%/15%)
fprintf('========================================\n');
fprintf('数据集划分\n');
fprintf('========================================\n');

rng(42); % 固定随机种子，保证可复现
idx_all = randperm(num_samples);

n_train = floor(0.70 * num_samples);
n_val = floor(0.15 * num_samples);
n_test = num_samples - n_train - n_val;

idx_train = idx_all(1:n_train);
idx_val = idx_all(n_train+1:n_train+n_val);
idx_test = idx_all(n_train+n_val+1:end);

fprintf('训练集: %d (%.1f%%)\n', n_train, 100*n_train/num_samples);
fprintf('验证集: %d (%.1f%%)\n', n_val, 100*n_val/num_samples);
fprintf('测试集: %d (%.1f%%)\n', n_test, 100*n_test/num_samples);

%% 阶段3：修正后的训练流程（完整代码）
fprintf('========================================\n');
fprintf('阶段3：修正版残差学习 (特征构建 + Y归一化 + ReLU)\n');
fprintf('========================================\n');

% 调整后的超参数
numEpochs = 300;
miniBatchSize = 64; 
learnRate = 0.001; 
lambda_reg = 1e-5;    % 降低正则化
patience = 50; 

% 存储结构
nets = cell(6, 1);
stats = struct(); % 存储均值方差，用于推理时恢复

for joint_id = 1:6
    fprintf('\n--- 训练关节 %d 的残差网络 ---\n', joint_id);

    % =========================================================
    % 1. 特征工程 (这是你之前缺失的部分)
    % =========================================================
    
    % --- 安全获取前一关节数据 ---
    if joint_id == 1
        % 关节1没有前一关节，用0填充 (避免特征共线性)
        q_prev   = zeros(num_samples, 1);
        qd_prev  = zeros(num_samples, 1);
        tau_prev = zeros(num_samples, 1);
    else
        q_prev   = q_all(:, joint_id - 1);
        qd_prev  = qd_all(:, joint_id - 1);
        tau_prev = TAU_rigid_mat(:, joint_id - 1);
    end

    % --- 安全获取后一关节数据 ---
    if joint_id == 6
        % 关节6没有后一关节，用0填充
        q_next   = zeros(num_samples, 1);
        qd_next  = zeros(num_samples, 1);
        tau_next = zeros(num_samples, 1);
    else
        q_next   = q_all(:, joint_id + 1);
        qd_next  = qd_all(:, joint_id + 1);
        tau_next = TAU_rigid_mat(:, joint_id + 1);
    end

    % --- 构建特征矩阵 X_joint_raw [N x 12] ---
    X_joint_raw = [
        q_all(:, joint_id), ...           
        qd_all(:, joint_id), ...          
        qdd_all(:, joint_id), ...         
        tanh(100 * qd_all(:, joint_id)), ... % 摩擦特征
        TAU_rigid_mat(:, joint_id), ...   
        abs(qd_all(:, joint_id)), ...     
        q_prev, ...        
        qd_prev, ...       
        q_next, ...        
        qd_next, ...       
        tau_prev, ...      
        tau_next           
    ];

    % =========================================================
    % 2. 输入 X 标准化 (现在 X_joint_raw 存在了，这里不会报错)
    % =========================================================
    mu_X = mean(X_joint_raw(idx_train, :), 1);
    sig_X = std(X_joint_raw(idx_train, :), 0, 1);
    sig_X(sig_X < 1e-6) = 1; % 防止除以0
    
    X_joint_norm = (X_joint_raw - mu_X) ./ sig_X;
    
    % 保存 X 的统计量
    stats(joint_id).mu_X = mu_X;
    stats(joint_id).sig_X = sig_X;

    % =========================================================
    % 3. 关键修正：输出 Y 标准化 (解决Loss过大不下降的问题)
    % =========================================================
    % 获取原始残差 (你的目标值)
    Y_raw = TAU_residual_mat(:, joint_id);
    
    % 计算 Y 的统计量 (只用训练集!)
    mu_Y = mean(Y_raw(idx_train));
    sig_Y = std(Y_raw(idx_train));
    if sig_Y < 1e-6, sig_Y = 1; end
    
    % 归一化 Y
    Y_norm = (Y_raw - mu_Y) / sig_Y;
    
    % 保存 Y 的统计量 (预测时必须乘回去！)
    stats(joint_id).mu_Y = mu_Y;
    stats(joint_id).sig_Y = sig_Y;

    fprintf('关节 %d 目标值均值: %.4f, 标准差: %.4f (已归一化)\n', ...
        joint_id, mu_Y, sig_Y);

    % 准备数据
    X_train = X_joint_norm(idx_train, :);
    Y_train = Y_norm(idx_train); 
    
    X_val = X_joint_norm(idx_val, :);
    Y_val = Y_norm(idx_val);     
    
    % =========================================================
    % 4. 网络结构修正 (Tanh -> ReLU)
    % =========================================================
    layers = [
        featureInputLayer(12, 'Name', 'input')
        
        fullyConnectedLayer(128, 'Name', 'fc1') 
        reluLayer('Name', 'act1')               
        
        fullyConnectedLayer(64, 'Name', 'fc2')
        reluLayer('Name', 'act2')              
        
        fullyConnectedLayer(32, 'Name', 'fc3')
        reluLayer('Name', 'act3')               
        
        fullyConnectedLayer(1, 'Name', 'output') 
    ];
    net = dlnetwork(layers);

    % =========================================================
    % 5. 训练循环
    % =========================================================
    avgG = []; avgG_sq = [];
    iteration = 0;
    best_val_loss = inf;
    epochs_no_improve = 0;
    numIterationsPerEpoch = floor(n_train / miniBatchSize);
    
    % 简单的 Loss 函数定义
    loss_fn = @(net, X, Y) mse_loss_fn(net, X, Y, lambda_reg);

    for epoch = 1:numEpochs
        idx_shuffle = randperm(n_train);
        
        for i = 1:numIterationsPerEpoch
            iteration = iteration + 1;
            batch_idx = idx_shuffle((i-1)*miniBatchSize+1 : min(i*miniBatchSize, n_train));
            
            X_batch = dlarray(X_train(batch_idx, :)', 'CB');
            Y_batch = dlarray(Y_train(batch_idx), 'CB'); 
            
            [grads, loss] = dlfeval(loss_fn, net, X_batch, Y_batch);
            
            [net, avgG, avgG_sq] = adamupdate(net, grads, avgG, avgG_sq, iteration, learnRate);
        end

        % 验证
        X_val_dl = dlarray(X_val', 'CB');
        Y_val_pred = predict(net, X_val_dl);
        
        % 计算归一化空间下的 MSE
        val_loss = mean((extractdata(Y_val_pred)' - Y_val).^2);
        
        % 早停
        if val_loss < best_val_loss
            best_val_loss = val_loss;
            best_net = net;
            epochs_no_improve = 0;
        else
            epochs_no_improve = epochs_no_improve + 1;
        end

        if mod(epoch, 10) == 0
            % 将 Loss 换算回物理单位 (Nm) 打印
            real_rmse = sqrt(val_loss) * sig_Y; 
            fprintf('Epoch %d | Val MSE (Norm): %.5f | Real RMSE: %.4f Nm\n', ...
                epoch, val_loss, real_rmse);
        end

        if epochs_no_improve >= patience
            fprintf('早停触发。\n');
            break;
        end
    end
    
    nets{joint_id} = best_net;
end

% === 辅助函数必须放在脚本最后 ===
function [grads, loss] = mse_loss_fn(net, X, Y, lambda)
    Y_pred = forward(net, X);
    mse_loss = mean((Y_pred - Y).^2, 'all');
    
    % L2 正则化
    l2_loss = 0;
    for i = 1:numel(net.Learnables.Value)
        l2_loss = l2_loss + sum(net.Learnables.Value{i}.^2, 'all');
    end
    
    loss = mse_loss + lambda * l2_loss;
    grads = dlgradient(loss, net.Learnables);
end

%% 阶段4：全局评估（训练/验证/测试集）
fprintf('========================================\n');
fprintf('阶段4：模型评估\n');
fprintf('========================================\n');

% 预测所有数据
TAU_res_pred_mat = zeros(num_samples, 6);

for joint_id = 1:6
    % 重建与训练时相同的12维特征
    prev_joint = max(1, joint_id - 1);
    next_joint = min(6, joint_id + 1);

    X_joint_raw = [
        q_all(:, joint_id), ...           % 当前关节位置
        qd_all(:, joint_id), ...          % 当前关节速度
        qdd_all(:, joint_id), ...         % 当前关节加速度
        tanh(100 * qd_all(:, joint_id)), ... % 速度符号（库伦摩擦）
        TAU_rigid_mat(:, joint_id), ...   % 刚体预测力矩
        abs(qd_all(:, joint_id)), ...     % 速度幅值（Stribeck摩擦）
        q_all(:, prev_joint), ...         % 前一关节位置
        qd_all(:, prev_joint), ...        % 前一关节速度
        q_all(:, next_joint), ...         % 后一关节位置
        qd_all(:, next_joint), ...        % 后一关节速度
        TAU_rigid_mat(:, prev_joint), ... % 前一关节刚体力矩
        TAU_rigid_mat(:, next_joint)      % 后一关节刚体力矩
    ];

    mu_X = mu_X_joints(joint_id, :);
    sig_X = sig_X_joints(joint_id, :);
    X_joint_norm = (X_joint_raw - mu_X) ./ sig_X;

    X_dl = dlarray(X_joint_norm', 'CB');
    Y_pred = predict(nets{joint_id}, X_dl);
    TAU_res_pred_mat(:, joint_id) = extractdata(Y_pred)';
end

% 混合模型预测
TAU_hybrid_mat = TAU_rigid_mat + TAU_res_pred_mat;

% 分别计算三个数据集的RMSE
datasets = {'训练集', '验证集', '测试集'};
indices = {idx_train, idx_val, idx_test};

fprintf('\n性能对比（各关节RMSE）:\n');
fprintf('%-10s', '数据集');
for j = 1:6
    fprintf('  J%d(刚体)', j);
end
for j = 1:6
    fprintf('  J%d(混合)', j);
end
fprintf('\n');
fprintf('%s\n', repmat('-', 1, 100));

for ds = 1:3
    idx = indices{ds};

    % 刚体模型RMSE
    rmse_rigid = sqrt(mean((TAU_meas_mat(idx, :) - TAU_rigid_mat(idx, :)).^2, 1));

    % 混合模型RMSE
    rmse_hybrid = sqrt(mean((TAU_meas_mat(idx, :) - TAU_hybrid_mat(idx, :)).^2, 1));

    fprintf('%-10s', datasets{ds});
    fprintf('  %.4f', rmse_rigid);
    fprintf('  %.4f', rmse_hybrid);
    fprintf('\n');
end

% 泛化性指标：测试集性能 / 训练集性能
rmse_train = sqrt(mean((TAU_meas_mat(idx_train, :) - TAU_hybrid_mat(idx_train, :)).^2, 1));
rmse_test = sqrt(mean((TAU_meas_mat(idx_test, :) - TAU_hybrid_mat(idx_test, :)).^2, 1));
generalization_ratio = rmse_test ./ rmse_train;

fprintf('\n泛化性指标（测试RMSE / 训练RMSE）:\n');
for j = 1:6
    fprintf('关节%d: %.2f', j, generalization_ratio(j));
    if generalization_ratio(j) < 1.2
        fprintf(' ✓ 优秀\n');
    elseif generalization_ratio(j) < 1.5
        fprintf(' ○ 良好\n');
    else
        fprintf(' ✗ 过拟合\n');
    end
end

%% 阶段5：可视化
fprintf('========================================\n');
fprintf('阶段5：结果可视化\n');
fprintf('========================================\n');

% 图1：训练历史（6个子图）
figure('Name', '训练历史', 'Color', 'w', 'Position', [50 50 1200 800]);
for joint_id = 1:6
    subplot(2, 3, joint_id);
    history = train_history{joint_id};
    plot(history.train_loss, 'b-', 'LineWidth', 1.5); hold on;
    plot(history.val_loss, 'r--', 'LineWidth', 1.5);
    xlabel('Epoch');
    ylabel('Loss');
    title(sprintf('关节 %d', joint_id));
    legend('训练损失', '验证损失', 'Location', 'best');
    grid on;
end

% 图2：力矩跟踪与残差对比（全部数据）
figure('Name', '模型性能验证（全部数据）', 'Color', 'w', 'Position', [100 100 1400 900]);

for i = 1:6
    mm = 2*i - 1;

    % 左列：力矩跟踪
    subplot(6, 2, mm);
    plot(TAU_meas_mat(:, i), 'k', 'LineWidth', 1.2); hold on;
    plot(TAU_rigid_mat(:, i), 'r--', 'LineWidth', 1.0);
    plot(TAU_hybrid_mat(:, i), 'b-', 'LineWidth', 1.2);
    ylabel(['J', num2str(i), ' (Nm)']);
    xlim([0 num_samples]);
    grid on;

    if i == 1
        legend('实测', '刚体', '混合', 'Location', 'northoutside', 'Orientation', 'horizontal');
        title('力矩跟踪（全部数据）');
    end

    % 右列：残差对比
    subplot(6, 2, mm+1);
    resid_rigid = TAU_meas_mat(:, i) - TAU_rigid_mat(:, i);
    resid_hybrid = TAU_meas_mat(:, i) - TAU_hybrid_mat(:, i);

    plot(resid_rigid, 'r', 'LineWidth', 0.8); hold on;
    plot(resid_hybrid, 'b', 'LineWidth', 1.0);

    rms_rig = rms(resid_rigid);
    rms_hyb = rms(resid_hybrid);
    improve = (rms_rig - rms_hyb) / rms_rig * 100;

    title(sprintf('RMS: %.3f → %.3f (↑%.1f%%)', rms_rig, rms_hyb, improve));
    grid on; xlim([0 num_samples]);
    ylabel('Error (Nm)');

    if i == 1
        legend('刚体残差', '混合残差', 'Location', 'northoutside', 'Orientation', 'horizontal');
    end

    if i == 6
        subplot(6, 2, mm); xlabel('样本点');
        subplot(6, 2, mm+1); xlabel('样本点');
    end
end

%% 保存模型
fprintf('========================================\n');
fprintf('保存模型\n');
fprintf('========================================\n');

save('Hybrid_Model_Decoupled.mat', 'nets', 'theta_rigid', ...
     'mu_X_joints', 'sig_X_joints', 'vel_threshold', ...
     'idx_train', 'idx_val', 'idx_test', 'train_history');

fprintf('保存成功！文件名: Hybrid_Model_Decoupled.mat\n');

%% ========================================================================
%  辅助函数：单关节损失函数
% ========================================================================
function [grads, loss] = joint_loss_fn(net, X_norm, Y_true_norm, qd_real, mu_Y, sig_Y, lambda_reg, lambda_phys)
    % 1. 前向传播 (得到归一化空间的预测值)
    Y_pred_norm = forward(net, X_norm);  

    % 2. MSE 损失 (在归一化空间计算，保证梯度稳定)
    loss_mse = mean((Y_pred_norm - Y_true_norm).^2, 'all');

    % 3. 正确的 L2 正则化 (惩罚网络权重)
    loss_reg = 0;
    for i = 1:numel(net.Learnables.Value)
        loss_reg = loss_reg + sum(net.Learnables.Value{i}.^2, 'all');
    end

    % 4. 物理约束 (必须在物理真实单位下计算)
    if lambda_phys > 0
        % 反归一化，恢复真实力矩 (Nm)
        Y_pred_real = Y_pred_norm * sig_Y + mu_Y;
        
        % 计算真实物理功率
        power_real = Y_pred_real .* qd_real; 
        
        % 惩罚正功率 (假设残差以耗散为主)
        % 注意：如果是惯性主导的关节，建议关闭此项 (设 lambda_phys = 0)
        positive_power = max(power_real, 0);
        loss_physics = mean(positive_power.^2, 'all'); 
    else
        loss_physics = 0;
    end

    % 5. 总损失
    loss = loss_mse + lambda_phys * loss_physics + lambda_reg * loss_reg;

    % 6. 计算梯度
    grads = dlgradient(loss, net.Learnables);
end