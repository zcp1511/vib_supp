% clear;
load('rbt_frq');
load('rbt_baseQR.mat');
load('rbt_IDTAU.mat');
load('rbt_PA_ID.mat');

numb_link=6;
a = rbt_frq.a; % sin coeffs
b = rbt_frq.b; % cos coeffs
c = rbt_frq.c; % p0 coeffs
Total_Time=15;
t=0:0.001:Total_Time;
w = (2 * pi) / Total_Time;
q=[];qd=[];qdd=[];
for i=1:numb_link
    [q(:,i),qd(:,i),qdd(:,i)] = fourier_series_traj(t,c(i),a(:,i),b(:,i),w,5);
end
%轨迹前后加入一段静止轨迹
ts=0:0.001:0.499;
te=ts+Total_Time+0.501;
for i=1:size(ts,2)
    qss(i,:)=q(1,:);  qse(i,:)=q(end,:);  qdss(i,:)=qd(1,:);  
    qdse(i,:)=qd(end,:);  qddss(i,:)=qdd(1,:);  qddse(i,:)=qdd(end,:);
end
t_all=[ts,t+0.5,te];
q_all=[qss;q;qse];qd_all=[qdss;qd;qdse];qdd_all=[qddss;qdd;qddse];
traj_dataq = [t_all', q_all];traj_dataqd = [t_all', qd_all];traj_dataqdd = [t_all', qdd_all];

%% 速度滤波：移除低速数据点
vel_threshold = 0.2;  % rad/s
valid_idx = all(abs(qd_all) > vel_threshold, 2);  % 所有关节速度都>阈值
fprintf('速度滤波: 原始样本 %d, 保留 %d (%.1f%%)\n', ...
    size(q_all,1), sum(valid_idx), 100*sum(valid_idx)/size(q_all,1));

q_filt = q_all(valid_idx, :);
qd_filt = qd_all(valid_idx, :);
qdd_filt = qdd_all(valid_idx, :);

% 加载力矩数据
TAU_filt1=rbt_IDTAU.TAU;
TAU_filt = TAU_filt1(valid_idx, :);

%%
%% 建立机器人DH参数，初始姿态为竖直
L(1)=Link('d',0.00,'a',0.00,'alpha', 0 ,'offset',0  ,'modified');
L(2)=Link('d',0.00,'a',0.175,'alpha', -pi/2  ,'offset',-pi/2   ,'modified');
L(3)=Link('d',0.00,'a',0.9,'alpha', 0 ,'offset',0 ,'modified');
L(4)=Link('d',0.96,'a',0.175,'alpha', -pi/2 ,'offset',0    ,'modified');
L(5)=Link('d',0.00,'a',0.00,'alpha', pi/2,'offset',-pi    ,'modified');
L(6)=Link('d',0.135,'a',0.00,'alpha', pi/2    ,'offset',0   ,'modified');
robot=SerialLink(L,'name','zme');
robot.gravity = [0; 0; 9.80665];

%% 阶段1：用高速数据辨识刚体参数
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

% 最小二乘辨识刚体参数
theta_rigid = HG_filt \ RTAU_filt_vec;
fprintf('刚体参数辨识完成。条件数: %.2f\n', cond(HG_filt));

% 保存刚体参数
rbt_PA_ID_rigid = struct;
rbt_PA_ID_rigid.theta_rigid = theta_rigid;
rbt_PA_ID_rigid.vel_threshold = vel_threshold;
save('rbt_PA_ID_rigid.mat', 'rbt_PA_ID_rigid');

%% 阶段2准备：计算刚体模型在全数据上的残差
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

% 计算刚体模型预测
TAU_rigid_pred = HG_full * theta_rigid;

% 计算残差（这是神经网络要学习的目标）
TAU_residual = RTAU_full - TAU_rigid_pred;

% 重塑为 [N x 6] 方便后续使用
TAU_residual_mat = reshape(TAU_residual, 6, [])';
TAU_rigid_mat = reshape(TAU_rigid_pred, 6, [])';
TAU_meas_mat = reshape(RTAU_full, 6, [])';

% 验证刚体模型性能
rms_rigid = sqrt(mean((TAU_meas_mat - TAU_rigid_mat).^2));
fprintf('刚体模型RMSE (各关节): ');
fprintf('%.4f ', rms_rigid);
fprintf('\n');

%% Part 3: 物理-神经网络联合优化 (Parallel Physics-NN Optimization)
fprintf('--------------------------------------------------\n');
fprintf('开始构建残差学习模型...\n');

% 1. 数据预处理与特征工程
% -------------------------------------------------------------------------
% 1. 数据预处理与特征工程（增强版）
% -------------------------------------------------------------------------
% 增强特征设计：包含位置、速度、加速度、力矩等信息（tanh项改为摩擦分支）
X_mlp_raw = [q_all, qd_all, qdd_all, TAU_rigid_mat, abs(qd_all)]; % [N x 30]

% 标准化处理 (对神经网络收敛至关重要)
mu_X = mean(X_mlp_raw, 1);
sig_X = std(X_mlp_raw, 0, 1);
sig_X(sig_X < 1e-8) = 1e-8; % 避免极小方差导致归一化数值不稳定
X_mlp_norm = (X_mlp_raw - mu_X) ./ sig_X;

% 2. 初始化网络（更深更宽的结构）
% -------------------------------------------------------------------------
% 输入维度: 30 (增强特征)
% 输出维度: 6 (对应6个关节的力矩残差)
% 网络容量：3层隐藏层 128-128-64
layers = [
    featureInputLayer(30, 'Name', 'input')
    fullyConnectedLayer(128, 'Name', 'fc1')  % 增加到128
    tanhLayer('Name', 'act1')
    dropoutLayer(0.1, 'Name', 'drop1')
    fullyConnectedLayer(128, 'Name', 'fc2')
    tanhLayer('Name', 'act2')
    dropoutLayer(0.1, 'Name', 'drop2')
    fullyConnectedLayer(64, 'Name', 'fc3')   % 新增第3层
    tanhLayer('Name', 'act3')
    dropoutLayer(0.1, 'Name', 'drop3')
    fullyConnectedLayer(6, 'Name', 'res_out')
];
net = dlnetwork(layers);

% 摩擦分支：每个关节一个可学习系数（仅依赖本关节tanh(qd)）
fric_scale = dlarray(zeros(6,1));
avgG_fric = []; avgG_sq_fric = [];

% 3. 训练设置
% -------------------------------------------------------------------------
numEpochs = 200;
miniBatchSize = 256;
learnRate = 0.001;  % 降低学习率，因为只训练网络
lambda_reg = 1e-4;   % L2 weight decay
lambda_physics = 0.5; % 物理约束权重（摩擦耗散性）
lambda_speed = 1.0;   % 速度加权系数（低速区域权重更高）
phys_speed_scale = 0.2; % 物理约束速度尺度，越小越强调低速段

val_ratio = 0.2;
rng(0);
idx_all = randperm(num_samples);
num_val = max(1, round(val_ratio * num_samples));
idx_val = idx_all(1:num_val);
idx_train = idx_all(num_val+1:end);
num_train = numel(idx_train);
miniBatchSize = min(miniBatchSize, num_train);

% Adam 优化器变量初始化
avgG_net = []; avgG_sq_net = [];

numIterationsPerEpoch = max(1, floor(num_train / miniBatchSize));
iteration = 0;

% 绘图监控
figure('Color','w', 'Name', '残差网络训练');
hLoss = animatedline('Color', 'k', 'LineWidth', 1.5);
xlabel('Iteration'); ylabel('Residual Loss');
grid on;

start_time = tic;

%% 4. 自定义训练循环
% -------------------------------------------------------------------------
fprintf('开始训练残差网络 (Epochs: %d, Batch: %d)...\n', numEpochs, miniBatchSize);

bestValLoss = inf;
best_net = net;
best_fric_scale = fric_scale;
patience = 20;
min_delta = 1e-4;
noImprove = 0;

for epoch = 1:numEpochs

    % 打乱数据索引
    idx = idx_train(randperm(num_train));

    for i = 1:numIterationsPerEpoch
        iteration = iteration + 1;

        % A. 获取当前 Batch 的索引
        idx_batch = idx((i-1)*miniBatchSize+1 : i*miniBatchSize);

        % B. 准备 MLP 的输入数据 [Batch x Feat]
        X_batch = dlarray(X_mlp_norm(idx_batch, :)', 'CB'); % 转置为 Channel x Batch

        % C. 准备残差目标（关键修改：直接使用预计算的残差）
        % 向量化生成行索引
        rows_mat = (idx_batch - 1) * numb_link + (1:numb_link)';
        rows_flat = rows_mat(:); % 展平

        TAU_residual_target = dlarray(TAU_residual(rows_flat));  % [6M x 1]

        % D. 准备速度数据（用于物理约束）
        qd_batch = dlarray(qd_all(idx_batch, :)', 'CB'); % [6 x M]

        % E. 计算梯度（只对网络，包含物理约束）
        [gradients_net, grad_fric, loss, loss_mse, loss_phys] = dlfeval(...
            @residual_model_loss, net, fric_scale, X_batch, TAU_residual_target, qd_batch, ...
            lambda_reg, lambda_physics, lambda_speed, phys_speed_scale);

        % E. 更新网络权重 (Adam)
        [net, avgG_net, avgG_sq_net] = adamupdate(net, gradients_net, ...
            avgG_net, avgG_sq_net, iteration, learnRate);
        [fric_scale, avgG_fric, avgG_sq_fric] = adamupdate(fric_scale, grad_fric, ...
            avgG_fric, avgG_sq_fric, iteration, learnRate);

        % F. 监控
        if mod(iteration, 50) == 0
            loss_val = extractdata(loss);
            mse_val = extractdata(loss_mse);
            phys_val = extractdata(loss_phys);
            addpoints(hLoss, iteration, double(loss_val));
            title(sprintf('Epoch %d | Loss: %.4f | MSE: %.4f | Physics: %.4f', ...
                epoch, loss_val, mse_val, phys_val));
            drawnow limitrate;
        end
    end

    % Validation loss (no gradients)
    X_val = dlarray(X_mlp_norm(idx_val, :)', 'CB');
    qd_val = dlarray(qd_all(idx_val, :)', 'CB');
    rows_val = (idx_val - 1) * numb_link + (1:numb_link)';
    TAU_residual_val = dlarray(TAU_residual(rows_val(:)));
    [val_loss, val_mse, val_phys] = dlfeval(@residual_model_loss_only, net, fric_scale, X_val, TAU_residual_val, qd_val, ...
        lambda_reg, lambda_physics, lambda_speed, phys_speed_scale);
    val_loss = extractdata(val_loss);
    if val_loss < (bestValLoss - min_delta)
        bestValLoss = val_loss;
        best_net = net;
        best_fric_scale = fric_scale;
        noImprove = 0;
    else
        noImprove = noImprove + 1;
    end
    fprintf('Epoch %d | ValLoss: %.4f | noImprove: %d\n', epoch, val_loss, noImprove);
    if noImprove >= patience
        fprintf('Early stopping at epoch %d. Best ValLoss: %.4f\n', epoch, bestValLoss);
        break;
    end
end

net = best_net;
fric_scale = best_fric_scale;

fprintf('训练完成! 耗时: %.2f 秒\n', toc(start_time));

%% 5. 结果提取与详细绘图验证
% 准备绘图数据
% 计算最终预测
X_full_dl = dlarray(X_mlp_norm', 'CB');
TAU_res_pred_dl = predict(net, X_full_dl);
TAU_res_nn = extractdata(TAU_res_pred_dl)';  % [N x 6]
fric_scale = extractdata(fric_scale);        % [6 x 1]
TAU_res_fric = tanh(100 * qd_all) .* fric_scale'; % [N x 6]
TAU_res_mat = TAU_res_nn + TAU_res_fric;     % [N x 6]
TAU_res_vec = reshape(TAU_res_mat', [], 1);   % [6N x 1]

% 混合模型总力矩
TAU_hybrid_pred = TAU_rigid_pred + TAU_res_vec;
TAU_hybrid_mat = reshape(TAU_hybrid_pred, 6, [])';

% 2. 循环绘图 (6行2列)
% ---------------------------------------------
figure(1); clf;
set(gcf, 'Name', '两阶段混合模型验证', 'Color', 'w', 'Position', [50 50 1400 900]);

num_plot_pts = size(TAU_meas_mat, 1); % 样本点数

for i = 1:6
    mm = 2*i - 1;

    % --- 左列: 力矩跟踪对比 ---
    subplot(6, 2, mm);

    % 1. 实测 (黑实线)
    plot(TAU_meas_mat(:, i), 'k', 'LineWidth', 1.2); hold on;
    % 2. 刚体模型 (红虚线)
    plot(TAU_rigid_mat(:, i), 'r--', 'LineWidth', 1.0);
    % 3. 混合模型预测 (蓝实线)
    plot(TAU_hybrid_mat(:, i), 'b-', 'LineWidth', 1.2);

    ylabel(['J', num2str(i), ' (Nm)']);
    xlim([0 num_plot_pts]);
    grid on;

    % 仅在第一行显示图例和标题
    if i == 1
        legend('实测力矩', '刚体模型', '混合模型(刚体+PINN)', ...
            'Location', 'northoutside', 'Orientation', 'horizontal');
        title('力矩跟踪性能');
    end

    % --- 右列: 残差对比 ---
    subplot(6, 2, mm+1);

    % 计算残差
    resid_rigid = TAU_meas_mat(:, i) - TAU_rigid_mat(:, i);
    resid_hybrid = TAU_meas_mat(:, i) - TAU_hybrid_mat(:, i);

    % 绘图
    plot(resid_rigid, 'r', 'LineWidth', 0.8); hold on;
    plot(resid_hybrid, 'b', 'LineWidth', 1.0);

    % 计算并显示 RMSE 提升
    rms_rig = rms(resid_rigid);
    rms_hyb = rms(resid_hybrid);
    improve = (rms_rig - rms_hyb) / rms_rig * 100;

    % 在标题中直接显示数值对比
    title_str = sprintf('RMS: %.3f \\rightarrow \\color{blue}%.3f (\\uparrow%.1f%%)', ...
        rms_rig, rms_hyb, improve);
    title(title_str);

    grid on; xlim([0 num_plot_pts]);
    ylabel('Error (Nm)');

    if i == 1
        legend('刚体模型残差', '混合模型残差', ...
            'Location', 'northoutside', 'Orientation', 'horizontal');
    end

    % 仅在最后一行显示 X 轴标签
    if i == 6
        subplot(6, 2, mm); xlabel('Sample Points');
        subplot(6, 2, mm+1); xlabel('Sample Points');
    end
end

fprintf('绘图完成。请查看 Figure 1 的对比结果。\n');

%% 6. 保存训练模型与预处理参数 (放在训练脚本最后)
% =========================================================================
fprintf('正在保存模型参数...\n');

% 必须保存的核心变量：
% 1. net: 训练好的神经网络
% 2. theta_rigid: 辨识出的刚体动力学参数
% 3. mu_X: 训练集特征的均值 (用于归一化)
% 4. sig_X: 训练集特征的标准差 (用于归一化)
% 5. vel_threshold: 速度阈值
% 6. TAU_rigid_mat, TAU_hybrid_mat: 预测结果（用于验证）

save('Hybrid_Model_Params.mat', 'net', 'theta_rigid', ...
     'mu_X', 'sig_X', 'vel_threshold', 'TAU_rigid_mat', 'TAU_hybrid_mat', 'fric_scale');

fprintf('保存成功！文件名为: Hybrid_Model_Params.mat\n');
%% ========================================================================
%  辅助函数: 残差网络损失函数（包含物理约束）
% ========================================================================
function [grad_net, grad_fric, loss_total, loss_mse, loss_physics] = residual_model_loss(net, fric_scale, X_mlp, Residual_true, qd_batch, lambda_reg, lambda_phys, lambda_speed, phys_speed_scale)

    % 1. 网络前向传播
    % X_mlp: [Feat x M] -> Net Out: [6 x M]
    Res_out_mat = forward(net, X_mlp);

    % 2. 重塑为 [6M x 1]
    fric_mat = fric_scale .* tanh(100 * qd_batch);  % [6 x M]
    Res_total_mat = Res_out_mat + fric_mat;
    Res_out_vec = reshape(Res_total_mat, [], 1);

    % 3. 基础MSE Loss: 拟合残差
    loss_mse_basic = mean((Res_out_vec - Residual_true).^2, 'all');

    % 4. 速度加权MSE：低速区域（摩擦主导）权重更高
    qd_vec = reshape(qd_batch, [], 1);  % [6M x 1]
    speed_weight = 1 + (2 * lambda_speed) * exp(-abs(qd_vec)/0.1);  % 低速权重可调
    loss_mse_weighted = mean(speed_weight .* (Res_out_vec - Residual_true).^2);

    % 综合MSE损失
    loss_mse = 0.5 * loss_mse_basic + 0.5 * loss_mse_weighted;

    % 5. 物理约束：摩擦耗散性（摩擦力不做正功）
    % 残差力矩主要来自摩擦，应满足：tau_friction * qd <= 0
    % 即：残差力矩与速度方向相反（耗散能量）
    fric_vec = reshape(fric_mat, [], 1);
    power_dissipation = fric_vec .* qd_vec;  % 功率 = 力矩 * 角速度

    % 惩罚正功率（违反耗散性）
    % 使用ReLU：只惩罚 power > 0 的部分
    positive_power = max(power_dissipation, 0);
    speed_gate = exp(-abs(qd_vec) / phys_speed_scale); % 仅在低速区加强耗散约束
    loss_physics = mean((speed_gate .* positive_power).^2);  % 平方惩罚，确保强约束

    % 6. L2正则化：防止过拟合
    learnables = net.Learnables;
    l2_sum = 0;
    weight_count = 0;
    for k = 1:size(learnables, 1)
        value = learnables.Value{k};
        l2_sum = l2_sum + sum(value.^2, 'all');
        weight_count = weight_count + numel(value);
    end
    loss_reg = l2_sum / max(1, weight_count);

    % 7. 总损失
    loss_total = loss_mse + lambda_phys * loss_physics + lambda_reg * loss_reg;

    % 8. 计算梯度
    [grad_net, grad_fric] = dlgradient(loss_total, net.Learnables, fric_scale);
end

function [loss_total, loss_mse, loss_physics] = residual_model_loss_only(net, fric_scale, X_mlp, Residual_true, qd_batch, lambda_reg, lambda_phys, lambda_speed, phys_speed_scale)
    Res_out_mat = predict(net, X_mlp);
    fric_mat = fric_scale .* tanh(100 * qd_batch);
    Res_total_mat = Res_out_mat + fric_mat;
    Res_out_vec = reshape(Res_total_mat, [], 1);

    loss_mse_basic = mean((Res_out_vec - Residual_true).^2, 'all');
    qd_vec = reshape(qd_batch, [], 1);
    speed_weight = 1 + (2 * lambda_speed) * exp(-abs(qd_vec)/0.1);
    loss_mse_weighted = mean(speed_weight .* (Res_out_vec - Residual_true).^2);
    loss_mse = 0.5 * loss_mse_basic + 0.5 * loss_mse_weighted;

    fric_vec = reshape(fric_mat, [], 1);
    power_dissipation = fric_vec .* qd_vec;
    positive_power = max(power_dissipation, 0);
    speed_gate = exp(-abs(qd_vec) / phys_speed_scale);
    loss_physics = mean((speed_gate .* positive_power).^2);

    learnables = net.Learnables;
    l2_sum = 0; weight_count = 0;
    for k = 1:size(learnables, 1)
        value = learnables.Value{k};
        l2_sum = l2_sum + sum(value.^2, 'all');
        weight_count = weight_count + numel(value);
    end
    loss_reg = l2_sum / max(1, weight_count);
    loss_total = loss_mse + lambda_phys * loss_physics + lambda_reg * loss_reg;
end
%%
