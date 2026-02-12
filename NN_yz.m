%% 新轨迹验证
load('rbt_frqyz');
load('rbt_baseQR.mat')
numb_link=6;
ayz = rbt_frqyz.a; % sin coeffs
byz = rbt_frqyz.b; % cos coeffs
cyz = rbt_frqyz.c; % p0 coeffs
Total_Timeyz=15;
tyz=0:0.001:Total_Timeyz;
wyz = (2 * pi) / Total_Timeyz;
qyz=[];
qdyz=[];
qddyz=[];
for i=1:numb_link
    [qyz(:,i),qdyz(:,i),qddyz(:,i)] = fourier_series_traj(tyz,cyz(i),ayz(:,i),byz(:,i),wyz,5);
end
tsyz=0:0.001:0.499;
teyz=tsyz+Total_Timeyz+0.501;
for i=1:size(tsyz,2)
    qss(i,:)=qyz(1,:);
    qse(i,:)=qyz(end,:);
    qdss(i,:)=qdyz(1,:);
    qdse(i,:)=qdyz(end,:);
    qddss(i,:)=qddyz(1,:);
    qddse(i,:)=qddyz(end,:);
end
t_allyz=[tsyz,tyz+0.5,teyz];
q_yz=[qss;qyz;qse];
qd_yz=[qdss;qdyz;qdse];
qdd_yz=[qddss;qddyz;qddse];
traj_dataq = [t_allyz', q_yz];
traj_dataqd = [t_allyz', qd_yz];
traj_dataqdd = [t_allyz', qdd_yz];
%% 

alldata_yz = out.TAUtest.Data; 
TAU_yz=alldata_yz(1:6,:)';
torqueyz=[];
%% 预测力矩计算
if ~exist('robot', 'var')
    L(1)=Link('d',0.495,'a',0.000,'alpha', 0 ,'offset',0  ,'modified');
    L(2)=Link('d',0.00,'a',0.175,'alpha', -pi/2  ,'offset',-pi/2   ,'modified');
    L(3)=Link('d',0.00,'a',0.9,'alpha', 0 ,'offset',0 ,'modified');
    L(4)=Link('d',0.96,'a',0.175,'alpha', -pi/2 ,'offset',0    ,'modified');
    L(5)=Link('d',0.00,'a',0.00,'alpha', pi/2,'offset',-pi    ,'modified');
    L(6)=Link('d',0.135,'a',0.00,'alpha', pi/2    ,'offset',0   ,'modified');
    robot=SerialLink(L,'name','zme');
    robot.gravity = [0; 0; 9.81];
end

% 加载辨识参数 PA_LS 和 E1
if ~exist('PA_LS', 'var') || ~exist('E1', 'var')
    try
        load('rbt_baseQR.mat');
        E1 = rbt_baseQR.permutationMatrix(:,1:rbt_baseQR.numberOfBaseParameters);
        
        load('rbt_PA_ID.mat'); % 假设 PA_LS 保存在这里
        if isfield(rbt_PA_ID, 'PALS')
            PA_LS = rbt_PA_ID.PALS;
        end
    catch
        error('错误：未找到 PA_LS 或 E1 参数，请检查 rbt_baseQR.mat 和 rbt_PA_ID.mat');
    end
end

% 检查神经网络模型是否存在
if ~exist('Models', 'var')
    error('错误：工作区中未找到 Models 变量。请先运行训练代码生成神经网络模型。');
end

% -------------------------------------------------------------------------
% 1. 计算刚体动力学基准 (Rigid Baseline)
% -------------------------------------------------------------------------
num_samples_yz = length(t_allyz);
numb_link = 6;
HG_yz = zeros(num_samples_yz * numb_link, size(E1, 2));

fprintf('1/3 正在构建新轨迹的回归矩阵...\n');
% 注意：这里使用你提供的 fourier_series_traj 生成的轨迹数据
for i=1:num_samples_yz
    % Y_observation 需要 [1x6] 的输入
    Y_temp = Y_observation(robot, q_yz(i,:), qd_yz(i,:), qdd_yz(i,:),[],100); 
    
    % 映射到最小参数集
    row_start = (i-1)*numb_link + 1;
    row_end = i*numb_link;
    
    HG_yz(row_start:row_end, :) = Y_temp * E1;
end

% 计算刚体部分力矩
tau_rigid_vec = HG_yz * PA_LS; 
TAU_rigid_yz = reshape(tau_rigid_vec, [numb_link, num_samples_yz])'; 

% -------------------------------------------------------------------------
% 2. 神经网络残差预测 (Residual Prediction)
% -------------------------------------------------------------------------
TAU_nn_pred_yz = zeros(size(TAU_rigid_yz));
% window_size = 5; % !不再需要窗口，注释掉!

fprintf('2/3 正在计算神经网络预测残差 (基于物理特征)...\n');

for j = 1:6 
    Mdl = Models{j}; % 获取第 j 个关节的网络
    
    % 1. 提取原始数据列向量
    q_j = q_yz(:, j);
    dq_j = qd_yz(:, j);
    tau_rig_j = TAU_rigid_yz(:, j);
    
    % 2. 构建特征矩阵 X_val (必须与训练时的 X_data 结构完全一致！)
    % 之前的训练建议顺序: [速度, 软符号函数, 刚体参考力矩, 位置余弦]
    
    feat_vel = dq_j;                 % 特征1: 速度
    feat_sign = tanh(10 * dq_j);     % 特征2: 摩擦力方向 (软符号)
    feat_tau_rigid = tau_rig_j;      % 特征3: 刚体模型力矩
    feat_pos = cos(q_j);             % 特征4: 位置特征 (可选，看你训练加没加)
    
    % 直接利用向量构建矩阵，无需 for 循环
    X_val = [feat_vel, feat_sign, feat_tau_rigid, feat_pos];
    
    % 3. 使用网络预测
    % 注意: fitrnet 训练时如果开启了 'Standardize', true，
    % predict 会自动使用训练集的均值方差进行标准化，无需手动处理
    Y_pred = predict(Mdl, X_val);
    
    % 4. 填入结果 (现在可以填满整个长度了，不需要跳过前几行)
    TAU_nn_pred_yz(:, j) = Y_pred;
end
% -------------------------------------------------------------------------
% 3. 合成总预测力矩
% -------------------------------------------------------------------------
fprintf('3/3 计算总力矩并绘图...\n');
torqueyz = TAU_rigid_yz + TAU_nn_pred_yz; % [Num_samples x 6]

% 修正：确保实测力矩 TAUyz 维度正确 [Num_samples x 6]
% 你的 alldata_yz 可能是 [Time x Signals]，请根据实际情况调整
% if exist('alldata_yz', 'var')
%     % 假设 out.TAUtest.Data 是列优先或行优先，请确保 TAUyz 是 [N x 6]
%     % 如果 alldata_yz 是 [6 x N]，则转置
%     if size(alldata_yz, 1) == 6 && size(alldata_yz, 2) == num_samples_yz
%         TAUyz = alldata_yz';
%     elseif size(alldata_yz, 2) == 6 && size(alldata_yz, 1) == num_samples_yz
%         TAUyz = alldata_yz;
%     else
%         % 如果长度不一致，尝试截取
%         len = min(size(alldata_yz, 1), num_samples_yz);
%         TAUyz = alldata_yz(1:len, 1:6);
%         torqueyz = torqueyz(1:len, :);
%         t_allyz = t_allyz(1:len);
%     end
% else
%     warning('未找到实测数据 alldata_yz，无法计算误差，仅显示预测曲线。');
%     TAUyz = zeros(size(torqueyz)); % 占位
% end

%% 绘图对比
figure(1); clf;
for i=1:6
    mm=2*i-1;
subplot(6,2,mm);
plot(TAU_yz(:,i), 'k', 'LineWidth', 1.5); hold on;
plot(torqueyz(:,i), 'b--');
plot(TAU_rigid_yz(:,i), 'r-.');
legend('实测力矩(滤波后)', 'NN预测','LS预测');
title('关节 力矩跟踪对比');
grid on;

subplot(6,2,mm+1);
plot(TAU_yz(:,i) - torqueyz(:,i), 'b'); hold on;
plot(TAU_yz(:,i) - TAU_rigid_yz(:,i), 'r');
legend('NN预测','LS预测');
title('残差');
grid on;
end