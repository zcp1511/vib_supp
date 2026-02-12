%% 混合模型验证程序 (Validation for Hybrid Physics-NN)

load('rbt_frqyz');     % 加载验证轨迹参数
load('rbt_baseQR.mat');% 加载机器人基参数映射

% --- 轨迹生成 ---
numb_link=6;
ayz = rbt_frqyz.a; byz = rbt_frqyz.b; cyz = rbt_frqyz.c;
Total_Timeyz=15;
tyz=0:0.001:Total_Timeyz;
wyz = (2 * pi) / Total_Timeyz;
qyz=[]; qdyz=[]; qddyz=[];

for i=1:numb_link
    [qyz(:,i),qdyz(:,i),qddyz(:,i)] = fourier_series_traj(tyz,cyz(i),ayz(:,i),byz(:,i),wyz,5);
end

% 前后加静止段
tsyz=0:0.001:0.499;
teyz=tsyz+Total_Timeyz+0.501;
qss = repmat(qyz(1,:), length(tsyz), 1);
qse = repmat(qyz(end,:), length(tsyz), 1);
qdss = zeros(length(tsyz), 6); qdse = zeros(length(tsyz), 6);
qddss = zeros(length(tsyz), 6); qddse = zeros(length(tsyz), 6);

t_allyz=[tsyz,tyz+0.5,teyz];
q_yz=[qss;qyz;qse];
qd_yz=[qdss;qdyz;qdse];
qdd_yz=[qddss;qddyz;qddse];
traj_dataq = [t_allyz', q_yz];
traj_dataqd = [t_allyz', qd_yz];
traj_dataqdd = [t_allyz', qdd_yz];

%% --- 加载实测数据 ---
% 假设 out 存在于工作区或文件中，如果没有请加载
if exist('out', 'var')
    alldata_yz = out.TAUtest.Data; 
    TAU_yz = alldata_yz(1:6,:)'; % [Samples x 6]
else
    error('请加载验证集的实测力矩数据 out.TAUtest');
end

% =========================================================================
% 2. 准备机器人模型与回归矩阵 (保持不变)
if ~exist('robot', 'var')
    % 定义机器人 (保持你的参数)
    L(1)=Link('d',0.00,'a',0.00,'alpha', 0 ,'offset',0  ,'modified'); % 修改了之前的 d=0.495? 按你原代码改回0
    L(2)=Link('d',0.00,'a',0.175,'alpha', -pi/2  ,'offset',-pi/2   ,'modified');
    L(3)=Link('d',0.00,'a',0.9,'alpha', 0 ,'offset',0 ,'modified');
    L(4)=Link('d',0.96,'a',0.175,'alpha', -pi/2 ,'offset',0    ,'modified');
    L(5)=Link('d',0.00,'a',0.00,'alpha', pi/2,'offset',-pi    ,'modified');
    L(6)=Link('d',0.135,'a',0.00,'alpha', pi/2    ,'offset',0   ,'modified');
    robot=SerialLink(L,'name','zme');
    robot.gravity = [0; 0; 9.80665];
end

E1 = rbt_baseQR.permutationMatrix(:,1:rbt_baseQR.numberOfBaseParameters);
num_samples_yz = size(q_yz, 1);
HG_yz = zeros(num_samples_yz * numb_link, size(E1, 2));

fprintf('1/3 正在构建新轨迹的回归矩阵 (可能较慢)...\n');
for i=1:num_samples_yz
    Y_temp = Y_observation(robot, q_yz(i,:), qd_yz(i,:), qdd_yz(i,:),[],100); 
    row_start = (i-1)*numb_link + 1;
    row_end = i*numb_link;
    HG_yz(row_start:row_end, :) = Y_temp * E1;
end

% =========================================================================
% 3. 混合模型预测 
% =========================================================================
fprintf('2/3 正在进行混合模型预测...\n');

% --- A. 加载训练好的模型参数 ---
load('Hybrid_Model_Params.mat'); % 包含: net, final_theta, mu_X, sig_X, initial_theta

% --- B. 计算刚体部分 (Physics Branch) ---
% 使用联合优化得到的刚体参数 final_theta
tau_phys_vec = HG_yz * final_theta;
TAU_phys_yz = reshape(tau_phys_vec, [numb_link, num_samples_yz])'; 

% 计算对比用的原始 LS 预测
tau_ls_vec = HG_yz * initial_theta;
TAU_ls_yz = reshape(tau_ls_vec, [numb_link, num_samples_yz])';

% --- C. 计算残差部分 (NN Branch) ---
% 1. 构建特征 (必须与训练时完全一致: q, qd, tanh(10*qd))
X_val_raw = [q_yz, qd_yz, tanh(10 * qd_yz)];

% 2. 归一化 (关键! 使用训练集的 mu 和 sigma)
X_val_norm = (X_val_raw - mu_X) ./ sig_X;

% 3. 转换为 dlarray 并预测
X_val_dl = dlarray(X_val_norm', 'CB'); % 转置为 Channel x Batch
TAU_nn_pred_dl = predict(net, X_val_dl);

% 4. 数据格式转换
TAU_nn_pred_mat = extractdata(TAU_nn_pred_dl)'; % [N x 6]

% --- D. 合成总力矩 ---
TAU_hybrid_pred = TAU_phys_yz + TAU_nn_pred_mat;

% =========================================================================
% 4. 绘图对比
% =========================================================================
fprintf('3/3 绘图...\n');
figure(1); clf;
set(gcf, 'Name', '新轨迹验证: 混合模型 vs 原始LS', 'Color', 'w');

for i=1:6
    mm=2*i-1;
    
    % --- 左图: 跟踪效果 ---
    subplot(6,2,mm);
    plot(TAU_yz(:,i), 'k', 'LineWidth', 1.5); hold on;
    plot(TAU_hybrid_pred(:,i), 'b--', 'LineWidth', 1.2); % 混合模型
    plot(TAU_ls_yz(:,i), 'r-.', 'LineWidth', 1.0);       % 原始LS
    
    if i==1
        legend('实测力矩', '混合模型预测(NN)', '原始LS预测');
        title('关节力矩跟踪验证');
    end
    ylabel(['J', num2str(i)]); grid on;
    xlim([0 num_samples_yz]);
    
    % --- 右图: 残差对比 ---
    subplot(6,2,mm+1);
    err_new = TAU_yz(:,i) - TAU_hybrid_pred(:,i);
    err_old = TAU_yz(:,i) - TAU_ls_yz(:,i);
    
    plot(err_old, 'r'); hold on;
    plot(err_new, 'b');
    
    rmse_old = sqrt(mean(err_old.^2));
    rmse_new = sqrt(mean(err_new.^2));
    
    if i==1
        legend('原始LS残差', '混合模型残差');
        title('残差对比');
    end
    % 标题显示 RMSE 改善情况
    title_str = sprintf('RMS: %.3f \\rightarrow \\color{blue}%.3f', rmse_old, rmse_new);
    text(num_samples_yz*0.05, max(err_old)*0.8, title_str, 'FontWeight', 'bold');
    
    grid on; xlim([0 num_samples_yz]);
end