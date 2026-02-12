% clear;
load('rbt_frq');
load('rbt_baseQR.mat')

numb_link=6;
a = rbt_frq.a; % sin coeffs
b = rbt_frq.b; % cos coeffs
c = rbt_frq.c; % p0 coeffs
Total_Time=15;
t=0:0.001:Total_Time;
w = (2 * pi) / Total_Time;
q=[];
qd=[];
qdd=[];
for i=1:numb_link
    [q(:,i),qd(:,i),qdd(:,i)] = fourier_series_traj(t,c(i),a(:,i),b(:,i),w,5);
end
%轨迹前后加入一段静止轨迹
ts=0:0.001:0.499;
te=ts+Total_Time+0.501;
for i=1:size(ts,2)
    qss(i,:)=q(1,:);
    qse(i,:)=q(end,:);
    qdss(i,:)=qd(1,:);
    qdse(i,:)=qd(end,:);
    qddss(i,:)=qdd(1,:);
    qddse(i,:)=qdd(end,:);
end
t_all=[ts,t+0.5,te];
q_all=[qss;q;qse];
qd_all=[qdss;qd;qdse];
qdd_all=[qddss;qdd;qddse];
traj_dataq = [t_all', q_all];
traj_dataqd = [t_all', qd_all];
traj_dataqdd = [t_all', qdd_all];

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
%%
E1 = rbt_baseQR.permutationMatrix(:,1:rbt_baseQR.numberOfBaseParameters);
num_samples = size(q_all,1);
num_base_params = size(E1, 2);
alldata = out.TAUtest.Data;
TAU_filt1=alldata(1:6,:)';

rbt_IDTAU.TAU = TAU_filt1;
filename = 'rbt_IDTAU.mat';
save(filename,'rbt_IDTAU');

% 预分配内存加速
HG = zeros(num_samples * numb_link, num_base_params);
RTAU = zeros(num_samples * numb_link, 1);

fprintf('正在构建回归矩阵...\n');
for i=1:num_samples
    % Y_observation 返回的是 [numb_link x num_standard_params]
    Y_temp = Y_observation(robot, q_all(i,:), qd_all(i,:), qdd_all(i,:),[],100); 
    
    % 映射到最小参数集
    row_start = (i-1)*numb_link + 1;
    row_end = i*numb_link;
    
    HG(row_start:row_end, :) = Y_temp * E1;
    RTAU(row_start:row_end, :) = TAU_filt1(i, :)'; 
end

%% 标准最小二乘法 (作为优化的初值)
%数据筛选与参数辨识
% 定义速度阈值 (通常取 0.05 - 0.1 rad/s)
vel_threshold = 0.2; 

% 1. 构建与 RTAU 对应的速度向量
% 注意：RTAU 的堆叠顺序是 [时刻1关节1..6, 时刻2关节1..6, ...]
% qd_all 是 [样本数 x 6]，需要转置后拉直以匹配 HG 的行序
qd_stack = qd_all';        % 变为 [6 x 样本数]
qd_stack = qd_stack(:);    % 拉直为 [总行数 x 1]

% 2. 生成筛选掩码 (Mask)
% 保留绝对速度大于阈值的数据索引
valid_indices = find(abs(qd_stack) > vel_threshold);

% 3. 剔除低速数据
HG_filt = HG(valid_indices, :);
RTAU_filt = RTAU(valid_indices);

% 输出筛选统计信息，确认没有剔除过多数据
fprintf('原始方程行数: %d\n', length(RTAU));
fprintf('剔除 |qd| < %.2f 后的方程行数: %d (保留率: %.2f%%)\n', ...
    vel_threshold, length(RTAU_filt), length(RTAU_filt)/length(RTAU)*100);

%% 标准最小二乘法 (LS)
fprintf('正在执行最小二乘法(LS)...\n');

% 使用筛选后的数据 (HG_filt, RTAU_filt) 进行计算
% 建议使用 PINV 或分解代替直接求逆，增加数值稳定性，虽然 '\' 算符已经很强健
PA_LS = HG_filt \ RTAU_filt; 
% 或者保持你原本的写法（但在数据量大时条件数可能不好）：
% PA_LS = (HG_filt' * HG_filt) \ (HG_filt' * RTAU_filt);

disp('参数辨识完成。');

%% 结果验证与绘图
% 计算残差
tau_pred_LS = HG * PA_LS;

% 重塑为 [样本数 x 关节数] 以便绘图
TAU_pred_LS_reshaped = reshape(tau_pred_LS, [numb_link, num_samples])';

% 计算 RMS 误差
rms_LS = sqrt(mean((TAU_filt1 - TAU_pred_LS_reshaped).^2));

fprintf('\n辨识结果对比 (RMSE):\n');
fprintf('关节 \t 最小二乘(LS) \t \n');
for i = 1:numb_link
    fprintf('%d \t %.4f \t\t \n', i, rms_LS(i));
end
%%
% 绘图对比
figure(1); clf;
for i=1:6
    mm=2*i-1;
subplot(6,2,mm);
plot(TAU_filt1(:,i), 'k', 'LineWidth', 1.5); hold on;
plot(TAU_pred_LS_reshaped(:,i), 'b--');
% plot(TAU_pred_Opt_reshaped(:,i), 'r-.');
legend('实测力矩(滤波后)', 'LS预测');
title('关节 力矩跟踪对比');
grid on;

subplot(6,2,mm+1);
plot(TAU_filt1(:,i) - TAU_pred_LS_reshaped(:,i), 'b'); hold on;
% plot(TAU_filt1(:,i) - TAU_pred_Opt_reshaped(:,i), 'r');
legend('LS残差');
title('残差');
grid on;
end
rbt_PA_ID.PALS = PA_LS;
% rbt_PA_ID.PAOPT = PA_Opt;
filename = 'rbt_PA_ID.mat';
save(filename,'rbt_PA_ID');
%%
figure
subplot(3,1,1)
plot(t,q)
ylabel('$q$','interpreter','latex')
grid on
legend('q1','q2','q3','q4','q5','q6','q7')
subplot(3,1,2)
plot(t,qd)
ylabel('$\dot{q}$','interpreter','latex')
grid on
legend('qd1','qd2','qd3','qd4','qd5','qd6','qd7')
subplot(3,1,3)
plot(t,qdd)
ylabel('$\ddot{q}$','interpreter','latex')
grid on
legend('q2d1','q2d2','q2d3','q2d4','q2d5','q2d6','q2d7')