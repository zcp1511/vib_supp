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

load('rbt_baseQR.mat');
E1 = rbt_baseQR.permutationMatrix(:,1:rbt_baseQR.numberOfBaseParameters);
load('rbt_PA_ID.mat'); % 假设 PA_LS 保存在这里

PA_LS = rbt_PA_ID.PALS;
PA_Opt_Base = rbt_PA_ID.PAOPT;
PA_DF = rbt_PA_ID.PADF; % Delta F
PA_vs = rbt_PA_ID.PAvs;  % vs
% PA_full = [PA_base;PA_DF;PA_vs];

num_samples_yz = length(t_allyz);
numb_link = 6;
HG_yz = zeros(num_samples_yz * numb_link, size(E1, 2));

fprintf('1/3 正在构建新轨迹的回归矩阵...\n');

for i=1:num_samples_yz
    % Y_observation 需要 [1x6] 的输入
    Y_temp = Y_observation(robot, q_yz(i,:), qd_yz(i,:), qdd_yz(i,:),[],100); 
    
    % 映射到最小参数集
    row_start = (i-1)*numb_link + 1;
    row_end = i*numb_link;
    
    HG_yz(row_start:row_end, :) = Y_temp * E1;
end

% 计算刚体部分力矩
tau_rigid_vec = HG_yz * PA_Opt_Base; 
tau_rigidls_vec = HG_yz * PA_LS;
TAU_rigid_yz = reshape(tau_rigid_vec, [numb_link, num_samples_yz])'; 
TAU_rigidls_yz = reshape(tau_rigidls_vec, [numb_link, num_samples_yz])';

% Stribeck 非线性部分贡献
% 准备数据结构 (展平 qd 以匹配 HG 的行顺序)
qd_vec = qd_yz'; 
qd_vec = qd_vec(:); % [N*samples x 1]

% 扩展参数以匹配数据长度
Delta_F_big = repmat(PA_DF, num_samples_yz, 1);
vs_big      = repmat(PA_vs, num_samples_yz, 1);

% 计算指数项 (与优化函数中的逻辑保持一致)
term_exp = exp( -(abs(qd_vec) ./ (vs_big + 1e-9)).^2 );
tau_opt_stribeck = Delta_F_big .* term_exp .* tanh(100 * qd_vec);

% (B3) 总预测力矩tau_rigid_vec
tau_pred_Opt = tau_rigid_vec + tau_opt_stribeck;
TAU_pred_Opt = reshape(tau_pred_Opt, [numb_link, num_samples_yz])';
%% 绘图对比
figure(1); clf;
for i=1:6
    mm=2*i-1;
subplot(6,2,mm);
plot(TAU_yz(:,i), 'k', 'LineWidth', 1.5); hold on;
plot(TAU_pred_Opt(:,i), 'b--');
plot(TAU_rigidls_yz(:,i), 'r-.');
legend('实测力矩(滤波后)', 'st预测','LS预测');
title('关节 力矩跟踪对比');
grid on;

subplot(6,2,mm+1);
plot(TAU_yz(:,i) - TAU_pred_Opt(:,i), 'b'); hold on;
plot(TAU_yz(:,i) - TAU_rigidls_yz(:,i), 'r');
legend('st预测','LS预测');
title('残差');
grid on;
end