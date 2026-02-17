% para_identification_robust_v2.m
% 鲁棒回归参数辨识：IRLS + Tukey双权/Huber M估计器
% 替代原始速度阈值硬滤波，自动降权非线性区域数据
%
% clear;
load('rbt_frq');
load('rbt_baseQR.mat');
load('rbt_IDTAU.mat');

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
% alldata = out.TAUtest.Data;
% TAU_filt1=alldata(1:6,:)';
TAU_filt1=rbt_IDTAU.TAU;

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

%% =====================================================================
%  鲁棒回归：温和速度滤波 + IRLS (Tukey双权 / Huber)
%  =====================================================================

% --- 可调参数 ---
robust_method = 'tukey';   % 'tukey' 或 'huber'
tukey_c = 4;           % Tukey调节常数 (降到3.0~4.0更激进)
huber_c = 1.345;           % Huber调节常数
max_iter = 50;             % IRLS最大迭代次数
tol = 1e-6;                % 收敛容差 (参数相对变化)
vel_weight_v0 = 0.02;  % velocity weight scale (rad/s)
qd_static_eps = 0.005;  % static speed threshold (rad/s)
qdd_static_eps = 0.05;  % static accel threshold (rad/s^2)

% --- Step 1: 温和速度滤波 ---
qd_stack = qd_all';        % [6 x 样本数]
qd_stack = qd_stack(:);    % [总行数 x 1]，与HG行序一致
qdd_stack = qdd_all';        % [6 x samples]
qdd_stack = qdd_stack(:);    % [total rows x 1]


HG_rob = HG;
RTAU_rob = RTAU;
qd_rob = qd_stack;
qdd_rob = qdd_stack;

% Joint index vector (each row belongs to which joint)
joint_indices_all = repmat((1:numb_link)', num_samples, 1);
joint_rob = joint_indices_all;

% Velocity weights: smaller near zero, approaches 1 as |qd| increases
w_vel = abs(qd_rob) ./ (abs(qd_rob) + vel_weight_v0);
is_static = (abs(qd_rob) <= qd_static_eps) & (abs(qdd_rob) <= qdd_static_eps);
w_vel(is_static) = 1;

% --- Step 2: 初始OLS解 ---
PA_init = HG_rob \ RTAU_rob;

% --- Step 3: IRLS迭代 ---
fprintf('正在执行IRLS鲁棒回归 (方法: %s)...\n', robust_method);
PA = PA_init;
w = ones(size(RTAU_rob));  % 初始权重全1

for iter = 1:max_iter
    % 计算残差
    r = RTAU_rob - HG_rob * PA;

    % 逐关节计算鲁棒权重
    for j = 1:numb_link
        idx_j = (joint_rob == j);
        r_j = r(idx_j);

        % 鲁棒尺度估计 (MAD)
        sigma_j = 1.4826 * median(abs(r_j - median(r_j)));
        sigma_j = max(sigma_j, 1e-6);  % 防除零

        % 标准化残差
        u_j = r_j / sigma_j;

        % 权重函数
        if strcmp(robust_method, 'tukey')
            w_j = zeros(size(u_j));
            inside = abs(u_j) <= tukey_c;
            w_j(inside) = (1 - (u_j(inside)/tukey_c).^2).^2;
        else  % huber
            w_j = ones(size(u_j));
            outside = abs(u_j) > huber_c;
            w_j(outside) = huber_c ./ abs(u_j(outside));
        end

        w(idx_j) = w_j .* w_vel(idx_j);
    end

    % 加权最小二乘 (sqrt技巧，避免构建大对角矩阵)
    W_sqrt = sqrt(w);
    HG_w = HG_rob .* W_sqrt;
    RTAU_w = RTAU_rob .* W_sqrt;

    % 秩检查
    if rank(HG_w) < num_base_params
        warning('第%d次迭代: 加权后矩阵秩亏! 考虑增大调节常数c或改用Huber。', iter);
    end

    PA_new = HG_w \ RTAU_w;

    % 收敛判据
    delta = norm(PA_new - PA) / max(norm(PA), 1e-10);
    if delta < tol
        fprintf('IRLS在第%d次迭代收敛 (delta=%.2e)\n', iter, delta);
        break;
    end
    PA = PA_new;
end

if iter == max_iter
    fprintf('IRLS达到最大迭代次数 (%d), delta=%.2e\n', max_iter, delta);
end

PA_Robust = PA_new;

% 同时计算标准LS (在相同温和滤波数据上，用于公平对比)
PA_LS = HG_rob \ RTAU_rob;

fprintf('参数辨识完成。\n');

%% =====================================================================
%  结果验证与对比
%  =====================================================================

% 在完整数据集上预测 (公平对比)
tau_pred_LS = HG * PA_LS;
tau_pred_Rob = HG * PA_Robust;

TAU_pred_LS_reshaped = reshape(tau_pred_LS, [numb_link, num_samples])';
TAU_pred_Rob_reshaped = reshape(tau_pred_Rob, [numb_link, num_samples])';

% 逐关节RMSE
rms_LS = sqrt(mean((TAU_filt1 - TAU_pred_LS_reshaped).^2));
rms_Rob = sqrt(mean((TAU_filt1 - TAU_pred_Rob_reshaped).^2));

fprintf('\n=== RMSE对比 ===\n');
fprintf('关节\tLS\t\tRobust\t\t改善\n');
for i = 1:numb_link
    improve = (rms_LS(i) - rms_Rob(i)) / rms_LS(i) * 100;
    fprintf('J%d\t%.4f\t\t%.4f\t\t%.2f%%\n', i, rms_LS(i), rms_Rob(i), improve);
end

% 权重统计 (诊断信息)
fprintf('\n=== 权重统计 (最终迭代) ===\n');
fprintf('关节\t平均权重\t零权重%%\t\t低权重(<0.5)%%\n');
for j = 1:numb_link
    idx_j = (joint_rob == j);
    w_j = w(idx_j);
    fprintf('J%d\t%.3f\t\t%.1f%%\t\t%.1f%%\n', ...
        j, mean(w_j), sum(w_j==0)/length(w_j)*100, ...
        sum(w_j<0.5)/length(w_j)*100);
end

%% =====================================================================
%  绘图：LS vs Robust 对比
%  =====================================================================

% 图1: 力矩跟踪与残差对比
figure(1); clf;
set(gcf, 'Name', 'LS vs Robust 力矩跟踪对比', 'Color', 'w');

for i = 1:6
    % 左列: 力矩跟踪
    subplot(6, 2, 2*i-1);
    plot(TAU_filt1(:,i), 'k', 'LineWidth', 1.2); hold on;
    plot(TAU_pred_LS_reshaped(:,i), 'b--', 'LineWidth', 0.8);
    plot(TAU_pred_Rob_reshaped(:,i), 'r-.', 'LineWidth', 1.0);
    if i == 1
        legend('实测力矩', 'LS预测', 'Robust预测', 'Location', 'best');
        title('力矩跟踪对比');
    end
    ylabel(['J', num2str(i), ' (Nm)']);
    grid on; axis tight;

    % 右列: 残差
    subplot(6, 2, 2*i);
    plot(TAU_filt1(:,i) - TAU_pred_LS_reshaped(:,i), 'b', 'Color', [0.6 0.6 1]); hold on;
    plot(TAU_filt1(:,i) - TAU_pred_Rob_reshaped(:,i), 'r');
    if i == 1
        legend('LS残差', 'Robust残差');
        title('残差对比');
    end
    grid on; axis tight;
end

% 图2: 权重-速度散点图 (关键诊断图)
figure(2); clf;
set(gcf, 'Name', '鲁棒权重 vs 关节速度', 'Color', 'w');

for j = 1:6
    subplot(2, 3, j);
    scatter(qd_rob(joint_rob==j), w(joint_rob==j), 5, 'filled', 'MarkerFaceAlpha', 0.3);
    xlabel('速度 (rad/s)'); ylabel('权重');
    title(['J', num2str(j), ' 权重分布']);
    grid on; ylim([-0.05, 1.05]);
end

%% 轨迹绘图
figure(3); clf;
set(gcf, 'Color', 'w');
subplot(3,1,1)
plot(t,q)
ylabel('$q$','interpreter','latex')
grid on
legend('q1','q2','q3','q4','q5','q6')
subplot(3,1,2)
plot(t,qd)
ylabel('$\dot{q}$','interpreter','latex')
grid on
legend('qd1','qd2','qd3','qd4','qd5','qd6')
subplot(3,1,3)
plot(t,qdd)
ylabel('$\ddot{q}$','interpreter','latex')
grid on
legend('q2d1','q2d2','q2d3','q2d4','q2d5','q2d6')

%% 保存结果
rbt_PA_ID.PALS = PA_LS;
rbt_PA_ID.PARobust = PA_Robust;
rbt_PA_ID.robust_weights = w;
rbt_PA_ID.robust_method = robust_method;
filename = 'rbt_PA_ID.mat';
save(filename,'rbt_PA_ID');
fprintf('结果已保存到 rbt_PA_ID.mat\n');
