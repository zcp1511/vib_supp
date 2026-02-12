1.确定转动关节连杆机器人动力学参数的最小参数集，只适合MDH建模
2.运行main函数即可
3.baseQR为求解得到的结构体数据
4.Y_observation求解观测矩阵
5.mycorss，mycorss2是定义的算子
6.T_para_mdh-变换矩阵
7.fourier_series_traj为傅里叶轨迹函数，condition_function是优化目标函数，主要是回归矩阵的条件数， zmb_nonlcon非线性约束函数
8.Uij和Uijk用于拉格朗日求解动力学
9.参考论文《协作机器人模型辨识方法与人机交互控制技术研究_韩勇》和《Numerical Calculation of the Base Inertial Parameters of Robots》，
《A Feasible Method for Evaluating Energy Consumption of Industrial Robots》以及《六自由度工业机械臂动力学模型简化分析_晁智强》