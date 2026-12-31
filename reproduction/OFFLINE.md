# 新电脑复现与 Sim2Real 离线回放

所有命令从仓库根目录执行。先完成 [README](../README.md) 的环境安装。无须训练或连接机器人。

## 快速使用

~~~sh
python reproduction/check_files.py
python -m pip check
python -m pytest -q
python reproduction/results.py
python reproduction/smoke.py
python reproduction/offline_replay.py --csv reproduction/sample/Heavy-Rough.csv
python reproduction/offline_replay.py
~~~

第一次回放直接读取随附的 **MuJoCo 重载样例**，写入 scratch/offline/predictions.csv。第二次逐一仿真六类推物、定点受力撤力和附加负载各一个代表回合。输出在 scratch/offline/，包含各回合输入 CSV 和 parity.json。--out 可另指定目录。scratch/ 已忽略，避免实测数据意外提交。自有数据请另选路径保存，重复运行会更新同名输出。

## 如何判断一致

1. 固定使用 V4 仿真测试集种子 202604，各工况取第一组。策略为非对称 SAC 种子 42 的 best_model.pt，确定性推理。仿真原始环境生成参考观测和参考动作。
2. 从同一时刻的未归一化传感量与控制器状态构造 CSV。离线编码器独立重建观测，与原版 env.py 的 55 维输出逐帧比较。输入不含物块质量、摩擦或 Critic 额外状态。
3. 把样本按 17 位有效数字落盘再读回，以 actor_v4.ts 推理，与原生 PyTorch 策略的 4 维动作比较。观测、动作分别按最大绝对误差 1e-6 判定，不设相对容差。超差终止，进程返回非零。
4. 这里验证的是输入编码与确定性策略推理的一致性。没有验证传感器精度、GMO 对真实力矩的适用性、控制周期抖动、实际闭环稳定性或全部 48 组回放。比较只覆盖送入策略的帧，不含回合结束后不再决策的末帧。

## 自有日志格式

列顺序见 [样例首行](sample/Heavy-Rough.csv)，字段定义在 [offline.py](../src/z1_compliance/v4/offline.py)。首行为英文列名，之后每行 32 个有限数值。每个文件独立初始化历史，包含从复位时刻开始的一个回合。按 20 ms 时基对齐，采样间隔容差 10 微秒；不要将未经同步的硬件原始日志直接代入。缺帧、乱序、错误表头、非有限值、无效增益和非单位方向会报错，不自动填补。

|字段|来源及单位|
|---|---|
|time_s|单调时间戳，秒|
|q1…q6、dq1…dq6|仿真关节顺序，rad 和 rad/s|
|ee、nominal|基坐标系下末端实测与名义轨迹 xyz，米。名义轨迹取导纳修正前的位置|
|offset、offset_v|控制器内部平面让位位移及速度，m 和 m/s|
|force_x_N、force_y_N|同一坐标系下滤波后的平面估计交互力，N|
|Bu、Ku、Bv、Kv|当前实际使用的推进与侧向阻尼、刚度，N·s/m 与 N/m|
|u_x、u_y|规划器给出的单位推进方向|
|tank_norm|按训练定义归一化的能量罐状态，范围 0 到 1|

历史首帧用自身填充，初始力变化率为零。此后按时间顺序使用此前三帧。进度分母固定为训练环境默认的 260 步。每行输出 time_s、dBu_norm、dKu_norm、dBv_norm、dKv_norm，只表示四个归一化增量。回放不修改输入日志中的已执行增益，不生成实际力矩或机器人控制指令。详见 [现场交接](SIM2REAL.md)。

## 演示视频

[1080p MP4](../academic/videos/Z1-V4-Adaptive-Admittance.mp4) 为无声对照，可配合现场讲解。左侧为优化固定参数组，右侧为种子 42 的非对称 SAC + DR。测试场景编号 0 和 8 对应轻载低摩擦及重载高摩擦。按 50 Hz 记录，0.25 倍速播放，先完成的一侧停留在末帧。下方曲线显示推进轴刚度、阻尼与平面估计力模长。曲线使用估计力，与论文表格的未滤波真值峰值口径不同。片尾为三种子跨工况汇总，不能由两个演示回合单独推出。

可选重制，需要 MuJoCo 图形上下文和 FFmpeg。第一步将每次回放的加加速度均方根、终点误差和原始峰值力与已归档逐回合记录对照，第二步生成视频，会更新同名文件。脚本优先使用 Arial，缺少时使用 DejaVu Sans。

~~~sh
python -m pip install imageio-ffmpeg==0.8.2
python reproduction/capture_demo.py
python reproduction/compose_demo.py
~~~
