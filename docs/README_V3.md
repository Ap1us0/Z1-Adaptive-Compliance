# V3 原装夹爪实验

本版新增闭爪直推和自由夹持 T 型推板。先阅读 outputs/v3/夹爪评测.md 中的假设、力估计漏检及限制。V2 的原始实验说明保留在下方。默认交互窗口为夹持 T 型挡板，使用 --tool direct 切换闭爪，使用 --tool v2 可恢复上一版。V3 沿用 V2 的非对称 SAC 最优权重，未连接实机。

在工程目录下运行以下 PowerShell 命令。重跑对比会更新同名结果。

~~~powershell
$py = 'D:\Miniconda3\envs\z1-compliance\python.exe'
$env:PYTHONPATH = Join-Path (Get-Location).Path 'src'
& $py scripts/visualize_policy.py --tool direct --case 10 --episodes 1
& $py scripts/visualize_policy.py --tool t --case 10 --episodes 1
& $py scripts/build_gripper.py
foreach ($tool in 'direct','t') {
    foreach ($mode in 'Medium','Stiff','SAC') {
        & $py scripts/compare_grip.py $tool $mode
    }
    & $py scripts/freeze_grip.py $tool
}
& $py scripts/grip_summary.py
& $py -m pytest -q
~~~

可选离线回放脚本为 scripts/gripper_video.py --out demo.mp4 --cases 2 10 18 22，需安装 imageio-ffmpeg。训练脚本新增 --tool direct 或 --tool t，可指定新的 --out-dir 做专项训练。不要覆盖 V2 权重。直接使用 XML 查看器不会执行夹持初始化，需由 GripEnv 重置场景。原始夹爪 MJCF 保持不变。

---

# 宇树 Z1 多方向柔顺推物仿真

本版依据《燕山大学开题报告－刘峰－推物修订版》实现推物仿真与策略训练。当前工程使用 MuJoCo 4.2.0，原有球头工程的 29 维输入、六维动作权重与新版不兼容。新版全部结果位于 outputs/v2。docs/EXPERIMENT_REPORT.md、docs/README_v1.md、旧的 phase 目录和 docs/figures 记录历史实验。outputs/v2_wrist_diagnostic 是排查腕部振荡时中止的训练，不能用于正式评测。

## 查看实际仿真

在工程目录下打开 PowerShell，执行以下命令。若从压缩包解压到其他位置，先在解压后的目录中运行，第三行会优先加载当前副本。

~~~powershell
$py = "D:\Miniconda3\envs\z1-compliance\python.exe"
$root = (Get-Location).Path
$env:PYTHONPATH = Join-Path $root "src"
& $py scripts/visualize_policy.py --case 10 --episodes 1
& $py scripts/visualize_policy.py --case 14 --episodes 1
& $py scripts/visualize_policy.py --randomize --episodes 5
~~~

标准工况按每组八个方向排列，索引 0–7、8–15、16–23 分别对应轻载、标称和重载。每组方向从 −180° 开始，每次增加 45°。横推索引为 2、6、10、14、18、22。其余操作包括鼠标旋转、缩放和关闭窗口。视频脚本依赖 Pillow、imageio-ffmpeg 和 Windows 微软雅黑字体，交互窗口无需视频编码器。

## 实验方法

- 推板宽 150 mm、高 38 mm、厚 16 mm，工具总质量暂设 0.16 kg。板面摩擦为 0.35，接触参数有独立优先级。实物设计前须实测惯量、摩擦及安装尺寸。
- 平面方向取物块中心指向目标的单位向量。利用旋转矩形的支撑距离确定接近位置。按推板双面对称性选择第六轴初始角，跟随第一轴补偿偏航。侧偏超过 12 mm 时，最多两次退开、调整板面并重新接近。进入目标区后冻结方向。导纳状态保存在世界坐标系，更新方向时重新投影。
- 规划器使用仿真中的物块位姿与尺寸。策略仅接收关节位置和速度、相对名义轨迹的位置和速度偏差、滤波后的三轴力、当前 B/K、规划器给出的推送方向。当前和上一帧合计 54 维。非对称双 Critic 另接收物块三维位置、四元数、线速度、角速度、平面目标差、质量、摩擦及二维质心偏移，合计 73 维，动作另计。
- 虚拟质量固定 1.5 kg。动作依次为纵向阻尼、纵向刚度、侧向阻尼、侧向刚度的增量。每 20 ms 上限分别为 4、45、4、45，单位分别为 N·s/m、N/m、N·s/m、N/m。初值 85、900、90、1050 与固定中等组相同。上下界与归一化见 src/z1_compliance/policy_io.py。未引入期望推力动作。
- MuJoCo 每 2 ms 积分，上一条关节命令与新命令间分十步插值。每个物理步进行腕力重力补偿和低通滤波。接触峰值取有推板或杆身与物块接触时的滤波平面合力最大值。与旧版 50 Hz 取峰不同。该信号可能包含工具惯性效应。
- 三组固定控制器和三组策略使用同一规划器、速度、底层跟踪、限幅和判据。默认推送上限 0.115 m/s。跟踪 RMSE 取实际末端相对修正参考的三维距离均方根。偏移 RMS 取修正参考相对名义轨迹的距离均方根。加加速度按 50 Hz 末端速度二阶后向差分，首个不足差分的样本不计入。
- 每次最多 250 步即 5 秒。推板名义退出至少 52 mm，进入观察阶段后连续 15 步脱离接触，物块中心到目标不超过 30 mm，线速度低于 10 mm/s 且角速度低于 0.15 rad/s，才判为成功。越界、保护和超时一律计失败。18 N 是奖励中开始惩罚的阈值。仿真保护阈值为滤波平面力 55 N、任一关节速度 4 rad/s 或末端速度 1 m/s。保护在控制周期结束时判定，不能作为真机急停。
- 训练场景由配置采样质量、尺寸、摩擦、初始位置、偏航、目标、力噪声和动作延迟，质心平面偏移每轴 ±4 mm。惯量按长方体尺寸及质量近似，质心在物块局部坐标系单独设置。直线路径取四点做 IK 可达性初筛，起点检查分离。该筛查不能保证任意重规划路径都无碰撞。
- 每组种子 42，前 2500 步随机探索，此后每三步更新一次，批量 128，两层各 128 个隐藏单元。每万步用固定 12 个验证回合评估，以平均回报加十倍成功比例选出 best_model.pt。final_model.pt 是第 50000 步。测试集不参与权重选择。

## 复现

以下训练示例写入独立目录。评测脚本读取 outputs/v2 内同名目录中的 best_model.pt，重跑评测会更新同名统计文件。

~~~powershell
& $py -m pytest -q
& $py scripts/check_plate.py
foreach ($mode in "standard_sac","symmetric_sac_dr","asymmetric_sac_dr") {
    & $py scripts/train_sac.py --mode $mode --device cpu --seed 42 --total-steps 50000 --eval-interval 10000 --out-dir "outputs/repeat/$mode"
}
& $py scripts/evaluate_and_plot.py
& $py scripts/evaluate_and_plot.py --holdout
& $py scripts/probe_response.py
& $py scripts/verify_results.py
& $py scripts/export_actor.py
~~~

## 结果目录与边界

| outputs/v2 下的路径 | 内容 |
|---|---|
| ablation | 24 个标准、36 个随机、16 个压力工况，六种方法逐次记录、均值和样本标准差。已用于排查问题，属于回归测试 |
| holdout | 830000 至 830063 共 64 个独立随机种子，固定中等组与非对称 SAC 使用相同工况。配对差取后者减前者，按工况重采样 10000 次给出 95% 百分位区间 |
| probes | 不推物。工具质心附加 0、0.25、0.5 kg 载荷跟踪同一余弦轨迹。单独定点保持，在 0.6 至 1.6 秒沿 ±X、±Y 施加 10 N 峰值的正弦平方脉冲。残余位移取最后 0.5 秒相对扰动前基准的投影绝对值均值 |
| actor_only | TorchScript 确定性 Actor 及观测、动作预处理，输出归一化增量，不含控制硬件接口 |
| asymmetric_sac_dr、symmetric_sac_dr、standard_sac | 三组权重、训练配置和历史 |

本版仅涉及仿真。策略迁移前需要独立的位姿来源或采用定点参考实验，检查实机负载、坐标系、时序、信号、力矩限值和急停。单一训练种子的测试不足以证明统计意义上的算法优势。

