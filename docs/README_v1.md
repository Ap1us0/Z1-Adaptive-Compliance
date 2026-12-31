# Z1-Adaptive-Compliance

本科毕业设计工程：**《基于强化学习的机械臂自适应柔顺控制系统设计》**

基于 Unitree Z1 六自由度机械臂与官方 MuJoCo 物理引擎，完成平面任意方向的柔顺推物任务：
- **Phase 0**：独立 Conda 环境（D 盘）、Unitree Z1 官方 MJCF 模型校验、推物仿真场景、腕部六维力传感器接口、配置化参数与域随机化预留接口。
- **Phase 1**：笛卡尔空间微分逆运动学（DLS-IK）、推物方向坐标系下的各向异性导纳控制（M-B-K）与固定参数基线评估。
- **Phase 2**：Gymnasium 标准强化学习环境封装与 Soft Actor-Critic（SAC）在线自适应导纳参数调节。
- **Phase 3**：非对称 Actor-Critic（Asymmetric SAC，Critic 接入仿真特权物理参数，Actor 仅使用真机可观测量）+ 全域随机化（质量、尺寸、摩擦、位姿、方向、传感器噪声与延迟）+ 消融对比实验与论文图表生成。
- **Phase 4（预留 Sim2Real）**：仅需部署 `best_model.pt` 中的 Actor 网络（29 维真机可观测量）+ 腕部六维力传感器接口。

## 快速开始

```powershell
# 激活独立 Conda 环境（位于 D:\Miniconda3\envs\z1-compliance）
$py = "D:\Miniconda3\envs\z1-compliance\python.exe"

# 1. 运行全套自动化测试（Phase 0 ~ Phase 3）
& $py -m pytest D:\Z1-Adaptive-Compliance\tests -v

# 2. Phase 0 无头 / 可视化验证
& $py D:\Z1-Adaptive-Compliance\scripts\run_phase0_demo.py --headless
& $py D:\Z1-Adaptive-Compliance\scripts\run_phase0_demo.py

# 3. Phase 1 固定参数导纳基线评测
& $py D:\Z1-Adaptive-Compliance\scripts\run_phase1_baseline.py

# 4. 可视化观看训练好的 Asymmetric SAC + DR 策略
& $py D:\Z1-Adaptive-Compliance\scripts\visualize_policy.py
```

## 目录结构

```text
D:\Z1-Adaptive-Compliance\
├── assets/
│   ├── robots/z1/          # 官方 MuJoCo Menagerie Unitree Z1 MJCF + STL + MODEL_SOURCE.md
│   └── scenes/             # z1_push_scene.xml（固定基座Z1 + 桌面 + 自由体物块 + 目标区）
├── configs/                # default_scene.yaml（物块、目标、传感器、域随机化配置）
├── docs/figures/           # 300 DPI 论文级实验图（学习曲线、跨域对比、在线导纳自适应曲线）
├── outputs/                # Phase 1~3 训练日志、权重（best_model.pt）与消融汇总 CSV
├── scripts/                # 训练、评测、绘图、模型检查与可视化演示脚本
├── src/z1_compliance/
│   ├── controllers/        # 关节保持、DLS-IK、推物坐标系导纳控制器、任意方向规划器
│   ├── envs/               # Z1CompliantPushEnv（Gymnasium + 特权观测）
│   ├── rl/                 # PyTorch SAC / Asymmetric SAC + Paired Replay Buffer
│   ├── sensors/            # 腕部六维力/力矩传感器封装（重力补偿、低通滤波、噪声注入）
│   ├── sim/                # Z1PushSim 核心 MuJoCo 仿真封装
│   └── utils/              # 配置加载与四元数工具
└── tests/                  # Phase 0~3 自动化单元测试
```
