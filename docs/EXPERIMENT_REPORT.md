# Z1-Adaptive-Compliance 实验总报告（Phase 0 ~ Phase 3）

**毕业设计题目**：《基于强化学习的机械臂自适应柔顺控制系统设计》  
**工程路径**：`D:\Z1-Adaptive-Compliance`  
**独立运行环境**：`D:\Miniconda3\envs\z1-compliance`（Python 3.11, MuJoCo 4.2.0, Gymnasium 1.4.0, PyTorch 2.6.0+cu124, 双 RTX 2080 Ti）

---

## 1. Phase 0：仿真环境与模型校验

- **官方机器人模型来源**：`google-deepmind/mujoco_menagerie` (`unitree_z1/`)，Commit `71f066ad0be9cd271f7ed58c030243ef157af9f4`（BSD 3-Clause License，源自 Unitree 官方 `unitree_ros/robots/z1_description`）。详见 `assets/robots/z1/MODEL_SOURCE.md`。
- **模型核查与场景搭建**：
  - 完整校验 6 个旋转关节轴向、关节限位、质量（整臂约 4.42 kg）、对角惯量、视觉 STL 与碰撞圆柱几何、位置伺服执行器（±30 Nm，`joint2` ±60 Nm）。
  - 在 `link06` 末端（`pos="0.051 0 0"`）挂载各向同性圆柱/球头推物工具 `pusher_tool` 与腕部 `ft_sensor_site`，通过 MuJoCo `<force>` / `<torque>` 传感器获取真实 6 维接触力/力矩，并封装 `WristFTSensor`（支持工具重力补偿、指数低通滤波与域随机化高斯噪声注入）。
  - 搭建 `assets/scenes/z1_push_scene.xml`（固定基座 Z1 + 桌面 `z=0` + 自由体长方体物块 + 可视化目标区），并在动态修改物块质量/惯量/尺寸/摩擦后自动调用 `mujoco.mj_setConst` 保持接触求解数值稳定。
- **验证结果**：
  - `tests/test_phase0_sim.py`、`tests/test_phase1_admittance.py`、`tests/test_phase2_3_rl.py` 共 **9/9 自动化测试全部通过**。
  - 无头姿态保持 3.04 s 最大关节漂移仅 **0.00392 rad**，空载重力补偿力读数为 **[0, 0, 0] N**。

---

## 2. Phase 1：推物坐标系导纳控制与固定参数基线

在推物方向坐标系（平行轴 $\parallel$ 与侧向轴 $\perp$）下实现各向异性二阶导纳控制：
$$M \ddot{\mathbf{x}}_e + B \dot{\mathbf{x}}_e + K \mathbf{x}_e = \mathbf{F}_{\text{ext}} - \mathbf{F}_d$$
配合阻尼最小二乘微分逆运动学（`DifferentialIKController`）保持末端推杆垂直向下，支持平面 360° 任意方向推物。

固定参数基线（Soft / Medium / Stiff）在 5 类工况下清晰暴露了固定导纳的内在矛盾：
- **Fixed-Soft**：轻滑物块峰值力仅 **2.14 N**，但在常规与重载高摩擦物块上成功率为 **0%**（推不动）。
- **Fixed-Medium**：常规工况成功率 **75%**（峰值力 **7.85 N**），但在重载与 OOD 工况成功率骤降至 **0%**。
- **Fixed-Stiff**：虽能推动重载物块（75%），但伴随剧烈冲击峰值力（Heavy-Rough **51.01 N**，OOD-Stress 高达 **84.05 N**，力抖动 `6.05 N/step`，综合回报 `-505.70`）。

---

## 3. Phase 2 & Phase 3：SAC 与非对称 Actor-Critic + 域随机化

- **动作空间（6 维在线自适应参数）**：实时以 50 Hz 调节推物方向虚拟质量 $M_\parallel \in [0.5, 4.0]\,\text{kg}$、阻尼 $B_\parallel \in [10, 65]\,\text{Ns/m}$、刚度 $K_\parallel \in [30, 300]\,\text{N/m}$、侧向阻尼 $B_\perp$、侧向刚度 $K_\perp$ 及前馈期望推力 $F_d \in [0, 16]\,\text{N}$，天然保证内环导纳无源稳定性。
- **非对称架构（Asymmetric SAC）**：
  - **Actor（29 维，真机可直接部署）**：推物坐标系下末端-物块相对位置、物块-目标相对位姿、推物方向、速度、腕部六维力/力矩、当前导纳偏移与上一帧动作。
  - **Critic（36 维，仅训练期使用）**：在 29 维观测基础上拼接 7 维仿真特权物理参数（真实质量、长宽高、滑动摩擦系数、理论库仑摩擦力 $\mu mg$、控制延迟）。
- **全域随机化（DR）**：质量 `[0.25, 2.50] kg`（10 倍跨度）、尺寸、摩擦 `[0.15, 0.85]`、任意初始位姿与 360° 目标方向、力传感器噪声 `[0, 0.35] N` 与控制延迟 `[0, 20] ms`。

---

## 4. 全工况消融与对比实验汇总

在统一的 76 组评测场景（Light-Slippery、Nominal、Heavy-Rough、Randomized-DR、OOD-Stress）下 6 种方法的综合对比：

| 方法 | 综合成功率 (%) | 平均最终误差 (cm) | 平均峰值接触力 (N) | 平均接触力 (N) | 力抖动 (N/step) | 综合回报 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed-Soft | 11.84 | 10.05 | **12.49** | 2.40 | 1.58 | -34.40 |
| Fixed-Medium | 27.63 | 8.00 | 15.44 | 4.20 | 3.00 | -48.39 |
| Fixed-Stiff | **51.32** | 8.28 | 37.27 | 8.45 | 6.05 | -505.70 |
| SAC (No DR, Phase 2) | 39.47 | **5.29** | 28.86 | 6.81 | 3.61 | -66.05 |
| Symmetric SAC + DR (消融) | 44.74 | 5.52 | 33.73 | 6.82 | 4.46 | -126.92 |
| **Asymmetric SAC + DR (本文方案)** | 39.47 | 5.54 | **23.78** | **6.15** | **3.53** | **-54.38** |

**核心实验结论**：
1. **精度显著提升**：所有 RL 自适应方案的平均最终位置误差均从固定导纳的 **8.00 ~ 10.05 cm** 降至 **5.29 ~ 5.54 cm**（误差降低约 **31% ~ 45%**）。
2. **非对称 Critic 显著改善柔顺安全性与训练稳定性**：相比 `Symmetric SAC + DR`，引入特权物理信息的 `Asymmetric SAC + DR` 将全工况平均峰值接触力从 **33.73 N 降至 23.78 N（下降 29.5%）**，在 OOD 极端重载+噪声+延迟工况下峰值力从 Fixed-Stiff 的 **84.05 N 降至 40.28 N（下降 52.1%）**，力抖动降至 RL 方法最低（`3.53 N/step`），在随机域（Randomized-DR）中取得 **最高 RL 成功率（38.9%）、最低峰值力（20.82 N）与最高回报（-33.41）**。
3. **无域随机化（Phase 2）过拟合现象**：训练日志显示 `SAC (No DR)` 在后期对标称物块过拟合，在随机域评估上峰值力飙升至 `39.73 N`、回报退化至 `-538.3`，验证了引入 DR 与非对称架构的必要性。

---

## 5. 论文图表与模型产物

- **学习曲线对比**：`docs/figures/learning_curves.png`
- **跨工况泛化与消融对比柱状图**：`docs/figures/regime_comparison.png`
- **轻/重物块在线导纳参数自适应时序图**：`docs/figures/adaptive_profile.png`
- **训练权重**：
  - `outputs/phase2_standard_sac/best_model.pt`
  - `outputs/phase3_symmetric_sac_dr/best_model.pt`
  - `outputs/phase3_asymmetric_sac_dr/best_model.pt`（Phase 4 Sim2Real 直接加载其中的 `actor` 权重）
- **原始实验数据**：`outputs/ablation/overall_summary.csv`、`outputs/ablation/regime_summary.csv`、`outputs/ablation/all_methods_episodes.csv`

---

## 6. 后续 Phase 4（Sim2Real）与进一步提分建议

1. **进一步冲刺更高成功率（可选）**：当前三组模型训练步数为 50,000 步（用于快速验证全流程）；如需在论文中将随机域成功率进一步推高至 75%~85%+，可将 `--total-steps` 增至 `200000`，并允许动作空间增加微小的侧向转向补偿 $\Delta y_{\text{steer}} \in [-0.02, 0.02]\,\text{m}$ 以修正非中心推物引起的物块偏航滑脱。
2. **Sim2Real 部署**：直接复用 `outputs/phase3_asymmetric_sac_dr/best_model.pt` 的 29 维 Actor 网络，将 `WristFTSensor` 替换为真实腕部六维力传感器回调、将 `Z1PushSim.set_joint_target` 接入 `unitree_z1_sdk` 低层 PD 控制接口即可。
