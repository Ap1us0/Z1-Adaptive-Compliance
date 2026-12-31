# Z1-Adaptive-Compliance 项目全面复核与审查报告（AUDIT_REPORT）

**审查日期**：2026-12-31  
**审查范围**：`D:\Z1-Adaptive-Compliance` 全部源码、配置文件、MuJoCo 模型、训练日志、模型权重与消融评测数据。  
**审查原则**：本轮严格保持只读审查，**未修改任何核心算法代码、未覆盖任何已有实验数据、未重启大规模训练**；所有补充数据均来自只读统计脚本与独立只读物理验证实验。  
**状态标签说明**：`[已验证]` / `[尚未验证]` / `[存在问题]` / `[未实现]`

---

## 一、控制算法与开题报告的一致性

### 问题 1：为什么四维增量式动作空间（$\Delta B_\parallel, \Delta K_\parallel, \Delta B_\perp, \Delta K_\perp$）变成了六维动作空间？
- **审查结论**：`[存在问题]`（与开题报告技术路线不一致）
- **事实核查**：
  - 源码位置：`src/z1_compliance/envs/z1_push_env.py:34-36, 65-67, 81-94`。
  - 实际实现的动作空间为 6 维 `Box(-1.0, 1.0, shape=(6,))`，分别映射为 `[m_par, b_par, k_par, b_perp, k_perp, f_des_par]`（即虚拟质量 $M_\parallel=M_\perp$、推物方向阻尼 $B_\parallel$、推物方向刚度 $K_\parallel$、侧向阻尼 $B_\perp$、侧向刚度 $K_\perp$、期望前馈推力 $F_d$）。
  - **偏离原因**：在开发过程中未收到开题报告原文约束，自主扩展了动作空间：
    1. 加入了 $M_\parallel$（虚拟质量）；
    2. 中途发现规划器在重物块下因稳态导纳偏移 $x_e = -F_{\text{friction}}/K_\parallel$ 停在目标前 5~6 cm，于是将第 6 维从最初的 `speed_scale` 改为了前馈期望推力 `f_des_par`。
  - **学术影响**：这确实偏离了开题报告“四维增量式调节 $\Delta B_\parallel, \Delta K_\parallel, \Delta B_\perp, \Delta K_\perp$”的原始问题设定，必须按开题报告回归或通过严格消融证明差异。

### 问题 2：Actor 输出的是变化量还是绝对目标值？请给出完整源码及数学表达式。
- **审查结论**：`[存在问题]`（当前为**绝对目标值直接映射**，并非增量式更新）
- **完整执行链路与源码**：
  1. **Actor 网络输出**（`src/z1_compliance/rl/sac.py:62-79`）：
     ```python
     # SquashedGaussianActor.sample()
     mean, log_std = self.forward(obs)
     if deterministic:
         action = torch.tanh(mean)   # a_t in [-1, 1]^6
     else:
         z = torch.distributions.Normal(mean, log_std.exp()).rsample()
         action = torch.tanh(z)      # a_t in [-1, 1]^6
     ```
  2. **动作反归一化为绝对参数值**（`src/z1_compliance/envs/z1_push_env.py:35-36, 81-94`）：
     ```python
     PARAM_LOW  = np.array([0.5, 10.0, 30.0, 12.0, 50.0, 0.0], dtype=np.float64)
     PARAM_HIGH = np.array([4.0, 65.0, 300.0, 70.0, 350.0, 16.0], dtype=np.float64)

     def _action_to_params(self, action: np.ndarray) -> tuple[AdmittanceParams, float]:
         a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
         vals = self.PARAM_LOW + 0.5 * (a + 1.0) * (self.PARAM_HIGH - self.PARAM_LOW)
         params = AdmittanceParams(
             m_par=float(vals[0]), b_par=float(vals[1]), k_par=float(vals[2]),
             m_perp=float(vals[0]), b_perp=float(vals[3]), k_perp=float(vals[4]),
         )
         f_des_par = float(vals[5])
         return params, f_des_par
     ```
  3. **导纳控制器直接覆写并执行**（`src/z1_compliance/envs/z1_push_env.py:242-265`、`src/z1_compliance/controllers/admittance.py:55-99`）：
     ```python
     self.admittance.set_params(params)  # 直接覆写，无累加
     f_des_xy = -f_des_par * u_push
     x_cmd_xy = self.admittance.step(x_des_xy=x_des_xyz[:2], f_ext_xy=state.wrench.force_world[:2],
                                     push_dir_xy=u_push, dt=self.sim.control_dt, f_des_xy=f_des_xy)
     ```
- **数学表达式**：
  $$\theta_t = \theta_{\min} + \frac{a_t + 1}{2}(\theta_{\max} - \theta_{\min}), \quad a_t = \tanh(\mu_\phi(o_t)) \in [-1, 1]^6$$
  其中 $\theta_t = [M_{\parallel,t}, B_{\parallel,t}, K_{\parallel,t}, B_{\perp,t}, K_{\perp,t}, F_{d,t}]^\top$，且 $M_{\perp,t} = M_{\parallel,t}$。

### 问题 3：是否实现了上一时刻参数累加、单步增量限制、累计参数范围限制、低通滤波或变化速率限制？
- **审查结论**：`[未实现]`（仅实现了绝对值范围裁剪，其余均未实现）
- **逐项核查**：
  - 上一时刻参数累加（$\theta_t = \theta_{t-1} + \Delta\theta_t$）：**未实现**（`z1_push_env.py:85` 直接绝对映射）。
  - 单步增量限制（$|\Delta\theta_t| \le \Delta\theta_{\max}$）：**未实现**。
  - 累计参数范围限制（$\theta_{\min} \le \theta_t \le \theta_{\max}$）：**已实现（等价于绝对值线性映射区间约束）**（`z1_push_env.py:35-36, 84-85` 及 `admittance.py:85-87` 下界保底）。
  - 参数低通滤波或变化速率硬限幅：**未实现**；仅在奖励函数中加入了软惩罚 `r_action_smooth = -0.02 * sum((action_raw - prev_action)^2)`（`z1_push_env.py:312`），因此在 `adaptive_profile.png` 中可以看到 $K_\parallel$ 在相邻 20 ms 步长间存在 `50 -> 280 N/m` 的剧烈跳变。

### 问题 4：为什么引入虚拟质量 $M_\parallel$？是否考虑时变虚拟惯性对稳定性的影响？
- **审查结论**：`[存在问题]`（未经确认引入，且未做时变惯性无源性/稳定性分析）
- **理论与工程核查**：
  - 在 `z1_push_env.py:35-36` 中引入了 $M_\parallel = M_\perp \in [0.5, 4.0]\,\text{kg}$，且每 20 ms 允许跳变。
  - **稳定性风险（严重缺陷）**：对时变导纳系统 $M(t)\ddot{x}_e + B(t)\dot{x}_e + K(t)x_e = F_{\text{ext}}$，存储函数 $V = \frac{1}{2}\dot{x}_e^\top M(t)\dot{x}_e + \frac{1}{2}x_e^\top K(t)x_e$ 的时间导数为：
    $$\dot{V} = \dot{x}_e^\top F_{\text{ext}} - \dot{x}_e^\top \left(B(t) - \frac{1}{2}\dot{M}(t)\right)\dot{x}_e + \frac{1}{2}x_e^\top \dot{K}(t) x_e$$
    当 $\dot{M}(t) > 2B(t)$ 或 $\dot{K}(t) > 0$ 且无阻尼耗散余量时，系统会**主动注入虚拟能量，破坏无源性（Passivity）**。此前报告中声称“正区间约束天然保证无源稳定性”**在数学上是不严谨、错误的**（仅对定常正参数成立，对快速时变 $M(t), K(t)$ 不成立）。
  - 应严格按开题报告固定 $M$（如 $M_\parallel = M_\perp = \text{const}$），并对增量 $\Delta K, \Delta B$ 施加单步速率限制或能量罐（Energy Tank）/ 阻尼耗散约束。

### 问题 5：为什么额外引入期望推力 $F_d$？是否改变了原有研究问题？
- **审查结论**：`[存在问题]`（改变了原有纯变参数导纳研究问题的边界）
- **事实核查**：
  - 源码位置：`z1_push_env.py:85-94, 259-265`。
  - 引入动机：原规划器在 `dist` 仍剩 5~6 cm 时提前锁定目标点，加上无前馈力时重物块稳态导纳偏移 $x_e = -F_{\text{friction}}/K_\parallel$ 较大，遂引入 $F_d \in [0, 16]\,\text{N}$ 作为前馈推力补偿。
  - **问题本质变化**：
    1. 原本研究的是“通过调节导纳 $(B, K)$ 改变机械臂柔顺阻抗特性”；引入 $F_d$ 后，策略实际上变成了**混合力前馈 + 变导纳控制**，RL 可以通过直接输出大 $F_d$ 来强行推动物块，掩盖了 $(B, K)$ 调节本身的真实作用。
    2. 更严重的是，由独立验证（见问题 6 ODE Case 3）可见：**在无接触空载状态下（$F_{\text{ext}}=0$），只要策略输出 $F_d > 0$，导纳方程就会在自由空间产生正向偏移 $x_e = +F_d/K$**，等价于 RL 在直接篡改参考轨迹位置！这在物理上属于“伪柔顺/轨迹偏置”。

### 问题 6：导纳方程正负号约定推导与独立实验验证
- **审查结论**：`[已验证]`（接触推物时正负号物理方向正确，但空载下 $F_d > 0$ 会产生前向位置偏置缺陷）
- **符号推导**（对应 `ft_sensor.py:84-96`、`admittance.py:72-99`、`z1_push_env.py:259-265`）：
  - 推物方向单位向量：$\mathbf{u}_\parallel = \frac{\mathbf{p}_{\text{target}} - \mathbf{p}_{\text{block}}}{\|\mathbf{p}_{\text{target}} - \mathbf{p}_{\text{block}}\|}$。
  - 推杆沿 $+\mathbf{u}_\parallel$ 推动物块时，物块施加在推杆上的环境反作用力 $\mathbf{F}_{\text{ext}}$ 沿 $-\mathbf{u}_\parallel$ 方向（即在推物坐标系下 $F_{\text{ext},\parallel} < 0$）。
  - MuJoCo `<force>` 传感器测量父连杆 `link06` 施加于子连杆 `pusher_tool` 的内力 $\mathbf{f}_{\text{sensor}}$。静态接触平衡时 $\mathbf{f}_{\text{sensor}} + m_{\text{tool}}\mathbf{g} + \mathbf{F}_{\text{ext}} = 0 \Rightarrow \mathbf{F}_{\text{ext}} = -\mathbf{R}_{\text{site}}\mathbf{f}_{\text{sensor}} - m_{\text{tool}}\mathbf{g}$（`ft_sensor.py:89`）。
  - 导纳方程：$M\ddot{\mathbf{x}}_e + B\dot{\mathbf{x}}_e + K\mathbf{x}_e = \mathbf{F}_{\text{ext}} - \mathbf{F}_d$，且 $\mathbf{x}_{\text{cmd}} = \mathbf{x}_d + \mathbf{x}_e$。
  - 代码中设 $\mathbf{F}_d = -f_{d,\parallel}\mathbf{u}_\parallel$（`z1_push_env.py:259`），故推物轴净力 $F_{\text{net},\parallel} = F_{\text{ext},\parallel} - (-f_{d,\parallel}) = F_{\text{ext},\parallel} + f_{d,\parallel}$。
- **独立只读实验验证结果**（`run_audit_analysis.py` Section 2）：
  - **ODE Case 1**（$u_\parallel=+X, F_{\text{ext}}=-5\,\text{N}, F_d=0, K=100$）：稳态 $x_e = [-0.05000, 0.00000]\,\text{m}$（向后退让，柔顺方向正确）。
  - **ODE Case 2**（$u_\parallel=+X, F_{\text{ext}}=-10\,\text{N}, f_{d,\parallel}=8\,\text{N}$）：稳态 $x_e = [-0.02000, 0.00000]\,\text{m}$（与理论值 $-2/100=-0.02\,\text{m}$ 完全一致）。
  - **ODE Case 3（暴露缺陷）**（空载 $F_{\text{ext}}=0, f_{d,\parallel}=8\,\text{N}$）：稳态 $x_e = [+0.08000, 0.00000]\,\text{m}$（无接触时仍向前伸出 8 cm，证实 $F_d$ 在非接触阶段等价于位置前冲）。
  - **MuJoCo 实时推物验证**（沿 $+X$ 推 5 kg 极重物块，step=35）：测得 `F_ext_world_xy = [-30.199, -0.007] N`（为负），导纳偏移 `x_e_xy = [-0.01947, -0.00001] m`（向后柔顺退让），**接触力与柔顺退让方向一致，无反号错误**。

---

## 二、对照实验公平性

### 问题 7：固定参数导纳控制器是否具备期望推力前馈机制？
- **审查结论**：`[存在问题]`（不具备，对照不公平）
- **源码证据**：`src/z1_compliance/envs/z1_push_env.py:81-83`：
  ```python
  def _action_to_params(self, action: np.ndarray) -> tuple[AdmittanceParams, float]:
      if self.fixed_admittance is not None:
          return self.fixed_admittance, 0.0   # 固定基线强制 f_des_par = 0.0！
  ```
- **结论**：固定参数基线没有期望推力前馈（$F_d \equiv 0$），而三组 RL 策略均有 $F_d \in [0, 16]\,\text{N}$。因此，**当前实验无法证明 RL 相对固定导纳的误差改善是来自“自适应导纳参数调节”，而非“额外获得的前馈推力 $F_d$”**。

### 问题 8：六组方法是否使用完全相同的规划器、IK、底层控制、力处理、频率、安全限制及成功判据？
- **审查结论**：`[存在问题]`（大部分一致，但存在 **1 项明确不一致**：规划器推进速度 `fixed_speed_scale` 不同）
- **逐项核查**：
  - 运动规划器结构 / IK（`DifferentialIKController`, `n_iters=3`）/ 底层 Z1 关节 PD 执行器 / `WristFTSensor`（`alpha=0.25`）/ 控制频率（50 Hz）/ 关节与工作空间限幅 / 成功判据（`dist <= 0.03 m` 连续保持 5 步）：**六组完全一致**（均调用同一个 `Z1CompliantPushEnv`）。
  - **不一致项（`scripts/run_phase1_baseline.py:22-34` vs `scripts/evaluate_and_plot.py:80-139`）**：
    - `Fixed-Soft` 使用 `fixed_speed_scale = 0.85`（7.65 cm/s）
    - `Fixed-Medium` 使用 `fixed_speed_scale = 1.05`（9.45 cm/s）
    - `Fixed-Stiff` 使用 `fixed_speed_scale = 1.40`（12.60 cm/s）
    - 三组 RL 方法均使用默认 `fixed_speed_scale = 1.00`（9.00 cm/s）
  - **影响**：这造成了双向不公平——RL 独享 $F_d$ 前馈，而 `Fixed-Stiff` 独享 1.40 倍推物速度（这也是 `Fixed-Stiff` 既更容易在 150 步内到达、又更容易在轻/中物块上把物块撞飞的重要原因）。

### 问题 9：固定参数 Soft、Medium、Stiff 如何确定？是否经过充分整定？
- **审查结论**：`[尚未验证]` / `[存在问题]`
- **事实核查**：`scripts/run_phase1_baseline.py:22-34` 中的三组参数为人工经验拍定（代表低/中/高刚度区间），**未进行网格搜索（Grid Search）或贝叶斯优化整定**。例如在 `Fixed-Medium`（$K=145, B=26$）与 `Fixed-Stiff`（$K=290, B=12$，阻尼比极低 $\zeta = 12/(2\sqrt{0.8\times 290}) = 0.39$，欠阻尼易振荡！）之间，完全可能存在“高刚度 + 临界/过阻尼（如 $K=220, B=40, v=1.0$）”的更优固定参数组合。`Fixed-Stiff` 的高冲击力部分源于其欠阻尼参数设置。

### 问题 10：修改规划器及动作空间后，是否重新运行了全部基线及 RL 训练？是否存在混用？
- **审查结论**：`[已验证]`（最终消融对比表 `outputs/ablation/` 中**无版本混用**）
- **核查依据**：
  - 在修改 `push_planner.py` 与 `z1_push_env.py`（加入 `f_des_par`）之后：
    1. 强制终止了旧版训练任务（`task-164/165/166`）；
    2. 重跑了 `run_phase1_baseline.py`（`task-186`）；
    3. 全新重跑了三组 50k 步训练（`task-191/192/193`），覆写了 `outputs/phase2_standard_sac`、`phase3_symmetric_sac_dr`、`phase3_asymmetric_sac_dr`；
    4. 统一在 `evaluate_and_plot.py`（`task-209`）中用同一份代码对 6 种方法运行了完全相同的 76 个场景。
  - 因此不存在不同代码版本结果混用的问题。

### 问题 11：是否应该补充五组细分消融实验？
- **审查结论**：`[完全认同，必须补充]`
- **建议消融矩阵**（固定相同的规划速度 `speed_scale=1.0`）：
  1. 充分整定的固定导纳基线（Grid-tuned Fixed $(B, K)$，且 $F_d=0$）；
  2. **四维增量式自适应导纳**（$\Delta B_\parallel, \Delta K_\parallel, \Delta B_\perp, \Delta K_\perp$，固定 $M$，$F_d=0$，**作为开题报告主方案**）；
  3. 四维绝对值式自适应导纳（直接输出 $B_\parallel, K_\parallel, B_\perp, K_\perp$，验证增量式 vs 绝对值式的平滑性与收敛性差异）；
  4. 增加虚拟质量调节（验证时变 $M$ 是否真的有增益还是引入不稳定）；
  5. 增加期望推力调节 $F_d$（单独量化前馈力与阻抗调节各自的贡献）；
  6. 完整六维方案（如必要仅作附录对比，不替代开题主方案）。

---

## 三、实验结果与结论

### 问题 12：完整方案成功率仅 39.47%，低于 Fixed-Stiff（51.32%）和 Symmetric SAC+DR（44.74%），为何宣称具有优势？
- **审查结论**：`[存在问题]`（此前总结措辞过于乐观，夸大了当前 50k 步模型的优势）
- **客观重评**：
  - 按当前 76 组混合数据，`Asymmetric SAC + DR` 的成功率（39.47%）**确实不如** `Fixed-Stiff`（51.32%）和 `Symmetric SAC + DR`（44.74%）。
  - 此前仅强调了 `Asymmetric SAC + DR` 在平均峰值力（23.78 N vs 37.27 N / 33.73 N）和综合回报（-54.38 vs -505.70 / -126.92）上的领先，属于**选择性侧重有利指标**。
  - **准确结论应为**：当前 50k 步训练尚未充分收敛，`Asymmetric SAC + DR` 表现出了**更强的降力/抑制尖峰倾向**，但在任务完成率上**尚未达到或超越基线**，目前不足以支撑“综合性能全面优越”的论文结论。

### 问题 13：普通 SAC 误差 5.29 cm，完整方案 5.54 cm。非对称 Critic 究竟改善了什么，牺牲了什么？
- **审查结论**：`[已验证]`（数据对比明确）
- **基于 `outputs/ablation/overall_summary.csv` 与 `regime_summary.csv` 的真实权衡**：
  - **改善了什么**：
    1. 训练期评估曲线更平稳，未出现 `SAC (No DR)` 后期过拟合崩溃（step 50k 回报 `-538.3`、峰值力 `39.73 N`）；
    2. 全工况平均峰值力降低：`Asymmetric SAC + DR`（`23.78 N`）< `SAC (No DR)`（`28.86 N`）< `Symmetric SAC + DR`（`33.73 N`）；
    3. 全工况综合回报更高：`-54.38` > `-66.05`（No DR）> `-126.92`（Symmetric DR）；
    4. Randomized-DR 域中峰值力最低（`20.82 N` vs `24.75 N` / `29.10 N`）且成功率略高（`38.9%` vs `36.1%` / `36.1%`）。
  - **牺牲了什么**：
    1. 策略过于保守，在重载（Heavy-Rough 成功率仅 `37.5%`，低于 No DR 和 Symmetric 的 `50.0%`）和 OOD（成功率仅 `6.25%`，远低于 Symmetric 的 `31.25%`）中推力不足或超时；
    2. 最终位置误差略差于 `SAC (No DR)`（`5.54 cm` vs `5.29 cm`，中位数 `4.89 cm` vs `4.19 cm`）。

### 问题 14：完整方案峰值力 23.78 N 高于 Fixed-Soft（12.49 N）和 Fixed-Medium（15.44 N），为何主要对比 Fixed-Stiff？
- **审查结论**：`[存在问题]`（对比对象选择有偏）
- **客观事实**：
  - `Fixed-Soft`（成功率 11.84%，Heavy/OOD 为 0%）和 `Fixed-Medium`（成功率 27.63%，Heavy/OOD 为 0%）在重载下几乎推不动或刚接触就退让，因此峰值力低是建立在**任务大量失败**的前提下的。
  - 然而，此前报告主要拿 `Fixed-Stiff`（37.27 N）做“降力 36.2%”的亮点宣传，而未在同成功率或共同成功子集下说明 `Asymmetric SAC + DR` 在轻/中工况下的峰值力其实**高于** `Fixed-Soft` 和 `Fixed-Medium`（见问题 15 数据），这不够全面。

### 问题 15：是否存在因策略保守/失败导致平均力下降？共同成功子集的接触力表现如何？
- **审查结论**：`[存在问题]`（**独立统计证实了该担忧！**）
- **原始统计数据**（`run_audit_analysis.py` Section 1）：
  1. **四方法共同成功子集**（`Fixed-Stiff`, `SAC No DR`, `Symmetric SAC+DR`, `Asymmetric SAC+DR` 均成功的相同场景，**$n = 23$**）：

     | 方法 | 样本数 $n$ | 最终误差 (cm) | 峰值接触力 (N) | 平均接触力 (N) | 力抖动 (N/step) | 平均回报 |
     | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
     | Fixed-Stiff | 23 | **2.01** | 17.54 | **3.51** | 3.68 | -19.86 |
     | SAC (No DR) | 23 | 2.27 | 21.05 | 4.62 | 3.05 | -7.02 |
     | Symmetric SAC + DR | 23 | 2.18 | 22.78 | 4.46 | 3.01 | -7.12 |
     | Asymmetric SAC + DR | 23 | 2.16 | **17.05** | 4.49 | **2.90** | **-3.47** |

  2. **六方法共同成功子集**（全部 6 方法均成功的轻/易场景，**$n = 7$**）：
     - `Fixed-Soft`: 峰值力 **2.43 N**，平均力 **0.82 N**
     - `Fixed-Medium`: 峰值力 **3.13 N**，平均力 **1.00 N**
     - `Fixed-Stiff`: 峰值力 **4.50 N**，平均力 **1.24 N**
     - `Asymmetric SAC + DR`: 峰值力 **5.65 N**，平均力 **1.48 N**（反而高于所有固定参数！）
  - **关键发现**：在 23 个共同成功场景下，`Asymmetric SAC + DR` 的峰值力（`17.05 N`）仅比 `Fixed-Stiff`（`17.54 N`）低 **2.8%**，且平均接触力（`4.49 N`）反而**高于** `Fixed-Stiff`（`3.51 N`）！全集上 `23.78 N vs 37.27 N` 的巨大差值，**主要来自失败/极端重载场景**（`Fixed-Stiff` 强行硬撞飙升至 50~84 N，而 `Asymmetric SAC + DR` 因保守推力不足停在半路）。

### 问题 16：全部 76 个测试工况的逐一失败原因分类
- **审查结论**：`[已验证]`（通过只读重放全部 76 个场景逐帧统计）
- **分类结果**（`run_audit_analysis.py` Section 4）：

  | 归因类别 | Asymmetric SAC + DR (例 / 占比) | Fixed-Stiff (例 / 占比) |
  | :--- | :---: | :---: |
  | **SUCCESS（成功）** | 30 (39.5%) | 39 (51.3%) |
  | **TIMEOUT_SHORT_OF_TARGET（超时未达，推进偏慢）** | **23 (30.3%)** | 4 (5.3%) |
  | **INSUFFICIENT_PUSH_FORCE（推力不足，位移<4cm）** | **8 (10.5%)** | 0 (0.0%) |
  | **LATERAL_DRIFT_AND_ROTATION（侧向偏滑+物块旋转）** | 6 (7.9%) | **16 (21.1%)** |
  | **LATERAL_DRIFT（侧向偏移>5.5cm）** | 7 (9.2%) | **8 (10.5%)** |
  | **BLOCK_ROTATION_SLIP（物块旋转滑脱>0.45rad）** | 2 (2.6%) | **7 (9.2%)** |
  | **BLOCK_OUT_OF_BOUNDS（物块出界）** | 0 (0.0%) | 1 (1.3%) |
  | **OVERSHOOT_OR_SLIP_OUT（曾进入目标区后过冲滑出）** | 0 (0.0%) | 1 (1.3%) |
  | **NO_CONTACT_OR_PLAN_FAIL（未建立接触/规划失败）** | 0 (0.0%) | 0 (0.0%) |

- **核心诊断**：
  1. `Asymmetric SAC + DR` 的 **46 例失败中有 31 例（67%）属于超时或推力不足**，根因是策略过度害怕力惩罚而保守推进 + 150 步（3.0 s）时限在重载下略紧；另有 15 例属于无主动侧向纠偏导致的物块偏航/侧滑。
  2. `Fixed-Stiff` 的 **37 例失败中有 31 例（84%）属于侧向偏滑与物块旋转滑脱**，因为高刚度+1.4倍速把物块撞偏了中心线。

### 问题 17：为什么 Fixed-Stiff 成功率最高（51.3%），但平均最终误差达 8.28 cm？
- **审查结论**：`[已验证]`（严重的右偏双峰长尾分布导致均值被异常值拉高）
- **误差分布原始统计（单位：cm）**：

  | 方法 | 均值 | **中位数** | 标准差 | 最小值 | P75 | P90 | 最大值 |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | Fixed-Soft | 10.05 | 11.46 | 3.42 | 2.34 | 12.18 | 12.68 | 15.19 |
  | Fixed-Medium | 8.00 | 9.11 | 4.30 | 1.93 | 10.30 | 13.08 | 17.72 |
  | **Fixed-Stiff** | **8.28** | **2.87** | **8.41** | 0.84 | 15.28 | **22.60** | **26.13** |
  | SAC (No DR) | 5.29 | 4.19 | 3.13 | 1.52 | 7.81 | 9.86 | 13.64 |
  | Symmetric SAC + DR | 5.52 | 3.86 | 4.01 | 0.45 | 7.46 | 11.35 | 18.50 |
  | Asymmetric SAC + DR | 5.54 | 4.89 | 3.45 | 0.68 | 8.84 | 10.34 | 15.16 |

- **异常失败案例（Top 5）**：
  - `id=2`（Light-Slippery, 0.30 kg, $\mu=0.18$）：`final_dist = 26.13 cm`
  - `id=6`（Light-Slippery, 0.30 kg, $\mu=0.18$）：`final_dist = 25.74 cm`
  - `id=38`（Randomized-DR, 1.61 kg, $\mu=0.44$）：`final_dist = 25.73 cm`
  - `id=10`（Nominal, 0.85 kg, $\mu=0.40$）：`final_dist = 25.14 cm`
  - `id=14`（Nominal, 0.85 kg, $\mu=0.40$）：`final_dist = 24.95 cm`
- **结论**：`Fixed-Stiff` 的**中位数误差（2.87 cm）反而是 6 种方法中最好的**！但它标准差高达 `8.41 cm`，在特定推物方向（如 `id=2, 6, 10, 14` 对应的横向 $\pm Y$ 方向）把物块撞滑至 `25~26 cm` 远处，从而将均值拖高至 `8.28 cm`。

### 问题 18：为什么仅训练 50,000 步？学习曲线是否收敛？是否存在策略退化、熵坍缩或奖励投机？
- **审查结论**：`[存在问题]`（50,000 步**尚未充分收敛**，且存在明显的局部退化与熵温度偏低现象）
- **原始日志核查**（`outputs/*/train_episodes.csv` 与 `eval_history.csv`）：
  - **训练回合数极少**：50,000 步仅对应 **430 ~ 529 个回合**（`SAC No DR`: 529 eps，`Symmetric`: 431 eps，`Asymmetric`: 430 eps），对于 29/36 维连续控制 + 全域随机化而言**严重欠训练**（通常需要 200k ~ 500k 步、1500+ 回合）。
  - **策略退化**：
    - `SAC (No DR)` 在 step 5000 达最高分（`-31.11`），之后持续退化，step 30k 跌至 `-408.22`，step 50k 跌至 `-538.29`（严重过拟合标称域）；
    - `Asymmetric SAC + DR` 在 step 20k 出现一次剧烈波动（`eval_ret = -307.50`），之后虽在 30k~50k 趋稳（`-28.29 ~ -29.96`），但成功率仍在 `50% ~ 60%` 震荡未收敛。
  - **熵温度 $\alpha$ 下降过快（接近熵坍缩边缘）**：三组实验的 $\alpha$ 均从初始 `0.2000` 迅速降至 `0.0092 ~ 0.0128`（仅 25k 步时就已跌至 `0.011~0.014`），导致后期探索不足，策略陷入保守局部最优。
  - **奖励投机倾向**：由于 `r_force_limit = -0.04*(F-18)^2 - 0.012*F` 在重载下惩罚很重，而 `r_success = +15` 是一次性稀疏奖励，策略容易学到“少用力、慢推、宁可超时也不触发大接触力惩罚”的保守策略（印证问题 16 中 40.8% 的超时/推力不足失败）。

### 问题 19：随机种子数量、训练/验证/测试集划分及 `best_model` 选取依据？
- **审查结论**：`[存在问题]`（单随机种子不满足学术严谨性；验证集与测试集独立，未泄漏测试集，但验证集样本量偏小）
- **核查依据**：
  - **随机种子数量**：每组仅跑了 **1 个随机种子（`seed=42`）**（`train_sac.py:85`），**未进行多种子（如 3~5 seeds）均值±标准差统计**，不符合毕业设计/学术论文实验规范。
  - **数据集独立性**：
    - 训练集：回合种子 `42 * 10000 + ep_idx`（`train_sac.py:165-171`）；
    - 训练期验证集：`evaluate_policy(..., n_episodes=20, seed=9000)`（`train_sac.py:217`，种子 `9000..9019`）；
    - 最终测试集：`build_benchmark_scenarios(n_random=36, seed=2026)` + `OOD-Stress(seed=777)`（`evaluate_and_plot.py:37-41`）。
    - 三者种子完全不重叠，**不存在测试集参与模型选择的问题**。
  - **`best_model` 选取依据**（`train_sac.py:240-243`）：`score = eval_return + 10.0 * eval_success_rate`。
    - 实际选出的步数：`SAC (No DR)` 选在 **step=5,000**（几乎刚过 warmup！），`Symmetric SAC + DR` 选在 **step=20,000**，`Asymmetric SAC + DR` 选在 **step=40,000**。这进一步说明 50k 步内训练极不稳定且 `SAC (No DR)` 实为“早期幸运 checkpoint”。

### 问题 20：分工况统计与各工况样本数量
- **审查结论**：`[已验证]`（76 组中 Randomized-DR 占比 47.4%、OOD 占比 21.1%，常规 3 类各仅 8 例，混合均值会掩盖工况差异）
- **精确样本分布与分工况成功率 / 最终误差 (cm) / 峰值力 (N)**（来源：`outputs/ablation/regime_summary.csv`）：

  | 工况 | 样本数 | Fixed-Soft | Fixed-Medium | Fixed-Stiff | SAC (No DR) | Sym SAC+DR | Asym SAC+DR |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | **Light-Slippery** | **8** | 75.0% / 4.98 / 2.14N | 75.0% / 6.11 / 2.67N | 75.0% / 7.97 / 3.84N | 75.0% / **2.85** / 5.42N | 75.0% / 3.26 / 6.22N | 75.0% / 3.81 / 4.64N |
  | **Nominal** | **8** | 0.0% / 8.37 / 6.33N | 75.0% / 5.69 / 7.85N | 75.0% / 7.71 / 11.65N | 75.0% / 4.24 / 14.92N | 75.0% / 4.30 / 18.76N | 75.0% / **4.17** / 12.98N |
  | **Heavy-Rough** | **8** | 0.0% / 11.96 / 19.12N | 0.0% / 9.96 / 22.17N | **75.0%** / **4.18** / 51.01N | 50.0% / 4.75 / 40.64N | 50.0% / 5.69 / 43.18N | 37.5% / 5.10 / 34.06N |
  | **Randomized-DR** | **36** | 8.3% / 10.31 / 9.89N | 25.0% / 8.08 / 11.85N | **44.4%** / 10.49 / 26.55N | 36.1% / 5.79 / 24.75N | 36.1% / 6.01 / 29.10N | 38.9% / **5.64** / **20.82N** |
  | **OOD-Stress** | **16** | 0.0% / 11.88 / 23.27N | 0.0% / 8.93 / 30.36N | **31.3%** / **5.81** / 84.05N | 6.3% / 6.17 / 50.93N | **31.3%** / 6.08 / 60.66N | 6.3% / 7.10 / 40.28N |

---

## 四、仿真物理真实性与 Sim2Real

### 问题 21：逐维列出 Actor 29 维观测、Critic 36 维输入及 6 维动作
- **审查结论**：`[已验证]`（源码：`src/z1_compliance/envs/z1_push_env.py:106-163` 及 `34-36, 81-94`）

#### (a) Actor 观测（29 维）
| 维度索引 | 物理含义 | 单位 | 归一化/截断方式 | 数据来源 |
| :---: | :--- | :---: | :--- | :--- |
| 0–1 | 推物系下末端相对物块位置 $R^\top(p_{ee,xy}-p_{b,xy})$ | m | `/ 0.15` | MuJoCo `site_xpos`, `qpos` |
| 2–3 | 推物系下物块到目标向量 $R^\top(p_{g,xy}-p_{b,xy})$ | m | `/ 0.20` | MuJoCo `body_pos`, `qpos` |
| 4–5 | 推物方向单位向量 $u_\parallel$（世界系） | 无量纲 | `[-1, 1]` | 由目标与物块位置计算 |
| 6 | 物块到目标欧氏距离 $\|p_{g,xy}-p_{b,xy}\|$ | m | `/ 0.20` | 同上 |
| 7–8 | 物块相对推物方向偏航角 $\sin(\Delta\psi), \cos(\Delta\psi)$ | 无量纲 | `[-1, 1]` | MuJoCo `block_quat` |
| 9–10 | 推物系下末端平面线速度 $R^\top v_{ee,xy}$ | m/s | `/ 0.30` | 雅可比 $J_p \dot{q}$ |
| 11–12 | 推物系下物块平面线速度 $R^\top v_{b,xy}$ | m/s | `/ 0.30` | MuJoCo `qvel`（仿真真值） |
| 13–15 | 推物系外力 $[F_\parallel, F_\perp, F_z]$ | N | `clip(F/15, -3, 3)` | `WristFTSensor` |
| 16–18 | 世界系外力矩 $[T_x, T_y, T_z]$ | Nm | `clip(T/2, -3, 3)` | `WristFTSensor` |
| 19–20 | 推物系导纳位置偏移 $R^\top x_e$ | m | `/ 0.08` | `PlanarAdmittanceController` |
| 21–22 | 推物系导纳速度偏移 $R^\top \dot{x}_e$ | m/s | `/ 0.50` | `PlanarAdmittanceController` |
| 23–28 | 上一时刻原始归一化动作 $a_{t-1}$ | 无量纲 | `[-1, 1]` | 环境缓存 `_prev_action` |

#### (b) Critic 额外 7 维特权输入（索引 29–35，拼在 29 维 Actor 观测之后）
| 维度索引 | 物理含义 | 单位 | 归一化方式 | 数据来源 |
| :---: | :--- | :---: | :--- | :--- |
| 29 | 物块真实质量 $m$ | kg | `(m - 1.0) / 1.0` | `sim.current_block_cfg.mass` |
| 30–31 | 物块半长/半宽 $h_x, h_y$ | m | `(h - 0.045) / 0.02` | `sim.current_block_cfg.size[:2]` |
| 32 | 物块半高 $h_z$ | m | `(hz - 0.035) / 0.015` | `sim.current_block_cfg.size[2]` |
| 33 | 滑动摩擦系数 $\mu$ | 无量纲 | `(mu - 0.5) / 0.35` | `sim.current_block_cfg.friction[0]` |
| 34 | 理论库仑摩擦力 $\mu m g$ | N | `(F_c - 5.0) / 8.0` | `mu * m * 9.81` |
| 35 | 动作控制延迟步数 | steps | 原值（0 或 1） | `sim.current_action_delay` |

#### (c) 动作空间（6 维，均为绝对目标值）
- `a[0]` $\to M_\parallel=M_\perp \in [0.5, 4.0]\,\text{kg}$
- `a[1]` $\to B_\parallel \in [10.0, 65.0]\,\text{Ns/m}$
- `a[2]` $\to K_\parallel \in [30.0, 300.0]\,\text{N/m}$
- `a[3]` $\to B_\perp \in [12.0, 70.0]\,\text{Ns/m}$
- `a[4]` $\to K_\perp \in [50.0, 350.0]\,\text{N/m}$
- `a[5]` $\to F_{d,\parallel} \in [0.0, 16.0]\,\text{N}$

### 问题 22：Actor 是否直接或间接使用了真机无法直接获取的仿真特权信息？
- **审查结论**：`[存在问题]`（存在两处间接/理想化泄漏）
- **源码证据**：
  1. **通过规划器间接泄漏了真实物块尺寸 `block_size`**：`z1_push_env.py:199-205`（`compute_staging_pose`）和 `249-255`（`planner.step`）直接传入了 `self.sim.current_block_cfg.size`（精确三维半长宽高），用于计算接触半径 `r_contact`、推物高度 `push_z` 和参考点 `x_des`。真机上若无尺寸先验或 3D 感知，无法直接获知任意未知物块的精确尺寸。
  2. **无噪声物块位姿与瞬时线速度**：`actor_obs` 中 `block_pos`、`block_yaw` 和 `block_linvel`（索引 0–3, 6–8, 11–12）直接取自 MuJoCo 精确物理状态，**未注入视觉/动捕位姿噪声、帧率延迟或差分测速噪声**。

### 问题 23：是否实现了历史观测输入？非对称 Critic 实际网络结构是什么？
- **审查结论**：`[未实现]`（历史观测未实现）；Critic 网络结构 `[已验证]`
- **核查细节**：
  - **历史观测**：**未实现**。Actor 仅输入当前单帧 29 维观测（虽包含 1 步 `prev_action`，但无多帧历史力/位姿滑窗，也没有 LSTM/TCN/GRU），因此 Actor 在线隐式辨识未知物块质量与摩擦的能力受限（这是 Asymmetric Critic 虽懂物理、但单帧 Actor 难以区分“重物低摩擦”与“轻物高摩擦”的根本原因之一）。
  - **实际网络结构**（`src/z1_compliance/rl/sac.py:39-96`）：
    - **Actor**（`SquashedGaussianActor`）：`Linear(29, 256) -> LayerNorm -> ReLU -> Linear(256, 256) -> LayerNorm -> ReLU -> Linear(256, 12)`（输出 6 维均值 + 6 维 `log_std`）。
    - **Twin-Q Critic**（`TwinQCritic`）：两个独立同构 MLP（Q1, Q2），输入为 `[critic_obs (36), action (6)]` 共 42 维：`Linear(42, 256) -> LayerNorm -> ReLU -> Linear(256, 256) -> LayerNorm -> ReLU -> Linear(256, 1)`。

### 问题 24：域随机化是否完整覆盖质量、尺寸、惯量、摩擦、质心偏移、初始位姿及目标位置？
- **审查结论**：`[存在问题]`（未覆盖质心偏移与独立惯量扰动）
- **逐项核查**（`src/z1_compliance/sim/z1_sim.py:130-209`）：
  - 质量 `mass`：`[0.25, 2.50] kg` — **已实现并验证生效**（`test_phase0_sim.py:44-61`）。
  - 尺寸 `size`：`hx, hy in [0.035, 0.060]`, `hz in [0.028, 0.045]` — **已实现并验证生效**。
  - 惯量 `inertia`：仅按均质长方体公式由 `mass, size` 确定性计算，**未做独立惯量随机扰动**。
  - 摩擦系数 `friction`：`mu in [0.15, 0.85]`，同步更新物块与桌面滑动摩擦 — **已实现并验证生效**（但扭转摩擦固定 `0.005`、滚动摩擦固定 `0.0001`，未随机化）。
  - **质心偏移 `com_offset`（`model.body_ipos`）**：**未实现**（始终固定在 `[0, 0, 0]`）。
  - 初始位姿与目标位置：`init_x, init_y, init_yaw` 与 360° 极坐标目标 — **已实现**。
  - 额外实现：力传感器噪声 `[0, 0.35] N` 与动作延迟 `{0, 1}` 步（但未随机化力矩噪声和视觉位姿噪声）。

### 问题 25：修改质量、惯量后调用 `mj_setConst` 的过程？切换 `pyramidal` 接触锥对物理一致性的影响？
- **审查结论**：`[存在问题]`（`mj_setConst` 有效解决了数值爆炸，但 `pyramidal` 锥引入了各向异性摩擦偏差，此前未做对比验证）
- **过程核查**（`src/z1_compliance/sim/z1_sim.py:140-151`）：
  - 修改 `model.body_mass`、`model.body_inertia`、`model.geom_size`、`model.geom_friction` 后调用 `mujoco.mj_setConst(self.model, self.data)`，重新计算 MuJoCo 内部缓存的 `body_invweight0`、`dof_invweight0` 等动力学常数，彻底消除了此前 `DOF 6 NaN/Inf` 发散。
- **独立物理一致性验证**（`run_audit_analysis.py` Section 3，同一常规 45° 斜向推物工况）：
  - `cone="pyramidal"`：`success=True`, `final_dist=2.73 cm`, `peak_F=5.73 N`, `mean_F=2.38 N`
  - `cone="elliptic"`：`success=False`, `final_dist=8.92 cm`, `peak_F=8.93 N`, `mean_F=3.70 N`
- **结论**：`pyramidal` 用四棱锥近似圆锥摩擦，在斜向（45°）推物时会改变等效摩擦系数（最大偏差可达 $\sqrt{2}$ 倍），导致与更真实的 `elliptic` 摩擦锥存在明显物理差异。后续在保证 `mj_setConst` 与合理 `solref` 的前提下，**应切回 `elliptic` 锥验证并复测**。

### 问题 26：六维力传感器如何获取交互力？动态测量是否准确？
- **审查结论**：`[存在问题]`（**独立动态验证发现严重惯性力未补偿 + 重复滤波缺陷！**）
- **源码核查**（`src/z1_compliance/sensors/ft_sensor.py:72-127` 与 `src/z1_compliance/sim/z1_sim.py:294-325`）：
  - 坐标变换与静态重力补偿：`f_ext_world = -(R_site @ f_local) - m_tool * g_world`，静态空载误差确实接近 `0 N`（`[-0.006, 0, -0.011] N`）。
  - **缺陷 1（未做惯性力补偿）**：`pusher_tool` 质量 `0.12 kg`，代码未扣除 $-m_{\text{tool}}\mathbf{a}_{\text{tool}}$ 及角加速度力矩。
  - **缺陷 2（高频重复读取）**：`z1_sim.py:295-296` 在 10 个子步中每步调用一次 `ft_sensor.read()`，`get_state()`（第 325 行）在同一物理时刻又额外调用第 11 次 `read()`，导致同帧重复加噪与滤波。
- **独立动态空载验证结果**（`check_q26.py`，物块移远，确认 `ncon` 中无任何推杆接触，末端以 1.5 Hz 正弦轨迹在空中运动）：
  - 最大末端速度 `1.045 m/s` 时，空载虚假力读数 **`mean = 9.30 N`, `max = 29.76 N`**（例如 step 2 读到 `[20.16, -6.93, -4.10] N`，step 35 在 `0.48 m/s` 时仍读到 `[-0.76, -7.77, 1.67] N`）。
  - **根因**：50 Hz 离散 IK 阶跃指令施加在刚性关节 PD 伺服（`kp=1000~1500`）上，产生高频瞬时加速度冲击，叠加未做惯性补偿的焊死子体 `<force>` 传感器，直接污染了导纳输入与奖励信号。这是一个**必须优先修复的高危物理仿真缺陷**。

### 问题 27：为什么部分工况峰值接触力高达 84 N？
- **审查结论**：`[已验证]`（排查定位了具体场景与物理成因）
- **实测异常尖峰定位**（`run_audit_analysis.py` Section 4）：
  - `Fixed-Stiff` `id=25`（Randomized-DR, `m=2.43 kg, mu=0.79`）：`step=115`, **`Fpeak = 84.5 N`**, 此时末端速度飙升至 **`ee_vel = 1.902 m/s`**！
  - `Fixed-Stiff` `id=19/20`（Heavy-Rough）：`Fpeak = 69.8 N / 69.0 N`；OOD-Stress 平均峰值力高达 `84.05 N`。
  - `Asymmetric SAC + DR` `id=60`（OOD-Stress, `m=2.85 kg, mu=0.83`）：`step=10`, `Fpeak = 65.2 N`。
- **四大物理成因**：
  1. **关节指令无平滑/速度限幅**：50 Hz IK 每步直接给 `kp=1000~1500` 伺服下发阶跃目标，推杆滑脱或碰撞瞬间末端速度可达 `0.6 ~ 1.9 m/s`，撞击重物块引发巨大冲量；
  2. **未扣除动态惯性力的虚假力叠加**（见问题 26），高加速度瞬间力传感器读数虚高 10~30 N；
  3. **`Fixed-Stiff` 欠阻尼 + 1.4 倍推进速度**（$B=12, K=290$）造成剧烈接触抖振；
  4. **单步控制周期 20 ms 相对高刚度伺服偏长**，且导纳积分在 20 ms 内只读 1 次力值（见问题 28）。

### 问题 28：各模块运行频率及跨频率动作保持/参数更新机制
- **审查结论**：`[已验证]`（存在导纳频率偏低问题）
- **实测频率清单**：
  - **MuJoCo 物理仿真频率**：`500 Hz`（`timestep = 0.002 s`，`configs/default_scene.yaml:4`）。
  - **底层关节 PD 伺服频率**：`500 Hz`（MuJoCo `<general>` 执行器在每个 `mj_step` 内计算力矩，但目标关节角 `data.ctrl` 以 `50 Hz` 零阶保持）。
  - **SAC 决策频率**：`50 Hz`（`control_substeps = 10`，每 20 ms 推理一次动作）。
  - **导纳控制更新频率**：**外部力输入仅 `50 Hz`**（`z1_push_env.py:260` 每 20 ms 仅读取一次 `state.wrench.force_world`，内部 `admittance.step(..., substeps=5)` 以常值力做 5 次 `4 ms` 积分，**并非真正的 250 Hz/500 Hz 闭环力控**！）。
  - **IK 求解频率**：`50 Hz`（每 20 ms 求解 3 次 DLS 迭代）。
- **问题**：真机导纳内环通常需 200~500 Hz 实时闭环力控，而 SAC 外环在 10~50 Hz 调节参数；当前导纳外环与 SAC 耦合在同一 50 Hz 循环内，加剧了高速接触冲击。

### 问题 29：是否实现了速度、力矩、工作空间及导纳参数安全限幅？是否验证？
- **审查结论**：`[部分实现，部分未实现/未验证]`
- **逐项核查**：
  - **关节位置限幅**：`[已实现]`（`z1_sim.py:282-286`，裁剪到 `joint_limits`）。
  - **关节力矩限幅**：`[已实现]`（MuJoCo 执行器 `forcerange="-30 30"`，`motor2` `"-60 60"`，`z1_with_pusher.xml:104-110`）。
  - **单步 IK 关节增量限幅**：`[已实现]`（`max_dq_step = 0.12 rad` 每次迭代，3 次迭代最多 `0.36 rad / 20 ms` = `18 rad/s`，**实际过于宽松！** `joint_controller.py:92`）。
  - **工作空间限幅**：`[部分实现]`（仅限制 `x_des_xy` 在 `x∈[0.18, 0.60], y∈[-0.32, 0.32]`，`push_planner.py:96-97`，**未对叠加导纳偏移后的 `x_cmd_xy` 再次限幅**）。
  - **导纳参数与状态限幅**：`[已实现]`（`max_offset=0.08 m, max_vel=0.5 m/s`，`admittance.py:42-43, 91-92`；但参数**无变化速率限幅**）。
  - **末端速度/接触力硬安全保护（急停/限力）**：`[未实现]`（仅在奖励中软惩罚 `F > 18 N`，无硬件级安全保护逻辑）。
  - **限幅功能单元测试**：`[尚未验证]`（9 项测试中未包含安全限幅边界专项测试）。

---

## 五、与毕业设计任务书的一致性

### 问题 30：是否完成机械臂末端变负载实验？
- **审查结论**：`[未实现]`
- **核查说明**：当前仅改变桌面被推长方体物块的质量（`push_block`），**未实现机械臂末端自身挂载不同负载质量（`pusher_tool` 质量恒定 0.12 kg）的变负载实验**，也未测试末端负载变化对重力补偿与轨迹跟踪的影响。

### 问题 31：是否完成动态外力施加与撤除实验？
- **审查结论**：`[未实现]`
- **核查说明**：未编写通过 MuJoCo `xfrc_applied` 对末端施加阶跃/脉冲/正弦外力并撤除的实验脚本，也未记录末端受扰位移、速度响应、恢复时间（Settling Time）及残余振荡指标。

### 问题 32：是否完成任务书要求的末端轨迹跟踪误差评价？
- **审查结论**：`[未实现]`（此前报告仅统计了物块最终位置误差，未在评估脚本中统计末端轨迹跟踪误差）
- **补充实测参考**（本次只读审计脚本新增测算）：在 76 个场景中，末端相对规划参考点误差 $\|p_{ee,xy} - x_{\text{des},xy}\|$ 均值：`Asymmetric SAC + DR` 为 **3.33 cm**，`Fixed-Stiff` 为 **3.03 cm**（尚未区分自由空间跟踪误差与接触柔顺偏移 $x_e$，也未记录完整时序跟踪曲线）。

### 问题 33：为何用力抖动 `N/step` 评价平滑性？是否计算了末端运动 RMS Jerk？
- **审查结论**：`[未实现]`（此前未计算末端加加速度均方根 RMS Jerk）
- **核查与补充实测**：
  - 此前 `evaluate_and_plot.py` 仅用相邻步力差 `||F_t - F_{t-1}||`（`N/step`）度量力平滑性，未计算开题报告要求的末端运动加加速度均方根 $\text{RMS Jerk} = \sqrt{\frac{1}{T}\sum \|\dddot{\mathbf{x}}_{ee}\|^2}$。
  - **本次只读审计补充测算结果**（76 场景均值 / 中位数）：
    - `Asymmetric SAC + DR`：均值 **`38.73 m/s³`**（中位数 `34.45 m/s³`）
    - `Fixed-Stiff`：均值 **`183.66 m/s³`**（中位数 `42.07 m/s³`）
  - 可见在 RMS Jerk 指标上柔顺策略确实显著优于欠阻尼的 `Fixed-Stiff`，但该指标需正式纳入核心评估脚本与论文表格。

### 问题 34：当前策略仅在推物工况下训练，如何保证适用于定点保持、外力施加与撤除等基础柔顺实验？
- **审查结论**：`[存在问题]`（当前策略**无法直接泛化**到无物块的基础柔顺实验！）
- **原因剖析**：
  1. `actor_obs` 中有 9 维强依赖物块状态（末端相对物块位置、物块到目标向量、物块偏航角、物块速度），在无物块的“定点保持 / 外力施加撤除”实验中，这些维度完全无定义；
  2. 当前策略包含 $F_d \in [0, 16]\,\text{N}$，在空载定点保持下若输出非零 $F_d$ 会导致末端自主漂移（见问题 6 ODE Case 3）。
- **解决思路**：若需同一策略覆盖基础柔顺实验与推物任务，必须将 Actor 观测重构为**任务无关的末端交互观测**（末端轨迹跟踪误差 $x_d - x_{ee}$、末端速度、导纳状态 $x_e, \dot{x}_e$、历史六维力/力矩序列、上一时刻导纳参数 $B, K$），并移除 $F_d$，同时在训练中混入自由空间扰动与定点外力冲击工况。

### 问题 35：仅有 9 项单元测试通过，是否足以支持“Sim2Real 之前全部工作已完成”？请重新评估实际进度。
- **审查结论**：`[存在问题]`（**不足以支持**！此前“Sim2Real 之前全部完成”的表述过于仓促、不符合毕业设计学术交付标准）
- **实事求是的进度重估**：
  - **Phase 0（仿真基础框架）**：**约 80% 完成**。环境、官方 Z1 模型、场景、配置加载和基础姿态保持已打通；但需修复 `WristFTSensor` 动态惯性力误差与重复滤波、切回/校验 `elliptic` 摩擦锥、补齐 `com_offset` 域随机化与安全限幅单元测试。
  - **Phase 1（导纳控制与基础柔顺实验）**：**约 55% 完成**。实现了推物坐标系导纳控制和任意方向推物，但缺少：① 250~500 Hz 真实高频导纳内环；② 固定参数充分整定；③ 末端变负载实验；④ 动态外力施加与撤除实验；⑤ 末端轨迹跟踪误差与 RMS Jerk 规范统计。
  - **Phase 2（四维增量式 SAC 自适应导纳）**：**约 35% 完成**。SAC 训练管线已跑通，但动作空间偏离了开题报告的四维增量式设定，未实现增量累加/速率限幅/历史观测，且 50k 步单一种子训练远未收敛（成功率仅 39.5%）。
  - **Phase 3（非对称 AC + 完整 DR + 规范消融）**：**约 35% 完成**。非对称网络与配对 Replay Buffer 代码已就绪，但存在规划器泄漏 `block_size`、单一种子、训练不足、对照不公平（`speed_scale` 与 $F_d$ 不对齐）以及缺少 5 组结构化消融实验等问题。

---

## 六、后续修改优先级建议（整改路线图）

### P0（必须立即修复，否则后续所有仿真与实验失真）
1. **修复六维力传感器动态测量缺陷（Q26）**：扣除 `pusher_tool` 惯性力（或采用 MuJoCo 接触力累加 `mj_contactForce` 作为理想仿真接触力基准 + 单独建模带噪声/滤波的真实腕部 F/T 传感器，并在 `step()` 中消除重复调用 `read()`）。
2. **解耦频率并平滑底层控制（Q27, Q28）**：将导纳内环与 IK 提升至 `250 Hz` 或 `500 Hz` 闭环运行（实时读取每步接触力），SAC 外环保持 `25~50 Hz` 更新导纳参数，收紧关节速度/加速度限幅，彻底消除 60~84 N 数值/速度冲击尖峰。
3. **对齐开题报告算法定义（Q1–Q5）**：回归**四维增量式动作空间**（$\Delta B_\parallel, \Delta K_\parallel, \Delta B_\perp, \Delta K_\perp$），固定虚拟质量 $M$，移除前馈推力 $F_d$，实现上一时刻参数累加、单步增量硬限幅、累计范围裁剪及平滑滤波。

### P1（保障实验公平性与物理真实性）
4. **消除对照不公平与特权泄漏（Q7, Q8, Q9, Q22）**：统一所有方法的规划器速度与接口；对固定参数基线做网格搜索整定；从规划器与 Actor 中移除精确 `block_size` 依赖，并给物块位姿观测加入真机级噪声。
5. **补全物理真实性与域随机化（Q24, Q25）**：在修复高频内环后切回 `elliptic` 摩擦锥对比验证；在 DR 中加入质心偏移 `com_offset`、独立惯量扰动及末端负载质量随机化。
6. **引入历史观测帧（Q23）**：为 Actor 增加 5~10 帧历史力/运动滑窗（或轻量化历史编码器），使单帧不可辨识的“质量/摩擦”可通过接触历史隐式辨识，真正发挥 Asymmetric Critic 的优势。

### P2（补齐任务书实验与学术级训练/评测）
7. **补全任务书核心基础柔顺实验（Q30–Q34）**：新增末端变负载实验、动态外力施加与撤除实验（记录位移、速度、恢复时间、残余振荡）、末端轨迹跟踪误差及 RMS Jerk 统计模块。
8. **规范化充分训练与 5 组消融实验（Q11, Q15, Q18, Q19, Q20）**：每组方法至少跑 **3 个随机种子 × 200k~300k 步**，调整奖励权重避免保守投机与过早熵坍缩，输出分工况统计、共同成功子集对比、失败归因分布及均值±标准差曲线。
