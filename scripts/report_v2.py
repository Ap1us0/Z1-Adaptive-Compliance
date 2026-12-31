"""Report the paired test results and individual transverse trials in Chinese."""

from pathlib import Path
import pandas as pd
import numpy as np

base = Path(__file__).resolve().parents[1]
out = base / "outputs/v2"
a = pd.read_csv(out / "ablation/all_methods_episodes.csv")
h = pd.concat(
    [
        pd.read_csv(out / "holdout" / (m + ".csv"))
        for m in ("Asymmetric", "Fixed-Medium")
    ]
)
ci = pd.read_csv(out / "holdout/paired_bootstrap.csv", index_col=0)
p = pd.read_csv(out / "probes/summary.csv")
labels = {
    "Fixed-Soft": "固定柔软",
    "Fixed-Medium": "固定中等",
    "Fixed-Stiff": "固定刚硬",
    "SAC": "标准 SAC",
    "Symmetric": "对称 SAC + DR",
    "Asymmetric": "非对称 SAC + DR",
}
lines = [
    "# Z1 平面柔顺推物复测",
    "",
    "推板、规划器和底层增益一并变更。旧版横推 36 次均失败，旧版与新版使用的成功判据、力采样频率和最长时长不同，不能将差异全部归因于强化学习。下表均为新版结果。",
    "",
]


def table(frame):
    lines.extend(
        [
            "| 方法 | 成功 | 成功率 | 终点误差 cm | 接触峰值 N | 跟踪 RMSE mm | 导纳偏移 RMS mm | 加加速度 RMS m/s³ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, g in frame.groupby("method", sort=False):
        metrics = [
            f"{g[c].mean():.2f} ± {g[c].std():.2f}"
            for c in [
                "final_dist_cm",
                "peak_force_N",
                "tracking_mm",
                "offset_mm",
                "jerk_m_s3",
            ]
        ]
        lines.append(
            f"| {labels[name]} | {g.success.sum()}/{len(g)} | {100 * g.success.mean():.2f}% | "
            + " | ".join(metrics)
            + " |"
        )
    lines.append("")


lines.extend(
    [
        "## 64 个独立随机工况",
        "",
        "种子 830000 至 830063。每一对试次具有相同的起点、目标、质量、尺寸、偏角、摩擦、质心偏移、测力噪声设置和动作延迟。下表含所有失败试次，连续指标给出均值 ± 样本标准差。",
        "",
    ]
)
table(h)
lines.extend(
    [
        "非对称策略减固定中等组的配对差如下。区间基于 10000 次配对自助重采样，仅反映测试工况变化。只训练了一个随机种子，不能据此推断不同训练种子下的稳定优势。",
        "",
    ]
)
for key, name, factor in [
    ("success", "成功率（百分点）", 100),
    ("final_dist_cm", "终点误差（cm）", 1),
    ("peak_force_N", "峰值力（N）", 1),
    ("jerk_m_s3", "加加速度 RMS（m/s³）", 1),
]:
    value, lo, hi = ci.loc[key] * factor
    lines.append(f"- {name}为 {value:+.3f}，95% 区间为 [{lo:+.3f}, {hi:+.3f}]。")
lines.extend(
    [
        "",
        "## 76 个回归工况",
        "",
        "包括八方向与三种载荷的 24 个标准工况、36 个随机工况和 16 个重载压力工况。原工况用于工程调试，另列独立随机测试以减少重复调试带来的偏差。",
        "",
    ]
)
table(a)
lines.extend(
    [
        "| 方法 | 轻载 | 标称 | 重载 | 随机 | 压力 | 超时 | 保护 | 越界 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
)
for m, g in a.groupby("method", sort=False):
    groups = [
        g[g.regime == reg]
        for reg in (
            "Light-Slippery",
            "Nominal",
            "Heavy-Rough",
            "Randomized-DR",
            "OOD-Stress",
        )
    ]
    cells = [f"{d.success.sum()}/{len(d)}" for d in groups] + [
        str((g.result == r).sum()) for r in ("timeout", "protection", "bounds")
    ]
    lines.append(f"| {labels[m]} | " + " | ".join(cells) + " |")
lines.extend(
    [
        "",
        "## 横推逐次结果",
        "",
        "物块初始偏角保留 ±22.5°。每次推送 13 cm，目标半径 3 cm。成功要求退离后持续 0.3 秒无接触并稳定停留。最大侧偏反映过程中偏离初始直线的程度，终点误差反映最终到位精度。",
        "",
        "| 方法 | 质量 kg | 方向 | 终点误差 cm | 最大侧偏 cm | 重新接近次数 | 峰值 N | 耗时 s | 结果 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
)
for r in a[
    (a.scenario_id < 24)
    & np.isclose(abs(a.angle_deg), 90)
    & a.method.isin(["Asymmetric", "Fixed-Medium"])
].itertuples():
    lines.append(
        f"| {labels[r.method]} | {r.mass:.2f} | {r.angle_deg:+.0f}° | {r.final_dist_cm:.2f} | {r.max_side_cm:.2f} | {r.replans} | {r.peak_force_N:.2f} | {r.steps * 0.02:.2f} | {r.result} |"
    )
lines.extend(
    [
        "",
        "## 独立负载和扰动试验",
        "",
        "工具质心附加三种载荷，空中跟踪同一轨迹。另在定点保持时分别沿四个方向施加 10 N 峰值的脉冲，1.6 秒时撤力。最后 0.5 秒沿扰动方向相对基准的平均绝对位移记作残余位移。",
        "",
        "| 方法 | 工况 | 跟踪 RMSE mm | 加加速度 RMS m/s³ | 最大让位 mm | 残余位移 mm |",
        "|---|---|---:|---:|---:|---:|",
    ]
)
for r in p.itertuples():
    last = (
        "— | —"
        if r.case.startswith("load")
        else f"{r.max_yield_mm:.2f} | {r.residual_mm:.3f}"
    )
    lines.append(
        f"| {labels[r.method]} | {r.case} | {r.tracking_mm:.2f} | {r.jerk_m_s3:.2f} | {last} |"
    )
lines.extend(["", "## 复现与使用范围", ""])
for run in ("standard_sac", "symmetric_sac_dr", "asymmetric_sac_dr"):
    df = pd.read_csv(out / run / "eval_history.csv")
    step = int(df.loc[(df.eval_return + 10 * df.eval_success_rate).idxmax(), "step"])
    lines.append(f"- {run} 训练至 {df.step.max()} 步，按验证集选用第 {step} 步。")
lines.extend(
    [
        "",
        "三组各使用一个训练种子。每万步在相同的 12 个验证工况上计算平均回报加十倍成功比例。独立测试结果不参与选模。详见工程 README.md 和 outputs/v2 中的逐试次 CSV。",
        "",
        "推物规划器仍使用仿真物块位姿和尺寸。Actor 只接收可测量数据和参考信息。推板参数为仿真假设，未进行实机标定、实机控制或安全认证。",
    ]
)
(out / "复测报告.md").write_text("\n".join(lines) + "\n", encoding="utf8")
