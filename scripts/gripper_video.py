"""Paired replays. The two simulations are independent, with a common time axis."""

import argparse
from pathlib import Path
import mujoco as mj
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from compare_grip import cases, BASE
from render_replay import actor_from, act, OUT, PHASE
from z1_compliance.grip import GripEnv


def render(dest, idxs, preview=False):
    torch.set_num_threads(1)
    envs = [GripEnv(tool) for tool in ["direct", "t"]]
    net = actor_from(OUT / "asymmetric_sac_dr/best_model.pt")
    cams = []
    renderers = []
    for e in envs:
        m = e.sim.model
        m.vis.headlight.diffuse[:] = 0.38
        m.vis.headlight.ambient[:] = 0.24
        m.light_diffuse[:] = 0.37
        m.site_rgba[:, 3] = 0
        cam = mj.MjvCamera()
        cam.lookat[:] = [0.335, 0, 0.087]
        cam.distance = 0.54
        cam.azimuth = 155
        cam.elevation = -27
        cams.append(cam)
        renderers.append(mj.Renderer(m, height=408, width=610))
    fonts = {
        n: ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", n) for n in (17, 20, 22, 27)
    }
    navy = "#112c42"
    teal = "#007961"
    writer = None
    if not preview:
        import imageio_ffmpeg

        writer = imageio_ffmpeg.write_frames(
            str(dest),
            (1280, 720),
            fps=25,
            codec="libx264",
            quality=8,
            macro_block_size=1,
        )
        writer.send(None)
    try:
        for idx in idxs:
            sc = list(cases())[idx]
            obs = [e.reset(seed=531000 + idx, options=sc)[0] for e in envs]
            done = [False] * 2
            info = [None] * 2
            for j in range(250):
                for k, e in enumerate(envs):
                    if not done[k]:
                        obs[k], _, t, tr, info[k] = e.step(act(net, obs[k]))
                        done[k] = t or tr
                if preview and j < 40:
                    continue
                if j % 2 and not all(done):
                    continue
                frame = Image.new("RGB", (1280, 720), "#f4f8fb")
                dr = ImageDraw.Draw(frame)
                dr.rectangle((0, 0, 1280, 64), fill=navy)
                dr.text(
                    (24, 10), "Z1   /   原装夹爪推物对比", font=fonts[27], fill="white"
                )
                dr.text(
                    (555, 17),
                    "非对称 SAC    ·    关节力矩残差反馈",
                    font=fonts[20],
                    fill="white",
                )
                dr.text(
                    (1015, 16),
                    f"{sc['block_cfg'].mass:.2f} kg    {idx % 8 * 45 - 180:+d}°    {(j + 1) * 0.02:.2f} s",
                    font=fonts[20],
                    fill="white",
                )
                for k, e in enumerate(envs):
                    x = 20 + k * 630
                    h = info[k]
                    label = ["A    闭合夹爪直接推", "B    夹持 T 型推板"][k]
                    dr.text((x, 76), label, font=fonts[22], fill=navy)
                    status = {
                        "success": "稳定到位",
                        "table": "触桌停止",
                        "timeout": "超时",
                        "protection": "触发保护",
                        "grip_loss": "夹持超限",
                        "bounds": "越界",
                    }.get(h["result"], PHASE[h["phase"]])
                    dr.text(
                        (x + 415, 76),
                        status,
                        font=fonts[22],
                        fill=teal if not done[k] or h["is_success"] else "#b74a18",
                    )
                    renderers[k].update_scene(e.sim.data, camera=cams[k])
                    frame.paste(Image.fromarray(renderers[k].render()), (x, 119))
                    for z, (name, value) in enumerate(
                        [
                            ("目标误差", f"{100 * h['dist_to_target']:.2f} cm"),
                            ("接触力峰值", f"{h['peak_force']:.1f} N"),
                            ("纵向刚度", f"{e.gains[1]:.0f} N/m"),
                        ]
                    ):
                        dr.text((x + z * 204, 542), name, font=fonts[17], fill=navy)
                        dr.text((x + z * 204, 571), value, font=fonts[27], fill=teal)
                    text = f"纵向阻尼  {e.gains[0]:.1f} N·s/m"
                    if k:
                        text += f"      推板最大相对位移  {h['slip_mm']:.2f} mm"
                    dr.text((x, 622), text, font=fonts[17], fill=navy)
                dr.text(
                    (20, 675),
                    "MuJoCo 仿真    /    峰值来自滤波后的接触参考力，仅用于评测。先结束的一侧保留末帧。",
                    font=fonts[17],
                    fill=navy,
                )
                if preview:
                    frame.save(dest)
                    return
                writer.send(np.ascontiguousarray(frame))
                if all(done):
                    print(
                        idx, [(h["result"], h["peak_force"]) for h in info], flush=True
                    )
                    for _ in range(20):
                        writer.send(np.ascontiguousarray(frame))
                    break
    finally:
        if writer:
            writer.close()
        for r in renderers:
            r.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--cases", nargs="+", type=int, default=[2, 10, 18])
    a = p.parse_args()
    render(a.out, a.cases, a.preview)
