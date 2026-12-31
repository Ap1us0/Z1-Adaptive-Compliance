"""Replay a frozen policy and render actual MuJoCo frames with measured traces."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from run_phase1_baseline import build_benchmark_scenarios

from z1_compliance.envs import Z1CompliantPushEnv
from z1_compliance.rl.sac import SquashedGaussianActor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/v2"
NAVY = "#112c42"
TEAL = "#02776b"
WHITE = "#f5f8fa"
ORANGE = "#c25418"
PHASE = {
    "push": "持续推送",
    "hold": "退出观察",
    "backoff": "退离",
    "realign": "调整接触点",
    "exit": "减速退出",
    "approach": "接近物块",
}


def actor_from(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert (checkpoint["actor_obs_dim"], checkpoint["act_dim"]) == (54, 4)
    net = SquashedGaussianActor(54, 4, tuple(checkpoint["hidden_dims"]))
    net.load_state_dict(checkpoint["actor"])
    return net.eval()


def act(net, obs):
    if net is None:
        return np.zeros(4)
    with torch.no_grad():
        return net.sample(torch.from_numpy(obs).unsqueeze(0), True)[0][0].numpy()


def replay(dest, cases, fixed, preview):
    torch.set_num_threads(1)
    env = Z1CompliantPushEnv()
    net = None if fixed else actor_from(OUT / "asymmetric_sac_dr/best_model.pt")
    model = env.sim.model
    # Render settings only, with a subdued table and softer light.
    model.vis.headlight.diffuse[:] = 0.38
    model.vis.headlight.ambient[:] = 0.24
    model.light_diffuse[:] = 0.37
    model.site_rgba[:, 3] = 0
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.33, 0, 0.105]
    cam.distance = 0.70
    cam.azimuth = 168
    cam.elevation = -38
    fonts = {
        n: ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", n)
        for n in [17, 20, 22, 25, 29]
    }
    options = build_benchmark_scenarios(0)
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
        with mujoco.Renderer(model, height=564, width=876) as renderer:
            for case in cases:
                sc = options[case]
                obs, k = env.reset(seed=case, options=sc)
                path = []
                for j in range(env.max_steps):
                    obs, _, t, tr, k = env.step(act(net, obs))
                    s = env._last_state
                    path.append(s.block_pos[:2].copy())
                    if preview and j < 44:
                        continue
                    if j % 2 and not (t or tr):
                        continue
                    renderer.update_scene(env.sim.data, camera=cam)
                    img = Image.new("RGB", (1280, 720), WHITE)
                    img.paste(Image.fromarray(renderer.render()), (20, 88))
                    d = ImageDraw.Draw(img)

                    def label(x, y, text, size=20, fill=NAVY, d=d):
                        d.text((x, y), text, font=fonts[size], fill=fill)

                    d.rectangle((0, 0, 1280, 68), fill=NAVY)
                    label(26, 12, "Z1   /   平面柔顺推物", 29, "white")
                    label(
                        430,
                        19,
                        "固定导纳" if fixed else "非对称 SAC  +  域随机化",
                        22,
                        "white",
                    )
                    label(
                        975,
                        19,
                        f"{sc['block_cfg'].mass:.2f} kg     {(-180 + 45 * (case % 8)):+d}°     {s.time - 0.04:.2f} s",
                        20,
                        "white",
                    )
                    label(925, 86, "物块中心轨迹   /   俯视", 22)

                    def point(xy):
                        x, y = xy
                        return (int(1090 + 900 * y), int(266 + 900 * (x - 0.39)))

                    for delta in range(-3, 4):
                        dx = delta * 45
                        d.line((1090 + dx, 131, 1090 + dx, 401), fill="#d2dfe4")
                        d.line((930, 266 + dx, 1250, 266 + dx), fill="#d2dfe4")
                    x, y = point(s.target_pos[:2])
                    d.ellipse(
                        (x - 27, y - 27, x + 27, y + 27), fill="#ace3cf", outline=TEAL
                    )
                    if len(path) > 1:
                        d.line([point(p) for p in path], width=4, fill=NAVY)
                    x, y = point(path[-1])
                    d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=ORANGE)
                    label(930, 417, "目标半径 3 cm   ·   每格 5 cm", 17, TEAL)
                    for row, (key, val) in enumerate(
                        [
                            ("距目标中心", f"{100 * k['dist_to_target']:.2f} cm"),
                            ("平面力", f"{k['force_norm']:.1f} N"),
                            ("接触峰值", f"{k['peak_force']:.1f} N"),
                            ("纵向阻尼", f"{env.gains[0]:.1f} N·s/m"),
                            ("纵向刚度", f"{env.gains[1]:.0f} N/m"),
                        ]
                    ):
                        label(930, 467 + row * 39, key)
                        label(1085, 467 + row * 39, val, 20, TEAL)
                    status = (
                        ("稳定到位" if k["is_success"] else k["result"])
                        if t or tr
                        else PHASE[k["phase"]]
                    )
                    label(27, 664, status, 25, TEAL if not tr else ORANGE)
                    label(275, 670, "蓝色物块      绿色目标区      橙色双面推板", 20)
                    label(931, 670, "MuJoCo   /   实时倍率 1×", 17)
                    if preview:
                        img.save(dest)
                        return
                    writer.send(np.ascontiguousarray(img))
                    if t or tr:
                        print(case, k["result"], k["dist_to_target"], flush=True)
                        for _ in range(15):
                            writer.send(np.ascontiguousarray(img))
                        break
    finally:
        if writer:
            writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", type=int, default=[10, 14, 18, 22])
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    replay(a.out, a.cases, a.fixed, a.preview)
