"""Export a deterministic inference-only policy. No simulator or hardware connection."""

import shutil

import torch
from render_replay import OUT, actor_from

from z1_compliance import policy_io
from z1_compliance.envs import Z1CompliantPushEnv


class MeanPolicy(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.net = actor.net

    def forward(self, obs):
        return torch.tanh(self.net(obs)[..., :4])


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = OUT / "actor_only"
    folder.mkdir(exist_ok=True)
    actor = actor_from(OUT / "asymmetric_sac_dr/best_model.pt")
    model = torch.jit.script(MeanPolicy(actor).eval())
    model.save(str(folder / "actor.ts"))
    shutil.copyfile(policy_io.__file__, folder / "policy_io.py")
    restored = torch.jit.load(str(folder / "actor.ts"), map_location="cpu")
    env = Z1CompliantPushEnv(domain_randomization=True)
    obs, _ = env.reset(seed=91353)
    with torch.inference_mode():
        for _ in range(100):
            x = torch.from_numpy(obs).unsqueeze(0)
            reference = actor.sample(x, True)[0]
            y = restored(x)
            torch.testing.assert_close(y, reference, rtol=1e-6, atol=1e-7)
            obs, _, term, tr, _ = env.step(y[0].numpy())
            if term or tr:
                break
    print("Export verified:", folder)
