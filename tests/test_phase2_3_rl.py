"""Phase 2 & 3 tests: Gymnasium env, Asymmetric SAC agent, replay buffer, and checkpointing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from z1_compliance.envs import Z1CompliantPushEnv
from z1_compliance.rl import AsymmetricReplayBuffer, SACAgent, SACConfig


def test_gym_env_actor_and_privileged_critic_obs() -> None:
    env = Z1CompliantPushEnv(domain_randomization=True, max_steps=30)
    obs, info = env.reset(seed=123)
    assert obs.shape == (env.actor_obs_dim,)
    assert info["critic_obs"].shape == (env.critic_obs_dim,)
    assert env.critic_obs_dim == env.actor_obs_dim + env.privileged_dim
    assert not np.any(np.isnan(obs))
    assert not np.any(np.isnan(info["critic_obs"]))

    for _ in range(10):
        act = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(act)
        assert np.isfinite(reward)
        assert not np.any(np.isnan(obs))
        if terminated or truncated:
            break


def test_asymmetric_sac_update_and_checkpoint(tmp_path: Path) -> None:
    actor_dim, critic_dim, act_dim = 29, 36, 6
    cfg = SACConfig(hidden_dims=(64, 64), batch_size=16, buffer_size=200)
    agent = SACAgent(actor_dim, critic_dim, act_dim, config=cfg, device="cpu")
    buf = AsymmetricReplayBuffer(200, actor_dim, critic_dim, act_dim)

    rng = np.random.default_rng(0)
    for _ in range(40):
        o = rng.standard_normal(actor_dim).astype(np.float32)
        c = rng.standard_normal(critic_dim).astype(np.float32)
        a = rng.uniform(-1, 1, size=act_dim).astype(np.float32)
        no = rng.standard_normal(actor_dim).astype(np.float32)
        nc = rng.standard_normal(critic_dim).astype(np.float32)
        buf.add(o, c, a, 1.0, no, nc, False)

    losses = agent.update(buf)
    assert np.isfinite(losses["critic_loss"])
    assert np.isfinite(losses["actor_loss"])

    ckpt = tmp_path / "test_sac.pt"
    agent.save(ckpt)
    agent2 = SACAgent(actor_dim, critic_dim, act_dim, config=cfg, device="cpu")
    agent2.load(ckpt)

    test_o = rng.standard_normal(actor_dim).astype(np.float32)
    np.testing.assert_allclose(
        agent.select_action(test_o, deterministic=True),
        agent2.select_action(test_o, deterministic=True),
        atol=1e-6,
    )
