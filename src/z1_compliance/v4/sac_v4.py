"""V4 SAC Agent with configurable alpha_min floor to prevent entropy collapse."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from z1_compliance.rl.sac import (
    AsymmetricReplayBuffer,
    SquashedGaussianActor,
    TwinQCritic,
)


@dataclass
class SACV4Config:
    hidden_dims: tuple[int, int] = (256, 256)
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    buffer_size: int = 300_000
    auto_alpha: bool = True
    init_alpha: float = 0.2
    alpha_min: float = 0.01
    target_entropy_scale: float = 0.75


class SACV4Agent:
    """Standard or Asymmetric SAC with entropy floor & larger networks for GPU training."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        act_dim: int,
        config: Optional[SACV4Config] = None,
        device: str = "cuda:0",
    ) -> None:
        self.cfg = config or SACV4Config()
        self.actor_obs_dim = int(actor_obs_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.act_dim = int(act_dim)
        self.device = torch.device(
            device if torch.cuda.is_available() and device.startswith("cuda") else "cpu"
        )

        self.actor = SquashedGaussianActor(
            actor_obs_dim, act_dim, self.cfg.hidden_dims
        ).to(self.device)
        self.critic = TwinQCritic(
            critic_obs_dim, act_dim, self.cfg.hidden_dims
        ).to(self.device)
        self.critic_target = TwinQCritic(
            critic_obs_dim, act_dim, self.cfg.hidden_dims
        ).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.critic_lr)

        self.target_entropy = -float(act_dim) * self.cfg.target_entropy_scale
        self.log_alpha_min = float(np.log(max(self.cfg.alpha_min, 1e-6)))
        self.log_alpha = torch.tensor(
            np.log(self.cfg.init_alpha),
            dtype=torch.float32,
            requires_grad=True,
            device=self.device,
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.cfg.alpha_lr)

    @property
    def alpha(self) -> float:
        return float(max(self.cfg.alpha_min, self.log_alpha.exp().item()))

    @torch.no_grad()
    def select_action(self, actor_obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(actor_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, _ = self.actor.sample(obs_t, deterministic=deterministic)
        return action.squeeze(0).cpu().numpy()

    def update(self, buffer: AsymmetricReplayBuffer) -> dict[str, float]:
        batch = buffer.sample(self.cfg.batch_size, self.device)
        actor_obs = batch["actor_obs"]
        critic_obs = batch["critic_obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_actor_obs = batch["next_actor_obs"]
        next_critic_obs = batch["next_critic_obs"]
        dones = batch["dones"]

        alpha = torch.clamp(self.log_alpha.exp(), min=self.cfg.alpha_min).detach()

        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(next_actor_obs)
            q1_next, q2_next = self.critic_target(next_critic_obs, next_actions)
            min_q_next = torch.min(q1_next, q2_next) - alpha * next_log_prob
            target_q = rewards + (1.0 - dones) * self.cfg.gamma * min_q_next

        q1, q2 = self.critic(critic_obs, actions)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_opt.step()

        new_actions, log_prob = self.actor.sample(actor_obs)
        q1_new, q2_new = self.critic(critic_obs, new_actions)
        actor_loss = (alpha * log_prob - torch.min(q1_new, q2_new)).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()

        alpha_loss_val = 0.0
        if self.cfg.auto_alpha:
            alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
            with torch.no_grad():
                self.log_alpha.clamp_(min=self.log_alpha_min)
            alpha_loss_val = float(alpha_loss.item())

        with torch.no_grad():
            for p, p_targ in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_targ.data.mul_(1.0 - self.cfg.tau).add_(self.cfg.tau * p.data)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha_loss": alpha_loss_val,
            "alpha": self.alpha,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "actor_obs_dim": self.actor_obs_dim,
                "critic_obs_dim": self.critic_obs_dim,
                "act_dim": self.act_dim,
                "hidden_dims": self.cfg.hidden_dims,
                "version": "v4",
            },
            p,
        )

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        with torch.no_grad():
            self.log_alpha.copy_(ckpt["log_alpha"].to(self.device))
