"""Soft Actor-Critic (SAC) with native Asymmetric Actor-Critic support.

- Standard SAC (Phase 2): actor_obs_dim == critic_obs_dim (both use deployable obs).
- Asymmetric SAC (Phase 3): Actor takes deployable obs (o_t), Twin-Q Critics take
  privileged state (s_t = [o_t, p_t]) including block pose, velocity, target error,
  mass, friction, and center-of-mass offset.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


@dataclass
class SACConfig:
    hidden_dims: tuple[int, int] = (256, 256)
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    buffer_size: int = 200_000
    auto_alpha: bool = True
    init_alpha: float = 0.2
    target_entropy_scale: float = 1.0


def _build_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.LayerNorm(h))
        layers.append(nn.ReLU())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class SquashedGaussianActor(nn.Module):
    """Tanh-squashed Gaussian policy operating strictly on deployable actor_obs."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: tuple[int, ...]) -> None:
        super().__init__()
        self.net = _build_mlp(obs_dim, hidden_dims, 2 * act_dim)
        self.act_dim = act_dim

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(obs)
        mean, log_std = torch.chunk(out, 2, dim=-1)
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs)
        if deterministic:
            action = torch.tanh(mean)
            log_prob = torch.zeros(obs.shape[0], 1, device=obs.device)
            return action, log_prob

        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        z = dist.rsample()
        action = torch.tanh(z)
        # Enforcing action bounds log-det Jacobian correction
        log_prob = dist.log_prob(z) - torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob


class TwinQCritic(nn.Module):
    """Twin Q-networks operating on critic_obs (privileged in Phase 3)."""

    def __init__(
        self, critic_obs_dim: int, act_dim: int, hidden_dims: tuple[int, ...]
    ) -> None:
        super().__init__()
        self.q1 = _build_mlp(critic_obs_dim + act_dim, hidden_dims, 1)
        self.q2 = _build_mlp(critic_obs_dim + act_dim, hidden_dims, 1)

    def forward(
        self, critic_obs: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([critic_obs, action], dim=-1)
        return self.q1(x), self.q2(x)


class AsymmetricReplayBuffer:
    """Off-policy replay buffer storing paired (actor_obs, critic_obs) transitions."""

    def __init__(
        self,
        capacity: int,
        actor_obs_dim: int,
        critic_obs_dim: int,
        act_dim: int,
    ) -> None:
        self.capacity = int(capacity)
        self.actor_obs = np.zeros((capacity, actor_obs_dim), dtype=np.float32)
        self.critic_obs = np.zeros((capacity, critic_obs_dim), dtype=np.float32)
        self.next_actor_obs = np.zeros((capacity, actor_obs_dim), dtype=np.float32)
        self.next_critic_obs = np.zeros((capacity, critic_obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        actor_obs: np.ndarray,
        critic_obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_actor_obs: np.ndarray,
        next_critic_obs: np.ndarray,
        done: bool,
    ) -> None:
        i = self.ptr
        self.actor_obs[i] = actor_obs
        self.critic_obs[i] = critic_obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_actor_obs[i] = next_actor_obs
        self.next_critic_obs[i] = next_critic_obs
        self.dones[i] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, device: torch.device
    ) -> dict[str, torch.Tensor]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return {
            "actor_obs": torch.as_tensor(self.actor_obs[idx], device=device),
            "critic_obs": torch.as_tensor(self.critic_obs[idx], device=device),
            "actions": torch.as_tensor(self.actions[idx], device=device),
            "rewards": torch.as_tensor(self.rewards[idx], device=device),
            "next_actor_obs": torch.as_tensor(self.next_actor_obs[idx], device=device),
            "next_critic_obs": torch.as_tensor(self.next_critic_obs[idx], device=device),
            "dones": torch.as_tensor(self.dones[idx], device=device),
        }


class SACAgent:
    """Standard or Asymmetric Soft Actor-Critic Agent."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        act_dim: int,
        config: Optional[SACConfig] = None,
        device: str = "cuda:0",
    ) -> None:
        self.cfg = config or SACConfig()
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
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=self.cfg.critic_lr
        )

        self.target_entropy = -float(act_dim) * self.cfg.target_entropy_scale
        self.log_alpha = torch.tensor(
            np.log(self.cfg.init_alpha),
            dtype=torch.float32,
            requires_grad=True,
            device=self.device,
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.cfg.alpha_lr)

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.exp().item())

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

        alpha = self.log_alpha.exp().detach()

        # 1. Critic update using privileged next_critic_obs & actor's next_actor_obs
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

        # 2. Actor update (Actor only sees actor_obs, evaluated by privileged Critic)
        new_actions, log_prob = self.actor.sample(actor_obs)
        q1_new, q2_new = self.critic(critic_obs, new_actions)
        min_q_new = torch.min(q1_new, q2_new)
        actor_loss = (alpha * log_prob - min_q_new).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()

        # 3. Entropy temperature alpha update
        alpha_loss_val = 0.0
        if self.cfg.auto_alpha:
            alpha_loss = -(
                self.log_alpha * (log_prob.detach() + self.target_entropy)
            ).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
            alpha_loss_val = float(alpha_loss.item())

        # 4. Soft target update
        with torch.no_grad():
            for p, p_targ in zip(
                self.critic.parameters(), self.critic_target.parameters()
            ):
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
