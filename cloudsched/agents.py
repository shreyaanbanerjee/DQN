"""DQN family in PyTorch, written from scratch.

One agent class, four switches, so each improvement can be ablated on its own:
    target_net  separate target network (Mnih et al. 2015)
    double      Double DQN target (van Hasselt et al. 2016)
    dueling     dueling value/advantage head (Wang et al. 2016)
    mask        feasibility action masking (paper Eq. 14) in acting AND in the target
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DQNConfig:
    target_net: bool = True
    double: bool = False
    dueling: bool = False
    mask: bool = False
    hidden: int = 128
    lr: float = 5e-4
    gamma: float = 0.95
    batch_size: int = 64
    buffer_size: int = 50_000
    learn_start: int = 1_000
    target_update: int = 500  # hard update period, in learning steps
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 40_000
    grad_clip: float = 10.0


VARIANTS = {
    # the published scheduler has no separate target network (it soft-blends the online net into itself)
    "dqn_no_target": DQNConfig(target_net=False),
    "dqn": DQNConfig(),
    "ddqn": DQNConfig(double=True),
    "dueling_ddqn": DQNConfig(double=True, dueling=True),
    "dueling_ddqn_mask": DQNConfig(double=True, dueling=True, mask=True),
}


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int, dueling: bool):
        super().__init__()
        self.dueling = dueling
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        if dueling:
            self.value = nn.Linear(hidden, 1)
            self.adv = nn.Linear(hidden, n_actions)
        else:
            self.head = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        if not self.dueling:
            return self.head(h)
        a = self.adv(h)
        # Q = V + (A - mean A): the mean-subtraction makes V/A identifiable
        return self.value(h) + a - a.mean(dim=1, keepdim=True)


class ReplayBuffer:
    def __init__(self, size: int, obs_dim: int, n_actions: int):
        self.size, self.ptr, self.full = size, 0, False
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.act = np.zeros(size, np.int64)
        self.rew = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)
        self.next_mask = np.ones((size, n_actions), bool)

    def add(self, o, a, r, o2, d, m2):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.done[i] = o, a, r, d
        if o2 is not None:
            self.next_obs[i] = o2
            self.next_mask[i] = m2
        self.ptr = (i + 1) % self.size
        self.full = self.full or self.ptr == 0

    def __len__(self):
        return self.size if self.full else self.ptr

    def sample(self, n: int, rng: np.random.Generator):
        idx = rng.integers(len(self), size=n)
        return (self.obs[idx], self.act[idx], self.rew[idx],
                self.next_obs[idx], self.done[idx], self.next_mask[idx])


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: DQNConfig, seed: int = 0):
        torch.manual_seed(seed)
        self.cfg, self.n_actions = cfg, n_actions
        self.rng = np.random.default_rng(seed)
        self.q = QNet(obs_dim, n_actions, cfg.hidden, cfg.dueling)
        self.q_target = copy.deepcopy(self.q) if cfg.target_net else self.q
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, obs_dim, n_actions)
        self.env_steps = 0
        self.learn_steps = 0

    # ---- acting ----
    def epsilon(self) -> float:
        frac = min(1.0, self.env_steps / self.cfg.eps_decay_steps)
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def act(self, obs: np.ndarray, mask: np.ndarray, greedy: bool = False) -> int:
        valid = mask if self.cfg.mask else np.ones(self.n_actions, bool)
        if not greedy and self.rng.random() < self.epsilon():
            return int(self.rng.choice(np.flatnonzero(valid)))
        with torch.no_grad():
            q = self.q(torch.as_tensor(obs).unsqueeze(0))[0].numpy()
        q[~valid] = -np.inf
        return int(q.argmax())

    # ---- learning ----
    def observe(self, o, a, r, o2, done, next_mask) -> float | None:
        self.buffer.add(o, a, r, o2, float(done), next_mask)
        self.env_steps += 1
        if len(self.buffer) < self.cfg.learn_start:
            return None
        return self._learn()

    def _learn(self) -> float:
        cfg = self.cfg
        o, a, r, o2, d, m2 = self.buffer.sample(cfg.batch_size, self.rng)
        o, o2 = torch.as_tensor(o), torch.as_tensor(o2)
        a, r, d = torch.as_tensor(a), torch.as_tensor(r), torch.as_tensor(d)
        m2 = torch.as_tensor(m2) if cfg.mask else torch.ones_like(torch.as_tensor(m2))

        q_sa = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next_target = self.q_target(o2).masked_fill(~m2, -1e9)
            if cfg.double:
                # online net selects, target net evaluates
                a_star = self.q(o2).masked_fill(~m2, -1e9).argmax(1, keepdim=True)
                q_next = q_next_target.gather(1, a_star).squeeze(1)
            else:
                q_next = q_next_target.max(1).values
            target = r + cfg.gamma * (1.0 - d) * q_next

        loss = F.smooth_l1_loss(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), cfg.grad_clip)
        self.opt.step()

        self.learn_steps += 1
        if cfg.target_net and self.learn_steps % cfg.target_update == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    def save(self, path: str) -> None:
        torch.save({"state_dict": self.q.state_dict(), "cfg": self.cfg.__dict__}, path)

    @classmethod
    def load(cls, path: str, obs_dim: int, n_actions: int) -> "DQNAgent":
        ckpt = torch.load(path, weights_only=False)
        agent = cls(obs_dim, n_actions, DQNConfig(**ckpt["cfg"]))
        agent.q.load_state_dict(ckpt["state_dict"])
        return agent
