import numpy as np
import pytest
import torch

from cloudsched.agents import VARIANTS, DQNAgent, QNet
from cloudsched.baselines import all_baselines
from cloudsched.env import CloudEnv


def run(env, policy, n=100, seed=1):
    env.reset(n, seed=seed)
    done = False
    while not done:
        _, _, done = env.step(policy(env))
    return env.summary()


def test_every_task_finishes_once():
    env = CloudEnv()
    for pol in all_baselines():
        s = run(env, pol)
        assert s["tasks"] == 100
        assert len({t.id for t in env.finished}) == 100


def test_resources_return_to_zero():
    env = CloudEnv()
    run(env, all_baselines()[0])
    for h in env.hosts:
        assert h.cpu_used == 0 and abs(h.mem_used) < 1e-9 and not h.running and not h.queue


def test_capacity_never_exceeded():
    env = CloudEnv(load=0.9)
    env.reset(300, seed=3)
    done = False
    while not done:
        _, _, done = env.step(0)  # worst case: everything on one host
        h = env.hosts[0]
        assert h.cpu_used <= h.cpu_cap and h.mem_used <= h.mem_cap + 1e-9


def test_same_seed_same_workload():
    a, b = CloudEnv(), CloudEnv()
    a.reset(50, seed=7)
    b.reset(50, seed=7)
    assert [t.arrival for t in a.tasks] == [t.arrival for t in b.tasks]


def test_mask_marks_fitting_hosts():
    env = CloudEnv()
    env.reset(10, seed=0)
    m = env.action_mask()
    assert m.all()  # empty cluster: every host fits


def test_dueling_head_is_identifiable():
    net = QNet(5, 4, 16, dueling=True)
    x = torch.randn(3, 5)
    h = net.body(x)
    q = net(x)
    # mean over actions of Q equals V by construction
    assert torch.allclose(q.mean(1, keepdim=True), net.value(h), atol=1e-5)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_agent_learn_step_runs(variant):
    env = CloudEnv()
    cfg = VARIANTS[variant]
    cfg = type(cfg)(**{**cfg.__dict__, "learn_start": 32, "batch_size": 32})
    agent = DQNAgent(env.obs_dim, env.n_actions, cfg)
    obs = env.reset(80, seed=0)
    mask = env.action_mask()
    done, losses = False, []
    while not done:
        a = agent.act(obs, mask)
        if cfg.mask:
            assert mask[a]
        obs2, r, done = env.step(a)
        mask2 = env.action_mask() if not done else np.ones(env.n_actions, bool)
        loss = agent.observe(obs, a, r, obs2, done, mask2)
        if loss is not None:
            losses.append(loss)
        obs, mask = obs2, mask2
    assert losses and all(np.isfinite(losses))
