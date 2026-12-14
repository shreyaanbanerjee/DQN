"""Event-driven cloud scheduling simulator.

Each decision step places one arriving task on one of N heterogeneous hosts.
Time is in minutes, power in watts, energy reported in kWh.

Power model (standard linear model, e.g. Fan et al. 2007 / CloudSim):
    P(host) = P_sleep                                  if the host has no work
    P(host) = P_idle + (P_max - P_idle) * cpu_util     otherwise

So energy depends on the policy in two ways: how many hosts are awake
(consolidation) and which hosts run the work (heterogeneous efficiency).
The cost of packing too hard is queueing, which shows up as deadline misses.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

TASK_CPU_CHOICES = np.array([1, 2, 4, 8])
TASK_CPU_PROBS = np.array([0.4, 0.3, 0.2, 0.1])


@dataclass
class Task:
    id: int
    arrival: float
    cpu: int
    mem: float
    duration: float
    deadline: float
    start: float | None = None
    finish: float | None = None


@dataclass
class Host:
    id: int
    cpu_cap: int
    mem_cap: float
    p_idle: float
    p_max: float
    p_sleep: float = 5.0
    cpu_used: int = 0
    mem_used: float = 0.0
    running: list = field(default_factory=list)  # (end_time, Task)
    queue: deque = field(default_factory=deque)

    def busy(self) -> bool:
        return bool(self.running) or bool(self.queue)

    def power(self) -> float:
        if not self.busy():
            return self.p_sleep
        return self.p_idle + (self.p_max - self.p_idle) * self.cpu_used / self.cpu_cap

    def fits_now(self, task: Task) -> bool:
        return (
            not self.queue
            and self.cpu_used + task.cpu <= self.cpu_cap
            and self.mem_used + task.mem <= self.mem_cap
        )

    def can_ever_fit(self, task: Task) -> bool:
        return task.cpu <= self.cpu_cap and task.mem <= self.mem_cap


def make_hosts(num_hosts: int, rng: np.random.Generator) -> list[Host]:
    """Heterogeneous cluster: small and large hosts, some older and less efficient."""
    hosts = []
    for i in range(num_hosts):
        large = i % 2 == 0
        cpu_cap = 32 if large else 16
        mem_cap = 128.0 if large else 64.0
        p_idle, p_max = (100.0, 220.0) if large else (60.0, 120.0)
        age_factor = rng.uniform(0.8, 1.3)  # >1 = older, burns more power
        hosts.append(Host(i, cpu_cap, mem_cap, p_idle * age_factor, p_max * age_factor))
    return hosts


def make_workload(num_tasks: int, total_cpu: int, load: float, rng: np.random.Generator) -> list[Task]:
    """Poisson arrivals sized so offered CPU load is `load` of cluster capacity."""
    mean_cpu = float((TASK_CPU_CHOICES * TASK_CPU_PROBS).sum())
    mean_dur = 32.5  # mean of U(5, 60)
    rate = load * total_cpu / (mean_cpu * mean_dur)  # tasks per minute
    t = 0.0
    tasks = []
    for i in range(num_tasks):
        t += rng.exponential(1.0 / rate)
        cpu = int(rng.choice(TASK_CPU_CHOICES, p=TASK_CPU_PROBS))
        mem = cpu * rng.uniform(1.0, 3.0)
        dur = rng.uniform(5.0, 60.0)
        slack = rng.uniform(1.5, 4.0)
        tasks.append(Task(i, t, cpu, mem, dur, t + slack * dur))
    return tasks


class CloudEnv:
    HOST_FEATURES = 7
    TASK_FEATURES = 4

    def __init__(self, num_hosts: int = 10, load: float = 0.5, miss_penalty: float = 2.0,
                 reward: str = "v2", wait_cost: float = 0.05):
        """reward="v1": energy + miss penalty charged when a late task *finishes* (sparse, delayed).
        reward="v2": miss penalty charged the moment a queued task can no longer meet its
        deadline, plus a holding cost per queued task per mean inter-arrival gap (Little's law)."""
        assert reward in ("v1", "v2")
        self.num_hosts = num_hosts
        self.load = load
        self.miss_penalty = miss_penalty
        self.reward_mode = reward
        self.wait_cost = wait_cost
        self.obs_dim = num_hosts * self.HOST_FEATURES + self.TASK_FEATURES
        self.n_actions = num_hosts

    # ---------- episode control ----------
    def reset(self, num_tasks: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        self.hosts = make_hosts(self.num_hosts, rng)
        total_cpu = sum(h.cpu_cap for h in self.hosts)
        self.tasks = make_workload(num_tasks, total_cpu, self.load, rng)
        self.max_p = max(h.p_max for h in self.hosts)
        mean_gap = self.tasks[-1].arrival / len(self.tasks)
        # reward scale: energy of a fully loaded cluster over one mean inter-arrival gap
        self.energy_norm = sum(h.p_max for h in self.hosts) * mean_gap
        self.mean_gap = mean_gap
        self.queue_task_min = 0.0  # integral of (number of queued tasks) dt
        self.doomed: set[int] = set()
        self.now = 0.0
        self.idx = 0
        self.energy_wmin = 0.0
        self.finished: list[Task] = []
        self._new_misses = 0
        return self._obs()

    def step(self, action: int):
        task = self.tasks[self.idx]
        host = self.hosts[action]
        if not host.can_ever_fit(task):  # never happens with current sizes; guard anyway
            host = max(self.hosts, key=lambda h: h.cpu_cap)
        host.queue.append(task)
        self._try_start(host)

        e_before, q_before = self.energy_wmin, self.queue_task_min
        self._new_misses = 0
        self.idx += 1
        done = self.idx >= len(self.tasks)
        if done:
            self._advance(float("inf"))  # drain everything
        else:
            self._advance(self.tasks[self.idx].arrival)
        if self.reward_mode == "v2":
            self._mark_doomed()
        energy = self.energy_wmin - e_before
        reward = -energy / self.energy_norm - self.miss_penalty * self._new_misses
        if self.reward_mode == "v2":
            reward -= self.wait_cost * (self.queue_task_min - q_before) / self.mean_gap
        obs = None if done else self._obs()
        return obs, reward, done

    # ---------- simulation core ----------
    def _try_start(self, host: Host) -> None:
        while host.queue:
            t = host.queue[0]
            if host.cpu_used + t.cpu > host.cpu_cap or host.mem_used + t.mem > host.mem_cap:
                return  # FIFO head blocks
            host.queue.popleft()
            host.cpu_used += t.cpu
            host.mem_used += t.mem
            t.start = self.now
            host.running.append((self.now + t.duration, t))

    def _next_completion(self) -> float:
        ends = [end for h in self.hosts for end, _ in h.running]
        return min(ends) if ends else float("inf")

    def _advance(self, t_target: float) -> None:
        while True:
            t_next = self._next_completion()
            if t_next == float("inf") or t_next > t_target:
                break
            self._integrate(t_next)
            for h in self.hosts:
                done = [(e, t) for e, t in h.running if e <= t_next]
                if not done:
                    continue
                h.running = [(e, t) for e, t in h.running if e > t_next]
                for _, t in done:
                    h.cpu_used -= t.cpu
                    h.mem_used -= t.mem
                    t.finish = t_next
                    self.finished.append(t)
                    if t.finish > t.deadline and t.id not in self.doomed:
                        self._new_misses += 1
                self._try_start(h)
            if self.reward_mode == "v2":
                self._mark_doomed()
        if t_target != float("inf"):
            self._integrate(t_target)

    def _mark_doomed(self) -> None:
        """v2: a queued task that can no longer finish on time is a miss *now*."""
        for h in self.hosts:
            for t in h.queue:
                if t.id not in self.doomed and self.now + t.duration > t.deadline:
                    self.doomed.add(t.id)
                    self._new_misses += 1

    def _integrate(self, t: float) -> None:
        dt = t - self.now
        if dt > 0:
            self.energy_wmin += dt * sum(h.power() for h in self.hosts)
            self.queue_task_min += dt * sum(len(h.queue) for h in self.hosts)
            self.now = t

    # ---------- observation / helpers ----------
    def current_task(self) -> Task:
        return self.tasks[self.idx]

    def action_mask(self) -> np.ndarray:
        """Feasibility mask (paper Eq. 14): hosts that can start the task right now.
        If none can, every host is allowed (the task must queue somewhere)."""
        task = self.current_task()
        fits = np.array([h.fits_now(task) for h in self.hosts])
        return fits if fits.any() else np.ones(self.num_hosts, dtype=bool)

    def _queued_work(self, h: Host) -> float:
        return sum(t.cpu * t.duration for t in h.queue)

    def _obs(self) -> np.ndarray:
        task = self.current_task()
        feats = []
        for h in self.hosts:
            feats += [
                h.cpu_used / h.cpu_cap,
                h.mem_used / h.mem_cap,
                min(len(h.queue), 10) / 10.0,
                1.0 if h.busy() else 0.0,
                1.0 if h.fits_now(task) else 0.0,
                h.p_idle / self.max_p,
                (h.p_max - h.p_idle) / h.cpu_cap / 10.0,  # marginal watts per core
            ]
        slack = (task.deadline - task.arrival) / task.duration
        feats += [task.cpu / 8.0, task.mem / 24.0, task.duration / 60.0, slack / 4.0]
        return np.asarray(feats, dtype=np.float32)

    def summary(self) -> dict:
        n = len(self.finished)
        resp = [t.finish - t.arrival for t in self.finished]
        wait = [t.start - t.arrival for t in self.finished]
        misses = sum(t.finish > t.deadline for t in self.finished)
        return {
            "tasks": n,
            "energy_kwh": self.energy_wmin / 60.0 / 1000.0,
            "deadline_miss_rate": misses / n,
            "mean_response_min": float(np.mean(resp)),
            "mean_wait_min": float(np.mean(wait)),
            "makespan_min": self.now,
        }
