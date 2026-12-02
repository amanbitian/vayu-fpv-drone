"""PPO (+ optional behaviour-cloning warm start) for the gate-racing quad. CPU torch, tiny MLP."""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .dynamics import HOVER_STICK, SPEC
from .env import ACT_DIM, OBS_DIM, VecEnv
from .policy import NumpyPolicy, from_torch


@dataclass
class TrainConfig:
    total_steps: int = 6_000_000
    num_envs: int = 256
    rollout: int = 64
    hidden: int = 128
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad: float = 0.5
    reward_scale: float = 0.2
    init_log_std: float = -1.0
    difficulty_start: float = 0.0
    difficulty_ramp: float = 0.5       # fraction of training over which difficulty goes start -> 1
    n_gates: int = 6
    wind_sigma: float = 0.0
    wind_base: float = 0.0
    obstacles: int = 0
    seed: int = 0
    bc_epochs: int = 0
    threads: int = 8
    eval_every: int = 25
    extra: dict = field(default_factory=dict)


def _nets(hidden: int):
    import torch.nn as nn
    actor = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                          nn.Linear(hidden, ACT_DIM))
    critic = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                           nn.Linear(hidden, 1))
    return actor, critic


def evaluate(policy: Callable[[np.ndarray], np.ndarray], n: int = 64, seed: int = 12345, difficulty: float = 1.0,
             n_gates: int = 6, wind_sigma: float = 0.0, wind_base: float = 0.0, obstacles: int = 0) -> dict:
    """Run n deterministic episodes on fixed-seed tracks (no auto-reset)."""
    env = VecEnv(n, seed=seed, n_gates=n_gates, difficulty=difficulty, wind_sigma=wind_sigma,
                 wind_base=wind_base, obstacles=obstacles, auto_reset=False, ground_start=0.5)
    done_all = np.zeros(n, bool)
    gates = np.zeros(n); crashed = np.zeros(n, bool); complete = np.zeros(n, bool); tfin = np.zeros(n)
    speeds = []
    o = env.obs()
    for _ in range(env.max_steps):
        o, r, d, info = env.step(policy(o))
        new = d & ~done_all
        gates[new] = info["gates"][new]; crashed[new] = info["crashed"][new]
        complete[new] = info["complete"][new]; tfin[new] = info["t"][new]
        speeds.append(np.linalg.norm(env.S.v[~done_all], axis=1).mean() if (~done_all).any() else 0)
        done_all |= d
        if done_all.all():
            break
    gates[~done_all] = env.ep_gates[~done_all]
    tfin[~done_all] = env.t[~done_all]
    dt = SPEC["dt"]
    return {"episodes": n, "success_rate": float(complete.mean()), "mean_gates": float(gates.mean()),
            "gates_total": n_gates, "crash_rate": float(crashed.mean()),
            "mean_speed_mps": float(np.mean(speeds)) if speeds else 0.0,
            "mean_course_time_s": float(tfin[complete].mean() * dt) if complete.any() else None,
            "difficulty": difficulty}


def behaviour_clone(actor, X: np.ndarray, Y: np.ndarray, epochs: int, log, lr: float = 1e-3, seed: int = 0) -> dict:
    import torch
    g = torch.Generator().manual_seed(seed)
    Xt, Yt = torch.from_numpy(X.astype(np.float32)), torch.from_numpy(Y.astype(np.float32))
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    n = len(Xt)
    first = last = None
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n, 512):
            b = perm[i:i + 512]
            loss = ((torch.clamp(actor(Xt[b]), -1, 1) - Yt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(b)
        last = tot / n
        first = first if first is not None else last
        if ep % max(1, epochs // 5) == 0 or ep == epochs - 1:
            log(f"BC epoch {ep + 1}/{epochs}  mse {last:.4f}")
    return {"samples": int(n), "epochs": epochs, "mse_first": first, "mse_last": last}


def train(cfg: TrainConfig, out_dir: Path, log: Callable[[str], None] = print,
          progress: Callable[[float, str], None] | None = None,
          bc_data: tuple[np.ndarray, np.ndarray] | None = None,
          should_stop: Callable[[], bool] = lambda: False) -> dict:
    import torch
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    actor, critic = _nets(cfg.hidden)
    log_std = torch.nn.Parameter(torch.full((ACT_DIM,), cfg.init_log_std))
    # start the throttle output near hover so the first rollouts do not just fall out of the sky
    with torch.no_grad():
        actor[-1].weight.mul_(0.1); actor[-1].bias.zero_(); actor[-1].bias[3] = HOVER_STICK

    result: dict = {"config": {k: v for k, v in cfg.__dict__.items()}}
    if bc_data is not None and cfg.bc_epochs > 0 and len(bc_data[0]) > 0:
        result["bc"] = behaviour_clone(actor, bc_data[0], bc_data[1], cfg.bc_epochs, log, seed=cfg.seed)
        with torch.no_grad():
            log_std.fill_(min(cfg.init_log_std, -1.2))

    params = list(actor.parameters()) + list(critic.parameters()) + [log_std]
    opt = torch.optim.Adam(params, lr=cfg.lr, eps=1e-5)
    env = VecEnv(cfg.num_envs, seed=cfg.seed, n_gates=cfg.n_gates, difficulty=cfg.difficulty_start,
                 wind_sigma=cfg.wind_sigma, wind_base=cfg.wind_base, obstacles=cfg.obstacles)
    N, T = cfg.num_envs, cfg.rollout
    iters = max(1, cfg.total_steps // (N * T))
    obs_b = np.zeros((T, N, OBS_DIM), np.float32); act_b = np.zeros((T, N, ACT_DIM), np.float32)
    logp_b = np.zeros((T, N), np.float32); val_b = np.zeros((T + 1, N), np.float32)
    rew_b = np.zeros((T, N), np.float32); done_b = np.zeros((T, N), np.float32)
    o = env.obs().astype(np.float32)
    rows, t0, best = [], time.time(), (-1.0, -1.0)
    csv_f = open(out_dir / "progress.csv", "w", newline="", encoding="utf-8")
    cw = csv.writer(csv_f)
    cw.writerow(["iter", "steps", "difficulty", "ep_return", "gates", "success", "crash", "sps", "eval_success", "eval_gates"])
    ev = {"success_rate": float("nan"), "mean_gates": float("nan")}
    steps = 0

    for it in range(iters):
        if should_stop():
            break
        frac = it / iters
        env.difficulty = float(np.clip(cfg.difficulty_start + (1 - cfg.difficulty_start) *
                                       (frac / max(cfg.difficulty_ramp, 1e-6)), 0, 1))
        for g in opt.param_groups:
            g["lr"] = cfg.lr * (1.0 - 0.9 * frac)
        fin_gates, fin_ok, fin_crash, fin_ret = [], [], [], []
        std = torch.exp(log_std)
        for t in range(T):
            with torch.no_grad():
                ot = torch.from_numpy(o)
                mean = actor(ot)
                dist = torch.distributions.Normal(mean, std)
                a = dist.sample()
                logp = dist.log_prob(a).sum(-1)
                val_b[t] = critic(ot).squeeze(-1).numpy()
            an = a.numpy()
            obs_b[t], act_b[t], logp_b[t] = o, an, logp.numpy()
            o2, r, d, info = env.step(an)
            rew_b[t] = r * cfg.reward_scale; done_b[t] = d
            if d.any():
                fin_gates += list(info["gates"][d]); fin_ok += list(info["complete"][d])
                fin_crash += list(info["crashed"][d]); fin_ret += list(info["ret"][d])
            o = o2.astype(np.float32)
        with torch.no_grad():
            val_b[T] = critic(torch.from_numpy(o)).squeeze(-1).numpy()
        adv = np.zeros((T, N), np.float32); last = 0.0
        for t in reversed(range(T)):
            nonterm = 1.0 - done_b[t]
            delta = rew_b[t] + cfg.gamma * val_b[t + 1] * nonterm - val_b[t]
            last = delta + cfg.gamma * cfg.lam * nonterm * last
            adv[t] = last
        ret = adv + val_b[:T]

        B = T * N
        X = torch.from_numpy(obs_b.reshape(B, -1)); A = torch.from_numpy(act_b.reshape(B, -1))
        LP = torch.from_numpy(logp_b.reshape(B)); ADV = torch.from_numpy(adv.reshape(B)); RET = torch.from_numpy(ret.reshape(B))
        for _ in range(cfg.epochs):
            perm = torch.randperm(B)
            for mb in perm.chunk(cfg.minibatches):
                mean = actor(X[mb]); std = torch.exp(log_std)
                dist = torch.distributions.Normal(mean, std)
                newlp = dist.log_prob(A[mb]).sum(-1)
                ratio = torch.exp(newlp - LP[mb])
                a_mb = (ADV[mb] - ADV[mb].mean()) / (ADV[mb].std() + 1e-8)
                pl = -torch.min(ratio * a_mb, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a_mb).mean()
                vl = 0.5 * ((critic(X[mb]).squeeze(-1) - RET[mb]) ** 2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pl + cfg.vf_coef * vl - cfg.ent_coef * ent
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad)
                opt.step()
            with torch.no_grad():
                log_std.clamp_(-3.0, 0.5)

        steps = (it + 1) * N * T
        sps = steps / max(time.time() - t0, 1e-6)
        if (it + 1) % cfg.eval_every == 0 or it == iters - 1:
            ev = evaluate(from_torch(actor), n=48, seed=999, difficulty=1.0, n_gates=cfg.n_gates,
                          wind_sigma=cfg.wind_sigma, wind_base=cfg.wind_base, obstacles=cfg.obstacles)
            score = (ev["success_rate"], ev["mean_gates"])
            if score > best:
                best = score
                pol = from_torch(actor); pol.meta = {"iter": it + 1, "steps": steps, "eval": ev}
                pol.save(out_dir / "policy_best.json")
        m = lambda x: float(np.mean(x)) if len(x) else float("nan")
        cw.writerow([it + 1, steps, round(env.difficulty, 3), round(m(fin_ret), 3), round(m(fin_gates), 3),
                     round(m(fin_ok), 3), round(m(fin_crash), 3), int(sps), round(ev["success_rate"], 3),
                     round(ev["mean_gates"], 3)])
        csv_f.flush()
        if (it + 1) % 5 == 0 or it == iters - 1:
            msg = (f"iter {it + 1}/{iters} steps {steps:,} diff {env.difficulty:.2f} return {m(fin_ret):.1f} "
                   f"gates {m(fin_gates):.2f}/{cfg.n_gates} success {m(fin_ok) * 100:.0f}% crash {m(fin_crash) * 100:.0f}% "
                   f"| eval success {ev['success_rate'] * 100:.0f}% gates {ev['mean_gates']:.2f} | {sps / 1000:.0f}k steps/s")
            log(msg)
            if progress:
                progress((it + 1) / iters, msg)
    csv_f.close()

    final = from_torch(actor)
    ev = evaluate(final, n=100, seed=4242, difficulty=1.0, n_gates=cfg.n_gates, wind_sigma=cfg.wind_sigma,
                  wind_base=cfg.wind_base, obstacles=cfg.obstacles)
    final.meta = {"steps": steps if iters else 0, "eval": ev, "config": result["config"]}
    final.save(out_dir / "policy.json")
    base = evaluate(lambda x: np.tile(np.array([0, 0, 0, HOVER_STICK]), (len(x), 1)), n=100, seed=4242,
                    n_gates=cfg.n_gates, wind_sigma=cfg.wind_sigma, wind_base=cfg.wind_base, obstacles=cfg.obstacles)
    result.update(eval=ev, baseline_hover=base, train_seconds=round(time.time() - t0, 1),
                  env_steps=int(steps if iters else 0))
    return result
