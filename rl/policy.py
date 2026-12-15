"""Shared ultra-smooth actor-critic policy, EMA slew-rate action filter & 36-D obs builder."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
try:
    import torch
    import torch.nn as nn
except ImportError:  # Allow numpy-only MuJoCo parity checks in minimal venvs
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from cad.parameters import (
    ARM_JOINTS,
    FINGER_LIMIT_MAX_DEG,
    FINGER_LIMIT_MIN_DEG,
    HOME_ARM_DEG,
    HOME_GRIP_DEG,
)
from control.kinematics import RK6Kinematics

OBS_DIM = 36
ACT_DIM = 7
CONTROL_HZ = 30.0
DT_CTRL = 1.0 / CONTROL_HZ
DEFAULT_EMA_ALPHA = 0.30
DEFAULT_TCP_Z_FLOOR_M = 0.015
DEFAULT_GRIP_MAX_DEG = 20.5
DEFAULT_GRIP_MAX_RAD = math.radians(DEFAULT_GRIP_MAX_DEG)

# Smooth angular velocity caps (rad/s) for J1..J6 + J7 gripper
MAX_RATE_RAD = np.array([1.5, 1.3, 1.4, 2.0, 1.8, 2.2, 1.2], dtype=np.float32)

Q_MIN_RAD = np.array(
    [math.radians(j["limit_deg"][0]) for j in ARM_JOINTS] + [math.radians(FINGER_LIMIT_MIN_DEG)],
    dtype=np.float32,
)
Q_MAX_RAD = np.array(
    [math.radians(j["limit_deg"][1]) for j in ARM_JOINTS] + [math.radians(FINGER_LIMIT_MAX_DEG)],
    dtype=np.float32,
)
Q_HOME_RAD = np.array(
    [math.radians(v) for v in HOME_ARM_DEG] + [math.radians(HOME_GRIP_DEG)],
    dtype=np.float32,
)


def build_observation(
    q_rad: np.ndarray,
    qdot_rad: np.ndarray,
    prev_action: np.ndarray,
    tcp_pos: np.ndarray,
    tcp_rot: np.ndarray,
    obj_pos: np.ndarray,
    goal_pos: np.ndarray,
    task_flag: float,
) -> np.ndarray:
    """Build exact 36-D normalized state vector shared across MuJoCo, Colab & Isaac Sim 6.2."""
    q = np.asarray(q_rad, dtype=np.float32).reshape(7)
    qd = np.asarray(qdot_rad, dtype=np.float32).reshape(7)
    pa = np.asarray(prev_action, dtype=np.float32).reshape(7)
    tcp_p = np.asarray(tcp_pos, dtype=np.float32).reshape(3)
    palm_z_world = np.asarray(tcp_rot, dtype=np.float32).reshape(3, 3)[:, 2]
    tcp_down_err = palm_z_world - np.array([0.0, 0.0, -1.0], dtype=np.float32)

    obj_p = np.asarray(obj_pos, dtype=np.float32).reshape(3)
    goal_p = np.asarray(goal_pos, dtype=np.float32).reshape(3)

    q_norm = 2.0 * (q - Q_MIN_RAD) / (Q_MAX_RAD - Q_MIN_RAD + 1e-6) - 1.0
    qdot_norm = np.clip(qd / MAX_RATE_RAD, -2.0, 2.0)

    rel_obj_to_tcp = np.clip(obj_p - tcp_p, -0.45, 0.45)
    if task_flag > 0.5:
        rel_goal_to_obj = np.clip(goal_p - obj_p, -0.45, 0.45)
        obj_height_rel = np.clip(np.array([(obj_p[2] - 0.016) / 0.10], dtype=np.float32), -0.5, 2.5)
        dist = float(np.linalg.norm(rel_obj_to_tcp))
        grasped = 1.0 if (
            (dist < 0.032 and float(q[6]) > math.radians(14.5) and float(pa[6]) > 0.15 and abs(float(qd[6])) < 0.18)
            or (float(obj_p[2]) > 0.026 and dist < 0.048)
        ) else 0.0
    else:
        rel_goal_to_obj = np.zeros(3, dtype=np.float32)
        obj_height_rel = np.zeros(1, dtype=np.float32)
        grasped = 0.0

    obs = np.concatenate(
        [
            q_norm,
            qdot_norm,
            pa,
            tcp_p,
            tcp_down_err,
            rel_obj_to_tcp,
            rel_goal_to_obj,
            obj_height_rel,
            np.array([grasped, float(task_flag)], dtype=np.float32),
        ]
    ).astype(np.float32)
    return obs


class SmoothActionFilter:
    """EMA low-pass + velocity-integrated joint target filter yielding C1-smooth trajectories."""

    def __init__(
        self,
        alpha: float = DEFAULT_EMA_ALPHA,
        dt: float = DT_CTRL,
        z_floor_m: float | None = DEFAULT_TCP_Z_FLOOR_M,
        max_grip_rad: float | None = DEFAULT_GRIP_MAX_RAD,
    ) -> None:
        self.alpha = float(alpha)
        self.dt = float(dt)
        self.z_floor_m = None if z_floor_m is None else float(z_floor_m)
        self._q_max_eff = Q_MAX_RAD.copy()
        if max_grip_rad is not None:
            self._q_max_eff[6] = min(float(Q_MAX_RAD[6]), float(max_grip_rad))
        self._kin = RK6Kinematics() if self.z_floor_m is not None else None
        self.a_filt = np.zeros(ACT_DIM, dtype=np.float32)
        self.a_prev = np.zeros(ACT_DIM, dtype=np.float32)
        self.a_prev2 = np.zeros(ACT_DIM, dtype=np.float32)
        self.q_target_rad = Q_HOME_RAD.copy()

    def reset(self, q_init_rad: np.ndarray | None = None) -> None:
        self.a_filt.fill(0.0)
        self.a_prev.fill(0.0)
        self.a_prev2.fill(0.0)
        base = Q_HOME_RAD if q_init_rad is None else np.asarray(q_init_rad, dtype=np.float32).reshape(ACT_DIM)
        self.q_target_rad = np.clip(base.copy(), Q_MIN_RAD, self._q_max_eff)

    def step(self, raw_action: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Filter raw [-1, 1] rate command and return (q_target_rad, rate_sq, jerk_sq)."""
        a_clip = np.clip(np.asarray(raw_action, dtype=np.float32).reshape(ACT_DIM), -1.0, 1.0)
        self.a_prev2 = self.a_prev.copy()
        self.a_prev = self.a_filt.copy()
        self.a_filt = self.alpha * a_clip + (1.0 - self.alpha) * self.a_filt
        q_prev = self.q_target_rad.copy()
        q_cand = np.clip(q_prev + self.dt * MAX_RATE_RAD * self.a_filt, Q_MIN_RAD, self._q_max_eff)

        if self.z_floor_m is not None and self._kin is not None:
            z_cand = float(self._kin.forward_kinematics(q_cand[:6])["tcp_pos"][2])
            if z_cand < self.z_floor_m:
                pitch_idx = [1, 2, 4]
                q_hold = q_cand.copy()
                q_hold[pitch_idx] = q_prev[pitch_idx]
                if float(self._kin.forward_kinematics(q_hold[:6])["tcp_pos"][2]) >= self.z_floor_m:
                    lo, hi = 0.0, 1.0
                    dq_p = q_cand[pitch_idx] - q_prev[pitch_idx]
                    for _ in range(5):
                        mid = 0.5 * (lo + hi)
                        q_try = q_cand.copy()
                        q_try[pitch_idx] = q_prev[pitch_idx] + mid * dq_p
                        if float(self._kin.forward_kinematics(q_try[:6])["tcp_pos"][2]) >= self.z_floor_m:
                            lo = mid
                        else:
                            hi = mid
                    q_cand[pitch_idx] = q_prev[pitch_idx] + lo * dq_p
                    self.a_filt[pitch_idx] *= 0.4
                else:
                    z_prev = float(self._kin.forward_kinematics(q_prev[:6])["tcp_pos"][2])
                    if z_prev >= self.z_floor_m:
                        lo, hi = 0.0, 1.0
                        dq_a = q_cand[:6] - q_prev[:6]
                        for _ in range(5):
                            mid = 0.5 * (lo + hi)
                            if float(self._kin.forward_kinematics(q_prev[:6] + mid * dq_a)["tcp_pos"][2]) >= self.z_floor_m:
                                lo = mid
                            else:
                                hi = mid
                        q_cand[:6] = q_prev[:6] + lo * dq_a
                        self.a_filt[:6] *= 0.4
                    elif z_cand < z_prev:
                        q_cand[:6] = q_prev[:6]
                        self.a_filt[:6] *= 0.3

        self.q_target_rad = q_cand
        rate_sq = float(np.sum((self.a_filt - self.a_prev) ** 2))
        jerk_sq = float(np.sum((self.a_filt - 2.0 * self.a_prev + self.a_prev2) ** 2))
        return self.q_target_rad.copy(), rate_sq, jerk_sq


class ObsNormalizer:
    """NumPy-backed Welford running mean/std normalizer (serializable as plain arrays)."""

    def __init__(self, dim: int = OBS_DIM, clip: float = 8.0) -> None:
        self.mean = np.zeros(dim, dtype=np.float32)
        self.var = np.ones(dim, dtype=np.float32)
        self.count = 1e-4
        self.clip = float(clip)

    def update(self, batch: np.ndarray) -> None:
        x = np.asarray(batch, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        n = x.shape[0]
        if n == 0:
            return
        b_mean = x.mean(axis=0)
        b_var = x.var(axis=0)
        delta = b_mean - self.mean
        tot = self.count + n
        new_mean = self.mean + delta * (n / tot)
        m_a = self.var * self.count
        m_b = b_var * n
        m2 = m_a + m_b + (delta**2) * (self.count * n / tot)
        self.mean = new_mean.astype(np.float32)
        self.var = np.maximum(m2 / tot, 1e-5).astype(np.float32)
        self.count = float(tot)

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        z = (np.asarray(obs, dtype=np.float32) - self.mean) / np.sqrt(self.var + 1e-6)
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": float(self.count),
            "clip": float(self.clip),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float32)
        self.var = np.asarray(state["var"], dtype=np.float32)
        self.count = float(state.get("count", 1.0))
        self.clip = float(state.get("clip", 8.0))


def _ortho_linear(in_f: int, out_f: int, gain: float = math.sqrt(2.0)):
    layer = nn.Linear(in_f, out_f)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


_NnBase = nn.Module if nn is not None else object


class RK6SmoothActorCritic(_NnBase):
    """Orthogonal-initialized LayerNorm + SiLU Actor-Critic for RK6-3F smooth control."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM) -> None:
        if nn is None or torch is None:
            raise ImportError("PyTorch is required to instantiate RK6SmoothActorCritic")
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        self.actor_net = nn.Sequential(
            _ortho_linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            _ortho_linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            _ortho_linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            _ortho_linear(128, act_dim, gain=0.05),
            nn.Tanh(),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.0))

        self.critic_net = nn.Sequential(
            _ortho_linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            _ortho_linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            _ortho_linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            _ortho_linear(128, 1, gain=1.0),
        )

    def forward_actor(self, obs: Any) -> Any:
        return self.actor_net(obs)

    def forward_critic(self, obs: Any) -> Any:
        return self.critic_net(obs).squeeze(-1)

    def act(
        self, obs: Any, deterministic: bool = True
    ) -> tuple[Any, Any, Any]:
        with torch.no_grad():
            mean = self.actor_net(obs)
            val = self.forward_critic(obs)
            if deterministic:
                logp = torch.zeros(obs.shape[0], device=obs.device, dtype=obs.dtype)
                return mean, logp, val
            std = torch.exp(torch.clamp(self.log_std, -4.0, 0.5))
            dist = torch.distributions.Normal(mean, std)
            action = torch.clamp(dist.sample(), -1.0, 1.0)
            logp = dist.log_prob(action).sum(dim=-1)
            return action, logp, val

    def evaluate_actions(
        self, obs: Any, actions: Any
    ) -> tuple[Any, Any, Any]:
        mean = self.actor_net(obs)
        std = torch.exp(torch.clamp(self.log_std, -4.0, 0.5))
        dist = torch.distributions.Normal(mean, std)
        logp = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        val = self.forward_critic(obs)
        return logp, entropy, val


def save_checkpoint(
    path: Path | str,
    model: RK6SmoothActorCritic,
    normalizer: ObsNormalizer,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save plain-tensor checkpoint (zero custom class pickle dependencies)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    norm_state = {
        k: (v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in normalizer.state_dict().items()
    }
    payload = {
        "obs_dim": int(model.obs_dim),
        "act_dim": int(model.act_dim),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "normalizer": norm_state,
        "meta": meta or {},
    }
    torch.save(payload, str(out))
    return out


def load_policy(
    path: Path | str, device: str = "cpu"
) -> tuple[RK6SmoothActorCritic, ObsNormalizer, dict[str, Any]]:
    """Load RK6SmoothActorCritic + ObsNormalizer from disk in eval mode."""
    payload = torch.load(str(path), map_location=device, weights_only=False)
    model = RK6SmoothActorCritic(
        obs_dim=int(payload.get("obs_dim", OBS_DIM)),
        act_dim=int(payload.get("act_dim", ACT_DIM)),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    norm = ObsNormalizer(dim=model.obs_dim)
    norm.load_state_dict(payload["normalizer"])
    return model, norm, dict(payload.get("meta", {}))
