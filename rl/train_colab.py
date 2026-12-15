"""Unified Two-Stage Smooth Training (Minimum-Jerk BC Warm-Start + PPO) for Colab & Local."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from control.kinematics import RK6Kinematics
from rl.kinematic_env import (
    RK6KinematicEnv,
    generate_teacher_dataset,
    markov_pick_place_action,
    markov_reach_action,
)
from rl.policy import (
    ACT_DIM,
    OBS_DIM,
    ObsNormalizer,
    RK6SmoothActorCritic,
    load_policy,
    save_checkpoint,
)


def _make_envs(backend: str, tasks: list[str], domain_rand: bool) -> list[Any]:
    if backend == "mujoco":
        from rl.rk6_mujoco_env import RK6MuJoCoEnv

        return [RK6MuJoCoEnv(task=t, domain_rand=domain_rand) for t in tasks]
    return [RK6KinematicEnv(task=t, domain_rand=domain_rand) for t in tasks]


def _run_bc_warmstart(
    model: RK6SmoothActorCritic,
    norm: ObsNormalizer,
    device: str,
    bc_demos: int,
    bc_epochs: int,
) -> list[float]:
    t0 = time.time()
    print(f"[BC] Generating {bc_demos} quintic minimum-jerk teacher rollouts...")
    obs_raw, act_raw = generate_teacher_dataset(num_demos=bc_demos, seed=42)
    norm.update(obs_raw)
    obs_norm = norm.normalize(obs_raw)

    n = len(obs_norm)
    idx_perm = np.random.default_rng(0).permutation(n)
    obs_t = torch.from_numpy(obs_norm[idx_perm]).to(device)
    act_t = torch.from_numpy(act_raw[idx_perm]).to(device)

    opt = torch.optim.AdamW(model.actor_net.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, bc_epochs))
    loss_fn = nn.SmoothL1Loss(beta=0.1)

    batch_size = 512
    losses: list[float] = []
    model.train()
    for ep in range(1, bc_epochs + 1):
        perm = torch.randperm(n, device=device)
        ep_loss = 0.0
        batches = 0
        for start in range(0, n, batch_size):
            b = perm[start : start + batch_size]
            pred = model.forward_actor(obs_t[b])
            loss = loss_fn(pred, act_t[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.actor_net.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            batches += 1
        sched.step()
        mean_l = ep_loss / max(1, batches)
        losses.append(mean_l)
        if ep == 1 or ep % 10 == 0 or ep == bc_epochs:
            print(f"  [BC epoch {ep:3d}/{bc_epochs}] loss={mean_l:.5f}")
    with torch.no_grad():
        model.log_std.fill_(-1.6)
    print(f"[BC] Finished {n} samples in {time.time() - t0:.1f}s")
    return losses


def _run_ppo_stage(
    stage_name: str,
    model: RK6SmoothActorCritic,
    norm: ObsNormalizer,
    envs: list[Any],
    device: str,
    total_steps: int,
    rollout_len: int = 256,
    lr: float = 1.8e-4,
    critic_warmup: int = 2,
    save_path: Path | None = None,
) -> dict[str, list[float]]:
    n_envs = len(envs)
    n_updates = max(1, total_steps // (n_envs * rollout_len))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5)

    obs_raw = np.stack([env.reset(seed=100 + i)[0] for i, env in enumerate(envs)], axis=0)
    ep_ret = np.zeros(n_envs, dtype=np.float32)
    ep_len = np.zeros(n_envs, dtype=np.int32)
    ep_jerk = np.zeros(n_envs, dtype=np.float32)
    ep_succ = np.zeros(n_envs, dtype=bool)

    hist_ret: list[float] = []
    hist_succ: list[float] = []
    hist_jerk: list[float] = []

    gamma = 0.99
    lam = 0.95
    clip_eps = 0.2
    ent_coef = 0.004
    vf_coef = 0.5
    best_ret = -1e9
    best_state: dict[str, torch.Tensor] | None = None

    print(f"[{stage_name}] Running PPO for {n_updates} updates ({n_updates * n_envs * rollout_len} env steps)...")
    t0 = time.time()

    for upd in range(1, n_updates + 1):
        buf_obs = np.zeros((rollout_len, n_envs, OBS_DIM), dtype=np.float32)
        buf_act = np.zeros((rollout_len, n_envs, ACT_DIM), dtype=np.float32)
        buf_logp = np.zeros((rollout_len, n_envs), dtype=np.float32)
        buf_rew = np.zeros((rollout_len, n_envs), dtype=np.float32)
        buf_done = np.zeros((rollout_len, n_envs), dtype=np.float32)
        buf_val = np.zeros((rollout_len, n_envs), dtype=np.float32)

        recent_rets: list[float] = []
        recent_succ: list[float] = []
        recent_jerk: list[float] = []

        model.eval()
        for t in range(rollout_len):
            obs_n = norm.normalize(obs_raw)
            buf_obs[t] = obs_n
            with torch.no_grad():
                act_t, logp_t, val_t = model.act(torch.from_numpy(obs_n).to(device), deterministic=False)
            act_np = act_t.cpu().numpy()
            buf_act[t] = act_np
            buf_logp[t] = logp_t.cpu().numpy()
            buf_val[t] = val_t.cpu().numpy()

            next_obs = np.zeros_like(obs_raw)
            for i, env in enumerate(envs):
                no, rew, term, trunc, info = env.step(act_np[i])
                done = bool(term or trunc)
                buf_rew[t, i] = rew
                buf_done[t, i] = float(done)
                ep_ret[i] += rew
                ep_len[i] += 1
                ep_jerk[i] += float(info.get("jerk_sq", 0.0))
                ep_succ[i] = ep_succ[i] or bool(info.get("success", False))
                if done:
                    recent_rets.append(float(ep_ret[i]))
                    recent_succ.append(float(ep_succ[i]))
                    recent_jerk.append(float(ep_jerk[i] / max(1, ep_len[i])))
                    ep_ret[i] = 0.0
                    ep_len[i] = 0
                    ep_jerk[i] = 0.0
                    ep_succ[i] = False
                    no, _ = env.reset()
                next_obs[i] = no
            obs_raw = next_obs

        # Bootstrap final value & compute GAE
        last_obs_n = norm.normalize(obs_raw)
        with torch.no_grad():
            last_val = model.forward_critic(torch.from_numpy(last_obs_n).to(device)).cpu().numpy()

        adv = np.zeros((rollout_len, n_envs), dtype=np.float32)
        last_gae = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(rollout_len)):
            next_nonterm = 1.0 - buf_done[t]
            next_vals = last_val if t == rollout_len - 1 else buf_val[t + 1]
            delta = buf_rew[t] + gamma * next_vals * next_nonterm - buf_val[t]
            last_gae = delta + gamma * lam * next_nonterm * last_gae
            adv[t] = last_gae
        returns = adv + buf_val

        # Flatten batch
        b_obs = torch.from_numpy(buf_obs.reshape(-1, OBS_DIM)).to(device)
        b_act = torch.from_numpy(buf_act.reshape(-1, ACT_DIM)).to(device)
        b_logp = torch.from_numpy(buf_logp.reshape(-1)).to(device)
        b_adv = torch.from_numpy(adv.reshape(-1)).to(device)
        b_ret = torch.from_numpy(returns.reshape(-1)).to(device)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        total_b = b_obs.shape[0]
        mb_size = min(512, total_b)
        model.train()
        for _ in range(4):
            perm = torch.randperm(total_b, device=device)
            early_stop = False
            for start in range(0, total_b, mb_size):
                mb = perm[start : start + mb_size]
                new_logp, ent, new_val = model.evaluate_actions(b_obs[mb], b_act[mb])
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                if upd <= critic_warmup:
                    loss = vf_coef * v_loss
                else:
                    log_ratio = new_logp - b_logp[mb]
                    ratio = torch.exp(log_ratio)
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    if approx_kl > 0.04:
                        early_stop = True
                        break
                    pg_loss1 = -b_adv[mb] * ratio
                    pg_loss2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                    loss = pg_loss + vf_coef * v_loss - ent_coef * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
            if early_stop:
                break

        mean_ret = float(np.mean(recent_rets)) if recent_rets else float(np.mean(buf_rew) * rollout_len)
        mean_succ = float(np.mean(recent_succ)) if recent_succ else 0.0
        mean_jerk = float(np.mean(recent_jerk)) if recent_jerk else 0.0
        hist_ret.append(mean_ret)
        hist_succ.append(mean_succ)
        hist_jerk.append(mean_jerk)

        if mean_ret >= best_ret:
            best_ret = mean_ret
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if save_path is not None:
                save_checkpoint(
                    save_path,
                    model,
                    norm,
                    meta={"stage": stage_name, "best_return": best_ret, "success_rate": mean_succ},
                )

        if upd == 1 or upd % max(1, n_updates // 5) == 0 or upd == n_updates:
            print(
                f"  [{stage_name} {upd:3d}/{n_updates}] ret={mean_ret:7.2f} | "
                f"succ={mean_succ*100:5.1f}% | jerk={mean_jerk:.4f} | t={time.time()-t0:.1f}s"
            )

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    if save_path is not None and not save_path.exists():
        save_checkpoint(
            save_path,
            model,
            norm,
            meta={"stage": stage_name, "final_return": hist_ret[-1], "success_rate": hist_succ[-1]},
        )
    return {"return": hist_ret, "success": hist_succ, "jerk": hist_jerk}


def _plot_curves(
    out_dir: Path,
    bc_losses: list[float],
    h1: dict[str, list[float]],
    h2: dict[str, list[float]],
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), dpi=120)
    axs[0, 0].plot(bc_losses, color="#2563eb", lw=2)
    axs[0, 0].set_title("Phase 0: Minimum-Jerk BC Warm-Start Loss")
    axs[0, 0].set_xlabel("Epoch")
    axs[0, 0].grid(alpha=0.3)

    axs[0, 1].plot(h1.get("return", []), label="Stage 1 (Reach)", color="#059669", lw=2)
    axs[0, 1].plot(h2.get("return", []), label="Stage 2 (Pick&Place)", color="#d97706", lw=2)
    axs[0, 1].set_title("PPO Episode Return")
    axs[0, 1].legend()
    axs[0, 1].grid(alpha=0.3)

    axs[1, 0].plot([s * 100.0 for s in h1.get("success", [])], label="Stage 1 Reach %", color="#059669", lw=2)
    axs[1, 0].plot([s * 100.0 for s in h2.get("success", [])], label="Stage 2 Pick&Place %", color="#d97706", lw=2)
    axs[1, 0].set_title("Success Rate (%)")
    axs[1, 0].set_ylim(-5, 105)
    axs[1, 0].legend()
    axs[1, 0].grid(alpha=0.3)

    axs[1, 1].plot(h1.get("jerk", []), label="Stage 1 Jerk^2", color="#059669", lw=2)
    axs[1, 1].plot(h2.get("jerk", []), label="Stage 2 Jerk^2", color="#d97706", lw=2)
    axs[1, 1].set_title("Motion Smoothness (Lower = Smoother)")
    axs[1, 1].legend()
    axs[1, 1].grid(alpha=0.3)

    fig.suptitle("RK6-3F Two-Stage Smooth RL Training Curves", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(out_dir / "training_curves.png"))
    plt.close(fig)
    print(f"[PLOT] Saved {out_dir / 'training_curves.png'}")


def _maybe_export_onnx(model: RK6SmoothActorCritic, out_path: Path, device: str) -> None:
    try:
        import onnx  # noqa: F401
    except ImportError:
        return
    model.eval()
    dummy = torch.zeros((1, OBS_DIM), dtype=torch.float32, device=device)
    torch.onnx.export(
        model.actor_net,
        dummy,
        str(out_path),
        input_names=["obs"],
        output_names=["action"],
        opset_version=17,
    )
    print(f"[ONNX] Exported {out_path}")


def _eval_mujoco_student(
    model: RK6SmoothActorCritic,
    norm: ObsNormalizer,
    device: str,
) -> dict[str, float]:
    """Evaluate deterministic student across Stage 1 Lissajous/Reach & Stage 2 Pick-and-Place."""
    from rl.rk6_mujoco_env import RK6MuJoCoEnv

    model.eval()
    env_r = RK6MuJoCoEnv(task="reach", domain_rand=False, max_steps=250)
    obs, _ = env_r.reset(seed=777)
    env_r._reach_moving = True
    env_r._reach_amp = np.array([0.032, 0.068, 0.032], dtype=np.float32)
    env_r._reach_phase = np.zeros(3, dtype=np.float32)
    env_r._update_reach_target(0.0)
    obs = env_r._obs()
    liss_errs: list[float] = []
    reach_jerks: list[float] = []
    for _ in range(240):
        obs_n = torch.from_numpy(norm.normalize(obs)).unsqueeze(0).to(device)
        act, _, _ = model.act(obs_n, deterministic=True)
        obs, _, _, _, info = env_r.step(act.squeeze(0).cpu().numpy())
        liss_errs.append(float(info["dist_m"]) * 1000.0)
        reach_jerks.append(float(info["jerk_sq"]))

    seed5_tail: list[float] = []
    for s in range(5):
        obs, _ = env_r.reset(seed=900 + s)
        errs = []
        for _ in range(130):
            obs_n = torch.from_numpy(norm.normalize(obs)).unsqueeze(0).to(device)
            act, _, _ = model.act(obs_n, deterministic=True)
            obs, _, _, _, info = env_r.step(act.squeeze(0).cpu().numpy())
            errs.append(float(info["dist_m"]) * 1000.0)
        seed5_tail.append(float(np.mean(errs[-25:])))

    env_p = RK6MuJoCoEnv(task="pick_place", domain_rand=False, max_steps=300)
    nom_z_peak = 0.0
    nom_y_final = 0.0
    nom_z_final = 0.0
    nom_max_grip = 0.0
    pick_jerks: list[float] = []
    pick_succ = 0
    n_pick_eval = 10
    for idx in range(n_pick_eval):
        if idx == 0:
            obs, _ = env_p.reset(seed=500, cube_xy=(0.175, -0.085), goal_xy=(0.175, 0.085))
        else:
            obs, _ = env_p.reset(seed=500 + idx)
        z_pk = 0.0
        g_pk = 0.0
        ep_ok = False
        for _ in range(280):
            obs_n = torch.from_numpy(norm.normalize(obs)).unsqueeze(0).to(device)
            act, _, _ = model.act(obs_n, deterministic=True)
            obs, _, _, _, info = env_p.step(act.squeeze(0).cpu().numpy())
            z_pk = max(z_pk, float(info["cube_z_m"]))
            g_pk = max(g_pk, float(np.degrees(env_p.data.qpos[env_p.finger_qpos_adr[0]])))
            pick_jerks.append(float(info["jerk_sq"]))
        c_final = env_p.data.qpos[env_p.cube_qpos_adr : env_p.cube_qpos_adr + 3]
        ep_ok = bool(info["success"]) and float(c_final[2]) < 0.025
        if ep_ok:
            pick_succ += 1
        if idx == 0:
            nom_z_peak = z_pk
            nom_y_final = float(c_final[1])
            nom_z_final = float(c_final[2])
            nom_max_grip = g_pk

    return {
        "reach_liss_mm": round(float(np.mean(liss_errs)), 2),
        "reach_5seed_mm": round(float(np.mean(seed5_tail)), 2),
        "reach_jerk": round(float(np.mean(reach_jerks)), 5),
        "pick_succ_rate": round(pick_succ / float(n_pick_eval), 3),
        "nom_z_peak_m": round(nom_z_peak, 4),
        "nom_y_final_m": round(nom_y_final, 4),
        "nom_z_final_m": round(nom_z_final, 4),
        "nom_max_grip_deg": round(nom_max_grip, 2),
        "pick_jerk": round(float(np.mean(pick_jerks)), 5),
    }


def _train_actor_supervised(
    model: RK6SmoothActorCritic,
    norm: ObsNormalizer,
    obs_raw: np.ndarray,
    act_raw: np.ndarray,
    device: str,
    epochs: int,
    lr: float,
) -> float:
    obs_n = norm.normalize(obs_raw)
    obs_t = torch.from_numpy(obs_n).to(device)
    act_t = torch.from_numpy(act_raw).to(device)
    n = obs_t.shape[0]
    opt = torch.optim.AdamW(model.actor_net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loss_fn = nn.SmoothL1Loss(beta=0.05)
    batch_size = 512
    last_loss = 0.0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        batches = 0
        for start in range(0, n, batch_size):
            b = perm[start : start + batch_size]
            pred = model.forward_actor(obs_t[b])
            loss = loss_fn(pred, act_t[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.actor_net.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
            batches += 1
        sched.step()
        last_loss = tot / max(1, batches)
    with torch.no_grad():
        model.log_std.fill_(-1.8)
    return last_loss


def _collect_mujoco_episodes(
    rng: np.random.Generator,
    kin: RK6Kinematics,
    env_r: Any,
    env_p: Any,
    n_reach: int,
    n_pick: int,
    student: RK6SmoothActorCritic | None,
    norm: ObsNormalizer,
    device: str,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    if student is not None:
        student.eval()

    for ep in range(n_reach):
        rand_pose = bool(ep % 3 == 1)
        obs, _ = env_r.reset(seed=int(rng.integers(0, 1_000_000)), random_start_pose=rand_pose)
        if ep < max(4, n_reach // 4):
            env_r._reach_moving = True
            env_r._reach_amp = np.array([0.032, 0.068, 0.032], dtype=np.float32)
            env_r._reach_phase = np.zeros(3, dtype=np.float32) if ep % 2 == 0 else rng.uniform(0.0, 2.0 * np.pi, size=3).astype(np.float32)
            env_r._update_reach_target(0.0)
            obs = env_r._obs()
        q_seed = None
        noisy = bool(ep % 2 == 1)
        for _ in range(120):
            q_now, _, _, _ = env_r._get_q_qd_tcp()
            exp_act, q_seed = markov_reach_action(kin, q_now, env_r.target_pos, q_seed)
            obs_list.append(obs)
            act_list.append(exp_act)
            if student is None:
                step_act = np.clip(exp_act + rng.normal(0.0, 0.025, size=7).astype(np.float32), -1.0, 1.0) if noisy else exp_act
            else:
                with torch.no_grad():
                    obs_t = torch.from_numpy(norm.normalize(obs)).unsqueeze(0).to(device)
                    s_act, _, _ = student.act(obs_t, deterministic=True)
                    step_act = s_act.squeeze(0).cpu().numpy()
                if noisy:
                    step_act = np.clip(step_act + rng.normal(0.0, 0.015, size=7).astype(np.float32), -1.0, 1.0)
            obs, _, _, _, _ = env_r.step(step_act)

    for ep in range(n_pick):
        rand_pose = bool(ep % 3 == 2)
        if ep < max(6, int(0.30 * n_pick)):
            c_xy = (float(0.175 + rng.uniform(-0.008, 0.008)), float(-0.085 + rng.uniform(-0.008, 0.008)))
            g_xy = (float(0.175 + rng.uniform(-0.008, 0.008)), float(0.085 + rng.uniform(-0.008, 0.008)))
            obs, _ = env_p.reset(seed=int(rng.integers(0, 1_000_000)), cube_xy=c_xy, goal_xy=g_xy, random_start_pose=rand_pose)
        else:
            obs, _ = env_p.reset(seed=int(rng.integers(0, 1_000_000)), random_start_pose=rand_pose)
        noisy = bool(ep % 3 == 1)
        for _ in range(280):
            q_now, qd_now, tcp_pos, _ = env_p._get_q_qd_tcp()
            cube_pos = env_p.data.qpos[env_p.cube_qpos_adr : env_p.cube_qpos_adr + 3].copy().astype(np.float32)
            exp_act = markov_pick_place_action(kin, q_now, qd_now, env_p.filter.a_filt, tcp_pos, cube_pos, env_p.goal_pos)
            obs_list.append(obs)
            act_list.append(exp_act)
            if student is None:
                if noisy:
                    arm_noise = np.concatenate([rng.normal(0.0, 0.015, size=6), [0.0]]).astype(np.float32)
                    step_act = np.clip(exp_act + arm_noise, -1.0, 1.0)
                else:
                    step_act = exp_act
            else:
                with torch.no_grad():
                    obs_t = torch.from_numpy(norm.normalize(obs)).unsqueeze(0).to(device)
                    s_act, _, _ = student.act(obs_t, deterministic=True)
                    step_act = s_act.squeeze(0).cpu().numpy()
                if noisy:
                    step_act = np.clip(step_act + rng.normal(0.0, 0.015, size=7).astype(np.float32), -1.0, 1.0)
            obs, _, _, _, _ = env_p.step(step_act)

    return obs_list, act_list


def _run_mujoco_dagger(
    model: RK6SmoothActorCritic,
    norm: ObsNormalizer,
    device: str,
    out_dir: Path,
    rounds: int = 3,
) -> dict[str, Any]:
    from rl.rk6_mujoco_env import RK6MuJoCoEnv

    t0 = time.time()
    rng = np.random.default_rng(2026)
    kin = RK6Kinematics()
    env_r = RK6MuJoCoEnv(task="reach", domain_rand=False, max_steps=130)
    env_p = RK6MuJoCoEnv(task="pick_place", domain_rand=True, max_steps=300)

    print("[DAGGER R0] Collecting closed-loop Markovian MuJoCo expert demos (70 Reach + 100 Pick&Place)...")
    obs_all, act_all = _collect_mujoco_episodes(rng, kin, env_r, env_p, 70, 100, None, norm, device)
    obs_np = np.asarray(obs_all, dtype=np.float32)
    act_np = np.asarray(act_all, dtype=np.float32)
    norm.update(obs_np)

    loss0 = _train_actor_supervised(model, norm, obs_np, act_np, device, epochs=65, lr=1.5e-3)
    ev0 = _eval_mujoco_student(model, norm, device)
    print(f"  [DAGGER R0] samples={len(obs_np)} loss={loss0:.5f} eval={json.dumps(ev0)}")

    best_score = (-1e9, -1e9)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_ev = ev0
    best_round = 0

    def _score(ev: dict[str, float]) -> tuple[float, float]:
        nom_ok = 1.0 if (ev["nom_z_peak_m"] >= 0.065 and ev["nom_y_final_m"] >= 0.060 and ev["nom_z_final_m"] <= 0.028) else 0.0
        reach_ok = 1.0 if ev["reach_liss_mm"] < 12.0 else 0.0
        return (ev["pick_succ_rate"] + 0.5 * nom_ok + 0.3 * reach_ok, -ev["reach_liss_mm"])

    best_score = _score(ev0)
    ckpt_path = out_dir / "rk6_smooth_policy.pt"

    for r in range(1, rounds + 1):
        new_obs, new_act = _collect_mujoco_episodes(rng, kin, env_r, env_p, 30, 55, model, norm, device)
        obs_all.extend(new_obs)
        act_all.extend(new_act)
        obs_np = np.asarray(obs_all, dtype=np.float32)
        act_np = np.asarray(act_all, dtype=np.float32)
        loss_r = _train_actor_supervised(model, norm, obs_np, act_np, device, epochs=50, lr=1.0e-3)
        ev_r = _eval_mujoco_student(model, norm, device)
        sc = _score(ev_r)
        print(f"  [DAGGER R{r}] samples={len(obs_np)} loss={loss_r:.5f} eval={json.dumps(ev_r)}")
        if sc >= best_score:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_ev = ev_r
            best_round = r

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta = {"stage": f"MUJOCO_DAGGER_R{best_round}", **best_ev}
    save_checkpoint(ckpt_path, model, norm, meta=meta)
    _maybe_export_onnx(model, out_dir / "rk6_smooth_policy.onnx", device)
    summary = {"stage": "dagger", "best_round": best_round, "elapsed_s": round(time.time() - t0, 1), **best_ev, "checkpoint": str(ckpt_path)}
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("[DAGGER DONE]", json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="RK6-3F Two-Stage Smooth RL Trainer (BC + PPO)")
    p.add_argument("--backend", choices=["mujoco", "kinematic"], default="mujoco")
    p.add_argument("--stage", choices=["all", "bc", "stage1", "stage2", "dagger"], default="all")
    p.add_argument("--dagger-rounds", type=int, default=3)
    p.add_argument("--resume", default="", help="Optional checkpoint path to resume from")
    p.add_argument("--bc-demos", type=int, default=180)
    p.add_argument("--bc-epochs", type=int, default=35)
    p.add_argument("--stage1-steps", type=int, default=120000)
    p.add_argument("--stage2-steps", type=int, default=300000)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--reach-ratio", type=float, default=0.5, help="Fraction of Reach replay envs in Stage 2")
    p.add_argument("--lr", type=float, default=1.2e-4, help="Stage 2 PPO learning rate")
    p.add_argument("--out-dir", type=Path, default=Path("rl/checkpoints"))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = out_dir / "train_history.json"
    print(f"[TRAIN] stage={args.stage} | backend={args.backend} | device={device} | out_dir={out_dir}")

    if args.resume:
        model, norm, resume_meta = load_policy(args.resume, device=device)
        print(f"[RESUME] Loaded {args.resume} (meta={resume_meta})")
    else:
        model = RK6SmoothActorCritic().to(device)
        norm = ObsNormalizer()

    if args.stage == "dagger":
        _run_mujoco_dagger(model, norm, device, out_dir, rounds=args.dagger_rounds)
        return

    history: dict[str, Any] = {"bc_losses": [], "h1": {}, "h2": {}}
    if hist_path.exists() and args.stage in ("stage1", "stage2"):
        try:
            history.update(json.loads(hist_path.read_text()))
        except Exception:
            pass

    if args.stage in ("all", "bc"):
        bc_losses = _run_bc_warmstart(model, norm, device, args.bc_demos, args.bc_epochs)
        history = {"bc_losses": bc_losses, "h1": {}, "h2": {}}
        hist_path.write_text(json.dumps(history))
        if args.stage == "bc":
            bc_ckpt = out_dir / "rk6_bc_warmstart.pt"
            save_checkpoint(bc_ckpt, model, norm, meta={"stage": "BC_WARMSTART", "final_loss": bc_losses[-1]})
            print(f"[BC] Saved warm-start checkpoint -> {bc_ckpt}")
            return

    if args.stage in ("all", "stage1"):
        envs_s1 = _make_envs(args.backend, ["reach"] * args.num_envs, domain_rand=False)
        h1 = _run_ppo_stage(
            "STAGE1_REACH",
            model,
            norm,
            envs_s1,
            device,
            total_steps=args.stage1_steps,
            save_path=out_dir / "rk6_stage1_reach.pt",
        )
        history["h1"] = h1
        history["h2"] = {}
        hist_path.write_text(json.dumps(history))
        if args.stage == "stage1":
            print(f"[STAGE1] Saved -> {out_dir / 'rk6_stage1_reach.pt'}")
            return

    if args.stage in ("all", "stage2"):
        # Stage 2 balances Reach replay environments so one unified policy masters both tasks
        n_reach = max(1, min(args.num_envs - 1, int(round(args.num_envs * args.reach_ratio)))) if args.num_envs >= 2 else 0
        s2_tasks = ["reach"] * n_reach + ["pick_place"] * (args.num_envs - n_reach)
        envs_s2 = _make_envs(args.backend, s2_tasks, domain_rand=True)
        h2_chunk = _run_ppo_stage(
            "STAGE2_PICK_PLACE",
            model,
            norm,
            envs_s2,
            device,
            total_steps=args.stage2_steps,
            lr=args.lr,
            save_path=out_dir / "rk6_smooth_policy.pt",
        )
        prev_h2 = history.get("h2") if isinstance(history.get("h2"), dict) else {}
        h2 = {k: list(prev_h2.get(k, [])) + list(h2_chunk.get(k, [])) for k in ("return", "success", "jerk")}
        history["h2"] = h2
        hist_path.write_text(json.dumps(history))

        bc_losses = history.get("bc_losses", [])
        h1 = history.get("h1", {})
        _plot_curves(out_dir, bc_losses, h1, h2)
        _maybe_export_onnx(model, out_dir / "rk6_smooth_policy.onnx", device)

        summary = {
            "backend": args.backend,
            "device": device,
            "bc_final_loss": round(bc_losses[-1], 6) if bc_losses else None,
            "stage1_best_return": round(max(h1["return"]), 3) if h1.get("return") else None,
            "stage2_best_return": round(max(h2["return"]), 3) if h2.get("return") else None,
            "stage2_best_success": round(max(h2["success"]), 3) if h2.get("success") else None,
            "checkpoint": str(out_dir / "rk6_smooth_policy.pt"),
        }
        (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
        print("[TRAIN DONE]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
