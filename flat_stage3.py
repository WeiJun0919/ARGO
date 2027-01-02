"""True flat-policy Stage III for the w/o Hierarchy ablation (paper Sec. 6.3.1).

The paper states that removing the hierarchy forces "a flat policy [to]
directly explore a substantially larger space of operation-instance
combinations", which increases runtime.  This module implements exactly that:
instead of the hierarchical decomposition (high-level PPO picks one operation,
then one low-level learned selector ranks instances), a SINGLE learned governor
scores every (operation, candidate-instance-batch) combination enumerated from
all selectors each step and chooses jointly with epsilon-greedy exploration.

Consequences vs. the hierarchical path:
  * every non-noop selector is invoked every step (4x select() cost), so the
    per-step decision cost is strictly larger -> longer Stage III runtime;
  * there is no operation-level / instance-level credit decomposition, so the
    joint decision problem is harder -> lower cleaning quality (paper direction).

Stages I/II, budgets, exact-evaluation schedule, proxy reward, differential
training, best-checkpoint tracking and early stopping are all unchanged; only
the Stage III decision structure is ablated.  The PPO agent is never used here.
"""

import time

import numpy as np
import torch
import torch.nn as nn

BATCH_FEAT_DIM = 5


class FlatJointGovernor(nn.Module):
    """One shared value network over (state, operation, instance-batch)."""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim + BATCH_FEAT_DIM, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state, onehot, feats):
        x = torch.cat([state, onehot, feats], dim=-1)
        return self.net(x).squeeze(-1)


def _batch_features(dataset, model, indices, budget):
    n = len(indices)
    if n == 0:
        return np.zeros(BATCH_FEAT_DIM, dtype=np.float32)
    idx = np.asarray(indices, dtype=int)
    X = np.asarray(dataset.X_train)[idx]
    y = np.asarray(dataset.y_train)[idx].astype(int)
    proba = np.asarray(model.predict_proba(X), dtype=float)
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    observed = proba[np.arange(n), np.clip(y, 0, proba.shape[1] - 1)]
    loss = -np.log(np.clip(observed, 1e-8, 1.0))
    return np.array([
        n / max(1, int(budget)),
        float(conf.mean()),
        float((pred != y).mean()),
        float(np.tanh(loss.mean())),
        float(conf.std()),
    ], dtype=np.float32)


def run_flat_stage3(trainer, total_steps, feedback_provider=None,
                    random_state=42, epsilon_start=0.30, epsilon_end=0.05,
                    hidden_dim=128, lr=3e-4):
    """Flat Stage III loop mirroring ARGOTrainer.joint_train's bookkeeping."""
    env = trainer.env
    trainer.restore_best()
    if hasattr(env.state_encoder, "reset"):
        env.state_encoder.reset()
    if hasattr(env.state_encoder, "max_steps"):
        env.state_encoder.max_steps = max(1, int(total_steps))
    if trainer.proxy_reward_trainer is not None:
        trainer.proxy_reward_trainer.activate()
        trainer.proxy_reward_trainer.maybe_recalibrate(force=True)

    # The flat governor is the only learned decision maker in Stage III:
    # low-level selector reward updates are disabled (heuristic ranking only).
    saved_updates = {}
    for name, sel in env.selectors.items():
        if hasattr(sel, "update_with_reward"):
            saved_updates[name] = sel.update_with_reward
            sel.update_with_reward = lambda *a, **k: None

    action_names = list(trainer.agent.action_names)
    action_dim = len(action_names)
    noop_id = action_names.index("noop") if "noop" in action_names else 0
    combo_actions = [
        (i, name) for i, name in enumerate(action_names)
        if name != "noop" and name in env.selectors
    ]
    state_dim = int(env.state_encoder.state_dim(env.dataset, env.model))
    device = torch.device("cpu")
    torch.manual_seed(int(random_state))
    governor = FlatJointGovernor(state_dim, action_dim, hidden_dim).to(device)
    optimizer = torch.optim.Adam(governor.parameters(), lr=lr)
    rng = np.random.default_rng(int(random_state))
    noop_feats = np.zeros(BATCH_FEAT_DIM, dtype=np.float32)

    def _onehot(aid):
        v = np.zeros(action_dim, dtype=np.float32)
        v[aid] = 1.0
        return v

    logs = []
    n_proxy, n_real = 0, 0
    low_gain_streak = 0
    early_stopped = False
    early_stop_probe_seconds = 0.0
    early_stop_probe_count = 0
    governor_update_seconds = 0.0
    flat_decision_seconds = 0.0
    stage3_step_wall = {
        "noop_seconds": 0.0,
        "proxy_seconds": 0.0,
        "full_retrain_step_seconds": 0.0,
        "diff_exact_seconds": 0.0,
        "other_seconds": 0.0,
        "policy_update_seconds": 0.0,
        "early_stop_probe_seconds": 0.0,
        "flat_decision_seconds": 0.0,
        "counts": {},
    }
    try:
        for step in range(total_steps):
            best_ref = float(trainer.best_score)
            state = env.get_state()
            state_t = torch.from_numpy(
                np.asarray(state, dtype=np.float32)
            ).to(device).unsqueeze(0)

            # --- flat decision: enumerate ALL operation-instance combos ---
            t_dec = time.perf_counter()
            budget = int(np.floor(len(env.dataset.y_train) * env.budget_ratio))
            combos = []
            cached = {}
            if budget > 0:
                for aid, aname in combo_actions:
                    idx, mods = env.selectors[aname].select(
                        env.dataset, env.model, budget
                    )
                    idx = np.asarray(idx, dtype=int)
                    cached[aname] = (idx, mods)
                    feats = _batch_features(env.dataset, env.model, idx, budget)
                    combos.append((aid, aname, feats))
            with torch.no_grad():
                values = [
                    float(governor(
                        state_t,
                        torch.from_numpy(_onehot(aid)).to(device).unsqueeze(0),
                        torch.from_numpy(feats).to(device).unsqueeze(0),
                    ).item())
                    for aid, _aname, feats in combos
                ]
                noop_value = float(governor(
                    state_t,
                    torch.from_numpy(_onehot(noop_id)).to(device).unsqueeze(0),
                    torch.from_numpy(noop_feats).to(device).unsqueeze(0),
                ).item())
            epsilon = epsilon_start + (epsilon_end - epsilon_start) * (
                step / max(1, total_steps - 1)
            )
            n_options = len(combos) + 1  # last option = noop
            if rng.random() < epsilon:
                pick = int(rng.integers(n_options))
            else:
                pick = int(np.argmax(values + [noop_value]))
            if pick == len(combos):
                action_id, action_name, chosen_feats = noop_id, "noop", noop_feats
            else:
                action_id, action_name, chosen_feats = combos[pick]

            # Reuse the enumerated candidates inside env.step (no second
            # select pass): patch each selector to return its cached batch.
            saved_select = {}
            for aname, (idx, mods) in cached.items():
                sel = env.selectors[aname]
                saved_select[aname] = sel.select
                sel.select = (lambda i, m: (lambda *a, **k: (i, m)))(idx, mods)
            flat_decision_seconds += time.perf_counter() - t_dec

            t_step = time.perf_counter()
            try:
                result = env.step(
                    action_id,
                    action_name,
                    feedback_provider=feedback_provider,
                    precomputed_state=state,
                    force_exact_eval=False,
                )
            finally:
                for aname, fn in saved_select.items():
                    env.selectors[aname].select = fn
            step_dt = time.perf_counter() - t_step
            if result.action_name == "noop" or result.n_processed == 0:
                bucket = "noop"
            elif getattr(result, "used_proxy", False):
                bucket = "proxy"
            elif getattr(result, "full_retrain_checkpoint", False):
                bucket = "full_retrain_step"
            elif getattr(result, "exact_evaluation", False):
                bucket = "diff_exact"
            else:
                bucket = "other"
            stage3_step_wall[bucket + "_seconds"] = (
                stage3_step_wall.get(bucket + "_seconds", 0.0) + step_dt
            )
            stage3_step_wall["counts"][bucket] = (
                int(stage3_step_wall["counts"].get(bucket, 0)) + 1
            )

            trainer.feedback_buffer.add(result.feedback)
            trainer.logs.append(result)
            logs.append(result)
            trainer._maybe_update_best_from_result(result)

            if trainer.proxy_reward_trainer is not None and not result.used_proxy:
                trainer.proxy_reward_trainer.maybe_recalibrate(force=False)

            if result.used_proxy:
                n_proxy += 1
            elif getattr(result, "exact_evaluation", True):
                n_real += 1

            # --- flat governor learning: value regression on realized reward ---
            t_upd = time.perf_counter()
            pred = governor(
                state_t,
                torch.from_numpy(_onehot(action_id)).to(device).unsqueeze(0),
                torch.from_numpy(chosen_feats).to(device).unsqueeze(0),
            )
            target = torch.tensor(
                [float(result.reward)], dtype=torch.float32, device=device
            )
            loss = (pred - target).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            governor_update_seconds += time.perf_counter() - t_upd

            # --- early stopping: identical protocol to joint_train ---
            full_retrain_ckpt = bool(getattr(result, "full_retrain_checkpoint", False))
            step_no = step + 1
            past_min = step_no >= trainer.stage3_min_steps
            periodic_due = (
                trainer.stage3_early_stop
                and trainer.stage3_early_stop_probe_mode in {"periodic_lightweight", "both"}
                and (step_no % trainer.stage3_probe_interval == 0)
                and past_min
            )
            retrain_due = (
                trainer.stage3_early_stop
                and trainer.stage3_early_stop_probe_mode in {"full_retrain_checkpoint", "both"}
                and full_retrain_ckpt
                and past_min
            )
            if periodic_due or retrain_due:
                probe_extra_s = 0.0
                if periodic_due and full_retrain_ckpt:
                    score_probe = float(result.new_score)
                    probe_source = "full_retrain_step_score"
                elif periodic_due:
                    t_probe = time.perf_counter()
                    score_probe = float(
                        env.model.score(env.dataset.X_val, env.dataset.y_val)
                    )
                    probe_extra_s = time.perf_counter() - t_probe
                    early_stop_probe_seconds += probe_extra_s
                    early_stop_probe_count += 1
                    stage3_step_wall["early_stop_probe_seconds"] += probe_extra_s
                    probe_source = "lightweight_val_score"
                else:
                    score_probe = float(result.new_score)
                    probe_source = "full_retrain_checkpoint"
                improvement = score_probe - best_ref
                if improvement < trainer.stage3_min_val_gain:
                    low_gain_streak += 1
                else:
                    low_gain_streak = 0
                if low_gain_streak >= trainer.stage3_low_gain_patience:
                    early_stopped = True
                    print(
                        f"[STAGE 3][FLAT] early stop at step={step_no} | "
                        f"probe={probe_source} gain={improvement:.4f} "
                        f"vs best_ref={best_ref:.4f} | low_gain_streak={low_gain_streak} | "
                        f"probe_extra_s={probe_extra_s:.3f}",
                        flush=True,
                    )
                    break
    finally:
        for name, fn in saved_updates.items():
            env.selectors[name].update_with_reward = fn

    trainer.stage3_early_stop_summary = {
        "enabled": trainer.stage3_early_stop,
        "probe_mode": trainer.stage3_early_stop_probe_mode,
        "probe_aligns_to_full_retrain_only": (
            trainer.stage3_early_stop_probe_mode == "full_retrain_checkpoint"
        ),
        "probe_interval_steps": trainer.stage3_probe_interval,
        "min_val_gain": trainer.stage3_min_val_gain,
        "low_gain_patience": trainer.stage3_low_gain_patience,
        "min_steps": trainer.stage3_min_steps,
        "triggered": early_stopped,
        "requested_steps": int(total_steps),
        "executed_steps": int(len(logs)),
        "low_gain_streak_at_stop": int(low_gain_streak) if early_stopped else 0,
        "early_stop_probe_count": int(early_stop_probe_count),
        "early_stop_probe_seconds": float(early_stop_probe_seconds),
        "flat_policy": True,
    }

    retrain_times = [
        float(getattr(log, "full_retrain_seconds", 0.0))
        for log in logs
        if getattr(log, "full_retrain_checkpoint", False)
    ]
    retrain_events = []
    for step_idx, log in enumerate(logs, start=1):
        if not getattr(log, "full_retrain_checkpoint", False):
            continue
        retrain_events.append({
            "step": int(step_idx),
            "action": str(log.action_name),
            "seconds": float(getattr(log, "full_retrain_seconds", 0.0)),
            "triggers": list(getattr(log, "full_retrain_triggers", ()) or ()),
            "reverted": bool(getattr(log, "reverted", False)),
        })
    total_retrain_s = float(sum(retrain_times))
    n_retrain = len(retrain_times)
    trainer.stage3_full_retrain_summary = {
        "full_retrain_count": n_retrain,
        "full_retrain_total_seconds": total_retrain_s,
        "full_retrain_mean_seconds": (
            total_retrain_s / n_retrain if n_retrain else 0.0
        ),
        "exact_eval_interval": int(getattr(env, "exact_eval_interval", 0)),
        "full_retrain_modified_ratio": float(
            getattr(env, "full_retrain_modified_ratio", 0.0)
        ),
        "events": retrain_events,
    }
    if n_retrain:
        print(
            f"[STAGE 3][FLAT] full retrains={n_retrain} | "
            f"mean={trainer.stage3_full_retrain_summary['full_retrain_mean_seconds']:.2f}s | "
            f"total_retrain={total_retrain_s:.2f}s",
            flush=True,
        )

    stage3_step_wall["policy_update_seconds"] = governor_update_seconds
    stage3_step_wall["flat_decision_seconds"] = flat_decision_seconds
    measured = sum(
        float(stage3_step_wall.get(k, 0.0))
        for k in (
            "noop_seconds",
            "proxy_seconds",
            "full_retrain_step_seconds",
            "diff_exact_seconds",
            "other_seconds",
            "policy_update_seconds",
            "early_stop_probe_seconds",
            "flat_decision_seconds",
        )
    )
    stage3_step_wall["measured_step_wall_seconds"] = measured
    trainer.stage3_time_breakdown = stage3_step_wall

    total = n_proxy + n_real
    print(
        f"[STAGE 3][FLAT] done | steps={len(logs)} | "
        f"proxy={n_proxy} ({100 * n_proxy / max(1, total):.0f}%) "
        f"| real={n_real} ({100 * n_real / max(1, total):.0f}%) | "
        f"decision_s={flat_decision_seconds:.1f} governor_update_s={governor_update_seconds:.1f}",
        flush=True,
    )
    if trainer.proxy_reward_trainer is not None and hasattr(trainer.proxy_reward_trainer, "print_timing_summary"):
        trainer.proxy_reward_trainer.print_timing_summary()
    return logs