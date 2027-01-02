import copy
import json
import os
import subprocess
import time
import numpy as np
from pathlib import Path
import pandas as pd
from argo.governance.feedback import FeedbackBuffer
from argo.data.io_utils import save_dataset_artifact


class ARGOTrainer:
    """
    Trainer for ARGO framework.

    - Supports warmup selectors
    - Fixed-policy refinement
    - End-to-end joint training
    - Tracks best dataset and model
    - Automatically saves best cleaned training set to CSV
    - Differential training: after warm-up, activates selective fine-tuning
      instead of full downstream retrain on every step.
    """
    def __init__(
        self,
        env,
        agent,
        save_best_csv: str = "best_cleaned_train.csv",
        save_best_dataset: str = "outputs/best_cleaned_dataset.pkl",
        proxy_reward_trainer=None,
        stage1_parallel_selectors: int = 0,
        stage1_selection: str = "ed2_ilde",
        stage1_classifier_epochs: int = 5,
        stage1_downstream_epoch_ratio: float = 0.30,
        stage1_governance_epochs: int = 30,
        stage3_early_stop: bool = False,
        stage3_probe_interval: int = 10,
        stage3_min_val_gain: float = 0.002,
        stage3_low_gain_patience: int = 2,
        stage3_min_steps: int = 30,
        stage3_early_stop_probe_mode: str = "periodic_lightweight",
        best_tiebreak_val_loss: bool = False,
    ):
        self.env = env
        self.agent = agent
        self.proxy_reward_trainer = proxy_reward_trainer
        self.stage1_parallel_selectors = int(stage1_parallel_selectors or 0)
        self.stage1_selection = str(stage1_selection or "ed2_ilde").lower()
        if self.stage1_selection not in {"ed2_ilde", "low_loss"}:
            raise ValueError(f"Unknown Stage-I selection method: {self.stage1_selection}")
        self.stage1_classifier_epochs = max(1, int(stage1_classifier_epochs))
        self.stage1_downstream_epoch_ratio = float(stage1_downstream_epoch_ratio)
        self.stage1_governance_epochs = max(1, int(stage1_governance_epochs))
        self.stage3_early_stop = bool(stage3_early_stop)
        self.stage3_probe_interval = max(1, int(stage3_probe_interval))
        self.stage3_min_val_gain = float(stage3_min_val_gain)
        self.stage3_low_gain_patience = max(1, int(stage3_low_gain_patience))
        self.stage3_min_steps = max(0, int(stage3_min_steps))
        probe_mode = str(stage3_early_stop_probe_mode or "periodic_lightweight").strip().lower()
        if probe_mode not in {
            "periodic_lightweight",
            "full_retrain_checkpoint",
            "both",
        }:
            probe_mode = "periodic_lightweight"
        self.stage3_early_stop_probe_mode = probe_mode
        self.best_tiebreak_val_loss = bool(best_tiebreak_val_loss)
        self.stage3_early_stop_summary = None
        self.stage3_full_retrain_summary = None
        self.stage3_time_breakdown = None
        self.logs = []
        self.feedback_buffer = FeedbackBuffer()
        self.best_score = env.model.score(env.dataset.X_val, env.dataset.y_val)
        self.best_val_loss = (
            self._mean_val_loss(env.model, env.dataset)
            if self.best_tiebreak_val_loss else float("inf")
        )
        self.best_dataset = env.dataset.copy()
        self.best_model = copy.deepcopy(env.model)
        self.artifact_score = self.best_score
        self.artifact_val_loss = self.best_val_loss
        self.artifact_dataset = self.best_dataset.copy()
        self.save_best_csv = Path(save_best_csv) if save_best_csv else None
        self.save_best_dataset = Path(save_best_dataset) if save_best_dataset else None

        if self.proxy_reward_trainer is not None and hasattr(env, "proxy_reward_trainer"):
            env.proxy_reward_trainer = self.proxy_reward_trainer

        self._save_best_artifacts(self.best_dataset, reason="initial")

    def warmup_selectors(self, clean_y_train=None, epochs=6, refit_downstream_model=True, use_oof=True, selector_epochs=None):
        """
        Stage 1 warmup with shared ILDE/ED2 detection.

        The expensive detection pass is selector-independent, so we run it once
        and then let each selector train on the cached pseudo-pair batches.  This
        avoids repeating ED2, ILDE clean-sample detection, pseudo-pair building,
        and downstream model refits for remove/augment/relabel/repair.
        """
        sel_epochs = epochs if selector_epochs is None else int(selector_epochs)
        if self.stage1_selection == "low_loss":
            return self._warmup_selectors_low_loss(epochs=epochs)
        warmed = []
        ilde_results = {}
        clean_indices = None

        warmup_items = [
            (name, sel)
            for name, sel in self.env.selectors.items()
            if hasattr(sel, "warmup") or hasattr(sel, "warmup_from_stage1_cache")
        ]

        stage1_cache = None
        used_shared_cache = False

        # Preferred fast path: run Stage-1 detection once, then reuse it for all
        # neural selectors that expose warmup_from_stage1_cache().
        if warmup_items and all(hasattr(sel, "warmup_from_stage1_cache") for _, sel in warmup_items):
            from argo.selectors.ide_module import run_stage1_ilde_detection

            stage1_cache = run_stage1_ilde_detection(
                dataset=self.env.dataset,
                model=self.env.model,
                clean_y_train=clean_y_train,
                epochs=epochs,
                verbose=False,
                modality=getattr(self.env.dataset, "modality", None),
            )
            used_shared_cache = True
            clean_indices = stage1_cache.get("_final_clean_indices")

            # Generated augmentation candidate pool (movie): synthesized from
            # clean-gated training rows only, so the augment selector ranks and
            # draws real candidates instead of copying existing training rows.
            from argo.data.augmentation_pool import maybe_build_generated_aug_pool
            aug_pool_info = maybe_build_generated_aug_pool(
                self.env.dataset, self.env.model, stage1_cache,
            )
            if aug_pool_info is not None:
                ilde_results["augmentation_pool"] = aug_pool_info

            # ``--skip-stage1-warmup`` passes selector_epochs=0.  Previously
            # this still entered selector warmup, whose internal minimum of
            # eight epochs meant the advertised Stage-I ablation was not an
            # ablation at all.  Keep the shared detector result available for
            # differential training, but do not update selector parameters.
            if sel_epochs > 0:
                for name, sel in warmup_items:
                    result = sel.warmup_from_stage1_cache(
                        stage1_cache,
                        self.env.dataset,
                        self.env.model,
                        epochs=sel_epochs,
                        verbose=False,
                    )
                    warmed.append(name)
                    if result is not None:
                        ilde_results[name] = self._summarize_ilde_result_for_log(result)
            else:
                ilde_results["selector_warmup_ablation"] = {
                    "enabled": True,
                    "selector_training_epochs": 0,
                    "detector_cache_retained_for_differential_training": True,
                }

        else:
            # Backward-compatible fallback for custom selectors.
            for name, sel in warmup_items:
                if hasattr(sel, "warmup"):
                    result = sel.warmup(
                        self.env.dataset,
                        self.env.model,
                        clean_y_train=clean_y_train,
                        epochs=epochs,
                    )
                    warmed.append(name)
                    if result is None and hasattr(sel, "ilde_result"):
                        result = sel.ilde_result
                    if result is not None:
                        ilde_results[name] = self._summarize_ilde_result_for_log(result)
                    if clean_indices is None and hasattr(sel, "get_clean_indices"):
                        try:
                            clean_indices = sel.get_clean_indices()
                        except Exception:
                            pass

        # ── Activate differential training once warm-up provides clean indices ─
        if clean_indices is not None and self.env._use_diff:
            self.env.enable_differential(clean_indices)

        diff_summary = {
            "enabled": bool(getattr(self.env, "_use_diff", False)),
            "activated": bool(getattr(self.env, "_diff_model", None) is not None),
            "deferred": bool(getattr(self.env, "_diff_deferred", False)),
            "mode": getattr(self.env, "_diff_mode", None),
            "dirty_scope": getattr(self.env, "_diff_dirty_scope", None),
            "protected_clean_count": (
                int(len(clean_indices)) if clean_indices is not None else 0
            ),
        }

        return {
            "stage": "stage_1_ilde_warmup",
            "epochs": epochs,
            "shared_detection_cache": used_shared_cache,
            "stage1_detection_runs": 1 if used_shared_cache else len(warmed),
            "stage1_shared_pair_warmup": False,
            "stage1_selector_parallel_workers": 0,
            "warmed_selectors": warmed,
            "ilde_results": ilde_results,
            "clean_indices_from_warmup": (
                int(len(clean_indices)) if clean_indices is not None else 0
            ),
            "differential_training": diff_summary,
        }

    def _stage1_low_loss_classifier_epochs(self, modality: str) -> int:
        image_like = {"image", "cifar", "cifar10", "cifar100", "text"}
        if modality in image_like:
            ratio = max(0.05, min(1.0, float(self.stage1_downstream_epoch_ratio)))
            return max(1, int(round(self.stage1_governance_epochs * ratio)))
        return int(self.stage1_classifier_epochs)

    def _warmup_selectors_low_loss(self, epochs=6):
        from argo.selectors.stage1_low_loss import run_stage1_low_loss_warmup

        log, clean_indices = run_stage1_low_loss_warmup(
            self.env.dataset,
            self.env.model,
            self.env.selectors,
            warmup_epochs=epochs,
            stage1_classifier_epochs=self.stage1_classifier_epochs,
            stage1_downstream_epoch_ratio=self.stage1_downstream_epoch_ratio,
            stage1_governance_epochs=self.stage1_governance_epochs,
            summarize_selector_log=self._summarize_ilde_result_for_log,
        )
        if self.env._use_diff:
            self.env.enable_differential(clean_indices)
        n_clean = int(len(clean_indices))
        log["differential_training"] = {
            "enabled": bool(getattr(self.env, "_use_diff", False)),
            "activated": bool(getattr(self.env, "_diff_model", None) is not None),
            "deferred": bool(getattr(self.env, "_diff_deferred", False)),
            "mode": getattr(self.env, "_diff_mode", None),
            "dirty_scope": getattr(self.env, "_diff_dirty_scope", None),
            "protected_clean_count": n_clean,
        }
        return log

    def _summarize_ilde_result_for_log(self, result):
        """Return a compact Stage-1 summary safe to print in demos."""
        if not isinstance(result, dict):
            return result

        out = {}
        for key, value in result.items():
            if key.startswith("_"):
                continue
            if key == "ed2_results" and isinstance(value, dict):
                # Keep Stage-1 logs compact.  ED2 row/column arrays are useful
                # internally but too large to print in terminal summaries.
                out[key] = {
                    k: v
                    for k, v in value.items()
                    if k not in {
                        "row_noise_scores",
                        "column_error_proba",
                        "cell_error_matrix",
                        "error_matrix",
                    }
                }
            elif key == "selector_pair_batches" and isinstance(value, list):
                out[key] = value
            else:
                out[key] = value
        return out


    def _maybe_update_best_from_result(self, result):
        """Use the score already computed inside env.step.

        Avoid an extra downstream score pass on every step, and skip cases where
        the dataset/model did not actually change (proxy, noop, rejected/reverted).
        """
        if getattr(result, "used_proxy", False):
            return
        if getattr(result, "reverted", False):
            return
        if getattr(result, "action_name", "noop") == "noop":
            return
        try:
            new_score = float(result.new_score)
        except Exception:
            return
        self._consider_best(new_score)

    def _maybe_update_best(self):
        score = self.env.model.score(self.env.dataset.X_val, self.env.dataset.y_val)
        self._consider_best(score)

    def _mean_val_loss(self, model, dataset):
        try:
            return float(np.mean(model.losses(dataset.X_val, dataset.y_val)))
        except Exception:
            return float("inf")

    def _consider_best(self, new_score):
        """Accuracy-first checkpoint selection; optional val-loss tiebreak.

        best_* (the restore checkpoint used by restore_best between stages)
        always follows the original strict-improvement rule, so the training
        trajectory is unchanged. With best_tiebreak_val_loss enabled, only the
        exported artifacts additionally accept equal-accuracy states with lower
        mean val cross-entropy. Default off reproduces the original rule exactly.
        """
        improved = new_score > self.best_score
        if improved:
            self.best_score = new_score
            self.best_dataset = self.env.dataset.copy()
            self.best_model = copy.deepcopy(self.env.model)
        if not self.best_tiebreak_val_loss:
            if improved:
                self._save_best_artifacts(self.best_dataset, reason="score_improved")
            return
        new_loss = self._mean_val_loss(self.env.model, self.env.dataset)
        art_improved = new_score > self.artifact_score
        art_tie = (new_score == self.artifact_score
                   and new_loss < self.artifact_val_loss - 1e-12)
        if art_improved or art_tie:
            self.artifact_score = new_score
            self.artifact_val_loss = new_loss
            self.artifact_dataset = self.env.dataset.copy()
            self._save_best_artifacts(
                self.artifact_dataset,
                reason="val_loss_tiebreak" if art_tie else "score_improved",
                score=self.artifact_score,
                val_loss=self.artifact_val_loss,
            )


    def _save_best_artifacts(self, dataset, reason="best", score=None, val_loss=None):
        if self.save_best_dataset is not None:
            shown_score = float(self.best_score if score is None else score)
            metadata = {
                "artifact_type": "best_cleaned_dataset",
                "reason": reason,
                "best_score": shown_score,
                "dataset_name": getattr(dataset, "name", "unknown"),
                "modality": getattr(dataset, "modality", "unknown"),
                "train_size": int(len(dataset.y_train)) if getattr(dataset, "y_train", None) is not None else 0,
                "val_size": int(len(dataset.y_val)) if getattr(dataset, "y_val", None) is not None else 0,
            }
            if self.best_tiebreak_val_loss:
                metadata["best_val_loss"] = float(self.best_val_loss if val_loss is None else val_loss)
            save_dataset_artifact(dataset, self.save_best_dataset, metadata=metadata)
            print(f"[BEST] saved dataset artifact: {self.save_best_dataset} | score={shown_score:.4f}")
        if self.save_best_csv is not None:
            self._save_best_csv(dataset)

    def _save_best_csv(self, dataset):
        if self.save_best_csv is None or dataset.X_train is None or dataset.y_train is None:
            return

        self.save_best_csv.parent.mkdir(parents=True, exist_ok=True)

        # 1. 模型用版本：标准化 + one-hot 后的矩阵
        feature_names = dataset.feature_names
        if feature_names is None:
            n_features = dataset.X_train.shape[1] if len(dataset.X_train.shape) > 1 else 1
            feature_names = [str(i) for i in range(n_features)]

        X_for_csv = dataset.X_train
        if hasattr(X_for_csv, "shape") and len(X_for_csv.shape) > 2:
            X_for_csv = X_for_csv.reshape(len(X_for_csv), -1)
            feature_names = [str(i) for i in range(X_for_csv.shape[1])]

        df_model = pd.DataFrame(X_for_csv, columns=feature_names)
        df_model["label"] = dataset.y_train
        model_path = self.save_best_csv.with_name(self.save_best_csv.stem + "_model.csv")
        df_model.to_csv(model_path, index=False)

        # 2. 用户可读版本：原始 Adult 字段
        if getattr(dataset, "raw_train_df", None) is not None:
            df_readable = dataset.raw_train_df.copy()
            label_col = getattr(dataset, "label_col", "label")
            if label_col not in df_readable.columns:
                label_col = "label"
            df_readable[label_col] = dataset.y_train

            readable_path = self.save_best_csv.with_name(self.save_best_csv.stem + "_readable.csv")
            df_readable.to_csv(readable_path, index=False)
            print(f"[BEST] saved readable CSV: {readable_path}")
            print(f"[BEST] saved model CSV: {model_path}")
        else:
            df_model.to_csv(self.save_best_csv, index=False)
            print(f"[BEST] saved model CSV: {self.save_best_csv}")

    def restore_best(self):
        self.env.dataset = self.best_dataset.copy()
        self.env.model = copy.deepcopy(self.best_model)
        # A differential/proxy trajectory belongs to the dataset/model state
        # that created it. Rebuild local approximations from the restored best
        # checkpoint instead of carrying stale parameters across stages.
        if hasattr(self.env, "_diff_model"):
            self.env._diff_model = None
            self.env._diff_deferred = bool(getattr(self.env, "_use_diff", False))
        if hasattr(self.env, "_steps_since_exact"):
            self.env._steps_since_exact = 0
        if hasattr(self.env, "_modified_since_full"):
            self.env._modified_since_full = 0
        if hasattr(self.env, "_validation_score_override"):
            self.env._validation_score_override = None
        if hasattr(self.env, "_state_revision"):
            self.env._state_revision += 1

    def refine_selectors_fixed_policy(self, steps_per_action=3, feedback_provider=None):
        """Stage II: strict round-robin selector refinement with PPO frozen."""
        logs = []
        self.agent.training_enabled = False
        selector_actions = [
            (i, name) for i, name in enumerate(self.agent.action_names)
            if name != "noop" and name in self.env.selectors
        ]
        for _ in range(int(steps_per_action)):
            for action_id, action_name in selector_actions:
                result = self.env.step(action_id, action_name, feedback_provider=feedback_provider)
                self.feedback_buffer.add(result.feedback)
                self.logs.append(result)
                logs.append(result)
                self._maybe_update_best_from_result(result)
        self.agent.training_enabled = True
        return logs

    def joint_train(self, total_steps=30, feedback_provider=None):
        """Stage III: jointly update the PPO/gate and invoked selectors."""
        # ARGO_STAGE3_CHECKPOINT_ENV_V1
        stage3_checkpoint_started = time.perf_counter()
        stage3_checkpoint_eval_seconds = 0.0
        checkpoint_dir_raw = os.environ.get("ARGO_STAGE3_CHECKPOINT_DIR", "").strip()
        checkpoint_interval = max(0, int(os.environ.get("ARGO_STAGE3_CHECKPOINT_INTERVAL", "0") or 0))
        checkpoint_dir = Path(checkpoint_dir_raw) if checkpoint_dir_raw and checkpoint_interval else None
        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # Stage II is selector training, not a requirement to keep every
        # round-robin modification. Start joint optimization from the best
        # validation-confirmed transaction observed so far.
        self.restore_best()
        self.agent.training_enabled = True
        # Stage II bypasses the high-level policy.  Its round-robin actions must
        # not appear as policy history or consume the Stage-III horizon.
        if hasattr(self.env.state_encoder, "reset"):
            self.env.state_encoder.reset()
        if hasattr(self.env.state_encoder, "max_steps"):
            self.env.state_encoder.max_steps = max(1, int(total_steps))
        if self.proxy_reward_trainer is not None:
            self.proxy_reward_trainer.activate()
            self.proxy_reward_trainer.maybe_recalibrate(force=True)

        logs = []
        n_proxy, n_real = 0, 0
        low_gain_streak = 0
        early_stopped = False
        early_stop_probe_seconds = 0.0
        early_stop_probe_count = 0
        stage3_step_wall = {
            "noop_seconds": 0.0,
            "proxy_seconds": 0.0,
            "full_retrain_step_seconds": 0.0,
            "diff_exact_seconds": 0.0,
            "other_seconds": 0.0,
            "policy_update_seconds": 0.0,
            "early_stop_probe_seconds": 0.0,
            "counts": {},
        }
        for step in range(total_steps):
            if hasattr(self.env.model, "set_governance_step"):
                self.env.model.set_governance_step(step + 1)
            best_ref = float(self.best_score)
            state = self.env.get_state()
            action_id = self.agent.select_action(state)
            action_name = self.agent.action_name(action_id)
            t_step = time.perf_counter()
            result = self.env.step(
                action_id,
                action_name,
                feedback_provider=feedback_provider,
                precomputed_state=state,
                force_exact_eval=False,
            )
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
            done = early_stopped or (step == total_steps - 1)
            self.agent.record_transition(
                result.state, action_id, result.reward, result.next_state,
                done=done,
            )
            self.feedback_buffer.add(result.feedback)
            self.logs.append(result)
            logs.append(result)
            self._maybe_update_best_from_result(result)

            if self.proxy_reward_trainer is not None and not result.used_proxy:
                self.proxy_reward_trainer.maybe_recalibrate(force=False)

            if result.used_proxy:
                n_proxy += 1
            elif getattr(result, "exact_evaluation", True):
                n_real += 1

            full_retrain_ckpt = bool(getattr(result, "full_retrain_checkpoint", False))
            step_no = step + 1
            if checkpoint_dir is not None and step_no % checkpoint_interval == 0:
                checkpoint_path = checkpoint_dir / f"step_{step_no:03d}.pkl"
                save_dataset_artifact(
                    self.env.dataset,
                    checkpoint_path,
                    metadata={
                        "artifact_type": "stage3_continuous_checkpoint",
                        "seed": int(os.environ.get("ARGO_STAGE3_CHECKPOINT_SEED", "0") or 0),
                        "step": int(step_no),
                        "requested_steps": int(total_steps),
                        "warmup_epochs": int(os.environ.get("ARGO_STAGE3_WARMUP_EPOCHS", "0") or 0),
                    },
                )
                checkpoint_elapsed = time.perf_counter() - stage3_checkpoint_started
                timing_path = checkpoint_dir / f"step_{step_no:03d}.timing.json"
                timing_path.write_text(
                    json.dumps({
                        "step": int(step_no),
                        "stage3_elapsed_seconds": float(max(0.0, checkpoint_elapsed - stage3_checkpoint_eval_seconds)),
                        "stage3_wall_seconds": float(checkpoint_elapsed),
                        "checkpoint_evaluation_seconds_before_checkpoint": float(stage3_checkpoint_eval_seconds),
                    }, indent=2) + "\n",
                    encoding="utf-8",
                )
                print(
                    f"[CHECKPOINT] saved step={step_no} | "
                    f"stage3_elapsed={checkpoint_elapsed:.2f}s | {checkpoint_path}",
                    flush=True,
                )
                # ARGO_STAGE3_BLOCKING_CHECKPOINT_EVAL_V1
                eval_script_raw = os.environ.get("ARGO_STAGE3_CHECKPOINT_EVAL_SCRIPT", "").strip()
                if eval_script_raw:
                    eval_python = os.environ.get("ARGO_STAGE3_CHECKPOINT_EVAL_PYTHON", "").strip()
                    if not eval_python:
                        raise RuntimeError("Missing ARGO_STAGE3_CHECKPOINT_EVAL_PYTHON")
                    eval_output_path = checkpoint_dir / f"step_{step_no:03d}_eval.json"
                    eval_log_path = checkpoint_dir / f"step_{step_no:03d}_eval.log"
                    eval_command = [
                        eval_python,
                        eval_script_raw,
                        "--eval-checkpoint", str(checkpoint_path),
                        "--step", str(step_no),
                        "--seed", os.environ.get("ARGO_STAGE3_CHECKPOINT_SEED", "0"),
                        "--mode", os.environ.get("ARGO_STAGE3_CHECKPOINT_MODE", ""),
                        "--output", str(eval_output_path),
                    ]
                    eval_started = time.perf_counter()
                    with eval_log_path.open("w", encoding="utf-8") as eval_log:
                        eval_process = subprocess.run(
                            eval_command,
                            cwd=os.getcwd(),
                            stdout=eval_log,
                            stderr=subprocess.STDOUT,
                            text=True,
                        )
                    eval_wall_seconds = time.perf_counter() - eval_started
                    stage3_checkpoint_eval_seconds += eval_wall_seconds
                    (checkpoint_dir / "checkpoint_eval_overhead.json").write_text(
                        json.dumps({"cumulative_evaluation_wall_seconds": stage3_checkpoint_eval_seconds}, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    if eval_process.returncode:
                        raise RuntimeError(
                            f"Synchronous checkpoint evaluation failed at step {step_no}; see {eval_log_path}"
                        )
            past_min = step_no >= self.stage3_min_steps
            periodic_due = (
                self.stage3_early_stop
                and self.stage3_early_stop_probe_mode in {"periodic_lightweight", "both"}
                and (step_no % self.stage3_probe_interval == 0)
                and past_min
            )
            retrain_due = (
                self.stage3_early_stop
                and self.stage3_early_stop_probe_mode in {"full_retrain_checkpoint", "both"}
                and full_retrain_ckpt
                and past_min
            )
            if periodic_due or retrain_due:
                probe_source = None
                probe_extra_s = 0.0
                if periodic_due and full_retrain_ckpt:
                    score_probe = float(result.new_score)
                    probe_source = "full_retrain_step_score"
                elif periodic_due:
                    t_probe = time.perf_counter()
                    score_probe = float(
                        self.env.model.score(
                            self.env.dataset.X_val,
                            self.env.dataset.y_val,
                        )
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
                if improvement < self.stage3_min_val_gain:
                    low_gain_streak += 1
                else:
                    low_gain_streak = 0
                if low_gain_streak >= self.stage3_low_gain_patience:
                    early_stopped = True
                    print(
                        f"[STAGE 3] early stop at step={step_no} | "
                        f"probe={probe_source} gain={improvement:.4f} "
                        f"vs best_ref={best_ref:.4f} | low_gain_streak={low_gain_streak} | "
                        f"probe_extra_s={probe_extra_s:.3f}"
                    )
                    break

        self.stage3_early_stop_summary = {
            "enabled": self.stage3_early_stop,
            "probe_mode": self.stage3_early_stop_probe_mode,
            "probe_aligns_to_full_retrain_only": (
                self.stage3_early_stop_probe_mode == "full_retrain_checkpoint"
            ),
            "probe_interval_steps": self.stage3_probe_interval,
            "min_val_gain": self.stage3_min_val_gain,
            "low_gain_patience": self.stage3_low_gain_patience,
            "min_steps": self.stage3_min_steps,
            "triggered": early_stopped,
            "requested_steps": int(total_steps),
            "executed_steps": int(len(logs)),
            "low_gain_streak_at_stop": int(low_gain_streak) if early_stopped else 0,
            "early_stop_probe_count": int(early_stop_probe_count),
            "early_stop_probe_seconds": float(early_stop_probe_seconds),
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
        self.stage3_full_retrain_summary = {
            "full_retrain_count": n_retrain,
            "full_retrain_total_seconds": total_retrain_s,
            "full_retrain_mean_seconds": (
                total_retrain_s / n_retrain if n_retrain else 0.0
            ),
            "exact_eval_interval": int(getattr(self.env, "exact_eval_interval", 0)),
            "full_retrain_modified_ratio": float(
                getattr(self.env, "full_retrain_modified_ratio", 0.0)
            ),
            "events": retrain_events,
        }
        if n_retrain:
            print(
                f"[STAGE 3] full retrains={n_retrain} | "
                f"mean={self.stage3_full_retrain_summary['full_retrain_mean_seconds']:.2f}s | "
                f"total_retrain={total_retrain_s:.2f}s"
            )

        t_pol = time.perf_counter()
        self.agent.update_policy(force=True)
        stage3_step_wall["policy_update_seconds"] = time.perf_counter() - t_pol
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
            )
        )
        stage3_step_wall["measured_step_wall_seconds"] = measured
        self.stage3_time_breakdown = stage3_step_wall

        total = n_proxy + n_real
        print(
            f"[STAGE 3] done | proxy={n_proxy} ({100 * n_proxy / max(1, total):.0f}%) "
            f"| real={n_real} ({100 * n_real / max(1, total):.0f}%)"
        )
        if self.proxy_reward_trainer is not None and hasattr(self.proxy_reward_trainer, "print_timing_summary"):
            self.proxy_reward_trainer.print_timing_summary()
        return logs

    def summarize_logs(self, logs):
        counts, reverted = {}, 0
        for log in logs:
            counts[log.action_name] = counts.get(log.action_name, 0) + 1
            reverted += int(log.reverted)
        noise_logs = [log for log in logs if getattr(log, "noise_count_before", None) is not None]
        noise_summary = None
        if noise_logs:
            noise_summary = {
                "lambda_noise_reduction": float(self.env.lambda_noise_reduction),
                "noise_count_source": getattr(
                    self.env, "_noise_reward_source", "model_loss_threshold",
                ),
                "initial_estimated_noisy_count": int(self.env._initial_estimated_noise_count),
                "mean_step_reduction_ratio": float(np.mean([
                    log.noise_reduction_ratio for log in noise_logs
                ])),
                "candidate_net_count_reduction_sum": int(sum(
                    log.noise_count_before - log.noise_count_after for log in noise_logs
                )),
            }
        return {
            "steps": len(logs),
            "action_counts": counts,
            "reverted_steps": reverted,
            "proxy_used_steps": sum(int(getattr(log, "used_proxy", False)) for log in logs),
            "real_eval_steps": sum(int(getattr(log, "exact_evaluation", True)) for log in logs),
            "diff_prefiltered_steps": sum(int(getattr(log, "diff_prefiltered", False)) for log in logs),
            "noise_reward": noise_summary,
            "current_score": self.env.model.score(self.env.dataset.X_val, self.env.dataset.y_val),
            "best_score": self.best_score,
        }

    def summary(self):
        out = self.summarize_logs(self.logs)
        out["feedback"] = self.feedback_buffer.summary()
        out["selector_stats"] = {
            k: v.stats()
            for k, v in self.env.selectors.items()
            if hasattr(v, "stats")
        }
        if self.proxy_reward_trainer is not None:
            out["proxy_reward"] = self.proxy_reward_trainer.summary()
        if self.agent.model is not None:
            state = self.env.get_state()
            out["ppo"] = {
                "updates": int(self.agent.update_count),
                "last_losses": dict(self.agent.last_losses),
                "action_probabilities": self.agent.action_probabilities(state),
                "gating_weights": self.agent.gating_weights(state),
            }
        return out
