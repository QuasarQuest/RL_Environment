"""Eval-best callback: batched, seeded evaluation selected by game score.

Every `eval_freq` timesteps the current policy plays one episode on each of
`n_episodes` fixed maps (training/evaluation.py — the same maps every time, so
successive evaluations are comparable), both with sampled actions and with argmax
actions, plus the greedy baseline bot once on the same maps. It logs

  eval/score_sampled, eval/score_deterministic, eval/score_greedy   (mean game score)
  eval/mean_reward, eval/mean_ep_length                             (sampled policy)

and on a new best `select` score saves `best_model.zip`, the matching VecNormalize
stats and the ONNX export.

Why both action modes: v1 agents stall under argmax (a Wait decision barely changes
the state, so argmax picks Wait again — 55% of deterministic decisions in a stage-1
run), which the viewer's ONNX policy inherits. Sampled play is the policy PPO actually
optimizes; the deterministic score shows how far the deployed argmax policy lags it.

Why score, not shaped reward: score is the game's objective; the reward includes
shaping terms and the time penalty, and the eval-best checkpoint is what the next
curriculum stage and the viewer start from.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from env.batch_vec_env import BatchVecEnv
from training.evaluation import EvalResult, greedy_policy, model_policy, run_episodes

SELECT_MODES = ("sampled", "deterministic")


class BatchedEvalCallback(BaseCallback):
    #: Consecutive export failures tolerated before aborting the run — a
    #: permanently broken export must not fail silently for an entire run.
    _MAX_EXPORT_FAILURES = 3

    def __init__(
            self,
            config_path: str,
            eval_freq: int,
            n_episodes: int,
            seed: int,
            best_model_save_path: str,
            log_path: str,
            select: str = "sampled",
            vec_normalize: VecNormalize | None = None,
            onnx_path: Path | None = None,
            verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        if select not in SELECT_MODES:
            raise ValueError(f"eval select must be one of {SELECT_MODES}, got {select!r}")
        self.config_path = config_path
        self.eval_freq = eval_freq
        self.n_episodes = n_episodes
        self.seed = seed
        self.best_model_save_path = best_model_save_path
        self.log_path = Path(log_path)
        self.select = select
        self._vec_normalize = vec_normalize
        self._onnx_path = Path(onnx_path) if onnx_path else None
        self._export_failures = 0
        self._last_eval = 0
        self.best_score = -np.inf
        self._greedy: EvalResult | None = None
        self._eval_env: BatchVecEnv | None = None
        self._history: dict[str, list] = {
            "timesteps": [], "results": [], "ep_lengths": [],
            "scores_sampled": [], "scores_deterministic": [],
        }

    def _on_training_start(self) -> None:
        # On resume, evaluate relative to where this learn() call starts.
        self._last_eval = self.num_timesteps

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval < self.eval_freq:
            return True
        self._last_eval = self.num_timesteps
        self.evaluate()
        return True

    def _on_training_end(self) -> None:
        # Always evaluate the final policy, so a run never ends on an un-scored stretch.
        if self.num_timesteps > self._last_eval:
            self.evaluate()
            # No further training iteration will flush these records — write them now.
            self.logger.dump(self.num_timesteps)
        if self._eval_env is not None:
            self._eval_env.close()
            self._eval_env = None

    def _get_eval_env(self) -> BatchVecEnv:
        if self._eval_env is None:
            self._eval_env = BatchVecEnv(self.n_episodes, self.config_path, seed=self.seed)
        return self._eval_env

    def evaluate(self) -> None:
        obs_transform = None
        if self._vec_normalize is not None and self._vec_normalize.norm_obs:
            obs_transform = self._vec_normalize.normalize_obs

        eval_env = self._get_eval_env()

        def play(deterministic: bool) -> EvalResult:
            policy = model_policy(self.model, deterministic=deterministic, obs_transform=obs_transform)
            return run_episodes(policy, self.config_path, self.n_episodes, self.seed, env=eval_env)

        sampled = play(deterministic=False)
        deterministic = play(deterministic=True)
        if self._greedy is None:  # policy-independent: once per run
            self._greedy = run_episodes(
                greedy_policy(), self.config_path, self.n_episodes, self.seed, env=eval_env,
            )

        lo, hi = sampled.score_ci95()
        self.logger.record("eval/score_sampled", sampled.mean_score)
        self.logger.record("eval/score_sampled_ci_low", lo)
        self.logger.record("eval/score_sampled_ci_high", hi)
        self.logger.record("eval/score_deterministic", deterministic.mean_score)
        if self._greedy is not None:
            self.logger.record("eval/score_greedy", self._greedy.mean_score)
        self.logger.record("eval/collapsed_regions_sampled", float(sampled.collapsed.mean()))
        self.logger.record("eval/gold_stock_sampled", float(sampled.stock.mean()))
        self.logger.record("eval/mean_reward", float(sampled.rewards.mean()))
        self.logger.record("eval/mean_ep_length", float(sampled.lengths.mean()))

        # Same keys plot_runs.py reads (timesteps / results / ep_lengths), plus scores.
        h = self._history
        h["timesteps"].append(self.num_timesteps)
        h["results"].append(sampled.rewards)
        h["ep_lengths"].append(sampled.lengths)
        h["scores_sampled"].append(sampled.scores)
        h["scores_deterministic"].append(deterministic.scores)
        self.log_path.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.log_path / "evaluations.npz",
            timesteps=np.asarray(h["timesteps"]),
            results=np.asarray(h["results"]),
            ep_lengths=np.asarray(h["ep_lengths"]),
            scores_sampled=np.asarray(h["scores_sampled"]),
            scores_deterministic=np.asarray(h["scores_deterministic"]),
        )

        chosen = sampled if self.select == "sampled" else deterministic
        if chosen.mean_score > self.best_score:
            self.best_score = chosen.mean_score
            self._save_best()

    def _save_best(self) -> None:
        Path(self.best_model_save_path).mkdir(parents=True, exist_ok=True)
        self.model.save(str(Path(self.best_model_save_path) / "best_model"))
        if self._vec_normalize is not None:
            self._vec_normalize.save(self.best_model_save_path + "_vecnorm.pkl")
        if self._onnx_path is not None:
            self._try_export_onnx()

    def _try_export_onnx(self) -> None:
        from network.export import export_to_onnx

        assert self._onnx_path is not None  # only called under this guard
        vn_path = Path(self.best_model_save_path + "_vecnorm.pkl")
        try:
            # Load the freshly saved best_model.zip on CPU instead of deepcopying
            # self.model.policy (which also clones Adam's GPU momentum buffers).
            cpu_policy = type(self.model).load(
                str(Path(self.best_model_save_path) / "best_model"), device="cpu"
            ).policy
            export_to_onnx(
                cpu_policy,
                self._onnx_path,
                vecnorm_path=vn_path if vn_path.exists() else None,
            )
            self._export_failures = 0
        except Exception as exc:
            self._export_failures += 1
            if self._export_failures >= self._MAX_EXPORT_FAILURES:
                raise RuntimeError(
                    f"ONNX export failed {self._export_failures} consecutive times "
                    f"— the run would end with no deployable policy."
                ) from exc
            print(f"  [ONNX export failed ({self._export_failures}/"
                  f"{self._MAX_EXPORT_FAILURES}): {exc}]")
