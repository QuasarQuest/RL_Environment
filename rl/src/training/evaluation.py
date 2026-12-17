"""Batched, seeded policy evaluation on the Rust BatchVecEnv.

One evaluation = one full episode in each of `n_episodes` parallel envs. Env i is
seeded `seed + i`, so a given (config, n_episodes, seed) always starts on the same
maps: repeated evaluations during training, the greedy baseline and a random policy
are all scored on identical map sets. (Item respawns still depend on the agent's
actions, so episodes diverge once play starts.)

Used by the eval-best callback (training/callbacks/eval.py) and rl/scripts/evaluate.py.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from env.batch_vec_env import BatchVecEnv
from network.extractor import ACTION_SIZE

#: Picks one action per env from (obs (n, OBS_TOTAL), masks (n, ACTION_SIZE) bool, env).
ActionFn = Callable[[np.ndarray, np.ndarray, BatchVecEnv], np.ndarray]


@dataclass
class EvalResult:
    scores: np.ndarray     # final game score per episode
    rewards: np.ndarray    # undiscounted, unnormalized episode return
    lengths: np.ndarray    # decisions (options) per episode
    collapsed: np.ndarray  # map regions emptied during the episode (renewable gold)
    stock: np.ndarray      # gold left on the map at episode end

    @property
    def mean_score(self) -> float:
        return float(self.scores.mean())

    def score_ci95(self, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
        """Bootstrap 95% confidence interval of the mean score."""
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(self.scores), size=(n_boot, len(self.scores)))
        means = self.scores[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        return float(lo), float(hi)


def run_episodes(
    act: ActionFn,
    config_path: str,
    n_episodes: int,
    seed: int,
    env: BatchVecEnv | None = None,
) -> EvalResult:
    """Play exactly one episode per env and collect score / return / length.

    Pass a pre-created ``BatchVecEnv`` (with ``num_envs == n_episodes``) to reuse
    its pinned host buffers across repeated evaluations; it will be reseeded in
    place and left open for the caller.
    """
    owns_env = env is None
    if env is None:
        env = BatchVecEnv(n_episodes, config_path, seed=seed)
    else:
        if env.num_envs != n_episodes:
            raise ValueError(f"eval env has {env.num_envs} envs, expected {n_episodes}")
        env.seed(seed, force=True)
    obs = env.reset()
    finished = np.zeros(n_episodes, dtype=bool)
    scores = np.zeros(n_episodes, dtype=np.float64)
    rewards = np.zeros(n_episodes, dtype=np.float64)
    lengths = np.zeros(n_episodes, dtype=np.int64)
    collapsed = np.zeros(n_episodes, dtype=np.int64)
    stock = np.zeros(n_episodes, dtype=np.int64)
    while not finished.all():
        actions = np.asarray(act(obs, env.action_masks(), env), dtype=np.int64)
        env.step_async(actions)
        obs, _, dones, infos = env.step_wait()
        # Envs that already finished keep playing (auto-reset) but are not recorded.
        for i in np.flatnonzero(dones & ~finished):
            scores[i] = infos[i]["score"]
            rewards[i] = infos[i]["episode"]["r"]
            lengths[i] = infos[i]["episode"]["l"]
            collapsed[i] = infos[i]["collapsed_regions"]
            stock[i] = infos[i]["gold_stock"]
            finished[i] = True
    if owns_env:
        env.close()
    return EvalResult(scores=scores, rewards=rewards, lengths=lengths, collapsed=collapsed, stock=stock)


# ── Policies ───────────────────────────────────────────────────────────────────

def greedy_policy(reserve: int = 0) -> ActionFn:
    """The Rust greedy baseline bot (sim/src/engine/greedy.rs). `reserve` > 0: the
    sustainable variant that leaves that many gold pieces in every map region."""
    out: np.ndarray | None = None

    def act(obs: np.ndarray, masks: np.ndarray, env: BatchVecEnv) -> np.ndarray:
        nonlocal out
        if out is None or len(out) != env.num_envs:
            out = np.zeros(env.num_envs, dtype=np.uint32)
        env.batch.greedy_actions_into(out, reserve)
        return out

    return act


def random_policy(seed: int = 0) -> ActionFn:
    """Uniformly random valid action (Wait is always valid, so a choice always exists)."""
    rng = np.random.default_rng(seed)

    def act(obs: np.ndarray, masks: np.ndarray, env: BatchVecEnv) -> np.ndarray:
        noise = rng.random((len(masks), ACTION_SIZE))
        noise[~masks] = -1.0
        return noise.argmax(axis=1)

    return act


def model_policy(model, deterministic: bool = True, obs_transform=None) -> ActionFn:
    """An SB3 (Maskable)PPO model. `obs_transform` applies VecNormalize obs stats if used."""
    from sb3_contrib import MaskablePPO

    maskable = isinstance(model, MaskablePPO)

    def act(obs: np.ndarray, masks: np.ndarray, env: BatchVecEnv) -> np.ndarray:
        x = obs_transform(obs) if obs_transform is not None else obs
        if maskable:
            actions, _ = model.predict(x, action_masks=masks, deterministic=deterministic)
        else:
            actions, _ = model.predict(x, deterministic=deterministic)
        return actions

    return act
