"""Zero-copy BatchVecEnv ≡ the previous copy-based wrapper logic.

Steps the real BatchVecEnv (step_batch_into + reset_flagged_into, alternating pinned
obs buffers) and a reference built on the copy API (step_batch + reset_batch +
get_agents, as the wrapper worked before) with identical seeds and actions, and
compares every step's obs, rewards, dones, masks and infos. Also checks that the
array returned by step t is still intact after step t+1 (SB3 holds it as _last_obs).

    rl/.venv/bin/python rl/tests/test_batch_vec_env.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import atb

from env.batch_vec_env import BatchVecEnv
from network.extractor import ACTION_SIZE, OBS_TOTAL
from training.config import resolve_config_path

N_ENVS, N_STEPS, SEED = 24, 300, 5


class ReferenceEnv:
    def __init__(self, stage: int) -> None:
        self.b = atb.PyBatchEnv(N_ENVS, resolve_config_path(stage), SEED)
        self.ep_r = np.zeros(N_ENVS, dtype=np.float32)
        self.ep_l = np.zeros(N_ENVS, dtype=np.int32)

    def reset(self):
        return np.frombuffer(self.b.reset_all(), dtype=np.float32).reshape(N_ENVS, OBS_TOTAL).copy()

    def masks(self):
        return np.asarray(self.b.action_masks(), dtype=bool).reshape(N_ENVS, ACTION_SIZE)

    def step(self, actions):
        ba, rews, dones = self.b.step_batch(actions.tolist())
        obs = np.frombuffer(ba, dtype=np.float32).reshape(N_ENVS, OBS_TOTAL).copy()
        rews = np.array(rews, dtype=np.float32)
        dones = np.array(dones, dtype=bool)
        self.ep_r += rews
        self.ep_l += 1
        infos = [{} for _ in range(N_ENVS)]
        done_idx = np.where(dones)[0]
        collapsed = np.zeros(N_ENVS, dtype=np.uint32)
        stock = np.zeros(N_ENVS, dtype=np.uint32)
        self.b.regrowth_stats_into(collapsed, stock)
        for i in done_idx:
            infos[i]["terminal_observation"] = obs[i].copy()
            infos[i]["TimeLimit.truncated"] = True
            infos[i]["episode"] = {"r": float(self.ep_r[i]), "l": int(self.ep_l[i])}
            infos[i]["score"] = float(self.b.get_agents(int(i))[0][4])
            infos[i]["collapsed_regions"] = int(collapsed[i])
            infos[i]["gold_stock"] = int(stock[i])
            self.ep_r[i] = 0.0
            self.ep_l[i] = 0
        if len(done_idx) > 0:
            new = np.frombuffer(self.b.reset_batch(done_idx.tolist()), dtype=np.float32)
            obs[done_idx] = new.reshape(len(done_idx), OBS_TOTAL)
        return obs, rews, dones, infos


def compare_infos(a: list[dict], b: list[dict]) -> None:
    for x, y in zip(a, b, strict=True):
        assert x.keys() == y.keys()
        for k in x:
            if isinstance(x[k], np.ndarray):
                assert np.array_equal(x[k], y[k]), k
            else:
                assert x[k] == y[k], (k, x[k], y[k])


def test_batch_vec_env_equivalence() -> None:
    for stage in (1, 3):
        env = BatchVecEnv(N_ENVS, resolve_config_path(stage), stage=stage, seed=SEED)
        ref = ReferenceEnv(stage)
        obs, obs_ref = env.reset(), ref.reset()
        assert np.array_equal(obs, obs_ref)
        rng = np.random.default_rng(stage)
        episodes = 0
        for t in range(N_STEPS):
            m, m_ref = env.action_masks(), ref.masks()
            assert np.array_equal(m, m_ref), f"masks differ at step {t}"
            actions = np.array([rng.choice(np.flatnonzero(row)) for row in m], dtype=np.int64)
            prev, prev_copy = obs, obs.copy()
            env.step_async(actions)
            obs, rews, dones, infos = env.step_wait()
            obs_ref, rews_ref, dones_ref, infos_ref = ref.step(actions)
            assert np.array_equal(prev, prev_copy), f"previous step's obs was overwritten at step {t}"
            assert np.array_equal(obs, obs_ref), f"obs differ at step {t}"
            assert np.array_equal(rews, rews_ref), f"rewards differ at step {t}"
            assert np.array_equal(dones, dones_ref), f"dones differ at step {t}"
            assert np.array_equal(env.option_ticks(), np.asarray(ref.b.option_ticks(), dtype=np.float32))
            compare_infos(infos, infos_ref)
            episodes += int(dones.sum())
        assert episodes > 0, "no episode ended — resets untested"
        print(f"stage {stage}: {N_STEPS} steps, {episodes} episode ends — identical")


def test_batch_vec_env_reseed_replays_maps() -> None:
    env = BatchVecEnv(8, resolve_config_path(1), stage=1, seed=42)
    obs1 = env.reset().copy()
    env.seed(42, force=True)
    obs2 = env.reset().copy()
    assert np.array_equal(obs1, obs2), "force-reseeding with same seed should replay identical maps"
    env.close()


def main() -> None:
    test_batch_vec_env_equivalence()
    test_batch_vec_env_reseed_replays_maps()
    print("reseed replay OK")


if __name__ == "__main__":
    main()
