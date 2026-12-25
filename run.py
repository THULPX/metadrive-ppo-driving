"""Reproduce MetaDrive's PPO example and compare lane-centered reward shaping."""

import argparse
import csv
import json
import os
from functools import partial
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gymnasium as gym
import numpy as np
import torch
from metadrive import MetaDriveEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

ROOT = Path(__file__).resolve().parent
TEST_START = 1000
TEST_SCENARIOS = 12
TEST_DENSITIES = (0.03, 0.10)


def environment_config(method, start_seed, count=None, density=None):
    reference = method == "reference"
    discrete = reference or method in {"scratch", "warm_start"}
    return {
        "map": "C" if discrete else "CC",
        "discrete_action": discrete,
        "discrete_throttle_dim": 3,
        "discrete_steering_dim": 3,
        "horizon": 500,
        "random_spawn_lane_index": not reference,
        "start_seed": start_seed,
        "num_scenarios": count if count is not None else (1 if reference else 12),
        "traffic_density": density if density is not None else (0 if reference else 0.03),
        "accident_prob": 0,
        "use_render": False,
        "show_interface": False,
        "log_level": 50,
        "use_lateral_reward": method == "lane_reward",
    }


class ScenarioSampler(gym.Wrapper):
    """Translate Gym's RNG seed into a draw from the configured scenario split."""

    def __init__(self, env, start_seed, count):
        super().__init__(env)
        self.start_seed = start_seed
        self.count = count
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        scenario = self.rng.integers(self.start_seed, self.start_seed + self.count)
        return self.env.reset(seed=int(scenario))


def training_environment(method):
    config = environment_config(method, 5 if method == "reference" else 100)
    return Monitor(ScenarioSampler(MetaDriveEnv(config), config["start_seed"], config["num_scenarios"]))


class EpisodeLog(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.rollouts = 0

    def _on_step(self):
        for info in self.locals["infos"]:
            episode = info.get("episode")
            if episode:
                self.rows.append({
                    "step": self.num_timesteps,
                    "return": episode["r"],
                    "length": episode["l"],
                    "success": int(info.get("arrive_dest", False)),
                })
        return True

    def _on_rollout_end(self):
        self.rollouts += 1
        if self.rollouts % 8 == 0:
            recent = self.rows[-25:]
            finished = sum(row["success"] for row in recent)
            print(f"  {self.num_timesteps:,} steps, {finished}/{len(recent)} recent episodes finished", flush=True)


def save_rows(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def road_segments(env):
    lines = []
    network = env.current_map.road_network
    for neighbors in network.graph.values():
        for lanes in neighbors.values():
            for lane in lanes:
                for offset in (-lane.width / 2, lane.width / 2):
                    points = [lane.position(float(s), offset)
                              for s in np.linspace(0, lane.length, max(3, int(lane.length / 2)))]
                    lines.append(np.asarray(points, dtype=float).tolist())
    return lines


def evaluate(model, method, train_seed, folder, save_all=False, env_factory=None,
             start_override=None):
    reference = method == "reference"
    transfer = method in {"scratch", "warm_start", "zero_shot"} or env_factory is not None
    test_start = 5 if reference else (2000 if transfer else TEST_START)
    if start_override is not None:
        test_start = start_override
    count = 1 if reference else TEST_SCENARIOS
    densities = (0,) if reference else TEST_DENSITIES
    rows, trajectories = [], []
    for density in densities:
        # Both compared policies use the standard reward and identical scenarios at evaluation.
        eval_method = "reference" if reference else ("scratch" if transfer else "ppo")
        config = environment_config(eval_method, test_start, count, density)
        env = env_factory(config) if env_factory else MetaDriveEnv(config)
        sim = env.unwrapped
        try:
            for test_seed in range(test_start, test_start + count):
                obs, _ = env.reset(seed=test_seed)
                route = [np.asarray(sim.agent.position, dtype=float).tolist()]
                commands = []
                lateral_error, speeds = [], []
                total_return, meta, collided, out_of_road = 0.0, {}, False, False
                for step in range(1, 501):
                    action, _ = model.predict(obs, deterministic=True)
                    act = int(action) if reference or transfer else action
                    if transfer:
                        commands.append(act)
                    obs, reward, terminated, truncated, meta = env.step(act)
                    total_return += float(reward)
                    collided |= bool(meta.get("crash_vehicle") or meta.get("crash_object")
                                     or meta.get("crash_building") or meta.get("crash_human"))
                    out_of_road |= bool(meta.get("out_of_road"))
                    lane = sim.agent.lane
                    if lane is not None:
                        _, lateral = lane.local_coordinates(sim.agent.position)
                        lateral_error.append(float(lateral))
                    speeds.append(float(sim.agent.speed_km_h))
                    route.append(np.asarray(sim.agent.position, dtype=float).tolist())
                    if terminated or truncated:
                        break
                rows.append({
                    "method": method, "train_seed": train_seed, "scenario_seed": test_seed,
                    "traffic_density": density, "success": int(meta.get("arrive_dest", False)),
                    "collision": int(collided), "out_of_road": int(out_of_road),
                    "completion": float(meta.get("route_completion", 0)),
                    "lateral_rmse_m": float(np.sqrt(np.mean(np.square(lateral_error)))),
                    "mean_speed_kmh": float(np.mean(speeds)), "steps": step,
                    "eval_return": total_return,
                })
                if save_all or test_seed in {test_start, test_start + 1, test_start + 2}:
                    trajectories.append({
                        "scenario": test_seed, "traffic_density": density,
                        "road": road_segments(sim), "route": route, "actions": commands,
                        "speeds": speeds,
                    })
        finally:
            env.close()
    save_rows(folder / "eval.csv", rows)
    (folder / "trajectories.json").write_text(json.dumps(trajectories), encoding="utf-8")
    print(f"{method}/{train_seed}: {sum(row['success'] for row in rows)}/{len(rows)} finished", flush=True)


def run(method, seed, steps, workers, folder, reference_checkpoint):
    folder.mkdir(parents=True, exist_ok=True)
    funcs = [partial(training_environment, method) for _ in range(workers)]
    env = SubprocVecEnv(funcs, start_method="spawn") if workers > 1 else DummyVecEnv(funcs)
    callback = EpisodeLog()
    try:
        model = PPO(
            "MlpPolicy", env, n_steps=4096 if method == "reference" else 512,
            seed=seed, device="cpu", verbose=0,
        )
        if method == "warm_start":
            pretrained = PPO.load(reference_checkpoint, device="cpu")
            model.policy.load_state_dict(pretrained.policy.state_dict())
        print(f"Training {method}/{seed}: requested {steps:,} steps on {workers} workers", flush=True)
        started = perf_counter()
        model.learn(total_timesteps=steps, callback=callback)
        elapsed = perf_counter() - started
        model.save(folder / "policy.zip")
        save_rows(folder / "train.csv", callback.rows)
        metadata = {
            "method": method, "train_seed": seed, "requested_steps": steps,
            "realized_steps": model.num_timesteps, "workers": workers, "wall_seconds": elapsed,
        }
        if method == "warm_start":
            metadata["reference_policy"] = reference_checkpoint.name
        (folder / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Trained {model.num_timesteps:,} steps in {elapsed:.1f}s", flush=True)
    finally:
        env.close()
    evaluate(model, method, seed, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("reference", "ppo", "lane_reward", "both",
                                             "scratch", "warm_start", "transfer"), default="both")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--reference-checkpoint", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or (args.steps is not None and args.steps < 1):
        parser.error("steps and workers must be positive")
    torch.set_num_threads(1)
    if args.method == "both":
        methods = ("ppo", "lane_reward")
    elif args.method == "transfer":
        methods = ("scratch", "warm_start")
    else:
        methods = (args.method,)
    if "warm_start" in methods and (not args.reference_checkpoint or not args.reference_checkpoint.is_file()):
        parser.error("warm-start runs require --reference-checkpoint PATH to the official PPO policy")
    for method in methods:
        steps = args.steps or {"reference": 300_000, "scratch": 65_536, "warm_start": 65_536}.get(method, 196_608)
        run(method, args.seed, steps, args.workers, args.output / f"{method}-{args.seed}", args.reference_checkpoint)


if __name__ == "__main__":
    main()
