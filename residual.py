"""Lane tracking and car following with a learned discrete PPO residual."""
from run import (gym, np, torch, PPO, MetaDriveEnv, Monitor, ScenarioSampler, ROOT,
                 EpisodeLog, SubprocVecEnv, environment_config, evaluate, save_rows)
from metadrive.policy.idm_policy import FrontBackObjects
from metadrive.component.vehicle.PID_controller import PIDController
from metadrive.utils.math import wrap_to_pi
import argparse
import json
import time


def decode(action):
    return (int(action) % 3 - 1) * 0.035, (24., 32., 44.)[int(action)//3]


def car_follow(speed, target_kmh, distance, closing):
    free = 1 - (max(speed, 0.) * 3.6 / target_kmh) ** 6
    gap = 6.0 + max(0., speed * 1.4 + speed * closing / 4.5)
    return float(np.clip(free - (gap / max(0.1, distance))**2, -1., 1.))


class Residual(gym.ActionWrapper):
    def __init__(self, config):
        super().__init__(MetaDriveEnv({**config, "discrete_action": False}))
        self.action_space = gym.spaces.Discrete(9)

    def reset(self, **kwargs):
        self.heading = PIDController(1.7, .01, 3.5)
        self.lateral = PIDController(.3, .002, .05)
        return self.env.reset(**kwargs)

    def action(self, action):
        steer_delta, target = decode(action)
        v = self.env.agent
        lane = v.lane
        s, y = lane.local_coordinates(v.position)
        angle = wrap_to_pi(lane.heading_theta_at(s+1.) - v.heading_theta)
        steering = self.heading.get_result(-angle) + self.lateral.get_result(-y)
        nearby = v.lidar.get_surrounding_objects(v)
        objects = FrontBackObjects.get_find_front_back_objs(
            [o for o in nearby if getattr(o, "lane", None) is not None],
            lane, v.position, 55.)
        front = objects.front_object()
        distance = objects.front_min_distance() if front is not None else float("inf")
        closing = float(np.dot(v.velocity-front.velocity, v.heading)) if front is not None else 0.
        throttle = car_follow(v.speed, target, distance, closing)
        return np.array([np.clip(steering + steer_delta, -1., 1.), throttle], dtype=np.float32)


def curvature_of(lane):
    radius = getattr(lane, "radius", 0.)
    return 1. / abs(radius) if radius else 0.


class Adaptive(Residual):
    """PPO chooses cruise speed, with a projected lateral acceleration cost in training only."""
    def __init__(self, config, training=False):
        super().__init__(config)
        self.training = training
        self.observation_space = gym.spaces.Box(-5., 5., shape=(6,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(3)

    def state(self):
        v = self.env.agent
        lane = v.lane
        s, y = lane.local_coordinates(v.position)
        following = v.navigation.next_ref_lanes
        curvature = curvature_of(lane)
        if following and lane.length-s < 16.:
            nxt = following[min(lane.index[-1], len(following)-1)]
            curvature = max(curvature, curvature_of(nxt))
        self.kappa = curvature
        nearby = v.lidar.get_surrounding_objects(v)
        objects = FrontBackObjects.get_find_front_back_objs(
            [o for o in nearby if getattr(o, "lane", None) is not None], lane, v.position, 55.)
        front = objects.front_object()
        closing = float(np.dot(v.velocity-front.velocity, v.heading)) if front is not None else 0.
        angle = wrap_to_pi(lane.heading_theta_at(s+1.) - v.heading_theta)
        return np.clip(np.array([v.speed/12, curvature*40, y, angle,
                       objects.front_min_distance()/55, closing/12], dtype=np.float32), -5., 5.)

    def reset(self, **kwargs):
        _, info = super().reset(**kwargs)
        return self.state(), info

    def step(self, action):
        command = int(action)*3 + 1
        accel = self.kappa * (decode(command)[1]/3.6)**2
        _, reward, done, truncated, info = super().step(command)
        if self.training:
            reward += self.shaping(command, accel)
        return self.state(), reward, done, truncated, info

    def shaping(self, command, accel):
        return -0.30 - 0.6 * max(0., accel - 2.5)


class Pace(Adaptive):
    def shaping(self, command, accel):
        # Penalize inefficient target speeds on straights and high projected
        # lateral acceleration in curves. Evaluation always uses the stock reward.
        return 0.9 * (decode(command)[1]/44. - 1.) - 0.55 * max(0., accel - 3.2)


class Cruise(Adaptive):
    def shaping(self, command, accel):
        return (decode(command)[1]-44.)/20. - min(6., 1.2*max(0., accel-2.5))


FACTORIES = {"residual": Residual, "adaptive": Adaptive, "pace": Pace, "cruise": Cruise}


def make_env(method):
    cfg = environment_config("scratch", 100)
    base = Residual(cfg) if method == "residual" else FACTORIES[method](cfg, training=True)
    return Monitor(ScenarioSampler(base, 100, 12))


class Fixed:
    def __init__(self, action):
        self.action = action

    def predict(self, obs, deterministic=True):
        return self.action, None


def train(seed, out, method):
    from functools import partial
    out.mkdir(exist_ok=True, parents=True)
    env = SubprocVecEnv([partial(make_env, method)]*2, start_method="spawn")
    try:
        start = time.perf_counter()
        cb = EpisodeLog()
        kwargs = dict(gamma=0.95, ent_coef=0.01) if method == "pace" else {}
        if method == "cruise":
            kwargs = dict(gamma=.8, ent_coef=.03)
        model = PPO("MlpPolicy", env, n_steps=512, seed=seed, device="cpu", **kwargs)
        model.learn(total_timesteps=65536, callback=cb)
        model.save(out/"policy.zip")
        save_rows(out/"train.csv", cb.rows)
        info = dict(seed=seed, workers=2, realized_steps=model.num_timesteps,
                    seconds=time.perf_counter()-start, pretraining=0)
        (out/"run.json").write_text(json.dumps(info, indent=2))
    finally:
        env.close()
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--method", choices=[*FACTORIES,"fixed32","fixed44","warm_start"], default="cruise")
    p.add_argument("--blind-only", action="store_true")
    p.add_argument("--evaluate-only", action="store_true")
    p.add_argument("--holdout-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    method, seed = args.method, args.seed
    root = ROOT/"results"/"v2"
    out = root/f"{method}-{seed}"
    factory = Residual
    if method in FACTORIES:
        factory = FACTORIES[method]
        model = PPO.load(out/"policy.zip", device="cpu") if args.evaluate_only or args.holdout_only or args.blind_only else train(seed, out, method)
    elif method == "warm_start":
        model = PPO.load(ROOT/f"results/transfer/warm_start-{seed}/policy.zip", device="cpu")
        factory = None
    else:
        model = Fixed(4 if method=="fixed32" else 7)
    splits = [(2000, out), (3000, root/"extra"/out.name), (4000, root/"holdout"/out.name)]
    if args.blind_only:
        splits = [(5000, root/"blind"/out.name)]
    for start, folder in splits:
        if args.holdout_only and start != 4000:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        evaluate(model, method, seed, folder, save_all=True, env_factory=factory, start_override=start)


if __name__=="__main__":
    main()

