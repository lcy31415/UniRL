"""Play a trained G1 walking policy. Run with your configured Isaac Lab Python."""

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=0, help="Stop after this many steps; 0 runs until closed.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.checkpoint.is_file():
    parser.error(f"Checkpoint not found: {args.checkpoint}")
if args.num_envs < 1 or args.steps < 0:
    parser.error("--num_envs must be positive; --steps must be nonnegative")
app = AppLauncher(args).app

import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from unirl.environment import EnvironmentConfig
from unirl.training import TrainingConfig


def main():
    environment = EnvironmentConfig()
    training = TrainingConfig()
    environment.scene.num_envs = args.num_envs
    environment.sim.device = args.device or environment.sim.device
    training.device = environment.sim.device
    environment.observations.policy.enable_corruption = False
    environment.events.base_external_force_torque = None
    environment.events.push_robot = None
    environment.commands.base_velocity.ranges.lin_vel_x = (0.5, 0.5)
    environment.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    environment.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    environment.commands.base_velocity.heading_command = False
    environment.commands.base_velocity.rel_standing_envs = 0.0
    env = ManagerBasedRLEnv(cfg=environment)
    try:
        env = RslRlVecEnvWrapper(env, clip_actions=training.clip_actions)
        runner = OnPolicyRunner(env, training.to_dict(), log_dir=None, device=training.device)
        runner.load(str(args.checkpoint.resolve()))
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        network = getattr(runner.alg, "policy", None)
        if network is None:
            network = runner.alg.actor_critic
        observations = env.get_observations()
        step = 0
        while app.is_running() and (not args.steps or step < args.steps):
            started = time.monotonic()
            with torch.inference_mode():
                actions = policy(observations)
                observations, _, dones, _ = env.step(actions)
                network.reset(dones)
            step += 1
            if not args.headless:
                time.sleep(max(0.0, env.unwrapped.step_dt - (time.monotonic() - started)))
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
