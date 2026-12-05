"""Train G1 walking using PPO. Run with your configured Isaac Lab Python."""

import argparse
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--iterations", type=int, default=1500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--checkpoint", type=Path, help="Resume training from this checkpoint.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs < 1 or args.iterations < 1:
    parser.error("--num_envs and --iterations must be positive")
app = AppLauncher(args).app

# Simulation-dependent imports must follow AppLauncher.
from rsl_rl.runners import OnPolicyRunner
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from unirl.environment import EnvironmentConfig
from unirl.training import TrainingConfig


def main():
    environment = EnvironmentConfig()
    training = TrainingConfig()
    environment.scene.num_envs = args.num_envs
    environment.seed = training.seed = args.seed
    environment.sim.device = args.device or environment.sim.device
    training.device = environment.sim.device
    training.max_iterations = args.iterations
    training.logger = "tensorboard"
    output = ROOT / "logs" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    output.mkdir(parents=True)
    environment.log_dir = str(output)
    env = ManagerBasedRLEnv(cfg=environment)
    try:
        env = RslRlVecEnvWrapper(env, clip_actions=training.clip_actions)
        runner = OnPolicyRunner(env, training.to_dict(), log_dir=str(output), device=training.device)
        if args.checkpoint:
            runner.load(str(args.checkpoint.resolve()))
        dump_yaml(str(output / "environment.yaml"), environment)
        dump_yaml(str(output / "training.yaml"), training)
        print(f"Training logs: {output}")
        runner.learn(num_learning_iterations=training.max_iterations, init_at_random_ep_len=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
