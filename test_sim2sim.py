#!/usr/bin/env python3
"""Test sim2sim pipeline using IsaacLab's AppLauncher pattern."""

import argparse
import torch
import numpy as np
from pathlib import Path

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Test sim2sim pipeline with CartPole.")
parser.add_argument("--num_envs", type=int, default=4, help="Number of environments to spawn.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

print("[DEBUG] About to import IsaacLab modules...")
from isaaclab.envs import DirectRLEnv
from isaaclab_tasks.direct.cartpole.cartpole_env import CartpoleEnv, CartpoleEnvCfg
print("[DEBUG] Successfully imported IsaacLab modules")

def main():
    """Main function."""
    print("=" * 60)
    print("TESTING SIM2SIM PIPELINE")
    print("=" * 60)

    # create environment configuration
    env_cfg = CartpoleEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device

    # setup RL environment
    env = CartpoleEnv(cfg=env_cfg)
    print(f"✅ Environment created with {args_cli.num_envs} envs")

    # Load policy
    print("\nLoading exported policy...")
    policy_path = Path("logs/exports/policy.pt")
    if not policy_path.exists():
        print(f"❌ No policy found at {policy_path}")
        print("   Please run: mise run train-puffer && mise run export")
        env.close()
        return

    policy = torch.jit.load(str(policy_path), map_location=args_cli.device)
    policy.eval()
    print(f"✅ Policy loaded from {policy_path}")

    # Run evaluation
    print("\nRunning evaluation...")
    n_episodes = 10
    episode_rewards = []
    episode_lengths = []

    obs, info = env.reset()
    episode_reward = torch.zeros(env.num_envs, device=args_cli.device)
    episode_length = torch.zeros(env.num_envs, device=args_cli.device)
    episodes_completed = 0

    count = 0
    max_steps = 500 * n_episodes

    while episodes_completed < n_episodes and count < max_steps:
        with torch.no_grad():
            # Policy outputs logits for discrete actions
            logits = policy(obs["policy"])
            # Convert to discrete actions (0 or 1)
            discrete_actions = torch.argmax(logits, dim=-1)
            # Convert to continuous force [-1, 1] for IsaacLab CartPole
            actions = (discrete_actions.float() * 2.0 - 1.0).unsqueeze(-1)

        # Step environment
        obs, reward, terminated, truncated, info = env.step(actions)

        episode_reward += reward
        episode_length += 1
        count += 1

        # Check for completed episodes
        done = terminated | truncated
        if done.any():
            for i in range(env.num_envs):
                if done[i]:
                    episode_rewards.append(episode_reward[i].item())
                    episode_lengths.append(episode_length[i].item())
                    episodes_completed += 1

                    # Reset
                    episode_reward[i] = 0
                    episode_length[i] = 0

                    if episodes_completed >= n_episodes:
                        break

    # Display results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    if episode_rewards:
        print(f"Episodes completed: {len(episode_rewards)}")
        print(f"Mean Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
        print(f"Mean Length: {np.mean(episode_lengths):.2f}")
        print(f"Max Length: {max(episode_lengths):.0f}")

        # Success metric for CartPole (195+ steps)
        successes = [l >= 195 for l in episode_lengths]
        print(f"Success Rate (195+ steps): {np.mean(successes):.1%}")

    # close the environment
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()