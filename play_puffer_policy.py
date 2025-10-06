#!/usr/bin/env python3
"""Play Puffer-trained policy in IsaacLab with visualization (RSL-RL compatible)."""

import argparse
import os
import time
import torch
from pathlib import Path

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Play PufferLib-trained policy in IsaacLab.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during playback.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--checkpoint", type=str, default="logs/exports/policy.pt", help="Path to JIT policy checkpoint.")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time for visualization.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app (with rendering if not headless)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
from isaaclab_tasks.direct.cartpole.cartpole_env import CartpoleEnv, CartpoleEnvCfg
from isaaclab.utils.dict import print_dict

def main():
    """Play PufferLib policy in IsaacLab environment."""

    print("=" * 60)
    print("PLAYING PUFFER POLICY IN ISAACLAB")
    print("=" * 60)

    # Load the exported policy
    checkpoint_path = Path(args_cli.checkpoint)
    if not checkpoint_path.exists():
        print(f"[ERROR] Checkpoint not found at: {checkpoint_path}")
        print("       Please run: mise run train-puffer && mise run export")
        return

    print(f"[INFO] Loading policy from: {checkpoint_path}")
    policy = torch.jit.load(str(checkpoint_path), map_location=args_cli.device)
    policy.eval()

    # Create environment configuration
    env_cfg = CartpoleEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device

    # Set render settings for visualization
    if not args_cli.headless:
        env_cfg.sim.render_interval = 1  # Render every frame
        print("[INFO] Rendering enabled for visualization")

    # Create environment
    print(f"[INFO] Creating CartPole environment with {args_cli.num_envs} envs on {args_cli.device}")
    env = CartpoleEnv(cfg=env_cfg)

    # Wrap for video recording if requested
    if args_cli.video:
        video_dir = os.path.join(os.path.dirname(checkpoint_path), "videos")
        os.makedirs(video_dir, exist_ok=True)
        video_kwargs = {
            "video_folder": video_dir,
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording video...")
        print_dict(video_kwargs, nesting=4)
        # Note: Video recording requires additional setup with gymnasium wrappers

    # Get step time for real-time playback
    dt = env.step_dt

    # Reset environment
    obs, info = env.reset()
    print(f"[INFO] Environment reset. Starting playback...")

    # Tracking metrics
    episode_count = 0
    episode_length = 0
    episode_reward = 0.0
    total_episodes = []

    timestep = 0
    max_timesteps = args_cli.video_length if args_cli.video else float('inf')

    # Main simulation loop
    while simulation_app.is_running() and timestep < max_timesteps:
        start_time = time.time()

        # Run inference
        with torch.no_grad():
            # Get policy output (logits for discrete actions)
            logits = policy(obs["policy"])

            # Convert to discrete actions (0 or 1)
            discrete_actions = torch.argmax(logits, dim=-1)

            # Convert to continuous force [-1, 1] for IsaacLab CartPole
            actions = (discrete_actions.float() * 2.0 - 1.0).unsqueeze(-1)

        # Step environment
        obs, reward, terminated, truncated, info = env.step(actions)

        # Track metrics
        episode_length += 1
        episode_reward += reward[0].item() if reward.numel() > 0 else 0.0

        # Check for episode end
        done = (terminated | truncated).any()
        if done:
            print(f"[Episode {episode_count + 1}] Length: {episode_length}, Reward: {episode_reward:.2f}")
            total_episodes.append({
                'length': episode_length,
                'reward': episode_reward
            })

            episode_count += 1
            episode_length = 0
            episode_reward = 0.0

            # Reset if all environments are done
            if (terminated | truncated).all():
                obs, info = env.reset()

        timestep += 1

        # Time delay for real-time visualization
        if args_cli.real_time and not args_cli.headless:
            sleep_time = dt - (time.time() - start_time)
            if sleep_time > 0:
                time.sleep(sleep_time)

        # Print progress for headless mode
        if args_cli.headless and timestep % 100 == 0:
            print(f"[INFO] Timestep {timestep}: Episode {episode_count + 1}, Length {episode_length}")

    # Print summary statistics
    print("\n" + "=" * 60)
    print("PLAYBACK SUMMARY")
    print("=" * 60)

    if total_episodes:
        import numpy as np
        lengths = [ep['length'] for ep in total_episodes]
        rewards = [ep['reward'] for ep in total_episodes]

        print(f"Total Episodes: {len(total_episodes)}")
        print(f"Mean Episode Length: {np.mean(lengths):.2f} ± {np.std(lengths):.2f}")
        print(f"Mean Episode Reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
        print(f"Max Episode Length: {max(lengths)}")

        # Success metric for CartPole (195+ steps)
        successes = [l >= 195 for l in lengths]
        print(f"Success Rate (195+ steps): {np.mean(successes):.1%}")

    # Clean up
    env.close()
    print("\n[INFO] Playback complete!")


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()