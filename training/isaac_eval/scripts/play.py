"""Evaluate PufferLib-trained policy in IsaacLab."""
import torch
import numpy as np
import argparse
import yaml
from pathlib import Path
from typing import Dict, Any

from cartpole_isaac.env import create_cartpole_isaac
from adapters.obs_action_mapping import Sim2SimAdapter


class IsaacEvaluator:
    """Evaluate policies in IsaacLab environment."""

    def __init__(
        self,
        policy_path: str,
        mapping_config_path: str,
        device: str = "cuda:0",
        num_envs: int = 32,
        headless: bool = True
    ):
        """Initialize evaluator.

        Args:
            policy_path: Path to exported JIT policy
            mapping_config_path: Path to sim2sim mapping config
            device: CUDA device
            num_envs: Number of parallel environments
            headless: Run without rendering
        """
        self.device = torch.device(device)

        # Load policy
        print(f"Loading policy from {policy_path}")
        self.policy = torch.jit.load(policy_path, map_location=self.device)
        self.policy.eval()

        # Load adapter
        self.adapter = Sim2SimAdapter(mapping_config_path)

        # Create environment
        self.env = create_cartpole_isaac(
            num_envs=num_envs,
            device=device,
            headless=headless
        )

    def evaluate(self, n_episodes: int = 100) -> Dict[str, float]:
        """Run evaluation episodes.

        Args:
            n_episodes: Number of episodes to evaluate

        Returns:
            Dictionary with evaluation metrics
        """
        episode_rewards = []
        episode_lengths = []
        successes = []

        episodes_completed = 0
        obs, _ = self.env.reset()
        episode_reward = torch.zeros(self.env.num_envs, device=self.device)
        episode_length = torch.zeros(self.env.num_envs, device=self.device)

        while episodes_completed < n_episodes:
            # Get action from policy
            with torch.no_grad():
                # Policy already has normalization embedded
                logits = self.policy(obs)
                # Convert logits to discrete actions
                action = torch.argmax(logits, dim=-1)

            # For CartPole, actions are discrete (0 or 1)
            # No scaling needed for discrete actions
            # Step environment
            obs, reward, terminated, truncated, info = self.env.step(action)

            # Track metrics
            episode_reward += reward
            episode_length += 1

            # Check for completed episodes
            done = terminated | truncated
            if done.any():
                for i in torch.where(done)[0]:
                    episode_rewards.append(episode_reward[i].item())
                    episode_lengths.append(episode_length[i].item())
                    # Cartpole is "solved" at 195+ steps
                    successes.append(episode_length[i].item() >= 195)
                    episodes_completed += 1

                    # Reset completed environments
                    episode_reward[i] = 0
                    episode_length[i] = 0

                    if episodes_completed >= n_episodes:
                        break

        # Calculate metrics
        metrics = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'success_rate': np.mean(successes),
            'max_reward': np.max(episode_rewards),
            'min_reward': np.min(episode_rewards)
        }

        return metrics


def validate_sim2sim_transfer(
    policy_path: Path,
    mapping_config_path: Path,
    n_episodes: int = 100,
    device: str = "cuda:0"
) -> Dict[str, float]:
    """Validate sim2sim transfer with detailed metrics.

    Args:
        policy_path: Path to exported policy
        mapping_config_path: Path to mapping configuration
        n_episodes: Number of evaluation episodes
        device: CUDA device

    Returns:
        Dictionary with validation metrics
    """
    print("=" * 60)
    print("SIM2SIM TRANSFER VALIDATION")
    print("=" * 60)
    print(f"Policy: {policy_path}")
    print(f"Config: {mapping_config_path}")
    print(f"Episodes: {n_episodes}")
    print("-" * 60)

    # Create evaluator
    evaluator = IsaacEvaluator(
        policy_path=str(policy_path),
        mapping_config_path=str(mapping_config_path),
        device=device,
        num_envs=min(32, n_episodes),  # Parallel evaluation
        headless=True
    )

    # Run evaluation
    metrics = evaluator.evaluate(n_episodes=n_episodes)

    # Display results
    print("\nEVALUATION RESULTS:")
    print("-" * 60)
    print(f"Success Rate:     {metrics['success_rate']:.2%}")
    print(f"Mean Reward:      {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
    print(f"Mean Episode Len: {metrics['mean_length']:.2f}")
    print(f"Max Reward:       {metrics['max_reward']:.2f}")
    print(f"Min Reward:       {metrics['min_reward']:.2f}")
    print("-" * 60)

    # Determine transfer quality
    if metrics['success_rate'] > 0.8:
        quality = "EXCELLENT"
    elif metrics['success_rate'] > 0.6:
        quality = "GOOD"
    elif metrics['success_rate'] > 0.4:
        quality = "ACCEPTABLE"
    else:
        quality = "POOR"

    print(f"\nTransfer Quality: {quality}")

    # Check for sim2sim gap
    sim_gap = 1.0 - metrics['success_rate']
    if sim_gap < 0.2:
        print(f"Sim2Sim Gap: {sim_gap:.1%} - Within acceptable range")
    else:
        print(f"Sim2Sim Gap: {sim_gap:.1%} - Consider adjusting normalization or mappings")

    print("=" * 60)

    return metrics


def main():
    """Main evaluation script."""
    parser = argparse.ArgumentParser(description="Evaluate policy in IsaacLab")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="logs/checkpoint_final.pt",
        help="Path to checkpoint or exported JIT policy"
    )
    parser.add_argument(
        "--mapping",
        type=str,
        default="../configs/sim2sim_mapping.yaml",
        help="Path to mapping configuration"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of evaluation episodes"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="CUDA device"
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Enable rendering"
    )
    args = parser.parse_args()

    # Resolve paths
    base_path = Path(__file__).parent
    project_root = base_path.parent.parent.parent  # Go up to project root

    # Try to find checkpoint in multiple locations
    if Path(args.checkpoint).is_absolute():
        policy_path = Path(args.checkpoint)
    elif (project_root / args.checkpoint).exists():
        policy_path = project_root / args.checkpoint
    elif (base_path / args.checkpoint).exists():
        policy_path = base_path / args.checkpoint
    else:
        policy_path = Path(args.checkpoint)

    mapping_path = base_path / args.mapping

    # Create default mapping if it doesn't exist
    if not mapping_path.exists():
        print(f"Creating default mapping config at {mapping_path}")
        mapping_path.parent.mkdir(parents=True, exist_ok=True)
        default_mapping = {
            'puffer_indices': [0, 1, 2, 3],
            'isaac_indices': [0, 1, 2, 3],
            'normalization': {
                'mean': [0.0, 0.0, 0.0, 0.0],
                'std': [1.0, 1.0, 1.0, 1.0]
            },
            'action_space': {
                'puffer': {
                    'type': 'continuous',
                    'shape': [1],
                    'range': [-1.0, 1.0]
                },
                'isaac': {
                    'type': 'continuous',
                    'shape': [1],
                    'range': [-100.0, 100.0]
                },
                'scale_factor': 100.0
            }
        }
        with open(mapping_path, 'w') as f:
            yaml.dump(default_mapping, f, default_flow_style=False)

    # Check if policy exists and determine type
    if not policy_path.exists():
        print(f"Policy/checkpoint not found at {policy_path}")
        print("\nTo use this script, you need either:")
        print("  1. A trained checkpoint: mise run train-puffer")
        print("  2. An exported JIT model: mise run export")
        print("\nFor the full pipeline: mise run sim2sim")
        return

    # Check if it's a checkpoint or exported model
    if policy_path.suffix == '.pt':
        try:
            # Try loading as JIT model first
            test_model = torch.jit.load(str(policy_path), map_location='cpu')
            print(f"Found exported JIT model at {policy_path}")
        except:
            # It's a checkpoint, need to export first
            print(f"Found checkpoint at {policy_path}")
            print("This appears to be a raw checkpoint, not an exported model.")
            print("\nExporting model for evaluation...")

            # Auto-export the checkpoint
            import subprocess
            import sys

            export_script = base_path.parent.parent / "puffer_train" / "scripts" / "export_policy.py"
            if export_script.exists():
                result = subprocess.run(
                    [sys.executable, str(export_script), "--checkpoint", str(policy_path)],
                    capture_output=True,
                    text=True
                )

                if result.returncode == 0:
                    # Try to find the exported model
                    export_dir = policy_path.parent / "exports"
                    if export_dir.exists():
                        jit_files = list(export_dir.glob("*_jit.pt"))
                        if jit_files:
                            policy_path = jit_files[-1]  # Use most recent
                            print(f"Using exported model: {policy_path}")
                        else:
                            print("Export succeeded but no JIT model found")
                            return
                    else:
                        print("Export succeeded but exports directory not found")
                        return
                else:
                    print("Failed to export model:")
                    print(result.stderr)
                    print("\nPlease run: mise run export")
                    return
            else:
                print("Export script not found.")
                print("Please run: mise run export")
                return

    # Run validation
    validate_sim2sim_transfer(
        policy_path=policy_path,
        mapping_config_path=mapping_path,
        n_episodes=args.episodes,
        device=args.device
    )


if __name__ == "__main__":
    main()