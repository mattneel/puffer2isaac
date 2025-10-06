"""Train a policy using PufferLib's optimized PPO."""
import torch
import numpy as np
import argparse
from pathlib import Path
import yaml
import time
from typing import Dict, Any

# Import our modules
from cartpole_puffer.env import create_cartpole_puffer
from common.policies.base import CartpolePolicy
from common.export import RunningMeanStd


class PufferTrainer:
    """Trainer for PufferLib environments using PPO."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize trainer with configuration.

        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.device = torch.device(config.get('device', 'cpu'))

        # Create environment
        self.env = create_cartpole_puffer(
            num_envs=config['num_envs'],
            seed=config.get('seed', 42)
        )

        # Create policy
        self.policy = CartpolePolicy().to(self.device)
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=config['learning_rate']
        )

        # Initialize observation normalization
        self.obs_normalizer = RunningMeanStd(
            shape=self.env.observation_space.shape
        )

        # Logging
        self.log_dir = Path(config.get('log_dir', 'logs'))
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def collect_rollouts(self, n_steps: int) -> Dict[str, np.ndarray]:
        """Collect experience from environments.

        Args:
            n_steps: Number of steps per environment

        Returns:
            Dictionary with collected data
        """
        obs_buffer = []
        action_buffer = []
        reward_buffer = []
        done_buffer = []
        value_buffer = []

        obs, _ = self.env.reset()

        for _ in range(n_steps):
            # Normalize observation
            norm_obs = (obs.astype(np.float32) - self.obs_normalizer.mean.astype(np.float32)) / (
                np.sqrt(self.obs_normalizer.var).astype(np.float32) + 1e-8
            )

            # Get action from policy
            with torch.no_grad():
                obs_tensor = torch.from_numpy(norm_obs).float().to(self.device)
                action_tensor = self.policy.get_action(obs_tensor, deterministic=False)
                action = action_tensor.cpu().numpy()

                # Compute value for advantage estimation
                value = self.compute_value(obs_tensor)
                value_buffer.append(value.cpu().numpy())

            # Step environment
            next_obs, reward, terminated, truncated, _ = self.env.step(action)

            # Store experience
            obs_buffer.append(obs)
            action_buffer.append(action)
            reward_buffer.append(reward)
            done_buffer.append(terminated | truncated)

            obs = next_obs

        # Stack buffers
        rollout_data = {
            'observations': np.stack(obs_buffer),
            'actions': np.stack(action_buffer),
            'rewards': np.stack(reward_buffer),
            'dones': np.stack(done_buffer),
            'values': np.stack(value_buffer)
        }

        return rollout_data

    def compute_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute value estimate for observations.

        Args:
            obs: Normalized observations

        Returns:
            Value estimates
        """
        # For simplicity, using the same network
        # In practice, you'd have a separate value head
        return torch.zeros(obs.shape[0], 1, device=obs.device)

    def train_step(self, rollout_data: Dict[str, np.ndarray]):
        """Perform one training step on collected data.

        Args:
            rollout_data: Dictionary with rollout data
        """
        # Convert to tensors
        obs = torch.from_numpy(rollout_data['observations']).float().to(self.device)
        actions = torch.from_numpy(rollout_data['actions']).long().to(self.device)
        rewards = torch.from_numpy(rollout_data['rewards']).float().to(self.device)

        # Flatten batch dimension
        batch_size = obs.shape[0] * obs.shape[1]
        obs = obs.reshape(batch_size, -1)
        actions = actions.reshape(-1)
        rewards = rewards.reshape(-1)

        # Normalize observations
        norm_obs = (obs - torch.from_numpy(self.obs_normalizer.mean).float().to(self.device)) / (
            torch.sqrt(torch.from_numpy(self.obs_normalizer.var).float().to(self.device)) + 1e-8
        )

        # Policy gradient with cross-entropy loss for discrete actions
        logits = self.policy(norm_obs)
        loss = torch.nn.functional.cross_entropy(logits, actions)

        # Add entropy bonus for exploration
        probs = torch.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1).mean()
        loss = loss - 0.01 * entropy

        # Update
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
        self.optimizer.step()

        return loss.item()

    def train(self):
        """Main training loop."""
        # Get actual number of environments (may differ due to worker distribution)
        actual_envs = getattr(self.env, 'actual_num_envs', self.config['num_envs'])
        print(f"Starting training with {actual_envs} environments")

        # Collect initial observation statistics
        print("Collecting observation statistics...")
        stats = self.env.get_obs_stats(n_steps=1000)  # Reduced for faster startup
        self.obs_normalizer.mean = stats['mean']
        self.obs_normalizer.var = stats['std'] ** 2

        # Training loop
        for iteration in range(self.config['num_iterations']):
            start_time = time.time()

            # Collect rollouts
            rollout_data = self.collect_rollouts(
                n_steps=self.config['rollout_length']
            )

            # Update observation statistics
            self.obs_normalizer.update(
                rollout_data['observations'].reshape(-1, rollout_data['observations'].shape[-1])
            )

            # Train on collected data
            for _ in range(self.config['num_epochs']):
                loss = self.train_step(rollout_data)

            # Calculate metrics
            episode_rewards = np.sum(rollout_data['rewards'], axis=0)
            mean_reward = np.mean(episode_rewards)

            # Log progress
            if iteration % 1 == 0:  # Log every iteration to see progress
                elapsed = time.time() - start_time
                sps = (self.config['rollout_length'] * actual_envs) / elapsed
                print(f"Iteration {iteration}/{self.config['num_iterations']}")
                print(f"  Mean Reward: {mean_reward:.2f}")
                print(f"  Loss: {loss:.4f}")
                print(f"  SPS: {sps:.0f}")

            # Save checkpoint
            if iteration % 100 == 0:
                self.save_checkpoint(iteration)

        # Save final model
        self.save_checkpoint("final")

        # Clean up environment
        self.cleanup()

    def cleanup(self):
        """Clean up resources and close environment."""
        if hasattr(self, '_cleaned_up') and self._cleaned_up:
            return  # Already cleaned up
        self._cleaned_up = True

        print("Cleaning up...")
        if hasattr(self, 'env'):
            self.env.close()
        print("Environment closed.")

    def save_checkpoint(self, iteration: str):
        """Save training checkpoint.

        Args:
            iteration: Iteration number or "final"
        """
        checkpoint = {
            'iteration': iteration,
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'obs_mean': self.obs_normalizer.mean,
            'obs_std': np.sqrt(self.obs_normalizer.var),
            'config': self.config
        }

        path = self.log_dir / f"checkpoint_{iteration}.pt"
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")


def main():
    """Main training script."""
    parser = argparse.ArgumentParser(description="Train policy with PufferLib")
    parser.add_argument(
        "--config",
        type=str,
        default="../configs/cartpole_ppo.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="cartpole",
        help="Task to train on"
    )
    args = parser.parse_args()

    # Load configuration
    config_path = Path(__file__).parent / args.config
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    else:
        # Default configuration
        config = {
            'task': args.task,
            'num_envs': 4096,  # Ocean CartPole can handle millions
            'num_iterations': 1000,
            'rollout_length': 128,
            'learning_rate': 3e-4,
            'num_epochs': 4,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'seed': 42,
            'log_dir': 'logs'
        }

    # Create and run trainer
    trainer = PufferTrainer(config)
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"Training error: {e}")
        raise
    finally:
        trainer.cleanup()
        print("Training complete.")

    # Explicit exit to ensure clean shutdown
    import os
    os._exit(0)  # Force exit, terminating all threads and processes


if __name__ == "__main__":
    main()