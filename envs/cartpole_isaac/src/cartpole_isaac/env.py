"""IsaacLab Cartpole environment wrapper for sim2sim transfer."""
import torch
import numpy as np
from typing import Optional, Dict, Any, Tuple
import gymnasium as gym


class CartpoleIsaacEnv:
    """Cartpole environment using IsaacLab for GPU-accelerated physics."""

    def __init__(
        self,
        num_envs: int = 32,
        device: str = "cuda:0",
        headless: bool = True
    ):
        """Initialize IsaacLab Cartpole environment.

        Args:
            num_envs: Number of parallel environments on GPU
            device: CUDA device
            headless: Run without rendering
        """
        self.num_envs = num_envs
        self.device = device
        self.headless = headless

        # Import IsaacLab CartPole directly (Isaac Sim must be initialized first)
        from isaaclab_tasks.direct.cartpole.cartpole_env import CartpoleEnv, CartpoleEnvCfg

        # Create config
        cfg = CartpoleEnvCfg()
        cfg.scene.num_envs = num_envs
        cfg.sim.device = device

        # Create the environment
        self.env = CartpoleEnv(cfg)

        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space

    class TensorWrapper(gym.Wrapper):
        """Convert numpy arrays to tensors for compatibility."""

        def reset(self, **kwargs):
            obs, info = self.env.reset(**kwargs)
            return torch.from_numpy(obs).float(), info

        def step(self, action):
            if isinstance(action, torch.Tensor):
                action = action.cpu().numpy()
            obs, reward, terminated, truncated, info = self.env.step(action)
            return (
                torch.from_numpy(obs).float(),
                torch.tensor(reward).float(),
                torch.tensor(terminated).bool(),
                torch.tensor(truncated).bool(),
                info
            )

    def reset(
        self,
        seed: Optional[int] = None
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Reset all environments.

        Args:
            seed: Random seed

        Returns:
            Tuple of (observations as tensor, info dict)
        """
        if seed is not None:
            self.env.seed(seed)

        obs, info = self.env.reset()

        # Ensure tensor format
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs).float()

        return obs.to(self.device), info

    def step(
        self,
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        """Step all environments.

        Args:
            actions: Actions for each environment as tensor

        Returns:
            Tuple of (obs, rewards, terminated, truncated, info)
        """
        # Ensure actions are on correct device
        if not isinstance(actions, torch.Tensor):
            actions = torch.tensor(actions, device=self.device)
        else:
            actions = actions.to(self.device)

        obs, rewards, terminated, truncated, info = self.env.step(actions)

        # Ensure all outputs are tensors
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs).float()
        if not isinstance(rewards, torch.Tensor):
            rewards = torch.tensor(rewards).float()
        if not isinstance(terminated, torch.Tensor):
            terminated = torch.tensor(terminated).bool()
        if not isinstance(truncated, torch.Tensor):
            truncated = torch.tensor(truncated).bool()

        return (
            obs.to(self.device),
            rewards.to(self.device),
            terminated.to(self.device),
            truncated.to(self.device),
            info
        )

    def close(self):
        """Clean up environment."""
        self.env.close()

    def scale_action(self, normalized_action: torch.Tensor) -> torch.Tensor:
        """Scale normalized action [-1, 1] to IsaacLab physics units.

        Args:
            normalized_action: Action in [-1, 1] range

        Returns:
            Action scaled to physics units (Newtons for Cartpole)
        """
        # Cartpole expects force in Newtons, typically [-100, 100]
        return normalized_action * 100.0

    def unscale_action(self, physics_action: torch.Tensor) -> torch.Tensor:
        """Unscale physics action back to normalized [-1, 1].

        Args:
            physics_action: Action in physics units

        Returns:
            Normalized action in [-1, 1]
        """
        return physics_action / 100.0


def create_cartpole_isaac(
    num_envs: int = 32,
    device: str = "cuda:0",
    headless: bool = True
) -> CartpoleIsaacEnv:
    """Factory function to create Cartpole IsaacLab environment.

    Args:
        num_envs: Number of parallel environments
        device: CUDA device
        headless: Run without rendering

    Returns:
        Configured CartpoleIsaacEnv instance
    """
    return CartpoleIsaacEnv(
        num_envs=num_envs,
        device=device,
        headless=headless
    )