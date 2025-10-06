"""PufferLib Cartpole environment wrapper."""
import gymnasium as gym  # Using gymnasium, not gym
import pufferlib
import pufferlib.vector
import pufferlib.emulation
import numpy as np
from typing import Optional, Dict, Any


class CartpolePufferEnv:
    """Cartpole environment using PufferLib for fast vectorization."""

    def __init__(
        self,
        num_envs: int = 64,
        seed: Optional[int] = None,
        backend: str = "multiprocessing"
    ):
        """Initialize PufferLib Cartpole environment.

        Args:
            num_envs: Number of parallel environments
            seed: Random seed
            backend: Vectorization backend ("multiprocessing" or "serial")
        """
        self.num_envs = num_envs
        self.seed = seed

        # Select backend - use serial for small number of envs to avoid hanging
        if backend == "multiprocessing" and num_envs > 4:
            self.backend = pufferlib.vector.Multiprocessing
        else:
            self.backend = pufferlib.vector.Serial

        # Create vectorized environment
        self.vecenv = pufferlib.vector.make(
            self._make_single_env,
            backend=self.backend,
            num_envs=num_envs
        )

        # Get environment properties
        self.driver_env = self.vecenv.driver_env
        self.observation_space = self.driver_env.observation_space
        self.action_space = self.driver_env.action_space

    @staticmethod
    def _make_single_env(buf=None, **kwargs):
        """Create a single Cartpole environment.

        Args:
            buf: Optional buffer for PufferLib communication
            **kwargs: Additional keyword arguments
        """
        env = gym.make("CartPole-v1", render_mode=None)
        # Wrap with PufferLib's Gymnasium adapter
        return pufferlib.emulation.GymnasiumPufferEnv(env=env, buf=buf)

    def reset(self) -> tuple[np.ndarray, Dict[str, Any]]:
        """Reset all environments.

        Returns:
            Tuple of (observations, info dict)
        """
        obs, info = self.vecenv.reset()
        return obs, info

    def step(self, actions: np.ndarray) -> tuple:
        """Step all environments.

        Args:
            actions: Actions for each environment

        Returns:
            Tuple of (obs, rewards, terminated, truncated, info)
        """
        return self.vecenv.step(actions)

    def close(self):
        """Clean up environments."""
        if hasattr(self, 'vecenv'):
            self.vecenv.close()
            # For multiprocessing backend, ensure all processes are terminated
            if hasattr(self.vecenv, 'procs'):
                for proc in self.vecenv.procs:
                    if proc and proc.is_alive():
                        proc.terminate()
                        proc.join(timeout=1)

    def get_obs_stats(self, n_steps: int = 10000) -> Dict[str, np.ndarray]:
        """Collect observation statistics for normalization.

        Args:
            n_steps: Number of steps to collect

        Returns:
            Dictionary with mean and std of observations
        """
        obs_buffer = []
        obs, _ = self.reset()
        obs_buffer.append(obs)

        for _ in range(n_steps // self.num_envs):
            # Random actions for data collection
            actions = np.array([
                self.action_space.sample() for _ in range(self.num_envs)
            ])
            obs, _, terminated, truncated, _ = self.step(actions)
            obs_buffer.append(obs)

            # Reset terminated environments
            if np.any(terminated | truncated):
                obs, _ = self.reset()

        all_obs = np.concatenate(obs_buffer, axis=0)
        return {
            'mean': np.mean(all_obs, axis=0),
            'std': np.std(all_obs, axis=0) + 1e-8
        }


def create_cartpole_puffer(
    num_envs: int = 64,
    seed: Optional[int] = None
) -> CartpolePufferEnv:
    """Factory function to create Cartpole PufferLib environment.

    Args:
        num_envs: Number of parallel environments
        seed: Random seed

    Returns:
        Configured CartpolePufferEnv instance
    """
    return CartpolePufferEnv(num_envs=num_envs, seed=seed)