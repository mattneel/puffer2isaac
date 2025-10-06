"""PufferLib Cartpole environment wrapper."""
import numpy as np
import gymnasium
import pufferlib
import pufferlib.vector
from typing import Optional, Dict, Any

# Use gymnasium CartPole with PufferLib vectorization
import gymnasium as gym
import pufferlib.emulation


class CartpolePufferEnv:
    """Cartpole environment using PufferLib for fast vectorization.

    Uses Ocean C-based CartPole if available for millions of SPS performance.
    """

    def __init__(
        self,
        num_envs: int = 1024,
        seed: Optional[int] = None,
        backend: str = "native",  # Use native for Ocean envs
        continuous: bool = False
    ):
        """Initialize PufferLib Cartpole environment.

        Args:
            num_envs: Number of parallel environments
            seed: Random seed
            backend: Vectorization backend ("native" for Ocean, "multiprocessing", "serial")
            continuous: Whether to use continuous action space
        """
        self.num_envs = num_envs
        self.actual_num_envs = num_envs
        self.seed = seed if seed is not None else 0
        self.continuous = continuous

        print(f"Using Gymnasium CartPole with {backend} backend")

        if backend == "multiprocessing":
            vec_backend = pufferlib.vector.Multiprocessing
        else:
            vec_backend = pufferlib.vector.Serial

        # Create vectorized environment
        self.env = pufferlib.vector.make(
            self._make_gymnasium_env,
            backend=vec_backend,
            num_envs=num_envs
        )

        self.observation_space = self.env.driver_env.observation_space
        self.action_space = self.env.driver_env.action_space

    @staticmethod
    def _make_gymnasium_env(buf=None, **kwargs):
        """Create a single Gymnasium Cartpole environment.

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
        obs, info = self.env.reset()
        return obs, info

    def step(self, actions: np.ndarray) -> tuple:
        """Step all environments.

        Args:
            actions: Actions for each environment

        Returns:
            Tuple of (obs, rewards, terminated, truncated, info)
        """
        return self.env.step(actions)

    def close(self):
        """Clean up environments."""
        if hasattr(self, 'env'):
            try:
                self.env.close()
            except Exception:
                pass  # Some backends don't have close

            # For multiprocessing backend, ensure all processes are terminated
            if hasattr(self.env, 'procs'):
                for proc in self.env.procs:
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

        # Adjust for actual number of environments
        actual_num_envs = getattr(self, 'actual_num_envs', self.num_envs)
        steps_to_collect = max(10, n_steps // actual_num_envs)

        for _ in range(steps_to_collect):
            # Random actions for data collection - vectorized
            if self.continuous:
                actions = np.random.uniform(-1, 1, size=(actual_num_envs, 1)).astype(np.float32)
            else:
                actions = np.random.randint(0, self.action_space.n, size=actual_num_envs)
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