"""Observation and action mapping between PufferLib and IsaacLab."""
import numpy as np
import torch
from typing import Dict, Tuple, Optional, Union


class ObservationMapper:
    """Maps observations between PufferLib and IsaacLab formats."""

    def __init__(self, mapping_config: Dict):
        """Initialize mapper with configuration.

        Args:
            mapping_config: Configuration dictionary with mapping details
        """
        self.puffer_indices = mapping_config.get('puffer_indices', None)
        self.isaac_indices = mapping_config.get('isaac_indices', None)
        self.normalize_params = mapping_config.get('normalization', {})

    def puffer_to_isaac(self, obs: np.ndarray) -> torch.Tensor:
        """Convert PufferLib numpy obs to IsaacLab tensor.

        Args:
            obs: PufferLib observation as numpy array

        Returns:
            IsaacLab-compatible tensor observation
        """
        # Remap indices if joint ordering differs
        if self.puffer_indices is not None:
            remapped = obs[..., self.puffer_indices]
        else:
            remapped = obs

        # Convert to tensor
        tensor_obs = torch.from_numpy(remapped).float()

        # Normalize using saved parameters
        if self.normalize_params:
            mean = torch.tensor(self.normalize_params['mean'], dtype=torch.float32)
            std = torch.tensor(self.normalize_params['std'], dtype=torch.float32)
            tensor_obs = (tensor_obs - mean) / (std + 1e-8)

        return tensor_obs

    def isaac_to_puffer(self, obs: torch.Tensor) -> np.ndarray:
        """Convert IsaacLab tensor obs to PufferLib numpy.

        Args:
            obs: IsaacLab observation as tensor

        Returns:
            PufferLib-compatible numpy observation
        """
        # Denormalize if needed
        if self.normalize_params:
            mean = torch.tensor(self.normalize_params['mean'], dtype=torch.float32)
            std = torch.tensor(self.normalize_params['std'], dtype=torch.float32)
            obs = obs * (std + 1e-8) + mean

        # Convert to numpy
        obs_np = obs.cpu().numpy()

        # Remap indices back
        if self.isaac_indices is not None:
            remapped = obs_np[..., self.isaac_indices]
        else:
            remapped = obs_np

        return remapped


class ActionMapper:
    """Maps actions between PufferLib and IsaacLab formats."""

    def __init__(self, mapping_config: Dict):
        """Initialize action mapper.

        Args:
            mapping_config: Configuration with action space details
        """
        self.puffer_config = mapping_config.get('action_space', {}).get('puffer', {})
        self.isaac_config = mapping_config.get('action_space', {}).get('isaac', {})
        self.scale_factor = mapping_config.get('action_space', {}).get('scale_factor', 1.0)

    def puffer_to_isaac(self, action: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Convert PufferLib action to IsaacLab format.

        Args:
            action: PufferLib action (normalized to [-1, 1])

        Returns:
            IsaacLab action (scaled to physics units)
        """
        if isinstance(action, np.ndarray):
            action = torch.from_numpy(action).float()

        # Scale from normalized [-1, 1] to physical units
        scaled_action = action * self.scale_factor
        return scaled_action

    def isaac_to_puffer(self, action: torch.Tensor) -> np.ndarray:
        """Convert IsaacLab action to PufferLib format.

        Args:
            action: IsaacLab action in physics units

        Returns:
            PufferLib action normalized to [-1, 1]
        """
        # Scale from physical units to normalized [-1, 1]
        normalized_action = action / self.scale_factor
        return normalized_action.cpu().numpy()


class Sim2SimAdapter:
    """Complete adapter for sim2sim transfer."""

    def __init__(self, config_path: str):
        """Initialize adapter from YAML config.

        Args:
            config_path: Path to YAML configuration file
        """
        import yaml
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.obs_mapper = ObservationMapper(self.config)
        self.action_mapper = ActionMapper(self.config)

    def adapt_observation(
        self,
        obs: Union[np.ndarray, torch.Tensor],
        to_framework: str = "isaac"
    ) -> Union[np.ndarray, torch.Tensor]:
        """Adapt observation between frameworks.

        Args:
            obs: Observation to adapt
            to_framework: Target framework ("isaac" or "puffer")

        Returns:
            Adapted observation
        """
        if to_framework == "isaac":
            if isinstance(obs, torch.Tensor):
                obs = obs.cpu().numpy()
            return self.obs_mapper.puffer_to_isaac(obs)
        elif to_framework == "puffer":
            if isinstance(obs, np.ndarray):
                obs = torch.from_numpy(obs).float()
            return self.obs_mapper.isaac_to_puffer(obs)
        else:
            raise ValueError(f"Unknown framework: {to_framework}")

    def adapt_action(
        self,
        action: Union[np.ndarray, torch.Tensor],
        to_framework: str = "isaac"
    ) -> Union[np.ndarray, torch.Tensor]:
        """Adapt action between frameworks.

        Args:
            action: Action to adapt
            to_framework: Target framework ("isaac" or "puffer")

        Returns:
            Adapted action
        """
        if to_framework == "isaac":
            return self.action_mapper.puffer_to_isaac(action)
        elif to_framework == "puffer":
            if isinstance(action, np.ndarray):
                action = torch.from_numpy(action).float()
            return self.action_mapper.isaac_to_puffer(action)
        else:
            raise ValueError(f"Unknown framework: {to_framework}")