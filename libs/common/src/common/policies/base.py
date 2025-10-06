"""Base policy architecture for sim2sim transfer."""
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional


class BasePolicy(nn.Module):
    """Base policy class for Cartpole and other environments."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: Tuple[int, ...] = (64, 64),
        activation: str = "relu"
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Build MLP
        layers = []
        input_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            input_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(input_dim, action_dim))

        self.mlp = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.mlp(obs)


class CartpolePolicy(BasePolicy):
    """Specialized policy for Cartpole task."""

    def __init__(self):
        super().__init__(
            obs_dim=4,  # cart_pos, cart_vel, pole_angle, pole_vel
            action_dim=2,  # discrete actions: 0 (left) or 1 (right)
            hidden_dims=(64, 64),
            activation="relu"
        )
        # No output activation - use raw logits for categorical sampling

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass returning action logits."""
        return self.mlp(obs)

    def get_action(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """Get discrete action from observation.

        Args:
            obs: Observation tensor
            deterministic: If True, use argmax; otherwise sample

        Returns:
            Action indices (0 or 1)
        """
        logits = self.forward(obs)
        if deterministic:
            return torch.argmax(logits, dim=-1)
        else:
            probs = torch.softmax(logits, dim=-1)
            return torch.multinomial(probs, num_samples=1).squeeze(-1)