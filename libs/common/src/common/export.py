"""Policy export utilities for sim2sim transfer."""
import torch
import numpy as np
import yaml
from pathlib import Path
from typing import Optional


def export_policy_for_sim2sim(
    policy: torch.nn.Module,
    save_dir: Path,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    example_obs: torch.Tensor
):
    """Export policy with normalization embedded.

    Args:
        policy: Trained policy network
        save_dir: Directory to save exported models
        obs_mean: Observation mean for normalization
        obs_std: Observation std for normalization
        example_obs: Example observation for tracing

    Returns:
        Tuple of (jit_path, onnx_path)
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Wrap policy with normalization layer
    class NormalizedPolicy(torch.nn.Module):
        def __init__(self, policy, mean, std):
            super().__init__()
            self.policy = policy
            self.register_buffer('mean', torch.tensor(mean, dtype=torch.float32))
            self.register_buffer('std', torch.tensor(std, dtype=torch.float32))

        def forward(self, obs):
            normalized = (obs - self.mean) / (self.std + 1e-8)
            return self.policy(normalized)

    wrapped_policy = NormalizedPolicy(policy, obs_mean, obs_std)
    wrapped_policy.eval()

    # Export to JIT using trace for better compatibility
    with torch.no_grad():
        jit_policy = torch.jit.trace(wrapped_policy, example_obs)
    jit_path = save_dir / "policy.pt"
    jit_policy.save(str(jit_path))

    # Export to ONNX for maximum compatibility
    onnx_path = save_dir / "policy.onnx"
    torch.onnx.export(
        wrapped_policy,
        example_obs,
        str(onnx_path),
        input_names=['observation'],
        output_names=['action'],
        dynamic_axes={'observation': {0: 'batch_size'}},
        opset_version=11
    )

    # Save metadata
    metadata = {
        'obs_space': {'shape': list(example_obs.shape[1:])},
        'normalization': {
            'mean': obs_mean.tolist(),
            'std': obs_std.tolist()
        },
        'export_format': 'jit+onnx'
    }
    with open(save_dir / "metadata.yaml", 'w') as f:
        yaml.dump(metadata, f)

    print(f"Policy exported to {save_dir}")
    print(f"  - JIT: {jit_path}")
    print(f"  - ONNX: {onnx_path}")

    return jit_path, onnx_path


class RunningMeanStd:
    """Tracks running statistics for normalization."""

    def __init__(self, shape, epsilon=1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray):
        """Update running statistics."""
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        """Update from batch statistics."""
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        self.mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.var = M2 / tot_count
        self.count = tot_count