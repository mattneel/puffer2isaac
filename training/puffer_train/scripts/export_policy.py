"""Export trained policy for sim2sim transfer."""
import torch
import argparse
from pathlib import Path
import yaml

from common.export import export_policy_for_sim2sim
from common.policies.base import CartpolePolicy


def main():
    """Export trained policy with embedded normalization."""
    parser = argparse.ArgumentParser(description="Export policy for sim2sim")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="logs/checkpoint_final.pt",
        help="Path to checkpoint file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="logs/exports",
        help="Output directory for exported models"
    )
    args = parser.parse_args()

    # Resolve paths - look for checkpoint in multiple locations
    base_path = Path(__file__).parent
    project_root = base_path.parent.parent.parent  # Go up to project root

    # Try to find checkpoint
    if Path(args.checkpoint).is_absolute():
        checkpoint_path = Path(args.checkpoint)
    elif (project_root / args.checkpoint).exists():
        checkpoint_path = project_root / args.checkpoint
    elif (base_path / args.checkpoint).exists():
        checkpoint_path = base_path / args.checkpoint
    elif (base_path.parent / args.checkpoint).exists():
        checkpoint_path = base_path.parent / args.checkpoint
    else:
        checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.exists():
        print(f"Checkpoint not found. Searched locations:")
        print(f"  - {project_root / args.checkpoint}")
        print(f"  - {base_path / args.checkpoint}")
        print(f"  - {base_path.parent / args.checkpoint}")
        print(f"  - {Path(args.checkpoint).absolute()}")
        print("\nPlease train a model first with: mise run train-puffer")
        return

    print(f"Loading checkpoint from {checkpoint_path}")
    # Use weights_only=False for numpy arrays in checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    # Create and load policy
    policy = CartpolePolicy()
    policy.load_state_dict(checkpoint['policy_state_dict'])
    policy.eval()

    # Create output directory - use project root for relative paths
    if Path(args.output_dir).is_absolute():
        output_dir = Path(args.output_dir)
    else:
        output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Export policy
    example_obs = torch.randn(1, 4)  # Cartpole has 4D observation
    jit_path, onnx_path = export_policy_for_sim2sim(
        policy=policy,
        save_dir=output_dir,
        obs_mean=checkpoint['obs_mean'],
        obs_std=checkpoint['obs_std'],
        example_obs=example_obs
    )

    print(f"\nExport complete!")
    print(f"JIT model: {jit_path}")
    print(f"ONNX model: {onnx_path}")
    print(f"\nTo load in IsaacLab:")
    print(f"  policy = torch.jit.load('{jit_path}')")


if __name__ == "__main__":
    main()