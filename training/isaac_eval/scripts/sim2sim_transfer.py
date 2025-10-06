"""Complete sim2sim transfer pipeline."""
import torch
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import matplotlib.pyplot as plt


def run_complete_sim2sim_pipeline(
    puffer_checkpoint: Path,
    output_dir: Path,
    n_eval_episodes: int = 100
) -> Dict[str, Any]:
    """Run complete sim2sim transfer pipeline.

    Args:
        puffer_checkpoint: Path to PufferLib checkpoint
        output_dir: Directory for outputs
        n_eval_episodes: Number of evaluation episodes

    Returns:
        Dictionary with all results
    """
    results = {}
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Export policy from PufferLib checkpoint
    print("\n" + "=" * 60)
    print("STEP 1: EXPORTING POLICY")
    print("=" * 60)

    from common.export import export_policy_for_sim2sim
    from common.policies.base import CartpolePolicy

    checkpoint = torch.load(puffer_checkpoint, map_location='cpu')
    policy = CartpolePolicy()
    policy.load_state_dict(checkpoint['policy_state_dict'])

    export_dir = output_dir / "exported_policy"
    jit_path, onnx_path = export_policy_for_sim2sim(
        policy=policy,
        save_dir=export_dir,
        obs_mean=checkpoint['obs_mean'],
        obs_std=checkpoint['obs_std'],
        example_obs=torch.randn(1, 4)
    )
    results['export'] = {'jit': str(jit_path), 'onnx': str(onnx_path)}

    # Step 2: Create mapping configuration
    print("\n" + "=" * 60)
    print("STEP 2: CREATING MAPPING CONFIGURATION")
    print("=" * 60)

    mapping_config = {
        'puffer_indices': [0, 1, 2, 3],  # Cartpole obs ordering
        'isaac_indices': [0, 1, 2, 3],   # Same for this simple case
        'normalization': {
            'mean': checkpoint['obs_mean'].tolist(),
            'std': checkpoint['obs_std'].tolist()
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
                'range': [-100.0, 100.0]  # Force in Newtons
            },
            'scale_factor': 100.0
        }
    }

    mapping_path = output_dir / "sim2sim_mapping.yaml"
    with open(mapping_path, 'w') as f:
        yaml.dump(mapping_config, f, default_flow_style=False)
    print(f"Mapping configuration saved to {mapping_path}")

    # Step 3: Evaluate in IsaacLab
    print("\n" + "=" * 60)
    print("STEP 3: EVALUATING IN ISAACLAB")
    print("=" * 60)

    from play import validate_sim2sim_transfer
    metrics = validate_sim2sim_transfer(
        policy_path=jit_path,
        mapping_config_path=mapping_path,
        n_episodes=n_eval_episodes
    )
    results['evaluation'] = metrics

    # Step 4: Generate report
    print("\n" + "=" * 60)
    print("STEP 4: GENERATING REPORT")
    print("=" * 60)

    report = generate_sim2sim_report(results, output_dir)
    results['report'] = report

    return results


def generate_sim2sim_report(
    results: Dict[str, Any],
    output_dir: Path
) -> str:
    """Generate comprehensive sim2sim transfer report.

    Args:
        results: Dictionary with all pipeline results
        output_dir: Directory to save report

    Returns:
        Path to report file
    """
    report_path = output_dir / "sim2sim_report.txt"

    with open(report_path, 'w') as f:
        f.write("SIM2SIM TRANSFER REPORT\n")
        f.write("=" * 60 + "\n\n")

        # Export details
        f.write("EXPORT DETAILS:\n")
        f.write("-" * 40 + "\n")
        f.write(f"JIT Model:  {results['export']['jit']}\n")
        f.write(f"ONNX Model: {results['export']['onnx']}\n\n")

        # Evaluation metrics
        f.write("EVALUATION METRICS:\n")
        f.write("-" * 40 + "\n")
        metrics = results['evaluation']
        f.write(f"Success Rate:     {metrics['success_rate']:.2%}\n")
        f.write(f"Mean Reward:      {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}\n")
        f.write(f"Mean Episode Len: {metrics['mean_length']:.2f}\n")
        f.write(f"Max Reward:       {metrics['max_reward']:.2f}\n")
        f.write(f"Min Reward:       {metrics['min_reward']:.2f}\n\n")

        # Transfer quality assessment
        f.write("TRANSFER QUALITY ASSESSMENT:\n")
        f.write("-" * 40 + "\n")
        sim_gap = 1.0 - metrics['success_rate']
        f.write(f"Sim2Sim Gap: {sim_gap:.1%}\n")

        if sim_gap < 0.1:
            assessment = "EXCELLENT - Minimal performance degradation"
        elif sim_gap < 0.2:
            assessment = "GOOD - Acceptable performance transfer"
        elif sim_gap < 0.3:
            assessment = "FAIR - Some adaptation may be needed"
        else:
            assessment = "POOR - Significant sim2sim gap, review mappings"

        f.write(f"Assessment: {assessment}\n\n")

        # Recommendations
        f.write("RECOMMENDATIONS:\n")
        f.write("-" * 40 + "\n")
        if sim_gap < 0.2:
            f.write("✓ Transfer successful, ready for deployment\n")
        else:
            f.write("Suggested improvements:\n")
            f.write("- Verify observation normalization parameters\n")
            f.write("- Check action scaling factors\n")
            f.write("- Consider domain randomization during training\n")
            f.write("- Review physics parameter differences\n")

    print(f"Report saved to {report_path}")
    return str(report_path)


def visualize_transfer_results(
    puffer_rewards: list,
    isaac_rewards: list,
    output_path: Path
):
    """Create visualization of sim2sim transfer results.

    Args:
        puffer_rewards: Rewards from PufferLib training
        isaac_rewards: Rewards from IsaacLab evaluation
        output_path: Path to save plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Distribution comparison
    ax1.hist(puffer_rewards, alpha=0.5, label='PufferLib', bins=20)
    ax1.hist(isaac_rewards, alpha=0.5, label='IsaacLab', bins=20)
    ax1.set_xlabel('Episode Reward')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Reward Distribution Comparison')
    ax1.legend()

    # Performance over episodes
    ax2.plot(puffer_rewards, alpha=0.5, label='PufferLib')
    ax2.plot(isaac_rewards, alpha=0.5, label='IsaacLab')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Reward')
    ax2.set_title('Performance Over Episodes')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    """Main sim2sim transfer script."""
    import argparse

    parser = argparse.ArgumentParser(description="Complete sim2sim transfer")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="../../puffer_train/logs/checkpoint_final.pt",
        help="Path to PufferLib checkpoint"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="../logs/sim2sim_results",
        help="Output directory"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of evaluation episodes"
    )
    args = parser.parse_args()

    # Resolve paths
    base_path = Path(__file__).parent
    checkpoint_path = base_path / args.checkpoint
    output_dir = base_path / args.output

    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        print("Please train a policy first using: mise run train-puffer")
        return

    # Run complete pipeline
    results = run_complete_sim2sim_pipeline(
        puffer_checkpoint=checkpoint_path,
        output_dir=output_dir,
        n_eval_episodes=args.episodes
    )

    print("\n" + "=" * 60)
    print("SIM2SIM TRANSFER COMPLETE!")
    print("=" * 60)
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()