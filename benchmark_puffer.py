#!/usr/bin/env python
"""Benchmark PufferLib CartPole performance."""
import time
import numpy as np
from envs.cartpole_puffer.src.cartpole_puffer.env import CartpolePufferEnv

def benchmark(num_envs=4096, num_steps=10000, backend="serial"):
    """Benchmark environment performance.

    Args:
        num_envs: Number of parallel environments
        num_steps: Number of steps to run
        backend: Backend to use ("native", "serial", "multiprocessing")
    """
    print(f"\nBenchmarking with {num_envs} environments, {backend} backend")
    print("-" * 60)

    # Create environment
    env = CartpolePufferEnv(num_envs=num_envs, backend=backend, seed=42)

    # Reset
    obs, _ = env.reset()
    print(f"Observation shape: {obs.shape}")

    # Warm up
    for _ in range(10):
        actions = np.random.randint(0, env.action_space.n, size=num_envs)
        env.step(actions)

    # Benchmark
    start_time = time.time()
    for i in range(num_steps):
        actions = np.random.randint(0, env.action_space.n, size=num_envs)
        obs, rewards, terminated, truncated, info = env.step(actions)

        # Reset if needed
        if np.any(terminated | truncated):
            obs, _ = env.reset()

        if i > 0 and i % 1000 == 0:
            elapsed = time.time() - start_time
            sps = (i * num_envs) / elapsed
            print(f"  Step {i:5d}/{num_steps}: {sps:,.0f} SPS")

    # Final stats
    total_time = time.time() - start_time
    total_steps = num_steps * num_envs
    final_sps = total_steps / total_time

    print(f"\nResults:")
    print(f"  Total steps: {total_steps:,}")
    print(f"  Total time:  {total_time:.2f} seconds")
    print(f"  Final SPS:   {final_sps:,.0f}")

    env.close()
    return final_sps

if __name__ == "__main__":
    # Test different configurations
    configs = [
        (256, "serial"),
        (1024, "serial"),
        (4096, "serial"),
        (256, "multiprocessing"),
        (1024, "multiprocessing"),
        (4096, "multiprocessing"),
    ]

    results = {}
    for num_envs, backend in configs:
        try:
            sps = benchmark(num_envs=num_envs, num_steps=1000, backend=backend)
            results[f"{backend}_{num_envs}"] = sps
        except Exception as e:
            print(f"Error with {backend} backend, {num_envs} envs: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("PERFORMANCE SUMMARY")
    print("=" * 60)
    for config, sps in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"{config:30s}: {sps:>15,.0f} SPS")