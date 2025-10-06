#!/usr/bin/env python
"""Test Ocean performance environment speed."""
import time
import numpy as np
import pufferlib.ocean

def benchmark_ocean_performance(num_envs=4096, num_steps=10000):
    """Test Ocean performance environment."""
    print(f"Testing Ocean Performance environment with {num_envs} envs")

    # Create Ocean performance environment
    env = pufferlib.ocean.make_performance(num_envs=num_envs)

    # Reset
    obs, _ = env.reset()
    print(f"Observation shape: {obs.shape}")

    # Warm up
    for _ in range(10):
        actions = np.random.randint(0, 2, size=num_envs)
        env.step(actions)

    # Benchmark
    start_time = time.time()
    for i in range(num_steps):
        actions = np.random.randint(0, 2, size=num_envs)
        obs, rewards, terminated, truncated, info = env.step(actions)

        if i > 0 and i % 1000 == 0:
            elapsed = time.time() - start_time
            sps = (i * num_envs) / elapsed
            print(f"  Step {i:5d}: {sps:,.0f} SPS")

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
    # Test with different environment counts
    for num_envs in [1024, 4096, 16384]:
        sps = benchmark_ocean_performance(num_envs=num_envs, num_steps=5000)
        print(f"Performance with {num_envs} envs: {sps:,.0f} SPS\n")