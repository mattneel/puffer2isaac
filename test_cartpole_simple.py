#!/usr/bin/env python3
"""Minimal CartPole test following IsaacLab pattern EXACTLY."""

import argparse
import torch
from isaaclab.app import AppLauncher

# Create parser
parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

# Launch app
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# Now import everything else
from isaaclab_tasks.direct.cartpole.cartpole_env import CartpoleEnv, CartpoleEnvCfg

# Create environment
cfg = CartpoleEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.sim.device = args.device

env = CartpoleEnv(cfg=cfg)
print(f"✅ Environment created with {args.num_envs} environments")

# Run a few steps
obs, info = env.reset()
print(f"✅ Reset successful, obs shape: {obs['policy'].shape}")

for i in range(10):
    # Random actions
    actions = torch.randn(env.num_envs, 1, device=args.device)
    obs, reward, terminated, truncated, info = env.step(actions)
    print(f"Step {i+1}: reward={reward[0].item():.3f}")

print("✅ Test complete!")
env.close()
simulation_app.close()