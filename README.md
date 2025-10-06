# PufferLib-IsaacLab Sim2Sim Transfer Monorepo

Complete monorepo for sim2sim policy transfer between PufferLib and IsaacLab using modern Python tooling (mise + uv).

## 🚀 Quick Start

### Linux / macOS

```bash
# Clone repository
git clone <repository>
cd puffer2isaac

# Install mise (if not already installed)
curl https://mise.run | sh

# One-command setup (installs everything)
mise run setup

# Test the installation
mise run test-cartpole

# Run complete sim2sim pipeline
mise run sim2sim
```

### Windows

```powershell
# Clone repository
git clone <repository>
cd puffer2isaac

# Install mise (if not already installed)
winget install jdx.mise

# Option 1: PowerShell setup (recommended)
.\setup.ps1

# Option 2: Command Prompt setup
setup.bat

# Option 3: Manual setup
mise run setup
mise run test-clean
```

That's it! The setup is fully automated and reproducible on all platforms.

## 📋 Prerequisites

### All Platforms
- **Python 3.11** (managed by mise automatically)
- **Git** for cloning repositories
- **16GB+ RAM** recommended

### Platform-Specific
- **Linux**: glibc ≥ 2.35 (Ubuntu 22.04+)
- **Windows**: Windows 10/11 with PowerShell 5.1+
  - Install mise: `winget install jdx.mise`
  - Enable long paths: `git config --system core.longpaths true`
- **NVIDIA GPU**: CUDA 12+ driver (optional, CPU mode available)

## 🏗️ Architecture

This repository demonstrates policy transfer between:
- **PufferLib**: CPU-optimized vectorized training (270k+ steps/sec)
- **IsaacLab**: GPU-accelerated physics validation with Isaac Sim

## 📦 Installation Details

### Automated Setup (Recommended)

```bash
# Complete setup with one command
mise run setup
```

This command:
1. Creates Python 3.11 virtual environment
2. Installs PyTorch 2.7.0 with CUDA 12.8
3. Installs PufferLib and dependencies
4. Installs workspace packages in editable mode
5. (Optional) Installs Isaac Sim 5.0

### Manual Setup Steps

If you prefer manual control:

```bash
# 1. Install core dependencies
mise run deps-core

# 2. Install Isaac Sim (optional, ~10GB download)
mise run deps-isaac

# 3. Install workspace packages
mise run deps-workspace

# 4. Clone IsaacLab (optional)
mise run lab-clone
mise run lab-install
```

## 📁 Project Structure

```
puffer2isaac/
├── .mise.toml              # Task automation & environment management
├── test_cartpole_simple.py # Test CartPole environment in IsaacLab
├── test_sim2sim.py        # Test full sim2sim pipeline
│
├── libs/
│   ├── common/            # Shared policy architectures & export utils
│   └── adapters/          # Observation/action mapping between frameworks
│
├── envs/
│   ├── cartpole_puffer/   # PufferLib CartPole wrapper
│   └── cartpole_isaac/    # IsaacLab CartPole wrapper
│
├── training/
│   ├── puffer_train/      # PufferLib training pipeline
│   └── isaac_eval/        # IsaacLab evaluation pipeline
│
└── configs/               # YAML configurations for sim2sim mappings
```

## 🎯 Available Tasks

Run `mise tasks` to see all available commands, or use these key ones:

### Testing & Verification
```bash
mise run test-cuda      # Test PyTorch CUDA setup
mise run test-cartpole  # Test IsaacLab CartPole environment
mise run test-sim2sim   # Test sim2sim pipeline with exported policy
```

### Training & Evaluation
```bash
mise run train-quick    # Quick training (100 iterations)
mise run train-puffer   # Full PufferLib training
mise run export         # Export trained policy
mise run eval-isaac     # Evaluate in IsaacLab
```

### Policy Visualization & Inspection
```bash
mise run play           # Visualize policy with rendering (GUI)
mise run play-headless  # Test policy in headless mode
mise run play-video     # Record video of policy performance
```

### Complete Pipeline
```bash
mise run sim2sim        # Full pipeline: train → export → evaluate
```

### Isaac Sim/Lab (Optional)
```bash
mise run lab-clone      # Clone IsaacLab repository
mise run lab-install    # Install IsaacLab
mise run sim            # Run Isaac Sim GUI
mise run sim-tls        # Run with TLS workaround if needed
```

### Custom Training

```python
from cartpole_puffer.env import create_cartpole_puffer

# Create vectorized PufferLib environment
env = create_cartpole_puffer(num_envs=64, seed=42)

# Train your policy...
```

### Custom Evaluation

```python
from cartpole_isaac.env import create_cartpole_isaac
from adapters.obs_action_mapping import Sim2SimAdapter

# Load exported policy
policy = torch.jit.load('path/to/policy.pt')

# Create IsaacLab environment
env = create_cartpole_isaac(num_envs=32, device='cuda:0')

# Create adapter for mapping
adapter = Sim2SimAdapter('configs/sim2sim_mapping.yaml')

# Evaluate...
```

## Configuration

### Observation/Action Mapping

Edit `configs/joint_mappings/cartpole_puffer_to_isaac.yaml`:

```yaml
# Observation indices mapping
puffer_indices: [0, 1, 2, 3]
isaac_indices: [0, 1, 2, 3]

# Action scaling
action_space:
  scale_factor: 100.0  # Normalize [-1,1] to [-100,100] Newtons
```

### Training Configuration

Edit `training/puffer_train/configs/cartpole_ppo.yaml`:

```yaml
num_envs: 64
num_iterations: 1000
learning_rate: 0.0003
```

## Key Features

### 1. Automatic Environment Activation
- mise auto-activates Python environment when you cd into directory
- No manual venv activation needed

### 2. Fast Package Management
- uv provides 10-100x faster dependency resolution
- Single lockfile for entire workspace

### 3. Three-Layer Architecture
- **Environment Adapters**: Handle numpy ↔ tensor conversions
- **Policy Export**: JIT/ONNX with embedded normalization
- **Validation Pipeline**: Comprehensive sim2sim testing

### 4. Configuration-Driven
- YAML-based observation/action mappings
- Version-controllable configurations
- Easy parameter tuning

## Validation Metrics

The pipeline tracks:
- **Success Rate**: Episodes reaching 195+ steps
- **Mean Reward**: Average episode return
- **Sim2Sim Gap**: Performance degradation between simulators

### Expected Results

- **Excellent Transfer**: <10% sim2sim gap
- **Good Transfer**: 10-20% gap
- **Acceptable Transfer**: 20-30% gap
- **Poor Transfer**: >30% gap (review mappings)

## Troubleshooting

### Common Issues

1. **Python Version Mismatch**
   - Ensure Python 3.11 is installed
   - Check with `python --version`

2. **CUDA Compatibility**
   - Verify PyTorch CUDA version matches system
   - Test with `python -c "import torch; print(torch.cuda.is_available())"`

3. **IsaacLab Import Error**
   - Ensure IsaacLab is installed separately
   - The code gracefully falls back to mock environment

4. **Memory Issues**
   - Reduce `num_envs` in configurations
   - Use CPU for PufferLib training

## Advanced Usage

### Domain Randomization

Add randomization during training for better transfer:

```python
# In training script
env_params = {
    'cart_mass': np.random.uniform(0.8, 1.2),
    'pole_mass': np.random.uniform(0.08, 0.12),
    'friction': np.random.uniform(0.0, 0.001)
}
```

### Custom Metrics

Extend evaluation with custom metrics:

```python
# In evaluation script
def compute_stability_metric(trajectories):
    # Custom metric computation
    pass
```

## Contributing

1. Use the monorepo structure for new environments
2. Follow the three-layer architecture pattern
3. Add configurations for new sim2sim mappings
4. Document physics parameter differences

## ✨ Key Features

- **100% Reproducible**: Single `mise run setup` command installs everything
- **Clean Code**: Uses Gymnasium (no deprecated gym warnings)
- **Fast Setup**: uv provides 10-100x faster package management
- **Auto-activation**: mise automatically activates environment on `cd`
- **Modular Design**: Separate packages for each component
- **Export Support**: JIT and ONNX export for deployment
- **GPU/CPU Support**: Works with or without CUDA

## 🧪 Verified Components

✅ **PufferLib Training**: Fast vectorized training on CPU
✅ **Policy Export**: JIT and ONNX formats with embedded normalization
✅ **Gymnasium Integration**: Clean, modern RL environment interface
✅ **PyTorch 2.7.0 + CUDA 12.8**: Latest GPU acceleration
✅ **Sim2Sim Pipeline**: Complete train → export → evaluate workflow

## 📝 Notes

- The gym deprecation warning comes from PufferLib's internal imports and can be safely ignored
- Isaac Sim installation is optional (~10GB) and may fail on some systems
- The pipeline works fully with just PufferLib for training and testing
- Training scripts now properly clean up and exit (fixed hanging issue)
- Small environments (<= 4) use serial backend for better stability

## 🪟 Windows-Specific Information

### Installation Methods

1. **PowerShell (Recommended)**
   ```powershell
   # May need to allow script execution first
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   .\setup.ps1
   ```

2. **Command Prompt**
   ```cmd
   setup.bat
   ```

3. **Manual with mise**
   ```cmd
   REM Install mise first
   winget install jdx.mise

   REM Then run setup
   mise run setup
   ```

### Common Windows Issues

**Long Path Support**
```cmd
REM Enable long paths in Git
git config --system core.longpaths true

REM Enable in Windows (requires admin)
reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1
```

**CUDA on Windows**
- Install NVIDIA drivers from nvidia.com
- CUDA toolkit not required (PyTorch includes CUDA libraries)
- Use `mise run test-cuda` to verify GPU detection

**Virtual Environment Activation**
```powershell
# PowerShell
.\.venv\Scripts\Activate.ps1

# Command Prompt
.venv\Scripts\activate.bat
```

### Windows Task Differences

All tasks work on Windows with automatic command translation:
- Unix: `python test.py 2>/dev/null`
- Windows: `python test.py 2>NUL`

mise handles this automatically using `run_windows` directives.

## License

MIT License

## References

- [PufferLib Documentation](https://github.com/PufferAI/PufferLib)
- [IsaacLab Documentation](https://isaac-sim.github.io/IsaacLab)
- [mise Documentation](https://mise.jdx.dev/)
- [uv Documentation](https://github.com/astral-sh/uv)