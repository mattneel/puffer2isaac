# Windows Setup Guide for PufferLib-IsaacLab Monorepo

This guide provides detailed instructions for setting up the PufferLib-IsaacLab sim2sim transfer pipeline on Windows.

## Prerequisites

### Required Software
- **Windows 10/11** (64-bit)
- **Python 3.11** from [python.org](https://python.org)
- **Git** from [git-scm.com](https://git-scm.com)
- **Visual Studio 2022 Community** (for CUDA support)

### Optional but Recommended
- **NVIDIA GPU** with latest drivers from [nvidia.com](https://nvidia.com/drivers)
- **Windows Terminal** from Microsoft Store
- **PowerShell 7+** from [github.com/PowerShell](https://github.com/PowerShell/PowerShell)

## Quick Installation

### Method 1: PowerShell (Recommended)

1. Open PowerShell as Administrator
2. Enable script execution:
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```
3. Clone and setup:
   ```powershell
   git clone <repository>
   cd puffer2isaac
   .\setup.ps1
   ```

### Method 2: Command Prompt

1. Open Command Prompt
2. Clone and setup:
   ```cmd
   git clone <repository>
   cd puffer2isaac
   setup.bat
   ```

### Method 3: Manual with mise

1. Install mise:
   ```powershell
   winget install jdx.mise
   ```
2. Restart terminal (to refresh PATH)
3. Run setup:
   ```powershell
   cd puffer2isaac
   mise run setup
   ```

## Common Issues and Solutions

### Issue: "mise not found"
**Solution**: Restart terminal after installing mise, or manually add to PATH:
```powershell
$env:Path += ";$env:LOCALAPPDATA\mise\bin"
```

### Issue: "Python 3.11 not found"
**Solution**: Install Python 3.11 and ensure it's in PATH:
```powershell
# Check Python version
python --version

# Add to PATH if needed
[Environment]::SetEnvironmentVariable("Path", "$env:Path;C:\Python311", "User")
```

### Issue: Long path errors
**Solution**: Enable long paths in Windows and Git:
```powershell
# Run as Administrator
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force

# Configure Git
git config --system core.longpaths true
```

### Issue: CUDA not detected
**Solution**:
1. Install latest NVIDIA drivers
2. Restart computer
3. Verify with:
   ```powershell
   mise run test-cuda
   ```

### Issue: Virtual environment activation fails
**Solution**: Use the correct activation script:
```powershell
# PowerShell
.\.venv\Scripts\Activate.ps1

# Command Prompt
.venv\Scripts\activate.bat

# Git Bash
source .venv/Scripts/activate
```

## Testing the Installation

After setup, verify everything works:

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Run verification
python verify_installation.py

# Test pipeline (no warnings)
mise run test-clean

# Test CUDA
mise run test-cuda

# Run full pipeline
mise run sim2sim
```

## Windows-Specific Commands

All mise commands work on Windows with automatic translation:

| Task | Command | Description |
|------|---------|-------------|
| Setup | `mise run setup` | Complete installation |
| Test | `mise run test-clean` | Test without warnings |
| Train | `mise run train-quick` | Quick training test |
| Pipeline | `mise run sim2sim` | Full sim2sim pipeline |
| Clean | `mise run clean` | Remove logs/checkpoints |

## Using with IDEs

### Visual Studio Code
1. Install Python extension
2. Select interpreter: `.\.venv\Scripts\python.exe`
3. Terminal will auto-activate venv

### PyCharm
1. Add existing interpreter
2. Point to: `.\.venv\Scripts\python.exe`
3. Mark `src` folders as source roots

### Jupyter
```powershell
# Install Jupyter in venv
pip install jupyter

# Run Jupyter
jupyter notebook
```

## Performance Tips

1. **Disable Windows Defender** for project folder (improves I/O)
2. **Use SSD** for project location
3. **Close unnecessary apps** when training
4. **Set Python process priority** to High in Task Manager

## Troubleshooting Isaac Sim

Isaac Sim on Windows may require:

1. **Visual C++ Redistributables**:
   ```powershell
   winget install Microsoft.VCRedist.2015+.x64
   ```

2. **Accept EULA**:
   ```powershell
   echo Yes | python -c "import isaacsim"
   ```

3. **DirectX 12 Support**: Update Windows and GPU drivers

## Getting Help

- Check logs in `logs/` folder
- Run `python verify_installation.py` for diagnostics
- See main README.md for general documentation
- Report Windows-specific issues on GitHub

## Next Steps

1. ✅ Complete setup with `mise run setup`
2. ✅ Verify with `mise run test-clean`
3. 🚀 Train policies with `mise run train-quick`
4. 🎯 Run full pipeline with `mise run sim2sim`

Enjoy using PufferLib-IsaacLab on Windows!