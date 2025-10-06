#!/bin/bash
# Setup script for PufferLib-IsaacLab monorepo

set -e

echo "========================================"
echo "PufferLib-IsaacLab Monorepo Setup"
echo "========================================"

# Check Python version
python_version=$(python3 --version 2>&1 | grep -oP '\d+\.\d+')
if [[ "$python_version" != "3.11" ]]; then
    echo "Error: Python 3.11 required (found $python_version)"
    echo "Please install Python 3.11 first"
    exit 1
fi

echo "✓ Python 3.11 detected"

# Check for mise
if ! command -v mise &> /dev/null; then
    echo "Installing mise..."
    curl https://mise.run | sh
    export PATH="$HOME/.local/share/mise/shims:$PATH"
fi
echo "✓ mise installed"

# Check for uv
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    pip install --user uv
fi
echo "✓ uv installed"

# Create virtual environment
echo "Creating virtual environment..."
python3.11 -m venv .venv
source .venv/bin/activate

# Install workspace packages
echo "Installing workspace packages..."
uv sync --all-packages

# Check CUDA availability
python -c "import torch; print(f'✓ PyTorch installed (CUDA: {torch.cuda.is_available()})')"

echo ""
echo "========================================"
echo "Basic setup complete!"
echo "========================================"
echo ""
echo "Next steps:"
echo "1. Install Isaac Sim 5.X (when available):"
echo "   pip install 'isaacsim[all,extscache]==5.0.0' --extra-index-url https://pypi.nvidia.com"
echo ""
echo "2. Install IsaacLab:"
echo "   git clone -b feature/isaacsim_5_0 https://github.com/isaac-sim/IsaacLab.git"
echo "   cd IsaacLab && ./isaaclab.sh --install rsl_rl"
echo ""
echo "3. Return to this directory and run:"
echo "   mise run sim2sim"
echo ""
echo "For more info, see README.md"