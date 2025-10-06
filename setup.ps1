# PowerShell setup script for Windows
Write-Host "================================" -ForegroundColor Cyan
Write-Host "PufferLib-IsaacLab Setup (Windows)" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan

# Check if mise is installed
if (!(Get-Command mise -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] mise is not installed!" -ForegroundColor Red
    Write-Host "Install mise with: winget install jdx.mise" -ForegroundColor Yellow
    exit 1
}

Write-Host "[INFO] mise found at:" (Get-Command mise).Source -ForegroundColor Green

# Check if uv is available
Write-Host "[INFO] Checking for uv..." -ForegroundColor Yellow
mise install uv

# Run the setup
Write-Host "[INFO] Running setup..." -ForegroundColor Yellow
mise run setup

Write-Host "================================" -ForegroundColor Green
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host "Test with: mise run test-cartpole" -ForegroundColor Yellow
Write-Host "================================" -ForegroundColor Green