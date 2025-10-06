@echo off
REM Batch setup script for Windows Command Prompt

echo ================================
echo PufferLib-IsaacLab Setup (Windows)
echo ================================

REM Check if mise is installed
where mise >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] mise is not installed!
    echo Install mise with: winget install jdx.mise
    exit /b 1
)

echo [INFO] mise found
where mise

REM Check/install uv
echo [INFO] Checking for uv...
mise install uv

REM Run the setup
echo [INFO] Running setup...
mise run setup

echo ================================
echo Setup complete!
echo Test with: mise run test-cartpole
echo ================================