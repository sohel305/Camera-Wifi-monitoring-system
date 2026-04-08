#!/bin/bash

# setup_env.sh
# Run this script in your Kali Linux Terminal inside the project folder.

echo "--- Wi-Fi Sensing Project Setup ---"

# 1. Update and Install System Dependencies
echo "[*] Installing system dependencies..."
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip android-tools-adb

# 2. Create Python Virtual Environment
echo "[*] Creating Python Virtual Environment (venv)..."
python3 -m venv venv
source venv/bin/activate

# 3. Install Python Libraries
echo "[*] Installing Python libraries..."
pip install pyserial opencv-python numpy pandas esptool

echo "--- Setup Complete ---"
echo "To activate the environment in the future, run: source venv/bin/activate"
