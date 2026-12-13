#!/usr/bin/env bash
# ==============================================================================
# AetherHound Edge Device Setup Script (Raspberry Pi + HackRF / SDR)
# ==============================================================================

set -e

echo "[*] Initializing AetherHound Edge Setup on $(uname -m)..."

# 1. Update APT & install hardware driver dependencies
echo "[*] Installing SDR and Audio hardware libraries..."
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    git \
    librtlsdr-dev \
    rtl-sdr \
    hackrf \
    libhackrf-dev \
    portaudio19-dev \
    python3-dev \
    python3-pip \
    libasound2-dev

# 2. Install UDEV rules for SDR access without root
echo "[*] Installing UDEV rules for HackRF and RTL-SDR..."
if [ -f scripts/99-hackrf.rules ]; then
    sudo cp scripts/99-hackrf.rules /etc/udev/rules.d/
    sudo udevadm control --reload-rules
    sudo udevadm trigger
fi

# 3. Install Python dependencies
echo "[*] Installing Python SIGINT requirements..."
pip3 install -r requirements.txt
pip3 install pyrtlsdr pyaudio || echo "[!] Physical driver optional"

# 4. Compile C++ Fast DSP Engine
echo "[*] Compiling C++ DSP Matrix Engine..."
make || echo "[!] C++ compile skipped, will use NumPy fallback"

# 5. Train baseline model if not already present
if [ ! -f models/baseline_autoencoder.pth ]; then
    echo "[*] Training initial neural baseline..."
    python3 src/train.py
fi

echo "[+] AetherHound Edge Setup completed successfully!"
echo "    Launch terminal monitor: python3 src/cli_monitor.py"
