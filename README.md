# AetherHound Advanced v3.0: Air-Gapped SIGINT Defense SuiteAetherHound Advanced v3.0: Air-Gapped SIGINT Defense Suite

AetherHound Advanced is an enterprise-grade hardware-software Signals Intelligence (SIGINT) defense system engineered to detect, classify, and demodulate out-of-band acoustic, ultrasonic, and electromagnetic covert channel exfiltration from air-gapped critical infrastructure.

---

## 

---



---

## Project Structure


## Setup & Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Neural Baseline & Calibrate Sensor
```bash
python src/train.py
```

### 3. Launch the Live SIGINT Terminal Dashboard
```bash
# Standard 30+ FPS live waterfall display:
python src/cli_monitor.py --mode advanced

# With physical audio buzzer / bell alert:
python src/cli_monitor.py --mode advanced --buzzer

# In headless daemon mode for SIEM ingestion:
python src/cli_monitor.py --mode headless --ticks 100
```

### 4. Run Red-Team Malware Simulation
In a separate terminal, test detection by triggering physical covert channel exfiltration:
```bash
# Ultrasonic 2-FSK acoustic exfiltration (synthesizes inaudible audio)
python src/mock_malware.py --vector ultrasonic_fsk --payload "TOP_SECRET_FLAG"

# CPU cooling fan acoustic modulation (Morse Code)
python src/mock_malware.py --vector fan_morse --payload "SOS"

# Parasitic RF memory bus emission
python src/mock_malware.py --vector rf_burst
```

### 5. Run Verification Test Suite
```bash
python tests/test_all.py
```
All **18 unit tests** will execute and verify the hardware abstraction, GNU Radio flowgraph, C++ acceleration, DSP pipeline, neural models, demodulators, and threat classifier.

### 6. Launch the Interactive 3D Web GUI
Open the visualizer directly in any modern browser:
```bash
# On Windows:
start web/index.html

# On Linux:
xdg-open web/index.html
```

---

## Edge Device Deployment (Raspberry Pi + HackRF)

1. Connect the HackRF One / RTL-SDR and ultrasonic microphone to your Raspberry Pi 4/5.
2. Execute the automated edge installer:
   ```bash
   bash scripts/setup_edge.sh
   ```
3. Enable the persistent systemd service for headless background monitoring:
   ```bash
   sudo cp scripts/aetherhound.service /etc/systemd/system/
   sudo systemctl enable --now aetherhound.service
   ```

---

## License & Operational Usage
Developed for high-security defense and air-gapped critical infrastructure auditing. Compliant with MITRE ATT&CK Physical Security & Anti-Exfiltration defense matrices.
