# AetherHound Advanced v3.0: Air-Gapped SIGINT Defense Suite

AetherHound Advanced is an enterprise-grade hardware-software Signals Intelligence (SIGINT) defense system engineered to detect, classify, and demodulate out-of-band acoustic, ultrasonic, and electromagnetic covert channel exfiltration from air-gapped critical infrastructure.

---

## Key Capabilities

- **Multi-Vector Covert Channel Detection**:
  - **Ultrasonic Audio (18 kHz – 22 kHz)**: Detects inaudible acoustic exfiltration (*MOSQUITO*, *BadBIOS*).
  - **Fan Acoustic Modulation (100 Hz – 1.8 kHz)**: Tracks CPU/GPU load-induced PWM fan acoustic pitch shifting (*Fansmitter*).
  - **Parasitic RF Leakage (SDR & RF Proxies)**: Identifies electromagnetic bus radiation (*GSMem*, *AirHopper*, *RAMBO*).
- **Hybrid Neural & Statistical Ensemble**:
  - PyTorch Deep Autoencoder trained on ambient baseline server room acoustics.
  - Cell-Averaging Constant False Alarm Rate (**CA-CFAR**) spectral peak detector.
  - Cumulative Sum (**CUSUM**) temporal drift tracker.
  - Dynamic adaptive Z-score thresholding with zero false positives.
- **Real-Time Covert Demodulation & Protocol Decoding**:
  - **2-FSK Demodulator**: Frequency discriminator assembling Mark (19.5 kHz) and Space (20.5 kHz) tones into decoded ASCII payload streams.
  - **Morse Code Demodulator**: Schmitt-trigger envelope detector with adaptive dot-timing recovery.
- **Rich Terminal UI & SIEM Integration**:
  - Live 64-bin color spectral waterfall with frequency axis markers.
  - Real-time telemetry: Peak Frequency, SNR (dB), Wiener Flatness, Reconstruction Loss, Confidence %.
  - Live decoded plaintext stream buffer.
  - Structured audit trail logged to `covert_channel_alerts.json` with MITRE ATT&CK mapping (**T1052.001**).
- **Red-Team Covert Channel Simulator**:
  - Multi-vector adversarial payload generator (`mock_malware.py`) producing ultrasonic FSK WAV audio, CPU fan load bursts, and memory bus thrashing.

---

## Project Structure

```
AetherHound_Production_Ready_v2/
├── config/
│   └── settings.yaml           # Central runtime, DSP, vector, and SIEM thresholds
├── docs/
│   └── threat_model.md         # Comprehensive physical threat model & attack surface
├── models/
│   ├── baseline_autoencoder.pth # Trained PyTorch autoencoder weights
│   └── baseline_metadata.json   # Statistical calibration thresholds & metrics
├── src/
│   ├── cli_monitor.py          # Real-time multi-panel Rich dashboard & SIEM stream
│   ├── covert_demodulator.py   # 2-FSK, Morse, and OOK protocol demodulator
│   ├── dsp_pipeline.py         # Butterworth SOS filters, FFT, spectral features, noise floor
│   ├── mock_malware.py         # Red-team multi-vector malware simulator
│   ├── model.py                # Autoencoder, TemporalConv1D, VAE, & HybridEnsembleDetector
│   └── train.py                # Self-contained neural training & calibration pipeline
├── tests/
│   └── test_all.py             # 14 unit tests covering all components
└── requirements.txt            # Python dependencies (numpy, scipy, torch, rich, pyyaml)
```

---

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
python src/cli_monitor.py --mode advanced
```

To run in headless daemon mode for SIEM ingestion:
```bash
python src/cli_monitor.py --mode headless --ticks 100
```

### 4. Run Red-Team Malware Simulation
In a separate terminal, test the system against simulated physical exfiltration:
```bash
# Ultrasonic 2-FSK acoustic exfiltration (synthesizes inaudible audio)
python src/mock_malware.py --vector ultrasonic_fsk --payload "TOP_SECRET_FLAG"

# CPU cooling fan acoustic modulation
python src/mock_malware.py --vector fan_morse --payload "SOS"

# Parasitic RF memory bus emission
python src/mock_malware.py --vector rf_burst
```

### 5. Run Verification Test Suite
```bash
python tests/test_all.py
```
All 14 unit tests will execute and verify the DSP pipeline, neural models, demodulators, and threat classifier.

---

## License & Operational Usage
Developed for high-security defense and air-gapped critical infrastructure auditing. Compliant with MITRE ATT&CK Physical Security & Anti-Exfiltration defense matrices.
