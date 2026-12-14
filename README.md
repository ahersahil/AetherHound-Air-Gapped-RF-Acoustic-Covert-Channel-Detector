<div align="center">

# 🐺 AetherHound

### Air-Gapped RF & Acoustic Covert Channel Detector

**Detect, classify, and decode data being smuggled out of air-gapped machines through sound, fan noise, and radio leakage.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Raspberry%20Pi%20%7C%20Windows-lightgrey)
![MITRE ATT&CK](https://img.shields.io/badge/MITRE%20ATT%26CK-T1052.001-red)
![Network](https://img.shields.io/badge/Network-100%25%20Offline-success)
![Tests](https://img.shields.io/badge/tests-18%20passing-brightgreen)

</div>

---

## Table of Contents

- [Overview](#overview)
- [The Threat](#the-threat)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Red-Team Simulator](#red-team-simulator)
- [Configuration](#configuration)
- [Raspberry Pi / Edge Deployment](#raspberry-pi--edge-deployment)
- [SIEM Alert Format](#siem-alert-format)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Ethical Use](#ethical-use)
- [License](#license)

---

## Overview

High-security environments (military command systems, SCADA grids, HSM vaults) disconnect Ethernet, Wi-Fi, Bluetooth, and cellular so malware can't phone home. But malware that is *already inside* can still leak data through **physics**: making speakers emit inaudible tones, pulsing CPU load so fans change pitch, or striding through RAM so the memory bus radiates radio waves.

**AetherHound** is an independent sensor that sits in the room, never touches the target machine, and listens. It learns what "normal" server-room noise sounds like, flags anything structured that doesn't belong, and tries to **decode the leaked message** back into plain text.

> **Everything runs locally.** No cloud, no telemetry, no web dashboard. The monitor is a native terminal UI built to run on air-gapped hosts and edge devices like a Raspberry Pi.

---

## The Threat

| Vector | Known attacks | How data leaves | Band |
| :-- | :-- | :-- | :-- |
| **Ultrasonic audio** | MOSQUITO, BadBIOS | Speaker/buzzer emits inaudible 2-FSK or OOK tones | 18 – 22 kHz |
| **Fan acoustic modulation** | Fansmitter, AiR-ViBeR | CPU/GPU load toggles fan RPM, encoding Morse | 100 Hz – 1.8 kHz |
| **Parasitic RF leakage** | GSMem, AirHopper, USBee, RAMBO | Memory-bus activity radiates EM harmonics | 0.5 – 25 MHz |

All three map to **MITRE ATT&CK T1052.001 (Exfiltration Over Physical Medium)**. A fuller analysis, including thermal and optical (LED) channels, is in [`docs/threat_model.md`](docs/threat_model.md).

---

## Key Features

**Multi-vector detection**
- Ultrasonic, fan-PWM, and RF-bus emission channels monitored simultaneously.

**Hybrid ML + statistical ensemble**
- **Spectrogram Autoencoder** (PyTorch) trained on ambient room noise; reconstruction error signals anomalies.
- **Temporal Conv1D Autoencoder** and **Variational Autoencoder** variants.
- **CA-CFAR** (Cell-Averaging Constant False Alarm Rate) spectral peak detector.
- **CUSUM** drift tracker for slow, low-and-slow signals.
- **Adaptive Z-score** thresholding with periodic auto-recalibration.

**Covert payload recovery**
- **2-FSK demodulator**: Mark 19.5 kHz / Space 20.5 kHz, assembled into ASCII.
- **Morse demodulator**: Schmitt-trigger envelope detection with adaptive dot timing.
- OOK support in the protocol layer.

**Operator-friendly terminal UI** (built with [`rich`](https://github.com/Textualize/rich))
- Live 64-bin colour spectral waterfall.
- Telemetry: peak frequency, SNR (dB), spectral flatness, reconstruction loss, confidence %.
- Live decoded-text stream, severity banner, optional local buzzer.

**Performance**
- Optional **C++17 DSP engine** (`dsp_fast.so` / `.dll`) via `ctypes` for windowing, bin aggregation, and CA-CFAR, with an automatic **NumPy fallback** if it isn't compiled.

**Hardware or no hardware**
- Real capture via **HackRF / RTL-SDR** and **PyAudio**, with a calibrated software emulator so you can develop and demo on any laptop.

---

## How It Works

```mermaid
flowchart TD
    A["Sensors<br/>Ultrasonic mic • Audio • HackRF / RTL-SDR"] --> B["hardware_capture.py<br/>(or built-in emulator)"]
    B --> C["DSP pipeline<br/>Butterworth SOS • Hann FFT • noise-floor subtraction • 64-bin spectrogram"]
    C --> D["Neural detector<br/>Autoencoders (MSE / ELBO)"]
    C --> E["Statistical detector<br/>CA-CFAR • CUSUM • adaptive Z-score"]
    D --> F["Hybrid decision engine<br/>weighted confidence"]
    E --> F
    F --> G["Threat classifier<br/>vector • severity • MITRE ID"]
    G --> H["Demodulator<br/>2-FSK • Morse → ASCII"]
    G --> I["Terminal UI"]
    G --> J["JSON alert log → SIEM"]
```

1. **Capture** audio and/or RF I/Q samples.
2. **Filter and transform** into a normalised 64-bin spectrogram.
3. **Score** each frame with both the neural and statistical detectors.
4. **Fuse** the scores into a verdict, then **classify** the vector and severity (CRITICAL / HIGH / MEDIUM / LOW).
5. **Decode** any recoverable payload and **log** a structured alert.

---

## Quick Start

### Requirements

- Python 3.9+
- `numpy`, `scipy`, `torch`, `rich`, `pyyaml` (see `requirements.txt`)
- *Optional:* `g++` (C++ accelerator), `pyaudio` + `pyrtlsdr` (real hardware)

### Install

```bash
git clone https://github.com/<your-username>/AetherHound.git
cd AetherHound

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Build the C++ accelerator (optional)

```bash
make            # produces src/dsp_fast.so
```

Skip this step and AetherHound falls back to NumPy automatically.

### Train the baseline

The model weights are not committed (`models/*.pth` is git-ignored), so train a baseline on first run:

```bash
python src/train.py
```

This trains the autoencoder on synthetic ambient noise (pink noise, HVAC rumble, fan hum) and writes `models/baseline_autoencoder.pth` plus calibrated thresholds in `models/baseline_metadata.json`.

### Run it

```bash
python src/cli_monitor.py --mode advanced
```

---

## Usage

```bash
# Full live dashboard
python src/cli_monitor.py --mode advanced

# Headless daemon for SIEM ingestion, 100 ticks
python src/cli_monitor.py --mode headless --ticks 100

# Continuous run with buzzer on detection
python src/cli_monitor.py --mode advanced --ticks 0 --buzzer

# Clean ambient test: disable the simulated adversary
python src/cli_monitor.py --no-sim
```

| Flag | Description | Default |
| :-- | :-- | :-- |
| `--mode` | `advanced` (full UI), `headless` (logs only), `demod` (decoder view) | `advanced` |
| `--ticks` | Number of frames to process; `0` = run forever | `100` |
| `--no-sim` | Disable the built-in simulated adversary bursts | off |
| `--log-path` | Where to write JSON alerts | `covert_channel_alerts.json` |
| `--buzzer` | Sound a local alert on detection | off |

---

## Red-Team Simulator

`src/mock_malware.py` is a **benign** test harness that generates the same physical signatures real covert-channel malware would, so you can validate detection without any actual malware.

```bash
# Ultrasonic 2-FSK: writes an inaudible-tone WAV
python src/mock_malware.py --vector ultrasonic_fsk --payload "TOP_SECRET_FLAG"

# Fan-speed Morse via CPU load bursts
python src/mock_malware.py --vector fan_morse --payload "SOS"

# Memory-bus RF emission
python src/mock_malware.py --vector rf_burst

# Everything at once
python src/mock_malware.py --vector all
```

Run the simulator in one terminal and the monitor in another to watch detection and decoding happen live.

---

## Configuration

All tunables live in [`config/settings.yaml`](config/settings.yaml):

| Section | What you can tune |
| :-- | :-- |
| `system` | Sample rate (44.1 kHz), FFT bins (64), chunk length, window function, UI history depth |
| `detection` | Base threshold, adaptive Z-factor, CFAR guard/training cells, CUSUM tolerance, auto-recalibration interval, alert log path, SIEM format (`json` / `syslog` / `cef`) |
| `vectors` | Per-vector enable flag, frequency band, expected carrier, threat ID |
| `demodulation` | Protocols (`morse`, `fsk`, `ook`), FSK mark/space frequencies and baud, Morse unit, confidence cutoff |
| `hardware` | Audio device, SDR enable flag, centre frequency (default 433.92 MHz), sample rate, gain |

---

## Raspberry Pi / Edge Deployment

Tested layout: Raspberry Pi 4/5 + HackRF One + ultrasonic microphone.

```bash
# 1. Plug in the HackRF and microphone over USB
# 2. Install drivers, udev rules, Python deps, C++ engine, and baseline
bash scripts/setup_edge.sh

# 3. Run interactively
python3 src/cli_monitor.py --mode advanced --buzzer

# 4. Or install as a persistent service
sudo cp scripts/aetherhound.service /etc/systemd/system/
sudo systemctl enable --now aetherhound.service
```

> The bundled service file assumes the repo lives at `/home/pi/AetherHound` and runs as user `pi`. Edit `WorkingDirectory` and `User` if yours differ.

> `setup_edge.sh` uses `apt` and `pip` and therefore needs network access **once**. After installation the sensor runs fully offline.

---

## SIEM Alert Format

Each detection is appended to `covert_channel_alerts.json`:

```json
{
  "timestamp_utc": "2026-11-20 07:34:53",
  "threat_vector": "ULTRASONIC_ACOUSTIC",
  "mitre_attck_id": "T1052.001",
  "severity": "CRITICAL",
  "peak_frequency_khz": 20.2,
  "reconstruction_loss_mse": 0.021204,
  "dynamic_threshold": 0.027412,
  "confidence_score_pct": 25.0,
  "snr_db": 52.98,
  "extracted_payload": "<AWAITING_CARRIER>"
}
```

Set `siem_export_format` in `settings.yaml` to `json`, `syslog`, or `cef` to match your collector.

---

## Project Structure

```
AetherHound/
├── config/
│   └── settings.yaml            # DSP, detection, vector, demod & hardware settings
├── docs/
│   ├── project_report.md        # Architecture and weekly milestone report
│   └── threat_model.md          # Physical threat model & attack-surface analysis
├── models/
│   └── baseline_metadata.json   # Calibration thresholds (weights generated by train.py)
├── scripts/
│   ├── setup_edge.sh            # Raspberry Pi / SDR bootstrap
│   ├── aetherhound.service      # systemd unit
│   └── 99-hackrf.rules          # udev rules for non-root SDR access
├── src/
│   ├── cli_monitor.py           # Real-time Rich dashboard & SIEM logger
│   ├── hardware_capture.py      # PyAudio / HackRF / RTL-SDR ingestion + emulator
│   ├── dsp_pipeline.py          # Filters, FFT, spectral features, noise floor
│   ├── gnuradio_flowgraph.py    # GNU Radio-style processing topology
│   ├── dsp_fast.cpp / .py       # C++17 accelerator + ctypes bridge
│   ├── model.py                 # Autoencoders, VAE, HybridEnsembleDetector
│   ├── train.py                 # Baseline training & threshold calibration
│   ├── threat_classifier.py     # Vector / severity / MITRE classification
│   ├── covert_demodulator.py    # 2-FSK, Morse, OOK decoders
│   └── mock_malware.py          # Red-team signal simulator
├── tests/
│   └── test_all.py              # 18 unit tests
├── web/
│   └── index.html               # Project showcase page (see note below)
├── Makefile                     # Builds the C++ engine
└── requirements.txt
```

> **Note:** `web/index.html` is a standalone presentation page that loads fonts and libraries from public CDNs. It is **not** part of the sensor runtime. Open it on a connected machine only; the detector itself never uses it.

---

## Testing

```bash
python tests/test_all.py
# or
python -m pytest tests/ -v
```

The 18 tests cover signal generation and injection, filtering and spectrogram normalisation, noise-floor subtraction, all three autoencoder variants, the hybrid ensemble, Morse and FSK demodulators, vector classification, audio/SDR capture, the GNU Radio flowgraph, and the C++ DSP engine.

---

## Limitations

Being upfront about scope:

- **Validated on synthetic and emulated data.** Reported low false-alarm rates come from calibrated synthetic baselines. Real server rooms differ; **re-train and re-calibrate on-site** before trusting thresholds.
- **Hardware paths need real-world tuning.** SDR and microphone capture are implemented, but antenna placement, gain, and mic response strongly affect results.
- **Thermal and optical channels** are described in the threat model but not yet implemented as live detectors.
- **Decoding assumes known protocols** (2-FSK at the configured frequencies, Morse). Custom or encrypted modulation will be *detected* but not necessarily *decoded*.

---

## Roadmap

- [ ] Real-recording benchmark dataset and published detection metrics
- [ ] Thermal and optical (LED) channel detectors
- [ ] Syslog / CEF export hardening and Splunk/Elastic examples
- [ ] Multi-sensor correlation across several rooms
- [ ] Packaged releases for Raspberry Pi images
- [ ] Wheelhouse for fully offline installs

---

## Ethical Use

AetherHound is a **defensive** tool for auditing and protecting infrastructure you own or are authorised to assess. The included `mock_malware.py` only generates harmless test signals and transmits no real data or exploits. Do not use any component to attack or surveil systems or people without permission.

---

## License

Add your license here (MIT, Apache-2.0, etc.) and include a `LICENSE` file in the repo root.

---

<div align="center">

**Built for the places the internet can't reach.**

If this project helps you, consider giving it a ⭐

</div>
