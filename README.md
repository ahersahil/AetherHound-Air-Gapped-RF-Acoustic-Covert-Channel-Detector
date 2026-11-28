AetherHound Advanced v3.0: Air-Gapped SIGINT Defense Suite

AetherHound Advanced is an enterprise-grade hardware-software Signals Intelligence (SIGINT) defense system engineered to detect, classify, and demodulate out-of-band acoustic, ultrasonic, and electromagnetic covert channel exfiltration from air-gapped critical infrastructure.

Key Capabilities
Multi-Vector Covert Channel Detection:
Ultrasonic Audio (18 kHz – 22 kHz): Detects inaudible acoustic exfiltration (MOSQUITO, BadBIOS).
Fan Acoustic Modulation (100 Hz – 1.8 kHz): Tracks CPU/GPU load-induced PWM fan acoustic pitch shifting (Fansmitter).
Parasitic RF Leakage (SDR & RF Proxies): Identifies electromagnetic bus radiation (GSMem, AirHopper, RAMBO).
Hybrid Neural & Statistical Ensemble:
PyTorch Deep Autoencoder trained on ambient baseline server room acoustics.
Cell-Averaging Constant False Alarm Rate (CA-CFAR) spectral peak detector.
Cumulative Sum (CUSUM) temporal drift tracker.
Dynamic adaptive Z-score thresholding with zero false positives.
Real-Time Covert Demodulation & Protocol Decoding:
2-FSK Demodulator: Frequency discriminator assembling Mark (19.5 kHz) and Space (20.5 kHz) tones into decoded ASCII payload streams.
Morse Code Demodulator: Schmitt-trigger envelope detector with adaptive dot-timing recovery.
Rich Terminal UI & SIEM Integration:
Live 64-bin color spectral waterfall with frequency axis markers (30+ to 60 FPS).
Real-time telemetry: Peak Frequency, SNR (dB), Wiener Flatness, Reconstruction Loss, Confidence %.
Visual alarm banner and local audio buzzer alerting (--buzzer).
Structured audit trail logged to covert_channel_alerts.json with MITRE ATT&CK mapping (T1052.001).
Hardware Acceleration & Edge Support:
Native C++ vectorized DSP matrix math engine (dsp_fast.cpp / Makefile).
Raspberry Pi 4/5 + HackRF One / RTL-SDR automated deployment scripts.
Red-Team Covert Channel Simulator:
Multi-vector adversarial payload generator (mock_malware.py) producing ultrasonic FSK WAV audio, CPU fan load bursts, and memory bus thrashing.
Project Structure

AetherHound_Production_Ready_v2/ ├── config/ │ └── settings.yaml # Central runtime, DSP, vector, and SIEM thresholds ├── docs/ │ ├── project_report.md # Comprehensive technical report & milestone matrix │ ├── threat_model.md # Physical threat model & MITRE T1052.001 analysis │ └── week1_week2_writeup.md # Formal Week 1 & Week 2 submission write-up ├── models/ │ ├── baseline_autoencoder.pth # Trained PyTorch autoencoder weights │ └── baseline_metadata.json # Statistical calibration thresholds & metrics ├── scripts/ │ ├── 99-hackrf.rules # Linux UDEV permissions for HackRF & RTL-SDR │ ├── aetherhound.service # Systemd background service for headless edge nodes │ └── setup_edge.sh # Automated Raspberry Pi & SDR setup script ├── src/ │ ├── cli_monitor.py # Real-time multi-panel Rich dashboard & buzzer alerts │ ├── covert_demodulator.py # 2-FSK, Morse, and OOK protocol demodulator │ ├── dsp_fast.cpp # C++ high-performance matrix math & CFAR acceleration │ ├── dsp_fast.py # Python ctypes bridge for C++ DSP library │ ├── dsp_pipeline.py # Butterworth SOS filters, FFT, spectral features, noise floor │ ├── gnuradio_flowgraph.py # GNU Radio DSP flowgraph pipeline │ ├── hardware_capture.py # RTL-SDR, HackRF, and ultrasonic mic ingestion layer │ ├── mock_malware.py # Red-team multi-vector malware simulator │ ├── model.py # Autoencoder, TemporalConv1D, VAE & HybridEnsembleDetector │ ├── threat_classifier.py # MITRE ATT&CK TTP attribution & severity scoring │ └── train.py # Self-contained neural training & calibration pipeline ├── tests/ │ └── test_all.py # 18 unit tests covering all modules (100% passing) ├── web/ │ └── index.html # Cinematic 3D Three.js visualizer & live emulator GUI ├── Makefile # C++ compilation configuration └── requirements.txt # Python dependencies (numpy, scipy, torch, rich, pyyaml)

Setup & Quick Start

Install Dependencies: pip install -r requirements.txt

Train Neural Baseline & Calibrate Sensor: python src/train.py

Launch the Live SIGINT Terminal Dashboard:

Standard 30+ FPS live waterfall display:

python src/cli_monitor.py --mode advanced

With local audio buzzer alert enabled:

python src/cli_monitor.py --mode advanced --buzzer

In headless daemon mode for SIEM ingestion:

python src/cli_monitor.py --mode headless --ticks 100

Run Red-Team Malware Simulation:

Ultrasonic 2-FSK acoustic exfiltration (synthesizes inaudible audio)

python src/mock_malware.py --vector ultrasonic_fsk --payload "TOP_SECRET_FLAG"

CPU cooling fan acoustic modulation (Morse Code)

python src/mock_malware.py --vector fan_morse --payload "SOS"

Parasitic RF memory bus emission

python src/mock_malware.py --vector rf_burst

Run Verification Test Suite: python tests/test_all.py

All 18 unit tests will execute and verify the entire system.
