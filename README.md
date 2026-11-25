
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
Setup & Quick Start
1. Install Dependencies
bash
pip install -r requirements.txt
2. Train Neural Baseline & Calibrate Sensor
bash
python src/train.py
3. Launch the Live SIGINT Terminal Dashboard
bash
python src/cli_monitor.py --mode advanced

To run in headless daemon mode for SIEM ingestion:

bash
python src/cli_monitor.py --mode headless --ticks 100
4. Run Red-Team Malware Simulation

In a separate terminal, test the system against simulated physical exfiltration:

bash
# Ultrasonic 2-FSK acoustic exfiltration (synthesizes inaudible audio)
python src/mock_malware.py --vector ultrasonic_fsk --payload "TOP_SECRET_FLAG"
# CPU cooling fan acoustic modulation
python src/mock_malware.py --vector fan_morse --payload "SOS"
# Parasitic RF memory bus emission
python src/mock_malware.py --vector rf_burst
5. Run Verification Test Suite
bash
python tests/test_all.py

All 14 unit tests will execute and verify the DSP pipeline, neural models, demodulators, and threat classifier.
