. The Single Most Critical Fix (Change 14 to 18 tests)

In the tests/ row, update the test count:

diff
- │   └── test_all.py             # 14 unit tests covering all components
+ │   └── test_all.py             # 18 unit tests covering all components
2. The 4 Missing File Rows (~50 Characters Each)

Add these missing module entries into your project tree:

diff
  ├── docs/
+ │   ├── project_report.md       # Full SIGINT milestone technical report
+ │   └── week1_week2_writeup.md  # Formal Week 1 & 2 milestone write-up
  │   └── threat_model.md         # Comprehensive physical threat model & attack surface
  ├── src/
+ │   ├── threat_classifier.py    # MITRE ATT&CK T1052.001 attribution engine
Updated Tree Block (Ready to Copy-Paste)
text
├── docs/
│   ├── project_report.md        # Technical report & milestone matrix
│   ├── threat_model.md          # Physical threat model & attack surface
│   └── week1_week2_writeup.md   # Formal Week 1 & 2 write-up
├── models/
│   ├── baseline_autoencoder.pth # Trained PyTorch autoencoder weights
│   └── baseline_metadata.json   # Statistical calibration thresholds
├── src/
│   ├── cli_monitor.py           # Real-time multi-panel Rich dashboard
│   ├── covert_demodulator.py    # 2-FSK & Morse protocol demodulator
│   ├── dsp_pipeline.py          # Butterworth SOS filters, FFT, spectral features
│   ├── mock_malware.py          # Red-team multi-vector malware simulator
│   ├── model.py                 # Autoencoders & Hybrid CFAR/CUSUM detector
│   ├── threat_classifier.py     # MITRE ATT&CK attribution & severity engine
│   └── train.py                 # Neural baseline training pipeline
└── tests/
    └── test_all.py              # 18 unit tests covering all components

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
