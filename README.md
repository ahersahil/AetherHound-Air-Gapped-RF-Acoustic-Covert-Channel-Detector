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
  - Live 64-bin color spectral waterfall with frequency axis markers (30+ to 60 FPS).
  - Real-time telemetry: Peak Frequency, SNR (dB), Wiener Flatness, Reconstruction Loss, Confidence %.
  - Live decoded plaintext stream buffer.
  - Visual alarm banner and local audio buzzer alerting (`--buzzer`).
  - Structured audit trail logged to `covert_channel_alerts.json` with MITRE ATT&CK mapping (**T1052.001**).
- **Hardware Acceleration & Edge Support**:
  - Native C++ vectorized DSP matrix math engine (`dsp_fast.cpp` / `Makefile`).
  - Raspberry Pi 4/5 + HackRF One / RTL-SDR automated deployment scripts.
- **Interactive 3D Web Visualizer**:
  - Standalone browser GUI (`web/index.html`) featuring an interactive Three.js holographic globe, real-time audio waterfall, and red-team attack injection triggers.
- **Red-Team Covert Channel Simulator**:
  - Multi-vector adversarial payload generator (`mock_malware.py`) producing ultrasonic FSK WAV audio, CPU fan load bursts, and memory bus thrashing.

