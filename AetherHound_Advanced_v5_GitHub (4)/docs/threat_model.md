# AetherHound Advanced: Threat Model & Physical Attack Surface Analysis

## 1. Executive Summary
Air-gapped and high-security enclave systems (SCADA, cryptographic key vaults, defense command centers, air-gapped workstations) isolate network boundaries by physically disconnecting Ethernet, Wi-Fi, Bluetooth, and cellular modems. 

However, advanced physical side-channel and covert exfiltration attacks exploit the physics of hardware components (speakers, fans, memory buses, power distribution, LEDs) to broadcast data across physical air gaps. **AetherHound Advanced v3.0** implements real-time hardware-software signals intelligence (SIGINT) defense against multi-band physical covert channels.

---

## 2. Threat Vector Taxonomy & Detection Mechanisms

| Threat Vector | Real-World Precedents | Physical Carrier & Modulation | Frequency Band | AetherHound Detection & Demodulation Engine | MITRE ATT&CK Mapping |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ultrasonic Covert Audio** | *MOSQUITO*, *BadBIOS*, *SilverPush* | Inaudible acoustic pressure waves via standard speaker / buzzer. 2-FSK or OOK modulation. | 18 kHz – 22 kHz | Highpass & bandpass Butterworth SOS filtering, CFAR peak detector, 2-FSK Mark/Space discriminator, real-time ASCII byte assembler. | **T1052.001** (Exfiltration over Physical Medium) |
| **Fan PWM Acoustic Modulation** | *Fansmitter*, *AiR-ViBeR* | Alternating CPU/GPU core load cycles to modulate cooling fan RPM and acoustic pitch (Morse code). | 100 Hz – 1.8 kHz | STFT spectrogram tracking, harmonic comb filter, adaptive Schmitt-trigger Morse decoder with dynamic dot-timing recovery. | **T1052.001** (Exfiltration over Physical Medium) |
| **Parasitic RF Bus Leakage** | *GSMem*, *AirHopper*, *USBee*, *RAMBO* | Memory bus & DDR RAM stride memory accesses functioning as an accidental software-defined radio antenna. | 500 kHz – 25 MHz (parasitic harmonics) | SDR IQ streaming interface / RF proxy monitoring, spectral flatness & Wiener entropy anomaly tracking, CUSUM drift detection. | **T1052.001** / **T1001** (Data Obfuscation) |
| **Thermal Flux Exfiltration** | *BitWhisper* | Controlled CPU core thermal dissipation creating heat gradients measured by adjacent thermal sensors. | 0.001 Hz – 0.05 Hz | Ultra-low-frequency trend decomposition and gradient differential thresholding. | **T1052.001** (Exfiltration over Physical Medium) |
| **Optical / LED Modulation** | *xLED*, *HardDiskLED* | Blinking hard-drive activity or keyboard lock LEDs at high frequencies exceeding human visual flicker fusion. | Optical (1 kHz – 10 kHz) | Optical photodiode pulse-width demodulator and OOK bitstream parser. | **T1052.001** (Exfiltration over Physical Medium) |

---

## 3. Defense Architecture & Neural Anomaly Detection

```
+---------------------------------------------------------------------------------+
|                           PHYSICAL SENSING LAYER                                |
|  - Microphones (Audible & Ultrasonic 18-22 kHz)                                 |
|  - Accelerometers & Chassis Vibration Sensors                                   |
|  - SDR Receiver (RTL-SDR / HackRF for Parasitic RF Leakage)                     |
+---------------------------------------------------------------------------------+
                                       |
                                       v
+---------------------------------------------------------------------------------+
|                              DSP INGESTION ENGINE                               |
|  - Butterworth SOS Multi-Band Filtering (Ultrasonic / Fan / RF)                 |
|  - STFT Windowing (Hann / Blackman-Harris) & Energy Normalization               |
|  - Adaptive Noise Floor Estimation & Spectral Subtraction                       |
|  - Telemetry: Peak Freq, SNR (dB), Centroid, Rolloff, Flatness (Wiener Entropy) |
+---------------------------------------------------------------------------------+
                                       |
                   +-------------------+-------------------+
                   |                                       |
                   v                                       v
+-------------------------------------+   +-------------------------------------+
|        NEURAL ANOMALY DETECTOR      |   |    STATISTICAL ENSEMBLE DETECTOR    |
| - Baseline Spectrogram Autoencoder  |   | - Cell-Averaging CFAR Detector      |
| - Temporal Conv1D Autoencoder       |   | - CUSUM Accumulative Drift Filter   |
| - Variational Autoencoder (ELBO)    |   | - Adaptive Z-Score Floor            |
+-------------------------------------+   +-------------------------------------+
                   |                                       |
                   +-------------------+-------------------+
                                       |
                                       v
+---------------------------------------------------------------------------------+
|                    HYBRID DECISION & INCIDENT CLASSIFIER                        |
| - Multi-factor Anomaly Verdict & Weighted Confidence Score                      |
| - MITRE ATT&CK TTP Attribution (T1052.001)                                      |
| - Severity Rating (CRITICAL / HIGH / MEDIUM / LOW)                              |
+---------------------------------------------------------------------------------+
                   |                                       |
                   v                                       v
+-------------------------------------+   +-------------------------------------+
|       REAL-TIME DEMODULATOR         |   |          INCIDENT RESPONSE          |
| - 2-FSK Mark/Space Tone Discriminator|  | - Rich Terminal Waterfall Display   |
| - Adaptive Schmitt Morse Decoder    |   | - SIEM JSON / CEF / Syslog Dispatch |
| - ASCII/Hex Bitstream Reconstructor |   | - Automated Audio Mute / Alerting   |
+-------------------------------------+   +-------------------------------------+
```

---

## 4. Recommended Defensive Remediation Playbook

1. **Ultrasonic Audio Channels**:
   - Disconnect or physically disable non-essential internal buzzers and chassis speakers.
   - Deploy physical acoustic baffles or ultrasound attenuation foam inside server enclosures.
   - Enforce OS audio output driver sandboxing and real-time high-pass audio mute hooks.

2. **Fan PWM Channels**:
   - Configure BIOS/UEFI fan profiles to static fixed RPM mode rather than dynamic load-following curves.
   - Implement OS kernel CPU frequency scaling governors with random micro-jitter.

3. **Parasitic RF Channels**:
   - Enforce Faraday cage rack enclosures and TEMPEST-certified shielding standards.
   - Utilize spread-spectrum memory clocking (SSCG) to diffuse EM harmonic spikes across wide bandwidths.
