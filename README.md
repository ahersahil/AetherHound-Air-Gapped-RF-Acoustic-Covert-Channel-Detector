
# AetherHound Advanced v3.0: Air-Gapped SIGINT Defense SuiteAetherHound Advanced v3.0: Air-Gapped SIGINT Defense Suite

AetherHound Advanced is an enterprise-grade hardware-software Signals Intelligence (SIGINT) defense system engineered to detect, classify, and demodulate out-of-band acoustic, ultrasonic, and electromagnetic covert channel exfiltration from air-gapped critical infrastructure.

---

# On W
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
