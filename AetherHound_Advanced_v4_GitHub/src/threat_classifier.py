import time

ATTACK_SIGNATURES = {
    "ULTRASONIC_ACOUSTIC": {
        "mitre_id": "T1052.001",
        "description": "Inaudible ultrasonic covert channel (18-22 kHz) via audio speakers",
        "known_vectors": ["MOSQUITO", "BadBIOS", "SilverPush Beacons"],
        "severity": "CRITICAL",
        "carrier_band_khz": (18.0, 22.0),
        "typical_bitrate": "8 - 64 bps",
        "recommended_action": "Mute audio output; deploy physical ultrasonic attenuation or microphone blockers."
    },
    "FAN_PWM_ACOUSTIC": {
        "mitre_id": "T1052.001",
        "description": "Acoustic fan speed harmonic modulation via controlled CPU/GPU workloads",
        "known_vectors": ["Fansmitter", "AiR-ViBeR"],
        "severity": "HIGH",
        "carrier_band_khz": (0.1, 1.8),
        "typical_bitrate": "0.5 - 4 bps",
        "recommended_action": "Lock PWM fan speed to fixed RPM; enforce CPU load rate-limiting."
    },
    "PARASITIC_RF_LEAKAGE": {
        "mitre_id": "T1052.001",
        "description": "Electromagnetic radiation leaked from RAM/GPU memory bus during rhythmic read/write bursts",
        "known_vectors": ["GSMem", "AirHopper", "USBee", "RAMBO"],
        "severity": "CRITICAL",
        "carrier_band_khz": (500.0, 25000.0),
        "typical_bitrate": "100 - 1000 bps",
        "recommended_action": "Verify Faraday cage shielding; isolate memory bus clock frequencies."
    },
    "THERMAL_CPU_FLUX": {
        "mitre_id": "T1052.001",
        "description": "Thermal oscillation covert channel transmitting through chassis thermal sensors",
        "known_vectors": ["BitWhisper"],
        "severity": "MEDIUM",
        "carrier_band_khz": (0.001, 0.05),
        "typical_bitrate": "0.1 - 0.5 bps",
        "recommended_action": "Increase HVAC air circulation; physical air separation >= 1 meter."
    }
}

class ThreatClassifier:
    """Classifies detected SIGINT anomalies and generates SIEM-grade threat telemetry."""
    
    @staticmethod
    def classify(peak_freq_khz, snr_db, loss, threshold):
        """
        Maps signal parameters to known adversary tactics, techniques, and procedures (TTPs).
        """
        # 1. Ultrasonic acoustic band
        if 17.5 <= peak_freq_khz <= 22.5:
            sig = ATTACK_SIGNATURES["ULTRASONIC_ACOUSTIC"]
            vector_name = "ULTRASONIC_ACOUSTIC"
        # 2. Fan acoustic band
        elif 0.08 <= peak_freq_khz <= 2.0:
            sig = ATTACK_SIGNATURES["FAN_PWM_ACOUSTIC"]
            vector_name = "FAN_PWM_ACOUSTIC"
        # 3. High-frequency RF
        elif peak_freq_khz > 50.0:
            sig = ATTACK_SIGNATURES["PARASITIC_RF_LEAKAGE"]
            vector_name = "PARASITIC_RF_LEAKAGE"
        else:
            sig = ATTACK_SIGNATURES["ULTRASONIC_ACOUSTIC"]
            vector_name = "UNCLASSIFIED_PHYSICAL_COVERT_CHANNEL"

        confidence_pct = min(99.9, round(((loss - threshold) / (threshold + 1e-6) + 1.0) * 75.0, 1))

        return {
            "threat_vector": vector_name,
            "mitre_attck_id": sig.get("mitre_id", "T1052.001"),
            "severity": sig.get("severity", "HIGH"),
            "description": sig.get("description", "Physical covert channel exfiltration"),
            "known_adversaries": sig.get("known_vectors", ["Unknown"]),
            "estimated_bitrate": sig.get("typical_bitrate", "1-10 bps"),
            "recommended_action": sig.get("recommended_action", "Investigate host processes."),
            "confidence_pct": confidence_pct,
            "timestamp_epoch": time.time(),
            "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        }
