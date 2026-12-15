"""Centralized loader for config/settings.yaml ensuring canonical bands and thresholds."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple
import yaml

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_CONFIG_PATH = os.path.join(_REPO_ROOT, "config", "settings.yaml")

DEFAULT_SETTINGS: Dict[str, Any] = {
    "system": {
        "sample_rate_hz": 44100,
        "fft_bins": 64,
        "chunk_duration_sec": 0.25,
        "fft_window": "hann",
        "history_depth": 32,
        "active_mode": "advanced",
    },
    "detection": {
        "base_threshold": 0.018,
        "adaptive_z_factor": 2.8,
        "cfar_guard_cells": 2,
        "cfar_training_cells": 8,
        "cfar_threshold_factor": 2.6,
        "cusum_drift_tolerance": 0.004,
        "cusum_threshold": 0.025,
        "cusum_freeze_threshold": 0.008,
        "baseline_alpha": 0.94,
        "baseline_max_step_delta": 0.02,
        "persistence_window": 6,
        "persistence_min_hits": 2,
        "fusion_prob_threshold": 0.50,
        "classifier_unknown_threshold": 0.45,
        "alert_log_file": "covert_channel_alerts.json",
    },
    "vectors": {
        "ultrasonic": {
            "enabled": True,
            "min_hz": 18000,
            "max_hz": 22000,
            "expected_carrier_hz": 20000,
            "threat_id": "T1052.001-ACOUSTIC-ULTRASONIC",
        },
        "fan_modulation": {
            "enabled": True,
            "min_hz": 100,
            "max_hz": 1800,
            "expected_carrier_hz": 450,
            "threat_id": "T1052.001-ACOUSTIC-FAN-PWM",
        },
        "rf_memory_leakage": {
            "enabled": True,
            "min_hz": 500000,
            "max_hz": 25000000,
            "threat_id": "T1052.001-RF-BUS-EMISSION",
        },
        "thermal": {
            "enabled": True,
            "min_hz": 0.001,
            "max_hz": 0.05,
            "sample_rate_hz": 1.0,
            "threat_id": "T1052.001-THERMAL-FLUX",
        },
    },
    "demodulation": {
        "enabled": True,
        "fsk": {"mark_freq_hz": 19500, "space_freq_hz": 20500, "baud_rate": 20},
        "morse": {"base_unit_sec": 0.12},
        "confidence_cutoff": 0.65,
    },
    "hardware": {
        "audio_input_device": "default",
        "enable_sdr": False,
        "sdr_center_freq_hz": 433920000,
        "sdr_sample_rate": 2048000,
        "sdr_gain_db": 32.0,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_settings(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Loads settings.yaml merged onto canonical defaults."""
    path = config_path or DEFAULT_CONFIG_PATH
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}
            return _deep_merge(DEFAULT_SETTINGS, loaded)
        except Exception:
            pass
    return dict(DEFAULT_SETTINGS)


def get_vector_bands_hz(settings: Optional[Dict[str, Any]] = None) -> Dict[str, Tuple[float, float]]:
    """Returns canonical (min_hz, max_hz) tuples driven by settings.yaml."""
    cfg = settings if settings is not None else load_settings()
    vecs = cfg.get("vectors", {})
    return {
        "ULTRASONIC_ACOUSTIC": (
            float(vecs["ultrasonic"]["min_hz"]),
            float(vecs["ultrasonic"]["max_hz"]),
        ),
        "FAN_PWM_ACOUSTIC": (
            float(vecs["fan_modulation"]["min_hz"]),
            float(vecs["fan_modulation"]["max_hz"]),
        ),
        "PARASITIC_RF_LEAKAGE": (
            float(vecs["rf_memory_leakage"]["min_hz"]),
            float(vecs["rf_memory_leakage"]["max_hz"]),
        ),
        "THERMAL_CPU_FLUX": (
            float(vecs["thermal"]["min_hz"]),
            float(vecs["thermal"]["max_hz"]),
        ),
    }
