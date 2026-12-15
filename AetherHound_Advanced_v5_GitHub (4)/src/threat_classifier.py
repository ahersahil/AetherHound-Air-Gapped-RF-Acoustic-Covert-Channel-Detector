"""Feature-Based Calibrated SIGINT Threat Classifier driven by config/settings.yaml."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize

try:
    from config_loader import get_vector_bands_hz, load_settings
    from dsp_pipeline import extract_comprehensive_features
except ImportError:
    from src.config_loader import get_vector_bands_hz, load_settings
    from src.dsp_pipeline import extract_comprehensive_features

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_CLASSIFIER_PATH = os.path.join(_REPO_ROOT, "models", "threat_classifier.json")

CLASS_NAMES = (
    "CLEAN",
    "ULTRASONIC_ACOUSTIC",
    "FAN_PWM_ACOUSTIC",
    "PARASITIC_RF_LEAKAGE",
    "THERMAL_CPU_FLUX",
)


def _build_attack_signatures(settings: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    bands = get_vector_bands_hz(settings)
    u_lo, u_hi = bands["ULTRASONIC_ACOUSTIC"]
    f_lo, f_hi = bands["FAN_PWM_ACOUSTIC"]
    r_lo, r_hi = bands["PARASITIC_RF_LEAKAGE"]
    t_lo, t_hi = bands["THERMAL_CPU_FLUX"]

    return {
        "ULTRASONIC_ACOUSTIC": {
            "mitre_id": "T1052.001",
            "description": f"Inaudible ultrasonic covert channel ({u_lo/1000:.0f}-{u_hi/1000:.0f} kHz) via audio speakers",
            "known_vectors": ["MOSQUITO", "BadBIOS", "SilverPush Beacons"],
            "severity": "CRITICAL",
            "carrier_band_hz": (u_lo, u_hi),
            "carrier_band_khz": (u_lo / 1000.0, u_hi / 1000.0),
            "typical_bitrate": "8 - 64 bps",
            "recommended_action": "Mute audio output; deploy physical ultrasonic attenuation or microphone blockers.",
        },
        "FAN_PWM_ACOUSTIC": {
            "mitre_id": "T1052.001",
            "description": f"Acoustic fan speed harmonic modulation ({f_lo:.0f}-{f_hi:.0f} Hz) via controlled CPU/GPU workloads",
            "known_vectors": ["Fansmitter", "AiR-ViBeR"],
            "severity": "HIGH",
            "carrier_band_hz": (f_lo, f_hi),
            "carrier_band_khz": (f_lo / 1000.0, f_hi / 1000.0),
            "typical_bitrate": "0.5 - 4 bps",
            "recommended_action": "Lock PWM fan speed to fixed RPM; enforce CPU load rate-limiting.",
        },
        "PARASITIC_RF_LEAKAGE": {
            "mitre_id": "T1052.001",
            "description": f"Electromagnetic radiation leaked from RAM/GPU memory bus ({r_lo/1e3:.0f} kHz-{r_hi/1e6:.0f} MHz)",
            "known_vectors": ["GSMem", "AirHopper", "USBee", "RAMBO"],
            "severity": "CRITICAL",
            "carrier_band_hz": (r_lo, r_hi),
            "carrier_band_khz": (r_lo / 1000.0, r_hi / 1000.0),
            "typical_bitrate": "100 - 1000 bps",
            "recommended_action": "Verify Faraday cage shielding; isolate memory bus clock frequencies.",
        },
        "THERMAL_CPU_FLUX": {
            "mitre_id": "T1052.001",
            "description": f"Thermal oscillation covert channel ({t_lo:.3f}-{t_hi:.3f} Hz) through chassis thermal sensors",
            "known_vectors": ["BitWhisper"],
            "severity": "MEDIUM",
            "carrier_band_hz": (t_lo, t_hi),
            "carrier_band_khz": (t_lo / 1000.0, t_hi / 1000.0),
            "typical_bitrate": "0.01 - 0.1 bps",
            "recommended_action": "Increase HVAC air circulation; enforce physical air separation >= 1 meter.",
        },
        "UNKNOWN": {
            "mitre_id": "T1052.001",
            "description": "Unattributed physical anomaly outside calibrated covert-channel feature signatures",
            "known_vectors": ["Unidentified Anomaly / Interferer"],
            "severity": "LOW",
            "carrier_band_hz": (0.0, 0.0),
            "carrier_band_khz": (0.0, 0.0),
            "typical_bitrate": "Unknown",
            "recommended_action": "Inspect raw spectrum and ambient interference sources before escalating.",
        },
    }


ATTACK_SIGNATURES = _build_attack_signatures()


def features_to_vector(features: Dict[str, Any]) -> np.ndarray:
    """Maps extracted DSP + modulation feature dictionary to a fixed 19-D vector."""
    domain = str(features.get("domain", "audio"))
    peak_hz = float(features.get("peak_freq_hz", 0.0))
    bw_hz = float(features.get("bandwidth_3db_hz", 0.0))
    mod_est = str(features.get("modulation_est", "NONE"))

    return np.array(
        [
            float(np.log10(max(peak_hz, 1e-4))),
            float(features.get("ultrasonic_band_ratio", 0.0)),
            float(features.get("fan_band_ratio", 0.0)),
            float(features.get("thermal_band_ratio", 0.0)),
            1.0 if domain == "rf_iq" else 0.0,
            1.0 if domain == "thermal" else 0.0,
            float(min(40.0, float(features.get("ultrasonic_peak_snr_db", 0.0))) / 40.0),
            float(min(40.0, float(features.get("fan_peak_snr_db", 0.0))) / 40.0),
            float(min(40.0, float(features.get("thermal_peak_snr_db", 0.0))) / 40.0),
            float(np.log10(max(bw_hz, 1e-4) + 1.0) / 5.0),
            float(features.get("spectral_flatness", 1.0)),
            float(max(float(features.get("fsk_score", 0.0)), float(features.get("fan_fsk_score", 0.0)))),
            float(features.get("ook_score", 0.0)),
            float(features.get("cyclo_score", features.get("periodicity", 0.0))),
            float(features.get("duty_cycle", 0.0)),
            float(features.get("harmonic_ratio", 0.0)),
            1.0 if "FSK" in mod_est else 0.0,
            1.0 if "OOK" in mod_est else 0.0,
            1.0 if "FAN" in mod_est else 0.0,
        ],
        dtype=np.float64,
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / (np.sum(exps, axis=-1, keepdims=True) + 1e-12)


class CalibratedFeatureClassifier:
    """
    Multinomial logistic feature classifier with Platt / temperature scaling calibration.
    Pure NumPy/SciPy for fast inference and exact convex optimization.
    """

    def __init__(
        self,
        weights: Optional[np.ndarray] = None,
        bias: Optional[np.ndarray] = None,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
        temperature: float = 1.0,
        class_names: Sequence[str] = CLASS_NAMES,
    ):
        self.class_names = tuple(class_names)
        n_feat = 19
        n_cls = len(self.class_names)
        self.weights = np.zeros((n_feat, n_cls), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        self.bias = np.zeros(n_cls, dtype=np.float64) if bias is None else np.asarray(bias, dtype=np.float64)
        self.mean = np.zeros(n_feat, dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64)
        self.std = np.ones(n_feat, dtype=np.float64) if std is None else np.maximum(1e-6, np.asarray(std, dtype=np.float64))
        self.temperature = float(max(0.1, temperature))
        self.is_trained = weights is not None

    def logits(self, X: np.ndarray) -> np.ndarray:
        x_norm = (np.asarray(X, dtype=np.float64) - self.mean) / self.std
        return x_norm @ self.weights + self.bias

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.logits(X) / self.temperature
        return _softmax(logits)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        l2: float = 0.05,
    ) -> Dict[str, Any]:
        X_arr = np.asarray(X_train, dtype=np.float64)
        y_arr = np.asarray(y_train, dtype=np.int64)
        self.mean = np.mean(X_arr, axis=0)
        self.std = np.maximum(1e-4, np.std(X_arr, axis=0))
        X_norm = (X_arr - self.mean) / self.std

        n_feat = X_norm.shape[1]
        n_cls = len(self.class_names)
        n_samples = len(X_norm)
        y_onehot = np.eye(n_cls, dtype=np.float64)[y_arr]

        def obj(params: np.ndarray) -> Tuple[float, np.ndarray]:
            W = params[: n_feat * n_cls].reshape(n_feat, n_cls)
            b = params[n_feat * n_cls :]
            probs = _softmax(X_norm @ W + b)
            nll = -np.sum(y_onehot * np.log(probs + 1e-12)) / n_samples
            reg = 0.5 * l2 * float(np.sum(W ** 2))
            diff = (probs - y_onehot) / n_samples
            gW = X_norm.T @ diff + l2 * W
            gb = np.sum(diff, axis=0)
            return float(nll + reg), np.concatenate([gW.ravel(), gb])

        x0 = np.zeros(n_feat * n_cls + n_cls, dtype=np.float64)
        res = minimize(obj, x0, jac=True, method="L-BFGS-B", options={"maxiter": 400})
        self.weights = res.x[: n_feat * n_cls].reshape(n_feat, n_cls)
        self.bias = res.x[n_feat * n_cls :]
        self.is_trained = True

        if X_val is not None and y_val is not None and len(X_val) > 5:
            val_logits = self.logits(X_val)
            yv = np.asarray(y_val, dtype=np.int64)
            yv_oh = np.eye(n_cls, dtype=np.float64)[yv]

            def cal_obj(t_arr: np.ndarray) -> float:
                T = float(np.exp(t_arr[0]))
                p = _softmax(val_logits / T)
                return float(-np.mean(np.sum(yv_oh * np.log(p + 1e-12), axis=-1)))

            cal_res = minimize(cal_obj, np.array([0.0]), method="Nelder-Mead")
            self.temperature = float(np.clip(np.exp(cal_res.x[0]), 0.25, 8.0))
        else:
            self.temperature = 1.0

        val_probs = self.predict_proba(X_val if X_val is not None else X_arr)
        yv_eval = np.asarray(y_val if y_val is not None else y_arr, dtype=np.int64)
        val_acc = float(np.mean(np.argmax(val_probs, axis=1) == yv_eval))
        return {"converged": bool(res.success), "temperature": round(self.temperature, 4), "val_accuracy": round(val_acc, 4)}

    def save(self, path: str = DEFAULT_CLASSIFIER_PATH) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        data = {
            "class_names": list(self.class_names),
            "weights": self.weights.tolist(),
            "bias": self.bias.tolist(),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "temperature": self.temperature,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str = DEFAULT_CLASSIFIER_PATH) -> "CalibratedFeatureClassifier":
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                return cls(
                    weights=d["weights"],
                    bias=d["bias"],
                    mean=d["mean"],
                    std=d["std"],
                    temperature=d.get("temperature", 1.0),
                    class_names=d.get("class_names", CLASS_NAMES),
                )
            except Exception:
                pass
        return cls()


class ThreatClassifier:
    """Classifies detected SIGINT anomalies using calibrated multi-feature inference."""

    _cached_model: Optional[CalibratedFeatureClassifier] = None

    @classmethod
    def get_model(cls, model_path: str = DEFAULT_CLASSIFIER_PATH) -> CalibratedFeatureClassifier:
        if cls._cached_model is None or not cls._cached_model.is_trained:
            cls._cached_model = CalibratedFeatureClassifier.load(model_path)
        return cls._cached_model

    @classmethod
    def reload_model(cls, model_path: str = DEFAULT_CLASSIFIER_PATH) -> CalibratedFeatureClassifier:
        cls._cached_model = CalibratedFeatureClassifier.load(model_path)
        return cls._cached_model

    @staticmethod
    def _heuristic_calibrated_probs(features: Dict[str, Any], settings: Dict[str, Any]) -> np.ndarray:
        bands = get_vector_bands_hz(settings)
        u_lo, u_hi = bands["ULTRASONIC_ACOUSTIC"]
        f_lo, f_hi = bands["FAN_PWM_ACOUSTIC"]
        r_lo, r_hi = bands["PARASITIC_RF_LEAKAGE"]
        t_lo, t_hi = bands["THERMAL_CPU_FLUX"]

        peak_hz = float(features.get("peak_freq_hz", 0.0))
        domain = str(features.get("domain", "audio"))
        u_snr = float(features.get("ultrasonic_peak_snr_db", features.get("snr_db", 0.0)))
        f_snr = float(features.get("fan_peak_snr_db", features.get("snr_db", 0.0)))
        t_snr = float(features.get("thermal_peak_snr_db", features.get("snr_db", 0.0)))
        mod_u = max(float(features.get("fsk_score", 0.0)), float(features.get("ook_score", 0.0)), float(features.get("cyclo_score", 0.0)))
        harm = float(features.get("harmonic_ratio", 0.0))

        logits = np.array([0.8, -3.0, -3.0, -3.0, -3.0], dtype=np.float64)
        if domain == "rf_iq" or (r_lo <= peak_hz <= r_hi):
            logits[3] = 1.0 + 0.12 * min(25.0, float(features.get("snr_db", 0.0)))
        elif domain == "thermal" or (t_lo <= peak_hz <= t_hi):
            logits[4] = 0.8 + 0.12 * min(25.0, t_snr)
        elif u_lo <= peak_hz <= u_hi or float(features.get("ultrasonic_band_ratio", 0.0)) > 0.2:
            logits[1] = 0.4 + 0.12 * min(25.0, u_snr) + 1.8 * mod_u
        elif f_lo <= peak_hz <= f_hi:
            logits[2] = 0.3 + 0.10 * min(25.0, f_snr) + 1.4 * harm + 1.2 * float(features.get("fan_fsk_score", 0.0))

        return _softmax(logits)

    @classmethod
    def classify(
        cls,
        peak_freq_khz: float = 0.0,
        snr_db: float = 0.0,
        loss: float = 0.0,
        threshold: float = 0.015,
        signal: Optional[np.ndarray] = None,
        fs: float = 44100.0,
        domain: str = "audio",
        features: Optional[Dict[str, Any]] = None,
        settings: Optional[Dict[str, Any]] = None,
        model_path: str = DEFAULT_CLASSIFIER_PATH,
    ) -> Dict[str, Any]:
        """
        Maps extracted physical/modulation features to calibrated covert-channel classes.
        Returns UNKNOWN with low calibrated probability instead of falling back to ultrasonic.
        """
        cfg = settings if settings is not None else load_settings()
        signatures = _build_attack_signatures(cfg)
        bands = get_vector_bands_hz(cfg)
        det_cfg = cfg.get("detection", {})
        unknown_thresh = float(det_cfg.get("classifier_unknown_threshold", 0.45))

        if features is not None:
            feats = dict(features)
        elif signal is not None:
            feats = extract_comprehensive_features(signal, fs=fs, domain=domain, settings=cfg)
        else:
            peak_hz = float(peak_freq_khz) * 1000.0
            u_lo, u_hi = bands["ULTRASONIC_ACOUSTIC"]
            f_lo, f_hi = bands["FAN_PWM_ACOUSTIC"]
            t_lo, t_hi = bands["THERMAL_CPU_FLUX"]
            r_lo, r_hi = bands["PARASITIC_RF_LEAKAGE"]
            inferred_domain = "rf_iq" if r_lo <= peak_hz <= r_hi else ("thermal" if t_lo <= peak_hz <= t_hi else domain)
            feats = {
                "domain": inferred_domain,
                "peak_freq_hz": peak_hz,
                "snr_db": float(snr_db),
                "bandwidth_3db_hz": 200.0 if inferred_domain == "audio" else 1000.0,
                "spectral_flatness": 0.15 if snr_db > 6.0 else 0.7,
                "ultrasonic_band_ratio": 0.65 if u_lo <= peak_hz <= u_hi else 0.02,
                "ultrasonic_peak_snr_db": float(snr_db) if u_lo <= peak_hz <= u_hi else 2.0,
                "fan_band_ratio": 0.60 if f_lo <= peak_hz <= f_hi else 0.05,
                "fan_peak_snr_db": float(snr_db) if f_lo <= peak_hz <= f_hi else 2.0,
                "thermal_band_ratio": 0.75 if t_lo <= peak_hz <= t_hi else 0.0,
                "thermal_peak_snr_db": float(snr_db) if t_lo <= peak_hz <= t_hi else 0.0,
                "fsk_score": 0.55 if (u_lo <= peak_hz <= u_hi and snr_db >= 8.0) else 0.0,
                "fan_fsk_score": 0.45 if (f_lo <= peak_hz <= f_hi and snr_db >= 8.0) else 0.0,
                "ook_score": 0.35 if snr_db >= 8.0 else 0.0,
                "cyclo_score": 0.45 if snr_db >= 8.0 else 0.0,
                "periodicity": 0.45 if snr_db >= 8.0 else 0.0,
                "duty_cycle": 0.6,
                "harmonic_ratio": 0.45 if f_lo <= peak_hz <= f_hi else 0.02,
                "modulation_est": "ULTRASONIC_FSK" if u_lo <= peak_hz <= u_hi else ("FAN_PWM_MOD" if f_lo <= peak_hz <= f_hi else "NONE"),
            }

        model = cls.get_model(model_path)
        if model.is_trained and (signal is not None or features is not None):
            vec = features_to_vector(feats).reshape(1, -1)
            probs = model.predict_proba(vec)[0]
        else:
            probs = cls._heuristic_calibrated_probs(feats, cfg)

        class_probs = {name: round(float(probs[i]), 4) for i, name in enumerate(CLASS_NAMES)}
        threat_probs = probs[1:]
        best_threat_offset = int(np.argmax(threat_probs))
        best_threat_name = CLASS_NAMES[1 + best_threat_offset]
        best_threat_prob = float(threat_probs[best_threat_offset])
        clean_prob = float(probs[0])

        peak_hz = float(feats.get("peak_freq_hz", float(peak_freq_khz) * 1000.0))
        u_lo, u_hi = bands["ULTRASONIC_ACOUSTIC"]
        f_lo, f_hi = bands["FAN_PWM_ACOUSTIC"]
        in_any_band = (
            any(lo <= peak_hz <= hi for lo, hi in bands.values())
            or str(feats.get("domain", "audio")) in ("rf_iq", "thermal")
            or (
                float(feats.get("ultrasonic_peak_snr_db", 0.0)) >= 11.0
                and u_lo <= float(feats.get("ultrasonic_peak_freq_hz", 0.0)) <= u_hi
                and max(float(feats.get("fsk_score", 0.0)), float(feats.get("ook_score", 0.0)), float(feats.get("cyclo_score", 0.0))) >= 0.2
            )
            or (
                float(feats.get("fan_peak_snr_db", 0.0)) >= 12.0
                and f_lo <= float(feats.get("fan_peak_freq_hz", 0.0)) <= f_hi
                and max(float(feats.get("fan_fsk_score", 0.0)), float(feats.get("harmonic_ratio", 0.0))) >= 0.25
            )
        )

        if best_threat_prob < unknown_thresh or (clean_prob > best_threat_prob + 0.10) or not in_any_band:
            vector_name = "UNKNOWN"
            calibrated_prob = min(best_threat_prob, unknown_thresh - 0.01) if not in_any_band else best_threat_prob
            sig = signatures["UNKNOWN"]
        else:
            vector_name = best_threat_name
            calibrated_prob = best_threat_prob
            sig = signatures[vector_name]

        confidence_pct = round(float(np.clip(calibrated_prob * 100.0, 0.1, 99.9)), 1)

        return {
            "threat_vector": vector_name,
            "mitre_attck_id": sig.get("mitre_id", "T1052.001"),
            "severity": sig.get("severity", "LOW"),
            "description": sig.get("description", "Physical covert channel exfiltration"),
            "known_adversaries": sig.get("known_vectors", ["Unknown"]),
            "estimated_bitrate": sig.get("typical_bitrate", "Unknown"),
            "recommended_action": sig.get("recommended_action", "Investigate host processes."),
            "confidence_pct": confidence_pct,
            "calibrated_probability": round(float(calibrated_prob), 4),
            "class_probabilities": class_probs,
            "timestamp_epoch": time.time(),
            "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        }
