"""Realistic physical ambient acoustic & hard-negative interference synthesizer."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.signal import butter, sosfilt


@dataclass
class AmbientConfig:
    """Parameterized realistic server-room acoustic background model."""

    pink_level: float = 0.08
    brown_level: float = 0.06
    hvac_level: float = 0.12
    hvac_cutoff_hz: float = 110.0
    mains_hz: float = 60.0
    mains_level: float = 0.14
    mains_harmonics: Tuple[int, ...] = (1, 2, 3, 4, 5)
    fan_base_freqs_hz: Tuple[float, ...] = (240.0, 450.0, 580.0)
    fan_level: float = 0.16
    fan_drift_hz: float = 3.5
    fan_num_harmonics: int = 4
    coil_whine_hz: float = 8400.0
    coil_whine_level: float = 0.03
    transient_rate_hz: float = 0.45
    transient_level: float = 0.25

    @classmethod
    def sample_random(cls, rng: np.random.Generator) -> "AmbientConfig":
        """Draws domain-randomized server-room parameters for training/eval diversity."""
        num_fans = int(rng.integers(2, 5))
        fan_freqs = tuple(float(rng.uniform(160.0, 680.0)) for _ in range(num_fans))
        mains = float(rng.choice([50.0, 60.0]))
        return cls(
            pink_level=float(rng.uniform(0.04, 0.14)),
            brown_level=float(rng.uniform(0.03, 0.11)),
            hvac_level=float(rng.uniform(0.06, 0.20)),
            hvac_cutoff_hz=float(rng.uniform(75.0, 145.0)),
            mains_hz=mains,
            mains_level=float(rng.uniform(0.05, 0.22)),
            fan_base_freqs_hz=fan_freqs,
            fan_level=float(rng.uniform(0.08, 0.24)),
            fan_drift_hz=float(rng.uniform(1.5, 7.0)),
            fan_num_harmonics=int(rng.integers(3, 6)),
            coil_whine_hz=float(rng.uniform(3200.0, 15500.0)),
            coil_whine_level=float(rng.uniform(0.005, 0.05)),
            transient_rate_hz=float(rng.uniform(0.15, 0.9)),
            transient_level=float(rng.uniform(0.10, 0.38)),
        )


def generate_colored_noise(
    num_samples: int,
    fs: float,
    exponent: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generates zero-mean, unit-RMS 1/f^exponent noise via spectral shaping."""
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float64)
    white = rng.standard_normal(num_samples)
    if exponent == 0.0:
        std = float(np.std(white))
        return white / (std + 1e-12)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / fs)
    f_min = max(1.0, freqs[1] if len(freqs) > 1 else 1.0)
    scale = 1.0 / (np.maximum(freqs, f_min) ** (exponent / 2.0))
    scale[0] = 0.0
    spectrum = np.fft.rfft(white) * scale
    colored = np.fft.irfft(spectrum, n=num_samples)
    colored -= np.mean(colored)
    std = float(np.std(colored))
    return colored / (std + 1e-12)


def _generate_hvac_rumble(
    num_samples: int,
    fs: float,
    cutoff_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    raw = rng.standard_normal(num_samples)
    nyq = 0.5 * fs
    low = max(1e-4, 18.0 / nyq)
    high = min(0.95, cutoff_hz / nyq)
    if low < high:
        sos = butter(3, [low, high], btype="bandpass", output="sos")
        rumble = sosfilt(sos, raw)
    else:
        rumble = raw
    t = np.arange(num_samples, dtype=np.float64) / fs
    lfo_hz = float(rng.uniform(0.15, 0.45))
    lfo = 1.0 + 0.25 * np.sin(2.0 * np.pi * lfo_hz * t + float(rng.uniform(0, 2 * np.pi)))
    rumble = rumble * lfo
    rumble -= np.mean(rumble)
    return rumble / (float(np.std(rumble)) + 1e-12)


def _generate_fan_bank(
    num_samples: int,
    fs: float,
    base_freqs_hz: Tuple[float, ...],
    drift_hz: float,
    num_harmonics: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """Synthesizes multiple cooling fans with slow Ornstein-Uhlenbeck RPM drift and harmonics."""
    out = np.zeros(num_samples, dtype=np.float64)
    fan_meta: List[Dict[str, float]] = []
    if num_samples == 0 or not base_freqs_hz:
        return out, fan_meta

    # Generate drift at a coarse control rate (~50 Hz) and interpolate for fast synthesis
    ctrl_rate = min(50.0, fs)
    n_ctrl = max(2, int(np.ceil(num_samples / fs * ctrl_rate)) + 1)
    t_ctrl = np.linspace(0.0, num_samples / fs, n_ctrl)
    t_full = np.arange(num_samples, dtype=np.float64) / fs
    dt = t_ctrl[1] - t_ctrl[0]
    theta = 0.35
    sigma = drift_hz * np.sqrt(2.0 * theta)

    for idx, f0 in enumerate(base_freqs_hz):
        freq_ctrl = np.empty(n_ctrl, dtype=np.float64)
        freq_ctrl[0] = f0 + float(rng.uniform(-drift_hz, drift_hz))
        for i in range(1, n_ctrl):
            df = theta * (f0 - freq_ctrl[i - 1]) * dt + sigma * np.sqrt(dt) * float(rng.standard_normal())
            freq_ctrl[i] = max(40.0, freq_ctrl[i - 1] + df)
        inst_freq = np.interp(t_full, t_ctrl, freq_ctrl)
        base_phase = 2.0 * np.pi * np.cumsum(inst_freq) / fs + float(rng.uniform(0, 2 * np.pi))

        fan_sig = np.zeros(num_samples, dtype=np.float64)
        fan_weight = 1.0 / (1.0 + 0.25 * idx)
        for h in range(1, num_harmonics + 1):
            if h * f0 >= 0.45 * fs:
                break
            # Slight turbulence phase spread on higher harmonics
            jitter = 0.08 * h * np.sin(2.0 * np.pi * float(rng.uniform(0.8, 3.0)) * t_full)
            amp = fan_weight / (h ** 1.25)
            fan_sig += amp * np.sin(h * base_phase + jitter)
        out += fan_sig
        fan_meta.append({"base_hz": round(float(f0), 2), "mean_hz": round(float(np.mean(inst_freq)), 2)})

    out -= np.mean(out)
    std = float(np.std(out))
    if std > 1e-12:
        out /= std
    return out, fan_meta


def _generate_mains_hum(
    num_samples: int,
    fs: float,
    mains_hz: float,
    harmonics: Tuple[int, ...],
    rng: np.random.Generator,
) -> np.ndarray:
    t = np.arange(num_samples, dtype=np.float64) / fs
    hum = np.zeros(num_samples, dtype=np.float64)
    for h in harmonics:
        freq = mains_hz * h
        if freq >= 0.48 * fs:
            continue
        phase = float(rng.uniform(0, 2 * np.pi))
        amp = 1.0 / (h ** 1.15)
        hum += amp * np.sin(2.0 * np.pi * freq * t + phase)
    hum -= np.mean(hum)
    std = float(np.std(hum))
    return hum / (std + 1e-12)


def _generate_coil_whine(
    num_samples: int,
    fs: float,
    center_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    t = np.arange(num_samples, dtype=np.float64) / fs
    wobble_hz = float(rng.uniform(0.3, 1.8))
    wobble_dev = float(rng.uniform(5.0, 25.0))
    inst_freq = center_hz + wobble_dev * np.sin(2.0 * np.pi * wobble_hz * t)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / fs + float(rng.uniform(0, 2 * np.pi))
    whine = np.sin(phase)
    if 2.0 * center_hz < 0.48 * fs:
        whine += 0.35 * np.sin(2.0 * phase + float(rng.uniform(0, 2 * np.pi)))
    whine -= np.mean(whine)
    return whine / (float(np.std(whine)) + 1e-12)


def generate_transient_events(
    num_samples: int,
    fs: float,
    rate_hz: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Generates door slams, keyboard click bursts, and speech-band bursts."""
    out = np.zeros(num_samples, dtype=np.float64)
    events: List[Dict[str, Any]] = []
    duration_sec = num_samples / fs
    if duration_sec <= 0.05 or rate_hz <= 0.0:
        return out, events

    num_events = int(rng.poisson(rate_hz * duration_sec))
    for _ in range(num_events):
        kind = str(rng.choice(["door_slam", "keyboard_clicks", "speech_burst"]))
        start_idx = int(rng.integers(0, max(1, num_samples - int(0.05 * fs))))

        if kind == "door_slam":
            ev_len = min(num_samples - start_idx, int(rng.uniform(0.08, 0.22) * fs))
            if ev_len < 16:
                continue
            t_ev = np.arange(ev_len, dtype=np.float64) / fs
            decay = np.exp(-t_ev / float(rng.uniform(0.025, 0.06)))
            thud = (
                np.sin(2.0 * np.pi * float(rng.uniform(40.0, 95.0)) * t_ev)
                + 0.4 * rng.standard_normal(ev_len)
            ) * decay
            out[start_idx : start_idx + ev_len] += 1.4 * thud / (np.max(np.abs(thud)) + 1e-12)
            events.append({"kind": kind, "start_sec": round(start_idx / fs, 3), "duration_sec": round(ev_len / fs, 3)})

        elif kind == "keyboard_clicks":
            n_clicks = int(rng.integers(3, 9))
            cursor = start_idx
            click_start = start_idx
            for _ in range(n_clicks):
                c_len = min(num_samples - cursor, int(rng.uniform(0.006, 0.018) * fs))
                if c_len < 8:
                    break
                t_c = np.arange(c_len, dtype=np.float64) / fs
                env = np.exp(-t_c / 0.003)
                fc = float(rng.uniform(1800.0, 5200.0))
                click = env * (0.6 * np.sin(2.0 * np.pi * fc * t_c) + 0.6 * rng.standard_normal(c_len))
                out[cursor : cursor + c_len] += 0.9 * click / (np.max(np.abs(click)) + 1e-12)
                cursor += int(rng.uniform(0.06, 0.14) * fs)
                if cursor >= num_samples:
                    break
            events.append(
                {
                    "kind": kind,
                    "start_sec": round(click_start / fs, 3),
                    "duration_sec": round(min(num_samples, cursor) / fs - click_start / fs, 3),
                }
            )

        else:  # speech_burst
            ev_len = min(num_samples - start_idx, int(rng.uniform(0.25, 0.9) * fs))
            if ev_len < 64:
                continue
            raw = rng.standard_normal(ev_len)
            nyq = 0.5 * fs
            low = max(1e-4, 300.0 / nyq)
            high = min(0.95, 3400.0 / nyq)
            sos = butter(3, [low, high], btype="bandpass", output="sos")
            band = sosfilt(sos, raw)
            t_ev = np.arange(ev_len, dtype=np.float64) / fs
            syllable_hz = float(rng.uniform(3.0, 6.5))
            env = np.hanning(ev_len) * (0.5 + 0.5 * np.sin(2.0 * np.pi * syllable_hz * t_ev))
            burst = band * env
            out[start_idx : start_idx + ev_len] += 0.75 * burst / (np.max(np.abs(burst)) + 1e-12)
            events.append({"kind": kind, "start_sec": round(start_idx / fs, 3), "duration_sec": round(ev_len / fs, 3)})

    return out, events


def generate_hard_negative_interferer(
    num_samples: int,
    fs: float,
    kind: str,
    rng: np.random.Generator,
    amplitude: float = 0.25,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Generates realistic benign narrowband/transient interferers designed to challenge detectors:
    - pilot_19k: steady 19 kHz pilot/sync tone (no modulation)
    - switching_whine: switching power supply whine in upper audio/ultrasonic edge
    - fan_ramp: slow smooth non-covert thermal fan RPM ramp
    - speech_slam: high-energy room speech + door slam transients
    """
    t = np.arange(num_samples, dtype=np.float64) / fs
    if kind == "pilot_19k":
        freq_hz = 19000.0 + float(rng.uniform(-15.0, 15.0))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        sig = amplitude * np.sin(2.0 * np.pi * freq_hz * t + phase)
        return sig, {"hard_negative_kind": kind, "freq_hz": round(freq_hz, 2), "amplitude": amplitude}

    if kind == "switching_whine":
        base_hz = float(rng.uniform(15200.0, 18900.0))
        drift = float(rng.uniform(8.0, 25.0)) * np.sin(2.0 * np.pi * 0.2 * t)
        phase = 2.0 * np.pi * np.cumsum(base_hz + drift) / fs
        sig = amplitude * (0.85 * np.sin(phase) + 0.25 * np.sin(0.5 * phase))
        return sig, {"hard_negative_kind": kind, "freq_hz": round(base_hz, 2), "amplitude": amplitude}

    if kind == "fan_ramp":
        f_start = float(rng.uniform(350.0, 520.0))
        f_end = f_start + float(rng.uniform(120.0, 320.0))
        # Smooth bell-shaped thermal ramp (non-binary, non-periodic)
        profile = np.sin(np.pi * np.linspace(0.0, 1.0, num_samples)) ** 2
        inst_f = f_start + (f_end - f_start) * profile
        phase = 2.0 * np.pi * np.cumsum(inst_f) / fs
        sig = amplitude * (0.75 * np.sin(phase) + 0.35 * np.sin(2.0 * phase) + 0.15 * np.sin(3.0 * phase))
        return sig, {"hard_negative_kind": kind, "f_start_hz": round(f_start, 2), "f_end_hz": round(f_end, 2)}

    if kind == "speech_slam":
        sig, ev = generate_transient_events(num_samples, fs, rate_hz=max(2.0, 3.0 / max(0.5, num_samples / fs)), rng=rng)
        peak = float(np.max(np.abs(sig)))
        if peak > 1e-9:
            sig = amplitude * (sig / peak) * 1.4
        return sig, {"hard_negative_kind": kind, "events": ev}

    raise ValueError(f"Unknown hard-negative kind: {kind}")


def generate_ambient_room(
    duration_sec: float,
    fs: int = 44100,
    rng: Optional[np.random.Generator] = None,
    config: Optional[AmbientConfig] = None,
    include_transients: bool = True,
    hard_negative: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Synthesizes multi-component server-room ambient audio with ground-truth metadata."""
    if rng is None:
        rng = np.random.default_rng()
    if config is None:
        config = AmbientConfig()

    num_samples = int(round(duration_sec * fs))
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float32), {"config": asdict(config), "events": []}

    pink = config.pink_level * generate_colored_noise(num_samples, fs, exponent=1.0, rng=rng)
    brown = config.brown_level * generate_colored_noise(num_samples, fs, exponent=2.0, rng=rng)
    hvac = config.hvac_level * _generate_hvac_rumble(num_samples, fs, config.hvac_cutoff_hz, rng)
    fans_raw, fan_meta = _generate_fan_bank(
        num_samples, fs, config.fan_base_freqs_hz, config.fan_drift_hz, config.fan_num_harmonics, rng
    )
    fans = config.fan_level * fans_raw
    mains = config.mains_level * _generate_mains_hum(num_samples, fs, config.mains_hz, config.mains_harmonics, rng)
    coil = config.coil_whine_level * _generate_coil_whine(num_samples, fs, config.coil_whine_hz, rng)

    combined = pink + brown + hvac + fans + mains + coil
    events: List[Dict[str, Any]] = []
    if include_transients and duration_sec >= 0.2:
        trans, events = generate_transient_events(num_samples, fs, config.transient_rate_hz, rng)
        combined += config.transient_level * trans

    hard_neg_meta: Optional[Dict[str, Any]] = None
    if hard_negative:
        hn_sig, hard_neg_meta = generate_hard_negative_interferer(num_samples, fs, hard_negative, rng)
        combined += hn_sig

    meta = {
        "duration_sec": float(duration_sec),
        "sample_rate_hz": int(fs),
        "fans": fan_meta,
        "mains_hz": config.mains_hz,
        "coil_whine_hz": config.coil_whine_hz,
        "transients": events,
        "hard_negative": hard_neg_meta,
    }
    return combined.astype(np.float32), meta
