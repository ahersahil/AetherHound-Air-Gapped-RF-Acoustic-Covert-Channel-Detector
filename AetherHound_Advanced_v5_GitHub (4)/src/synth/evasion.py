"""Evasion-style test-case generators (low duty cycle, frequency hopping, sub-noise DSSS, slow drift)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .waveforms import _shape_symbol_sequence, generate_ultrasonic_waveform


def embed_low_duty_cycle(
    burst_wave: np.ndarray,
    total_samples: int,
    fs: float,
    duty_cycle: float = 0.12,
    start_sec: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Places a burst waveform inside a longer zero-padded buffer so active duty cycle
    matches `duty_cycle` (or keeps full burst if shorter). Returns (padded_wave, active_mask, meta).
    """
    if rng is None:
        rng = np.random.default_rng()
    burst_len = len(burst_wave)
    target_total = max(total_samples, int(round(burst_len / max(0.02, min(1.0, duty_cycle)))))

    if start_sec is not None:
        start_idx = int(np.clip(round(start_sec * fs), 0, max(0, target_total - burst_len)))
    else:
        margin = max(1, target_total - burst_len)
        start_idx = int(rng.integers(0, margin)) if margin > 1 else 0

    is_cpx = np.iscomplexobj(burst_wave)
    out = np.zeros(target_total, dtype=np.complex128 if is_cpx else np.float64)
    end_idx = min(target_total, start_idx + burst_len)
    out[start_idx:end_idx] = burst_wave[: end_idx - start_idx]

    mask = np.zeros(target_total, dtype=bool)
    mask[start_idx:end_idx] = True
    meta = {
        "evasion": "low_duty",
        "duty_cycle": round(float(np.mean(mask)), 4),
        "start_sec": round(start_idx / fs, 4),
        "end_sec": round(end_idx / fs, 4),
    }
    return out, mask, meta


def generate_frequency_hopping_ultrasonic(
    bits: Sequence[int],
    fs: int = 44100,
    baud: float = 20.0,
    hop_freqs_hz: Sequence[float] = (18400.0, 19100.0, 19800.0, 20500.0, 21200.0),
    symbols_per_hop: int = 4,
    tone_shift_hz: float = 250.0,
    amplitude: float = 0.8,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Generates a frequency-hopping 2-FSK ultrasonic signal hopping across `hop_freqs_hz`
    every `symbols_per_hop` bits.
    """
    if rng is None:
        rng = np.random.default_rng()
    sps = max(8, int(round(fs / float(baud))))
    bit_arr = [int(b) & 1 for b in bits]
    hop_list = [min(0.48 * fs, float(f)) for f in hop_freqs_hz]

    # Deterministic hop pattern per hop dwell
    hop_order = [int(rng.integers(0, len(hop_list))) for _ in range((len(bit_arr) + symbols_per_hop - 1) // symbols_per_hop)]
    sym_freqs: List[float] = []
    for idx, b in enumerate(bit_arr):
        center = hop_list[hop_order[idx // symbols_per_hop]]
        f_sym = center + (tone_shift_hz if b == 1 else -tone_shift_hz)
        sym_freqs.append(min(0.485 * fs, f_sym))

    freq_track = _shape_symbol_sequence(sym_freqs, sps, pulse_shaping="rc", rolloff=0.35)
    phase = 2.0 * np.pi * np.cumsum(freq_track) / float(fs) + float(rng.uniform(0, 2 * np.pi))
    wave = amplitude * np.sin(phase)

    meta = {
        "vector": "ultrasonic",
        "modulation": "fhss_2fsk",
        "evasion": "fhss",
        "carrier_hz": round(float(np.mean(hop_list)), 2),
        "hop_freqs_hz": [round(f, 2) for f in hop_list],
        "symbols_per_hop": int(symbols_per_hop),
        "baud": round(fs / float(sps), 3),
    }
    return wave, meta


def generate_spread_subnoise_ultrasonic(
    bits: Sequence[int],
    fs: int = 44100,
    carrier_hz: float = 20000.0,
    chip_rate_hz: float = 400.0,
    spreading_factor: int = 16,
    amplitude: float = 0.4,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Generates a DSSS BPSK spread-spectrum ultrasonic signal designed to operate
    below the broadband/narrowband noise floor.
    """
    if rng is None:
        rng = np.random.default_rng()
    pn_code = rng.choice([-1.0, 1.0], size=spreading_factor)
    chips: List[float] = []
    for b in bits:
        sym = 1.0 if (int(b) & 1) == 1 else -1.0
        chips.extend((sym * pn_code).tolist())

    sps_chip = max(8, int(round(fs / float(chip_rate_hz))))
    env = _shape_symbol_sequence(chips, sps_chip, pulse_shaping="rc", rolloff=0.35)
    t = np.arange(len(env), dtype=np.float64) / float(fs)
    phi0 = float(rng.uniform(0, 2 * np.pi))
    wave = amplitude * env * np.sin(2.0 * np.pi * float(carrier_hz) * t + phi0)

    meta = {
        "vector": "ultrasonic",
        "modulation": "dsss_bpsk",
        "evasion": "spread",
        "carrier_hz": float(carrier_hz),
        "chip_rate_hz": round(fs / float(sps_chip), 2),
        "spreading_factor": int(spreading_factor),
        "baud": round((fs / float(sps_chip)) / float(spreading_factor), 3),
    }
    return wave, meta


def apply_slow_drift_amplitude(
    wave: np.ndarray,
    start_scale: float = 0.08,
    end_scale: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Applies a slow linear amplitude ramp to test resistance against adaptive baseline poisoning."""
    ramp = np.linspace(float(start_scale), float(end_scale), len(wave), dtype=np.float64)
    return wave * ramp, {"evasion": "slow_drift", "start_scale": float(start_scale), "end_scale": float(end_scale)}
