"""Parameterized covert-channel waveform generators (Ultrasonic, Fan PWM, RF I/Q, Thermal)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.signal import fftconvolve, lfilter

MORSE_CODE: Dict[str, str] = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".",
    "F": "..-.", "G": "--.", "H": "....", "I": "..", "J": ".---",
    "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---",
    "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-",
    "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--",
    "Z": "--..", "0": "-----", "1": ".----", "2": "..---", "3": "...--",
    "4": "....-", "5": ".....", "6": "-....", "7": "--...", "8": "---..",
    "9": "----.", "_": "..--.-", "-": "-....-",
}


def _pulse_kernel(sps: int, pulse_shaping: str, rolloff: float = 0.35, span_syms: int = 4) -> np.ndarray:
    """Builds a smooth raised-cosine / root-raised-cosine edge-shaping kernel with zero center ISI."""
    if pulse_shaping == "none" or sps < 4:
        return np.ones(1, dtype=np.float64)

    beta = float(np.clip(rolloff, 0.05, 1.0))
    # Keep kernel width <= 0.75 * sps so neighboring symbols never cause ISI at symbol centers
    frac = 0.30 + 0.40 * beta if pulse_shaping == "rc" else 0.40 + 0.40 * beta
    k_len = max(3, int(round(sps * min(0.75, frac))))
    if k_len % 2 == 0:
        k_len += 1

    if pulse_shaping == "rc":
        # Raised-cosine (Hann-shaped) smooth transition window, non-negative -> zero overshoot
        h = np.hanning(k_len + 2)[1:-1]
    elif pulse_shaping == "rrc":
        t = np.linspace(-0.5, 0.5, k_len)
        h = np.sqrt(np.maximum(0.0, np.cos(np.pi * t)))
    else:
        raise ValueError(f"Unsupported pulse_shaping '{pulse_shaping}'")

    s = float(np.sum(h))
    if abs(s) > 1e-12:
        h /= s
    return h


def _shape_symbol_sequence(
    symbol_values: Sequence[float],
    samples_per_sym: int,
    pulse_shaping: str = "rc",
    rolloff: float = 0.35,
) -> np.ndarray:
    """Converts discrete symbol sequence to sample-rate waveform with optional pulse shaping."""
    raw = np.repeat(np.asarray(symbol_values, dtype=np.float64), samples_per_sym)
    if pulse_shaping == "none" or len(raw) == 0:
        return raw

    kernel = _pulse_kernel(samples_per_sym, pulse_shaping=pulse_shaping, rolloff=rolloff)
    if len(kernel) <= 1:
        return raw
    # Pad edges with boundary values so endpoints don't drop abruptly unless desired
    pad = len(kernel) // 2
    padded = np.pad(raw, (pad, pad), mode="edge")
    shaped = fftconvolve(padded, kernel, mode="valid")[: len(raw)]
    return shaped


def generate_ultrasonic_waveform(
    bits: Sequence[int],
    fs: int = 44100,
    modulation: str = "2fsk",
    baud: float = 20.0,
    carrier_hz: float = 20000.0,
    mark_hz: Optional[float] = None,
    space_hz: Optional[float] = None,
    tone_spacing_hz: float = 500.0,
    amplitude: float = 0.8,
    phase_continuous: bool = True,
    pulse_shaping: str = "rc",
    rolloff: float = 0.35,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Generates parameterized ultrasonic covert-channel waveform:
    Supports 2fsk, 4fsk, ook, bpsk with configurable baud, carrier, amplitude,
    continuous vs discontinuous phase transitions, and raised-cosine pulse shaping.
    """
    if rng is None:
        rng = np.random.default_rng()
    mod = modulation.lower()
    sps = max(8, int(round(fs / float(baud))))
    actual_baud = fs / float(sps)
    bit_arr = [int(b) & 1 for b in bits]

    if mod == "2fsk":
        f_mark = float(mark_hz) if mark_hz is not None else float(carrier_hz + 0.5 * tone_spacing_hz)
        f_space = float(space_hz) if space_hz is not None else float(carrier_hz - 0.5 * tone_spacing_hz)
        # Keep tones safely below Nyquist
        f_mark = min(f_mark, 0.485 * fs)
        f_space = min(f_space, 0.485 * fs)
        sym_freqs = [f_mark if b == 1 else f_space for b in bit_arr]
        total_samples = len(sym_freqs) * sps

        if phase_continuous:
            freq_track = _shape_symbol_sequence(sym_freqs, sps, pulse_shaping=pulse_shaping, rolloff=rolloff)
            phase = 2.0 * np.pi * np.cumsum(freq_track) / float(fs) + float(rng.uniform(0, 2 * np.pi))
            wave = amplitude * np.sin(phase)
        else:
            wave = np.empty(total_samples, dtype=np.float64)
            t_sym = np.arange(sps, dtype=np.float64) / float(fs)
            for idx, f_sym in enumerate(sym_freqs):
                phi0 = float(rng.uniform(0, 2 * np.pi))
                seg = amplitude * np.sin(2.0 * np.pi * f_sym * t_sym + phi0)
                if pulse_shaping != "none":
                    taper = np.minimum(16, sps // 4)
                    if taper > 1:
                        win = np.hanning(2 * taper)
                        seg[:taper] *= win[:taper]
                        seg[-taper:] *= win[taper:]
                wave[idx * sps : (idx + 1) * sps] = seg
        carrier_info: Dict[str, Any] = {
            "carrier_hz": round(0.5 * (f_mark + f_space), 2),
            "mark_hz": round(f_mark, 2),
            "space_hz": round(f_space, 2),
        }

    elif mod == "4fsk":
        padded = list(bit_arr)
        if len(padded) % 2 != 0:
            padded.append(0)
        offsets = [-1.5, -0.5, 0.5, 1.5]
        freqs_4 = [min(0.485 * fs, carrier_hz + off * tone_spacing_hz) for off in offsets]
        sym_freqs = [freqs_4[(padded[i] << 1) | padded[i + 1]] for i in range(0, len(padded), 2)]
        total_samples = len(sym_freqs) * sps

        if phase_continuous:
            freq_track = _shape_symbol_sequence(sym_freqs, sps, pulse_shaping=pulse_shaping, rolloff=rolloff)
            phase = 2.0 * np.pi * np.cumsum(freq_track) / float(fs) + float(rng.uniform(0, 2 * np.pi))
            wave = amplitude * np.sin(phase)
        else:
            wave = np.empty(total_samples, dtype=np.float64)
            t_sym = np.arange(sps, dtype=np.float64) / float(fs)
            for idx, f_sym in enumerate(sym_freqs):
                phi0 = float(rng.uniform(0, 2 * np.pi))
                wave[idx * sps : (idx + 1) * sps] = amplitude * np.sin(2.0 * np.pi * f_sym * t_sym + phi0)
        carrier_info = {"carrier_hz": round(float(carrier_hz), 2), "freqs_hz": [round(f, 2) for f in freqs_4]}

    elif mod == "ook":
        fc = min(float(carrier_hz), 0.485 * fs)
        sym_amps = [1.0 if b == 1 else 0.0 for b in bit_arr]
        env = _shape_symbol_sequence(sym_amps, sps, pulse_shaping=pulse_shaping, rolloff=rolloff)
        env = np.clip(env, 0.0, 1.2)
        t = np.arange(len(env), dtype=np.float64) / float(fs)
        if phase_continuous:
            phase = 2.0 * np.pi * fc * t + float(rng.uniform(0, 2 * np.pi))
        else:
            phase = np.empty_like(t)
            for idx in range(len(sym_amps)):
                phi0 = float(rng.uniform(0, 2 * np.pi))
                s0, s1 = idx * sps, (idx + 1) * sps
                phase[s0:s1] = 2.0 * np.pi * fc * (np.arange(sps) / float(fs)) + phi0
        wave = amplitude * env * np.sin(phase)
        carrier_info = {"carrier_hz": round(fc, 2)}

    elif mod == "bpsk":
        fc = min(float(carrier_hz), 0.485 * fs)
        sym_vals = [1.0 if b == 1 else -1.0 for b in bit_arr]
        # Default to raised-cosine envelope shaping if requested
        env = _shape_symbol_sequence(sym_vals, sps, pulse_shaping=pulse_shaping, rolloff=rolloff)
        t = np.arange(len(env), dtype=np.float64) / float(fs)
        phi0 = float(rng.uniform(0, 2 * np.pi))
        if phase_continuous:
            wave = amplitude * env * np.sin(2.0 * np.pi * fc * t + phi0)
        else:
            # Discontinuous phase jumps at symbol boundaries without envelope zero-crossing
            raw_sym = np.repeat(np.asarray(sym_vals, dtype=np.float64), sps)
            wave = amplitude * raw_sym * np.sin(2.0 * np.pi * fc * t + phi0)
        carrier_info = {"carrier_hz": round(fc, 2)}

    else:
        raise ValueError(f"Unsupported ultrasonic modulation: {modulation}")

    meta = {
        "vector": "ultrasonic",
        "modulation": mod,
        "baud": round(actual_baud, 3),
        "samples_per_symbol": sps,
        "phase_continuous": bool(phase_continuous),
        "pulse_shaping": pulse_shaping,
        "rolloff": float(rolloff),
        **carrier_info,
    }
    return wave.astype(np.float64), meta


def _ascii_to_morse_units(text: str) -> List[int]:
    """Converts ASCII text into unit-level on/off sequence (dot=1, dash=3)."""
    units: List[int] = []
    cleaned = text.upper().strip() or "SOS"
    for w_idx, word in enumerate(cleaned.split(" ")):
        if w_idx > 0:
            units.extend([0] * 4)  # Extra 4 units -> total 7-unit word gap after 3-unit char gap
        for c_idx, ch in enumerate(word):
            code = MORSE_CODE.get(ch)
            if not code:
                continue
            for s_idx, sym in enumerate(code):
                units.extend([1] * (1 if sym == "." else 3))
                if s_idx < len(code) - 1:
                    units.append(0)
            if c_idx < len(word) - 1:
                units.extend([0] * 3)
    units.extend([0] * 3)
    return units


def generate_fan_pwm_waveform(
    bits: Optional[Sequence[int]] = None,
    payload_text: str = "SOS",
    fs: int = 44100,
    modulation: str = "fsk",
    baud: float = 2.0,
    unit_sec: float = 0.25,
    base_freq_hz: float = 440.0,
    shift_freq_hz: float = 720.0,
    inertia_tau_sec: float = 0.18,
    harmonic_spread_hz: float = 4.0,
    amplitude: float = 0.7,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Synthesizes PWM-induced fan RPM shifts as slow FSK or Morse with realistic
    first-order fan mechanical inertia lag and harmonic spreading.
    """
    if rng is None:
        rng = np.random.default_rng()
    mod = modulation.lower()

    if mod == "morse":
        units = _ascii_to_morse_units(payload_text)
        sps = max(64, int(round(fs * unit_sec)))
        target_seq = [shift_freq_hz if u == 1 else base_freq_hz for u in units]
    elif mod == "fsk":
        if bits is None:
            raise ValueError("bits must be provided for fan_fsk modulation")
        sps = max(64, int(round(fs / float(baud))))
        target_seq = [shift_freq_hz if (int(b) & 1) == 1 else base_freq_hz for b in bits]
    else:
        raise ValueError(f"Unsupported fan modulation: {modulation}")

    f_target = np.repeat(np.asarray(target_seq, dtype=np.float64), sps)
    n = len(f_target)

    # First-order mechanical inertia lag: H(s) = 1 / (tau*s + 1)
    if inertia_tau_sec > 1e-4:
        alpha = 1.0 - np.exp(-1.0 / (float(fs) * float(inertia_tau_sec)))
        zi = [f_target[0] * (1.0 - alpha)]
        f_inst, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], f_target, zi=zi)
    else:
        f_inst = f_target

    # Harmonic spreading via narrowband turbulence jitter
    ctrl_rate = min(80.0, float(fs))
    n_ctrl = max(2, int(np.ceil(n / fs * ctrl_rate)) + 1)
    spread_ctrl = rng.normal(0.0, harmonic_spread_hz, n_ctrl)
    t_ctrl = np.linspace(0.0, n / fs, n_ctrl)
    t_full = np.arange(n, dtype=np.float64) / float(fs)
    spread = np.interp(t_full, t_ctrl, spread_ctrl)

    phase = 2.0 * np.pi * np.cumsum(f_inst + spread) / float(fs) + float(rng.uniform(0, 2 * np.pi))
    wave = np.zeros(n, dtype=np.float64)
    for h, w in ((1, 0.65), (2, 0.32), (3, 0.16)):
        if h * max(base_freq_hz, shift_freq_hz) < 0.45 * fs:
            jitter_h = 0.06 * h * np.sin(2.0 * np.pi * float(rng.uniform(1.2, 4.5)) * t_full)
            wave += w * np.sin(h * phase + jitter_h)

    wave *= amplitude
    meta = {
        "vector": "fan_modulation",
        "modulation": f"fan_{mod}",
        "base_freq_hz": float(base_freq_hz),
        "shift_freq_hz": float(shift_freq_hz),
        "carrier_hz": float(shift_freq_hz),
        "baud": float(baud if mod == "fsk" else 1.0 / unit_sec),
        "samples_per_symbol": sps,
        "inertia_tau_sec": float(inertia_tau_sec),
        "harmonic_spread_hz": float(harmonic_spread_hz),
    }
    return wave, meta


def generate_rf_iq_waveform(
    bits: Sequence[int],
    fs_rf: int = 256000,
    modulation: str = "fm",
    baud: float = 500.0,
    carrier_offset_hz: float = 35000.0,
    freq_dev_hz: float = 4000.0,
    am_depth: float = 0.75,
    amplitude: float = 0.7,
    dc_offset: Tuple[float, float] = (0.03, -0.02),
    iq_gain_imbalance: float = 0.06,
    iq_phase_imbalance_deg: float = 4.0,
    pulse_shaping: str = "rc",
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Synthesizes complex baseband RF/bus emission I/Q (AM or FM) with configurable
    carrier offset, DC offset, and gain/phase I/Q imbalance.
    """
    if rng is None:
        rng = np.random.default_rng()
    mod = modulation.lower()
    sps = max(8, int(round(fs_rf / float(baud))))
    actual_baud = fs_rf / float(sps)
    bit_arr = [int(b) & 1 for b in bits]

    sym_vals = [1.0 if b == 1 else 0.0 for b in bit_arr]
    env = _shape_symbol_sequence(sym_vals, sps, pulse_shaping=pulse_shaping, rolloff=0.35)
    t = np.arange(len(env), dtype=np.float64) / float(fs_rf)
    phi0 = float(rng.uniform(0, 2 * np.pi))

    if mod == "am":
        # AM envelope around carrier_offset_hz
        m = float(np.clip(am_depth, 0.1, 0.95))
        baseband = amplitude * (1.0 - m + m * env)
        iq_ideal = baseband * np.exp(1j * (2.0 * np.pi * carrier_offset_hz * t + phi0))
    elif mod == "fm":
        # Bipolar frequency deviation around carrier_offset_hz
        bipolar = 2.0 * env - 1.0
        inst_freq = carrier_offset_hz + freq_dev_hz * bipolar
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(fs_rf) + phi0
        iq_ideal = amplitude * np.exp(1j * phase)
    else:
        raise ValueError(f"Unsupported RF modulation: {modulation}")

    # Apply I/Q gain & phase imbalance + DC offset
    i_ideal = np.real(iq_ideal)
    q_ideal = np.imag(iq_ideal)
    g = float(iq_gain_imbalance)
    phi_rad = np.deg2rad(float(iq_phase_imbalance_deg))
    dc_i, dc_q = float(dc_offset[0]), float(dc_offset[1])

    i_imp = (1.0 + 0.5 * g) * i_ideal + dc_i
    q_imp = (1.0 - 0.5 * g) * (q_ideal * np.cos(phi_rad) + i_ideal * np.sin(phi_rad)) + dc_q
    iq_out = (i_imp + 1j * q_imp).astype(np.complex64)

    meta = {
        "vector": "rf_memory_leakage",
        "modulation": f"rf_{mod}",
        "fs_rf": int(fs_rf),
        "baud": round(actual_baud, 3),
        "samples_per_symbol": sps,
        "carrier_offset_hz": float(carrier_offset_hz),
        "dc_offset": [dc_i, dc_q],
        "iq_gain_imbalance": float(iq_gain_imbalance),
        "iq_phase_imbalance_deg": float(iq_phase_imbalance_deg),
    }
    return iq_out, meta


def generate_thermal_waveform(
    bits: Sequence[int],
    fs_thermal: float = 1.0,
    bit_period_sec: float = 40.0,
    thermal_tau_sec: float = 10.0,
    delta_temp_c: float = 1.6,
    baseline_temp_c: float = 34.0,
    ambient_drift_c: float = 0.25,
    sensor_noise_c: float = 0.04,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Synthesizes a slow thermal oscillation covert-channel sensor trace (0.001-0.05 Hz).
    Returns (covert_flux_component, baseline_plus_noise_component, meta).
    """
    if rng is None:
        rng = np.random.default_rng()

    # Fundamental square-wave cycle frequency for alternating bits is 1 / (2 * bit_period_sec)
    osc_hz = 1.0 / (2.0 * float(bit_period_sec))
    sps = max(2, int(round(fs_thermal * float(bit_period_sec))))
    bit_arr = [1.0 if (int(b) & 1) == 1 else 0.0 for b in bits]
    heat_drive = np.repeat(np.asarray(bit_arr, dtype=np.float64), sps)
    n = len(heat_drive)

    # First-order chassis thermal RC response
    alpha = 1.0 - np.exp(-1.0 / (float(fs_thermal) * float(thermal_tau_sec)))
    temp_flux, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], heat_drive * float(delta_temp_c), zi=[0.0])
    # Zero-center AC component for SNR mixing, keeping baseline in ambient trace
    flux_ac = temp_flux - np.mean(temp_flux)

    t = np.arange(n, dtype=np.float64) / float(fs_thermal)
    hvac_cycle_hz = float(rng.uniform(0.0002, 0.0007))
    ambient = (
        float(baseline_temp_c)
        + float(ambient_drift_c) * np.sin(2.0 * np.pi * hvac_cycle_hz * t + float(rng.uniform(0, 2 * np.pi)))
        + rng.normal(0.0, float(sensor_noise_c), n)
    )

    meta = {
        "vector": "thermal",
        "modulation": "thermal_ook",
        "fs_thermal": float(fs_thermal),
        "bit_period_sec": float(bit_period_sec),
        "oscillation_hz": round(osc_hz, 5),
        "baud": round(1.0 / float(bit_period_sec), 5),
        "samples_per_symbol": sps,
        "thermal_tau_sec": float(thermal_tau_sec),
        "delta_temp_c": float(delta_temp_c),
        "baseline_temp_c": float(baseline_temp_c),
    }
    return flux_ac.astype(np.float64), ambient.astype(np.float64), meta
