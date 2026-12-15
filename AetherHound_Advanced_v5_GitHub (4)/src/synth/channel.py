"""Channel impairment models (AWGN SNR calibration, multipath, clock drift, mic roll-off, ADC, interferers)."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.signal import butter, sosfilt


@dataclass
class ChannelConfig:
    """Configurable physical channel and sensor front-end impairments."""

    snr_db: Optional[float] = 10.0
    multipath_delays_ms: Tuple[float, ...] = ()
    multipath_gains: Tuple[float, ...] = ()
    clock_drift_ppm: float = 0.0
    mic_rolloff_hz: Optional[float] = 18500.0
    mic_rolloff_order: int = 3
    adc_bits: Optional[int] = 16
    clip_level: Optional[float] = 1.0
    interferers: Tuple[Dict[str, float], ...] = ()

    @classmethod
    def sample_random(cls, rng: np.random.Generator, snr_db: Optional[float] = None) -> "ChannelConfig":
        """Draws realistic randomized channel impairments for domain randomization."""
        use_mp = bool(rng.random() < 0.7)
        if use_mp:
            n_taps = int(rng.integers(1, 4))
            delays = tuple(round(float(d), 2) for d in np.sort(rng.uniform(1.0, 12.0, size=n_taps)))
            gains = tuple(round(float(g), 3) for g in rng.uniform(0.05, 0.30, size=n_taps))
        else:
            delays, gains = (), ()

        interferers: List[Dict[str, float]] = []
        if rng.random() < 0.35:
            interferers.append(
                {
                    "freq_hz": float(rng.choice([19000.0, 15625.0, float(rng.uniform(12000.0, 17500.0))])),
                    "amplitude": float(rng.uniform(0.03, 0.14)),
                }
            )

        return cls(
            snr_db=float(snr_db) if snr_db is not None else float(rng.uniform(-5.0, 25.0)),
            multipath_delays_ms=delays,
            multipath_gains=gains,
            clock_drift_ppm=float(rng.uniform(-180.0, 180.0)),
            mic_rolloff_hz=float(rng.uniform(18000.0, 20500.0)) if rng.random() < 0.8 else None,
            mic_rolloff_order=int(rng.integers(2, 5)),
            adc_bits=int(rng.choice([12, 16])),
            clip_level=1.0,
            interferers=tuple(interferers),
        )


def apply_multipath_fir(
    signal: np.ndarray,
    fs: float,
    delays_ms: Tuple[float, ...],
    gains: Tuple[float, ...],
) -> np.ndarray:
    """Applies short FIR echo taps without changing array length."""
    if not delays_ms or not gains:
        return signal
    out = signal.astype(np.complex128 if np.iscomplexobj(signal) else np.float64, copy=True)
    n = len(signal)
    for d_ms, gain in zip(delays_ms, gains):
        d_samples = int(round(d_ms * 1e-3 * fs))
        if 0 < d_samples < n:
            out[d_samples:] += gain * signal[: n - d_samples]
    return out


def apply_clock_drift(signal: np.ndarray, drift_ppm: float) -> np.ndarray:
    """Applies Doppler / sample-clock drift in parts-per-million via linear-time resampling."""
    if abs(drift_ppm) < 1e-3 or len(signal) < 4:
        return signal
    n = len(signal)
    ratio = 1.0 + float(drift_ppm) * 1e-6
    t_old = np.arange(n, dtype=np.float64)
    t_new = np.clip(t_old * ratio, 0.0, float(n - 1))
    if np.iscomplexobj(signal):
        re = np.interp(t_new, t_old, np.real(signal))
        im = np.interp(t_new, t_old, np.imag(signal))
        return re + 1j * im
    return np.interp(t_new, t_old, signal)


def apply_mic_rolloff(
    signal: np.ndarray,
    fs: float,
    rolloff_hz: Optional[float],
    order: int = 3,
) -> np.ndarray:
    """Models ultrasonic microphone transducer high-frequency roll-off above ~18 kHz."""
    if rolloff_hz is None or np.iscomplexobj(signal) or rolloff_hz >= 0.49 * fs:
        return signal
    nyq = 0.5 * fs
    wn = min(0.98, max(0.05, float(rolloff_hz) / nyq))
    sos = butter(order, wn, btype="lowpass", output="sos")
    return sosfilt(sos, signal)


def apply_adc_quantization(signal: np.ndarray, bits: Optional[int], full_scale: float = 1.0) -> np.ndarray:
    """Applies uniform mid-tread ADC quantization over [-full_scale, full_scale]."""
    if bits is None or bits <= 0:
        return signal
    levels = (2 ** (bits - 1)) - 1
    step = full_scale / float(levels)
    if np.iscomplexobj(signal):
        re = np.round(np.real(signal) / step) * step
        im = np.round(np.imag(signal) / step) * step
        return re + 1j * im
    return np.round(signal / step) * step


def apply_clipping(signal: np.ndarray, clip_level: Optional[float]) -> np.ndarray:
    """Applies symmetric hard saturation clipping."""
    if clip_level is None or clip_level <= 0.0:
        return signal
    lvl = float(clip_level)
    if np.iscomplexobj(signal):
        re = np.clip(np.real(signal), -lvl, lvl)
        im = np.clip(np.imag(signal), -lvl, lvl)
        return re + 1j * im
    return np.clip(signal, -lvl, lvl)


def add_narrowband_interferers(
    signal: np.ndarray,
    fs: float,
    interferers: Tuple[Dict[str, float], ...],
    rng: np.random.Generator,
) -> np.ndarray:
    """Injects continuous narrowband interferers (e.g., 19 kHz pilot tone, PSU whine)."""
    if not interferers or len(signal) == 0:
        return signal
    t = np.arange(len(signal), dtype=np.float64) / float(fs)
    out = signal.copy()
    for item in interferers:
        freq = float(item.get("freq_hz", 19000.0))
        amp = float(item.get("amplitude", 0.1))
        if abs(freq) >= 0.49 * fs:
            continue
        phi = float(rng.uniform(0, 2 * np.pi))
        if np.iscomplexobj(out):
            out += amp * np.exp(1j * (2.0 * np.pi * freq * t + phi))
        else:
            out += amp * np.sin(2.0 * np.pi * freq * t + phi)
    return out


def mix_at_target_snr(
    covert_signal: np.ndarray,
    background_noise: np.ndarray,
    snr_db: float,
    active_mask: np.ndarray,
    rng: np.random.Generator,
    awgn_fraction: float = 0.25,
    combined_rms: float = 0.18,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Mixes covert_signal and background_noise (+ AWGN) so that the active-window
    signal-to-noise ratio equals `snr_db` within < 0.05 dB without unintended clipping.

    Returns:
        (mixed_signal, scaled_covert, scaled_noise, measured_snr_db)
    """
    n = len(covert_signal)
    is_cpx = np.iscomplexobj(covert_signal) or np.iscomplexobj(background_noise)
    sig = covert_signal.astype(np.complex128 if is_cpx else np.float64)
    bg = background_noise.astype(np.complex128 if is_cpx else np.float64)

    mask = np.asarray(active_mask, dtype=bool)
    if not np.any(mask):
        mask = np.ones(n, dtype=bool)

    sig_power = float(np.mean(np.abs(sig[mask]) ** 2))
    if sig_power < 1e-18:
        return bg, np.zeros_like(sig), bg, -100.0

    # Add AWGN component so even a zero background produces exact AWGN at target SNR
    if is_cpx:
        awgn = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
    else:
        awgn = rng.standard_normal(n)

    bg_power = float(np.mean(np.abs(bg[mask]) ** 2))
    if bg_power < 1e-14:
        noise_raw = awgn
    else:
        awgn_scale = np.sqrt(awgn_fraction * bg_power)
        noise_raw = bg + awgn_scale * awgn

    noise_power = float(np.mean(np.abs(noise_raw[mask]) ** 2)) + 1e-18

    # Choose target RMS split so mixed RMS stays around `combined_rms` across -10..+30 dB
    gamma = 10.0 ** (float(snr_db) / 10.0)
    target_noise_rms = combined_rms / np.sqrt(1.0 + gamma)
    target_sig_rms = target_noise_rms * np.sqrt(gamma)

    sig_scaled = sig * (target_sig_rms / np.sqrt(sig_power))
    noise_scaled = noise_raw * (target_noise_rms / np.sqrt(noise_power))
    mixed = sig_scaled + noise_scaled

    p_s = float(np.mean(np.abs(sig_scaled[mask]) ** 2))
    p_n = float(np.mean(np.abs(noise_scaled[mask]) ** 2)) + 1e-18
    measured_snr = float(10.0 * np.log10(p_s / p_n))
    return mixed, sig_scaled, noise_scaled, measured_snr


def apply_channel_impairments(
    covert_signal: np.ndarray,
    background_noise: np.ndarray,
    fs: float,
    config: ChannelConfig,
    active_mask: np.ndarray,
    rng: np.random.Generator,
    apply_adc_and_clip: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Applies full physical channel & sensor chain:
    1. Multipath FIR echoes (on covert signal)
    2. Microphone frequency roll-off above 18 kHz (if real acoustic)
    3. Clock drift / Doppler resampling (ppm)
    4. Narrowband interferers (into background noise)
    5. Calibrated AWGN + ambient SNR mixing
    6. Optional ADC quantization + saturation clipping
    """
    sig = apply_multipath_fir(covert_signal, fs, config.multipath_delays_ms, config.multipath_gains)
    sig = apply_mic_rolloff(sig, fs, config.mic_rolloff_hz, order=config.mic_rolloff_order)
    sig = apply_clock_drift(sig, config.clock_drift_ppm)

    bg = apply_clock_drift(background_noise, config.clock_drift_ppm)
    bg = add_narrowband_interferers(bg, fs, config.interferers, rng)

    target_snr = config.snr_db if config.snr_db is not None else 10.0
    mixed, sig_scaled, noise_scaled, pre_adc_snr = mix_at_target_snr(
        sig, bg, snr_db=target_snr, active_mask=active_mask, rng=rng
    )

    out = mixed
    if apply_adc_and_clip:
        if config.clip_level is not None:
            out = apply_clipping(out, config.clip_level)
        if config.adc_bits is not None:
            out = apply_adc_quantization(out, config.adc_bits, full_scale=config.clip_level or 1.0)

    # Measure post-ADC SNR relative to clean scaled signal
    mask = np.asarray(active_mask, dtype=bool)
    if np.any(mask):
        residual_noise = out[mask] - sig_scaled[mask]
        p_s = float(np.mean(np.abs(sig_scaled[mask]) ** 2))
        p_n = float(np.mean(np.abs(residual_noise) ** 2)) + 1e-18
        post_adc_snr = float(10.0 * np.log10(p_s / p_n))
    else:
        post_adc_snr = pre_adc_snr

    meta = {
        **asdict(config),
        "pre_adc_snr_db": round(pre_adc_snr, 3),
        "measured_snr_db": round(post_adc_snr, 3),
    }
    return out, meta
