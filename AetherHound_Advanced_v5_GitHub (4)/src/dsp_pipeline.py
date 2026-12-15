"""AetherHound DSP Ingestion, Modulation-Aware Feature Extraction & Poison-Resistant Noise Floor."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import numpy as np
from scipy.signal import butter, detrend, hilbert, sosfilt

try:
    from config_loader import get_vector_bands_hz, load_settings
except ImportError:
    from src.config_loader import get_vector_bands_hz, load_settings


def apply_bandpass(signal, lowcut=18000, highcut=22000, fs=44100, order=5):
    """Butterworth bandpass filter using Second-Order Sections (SOS) for numerical stability."""
    nyq = 0.5 * fs
    low = max(0.001, lowcut / nyq)
    high = min(0.999, highcut / nyq)
    if low >= high:
        return signal
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    return sosfilt(sos, signal)


def apply_highpass(signal, cutoff=15000, fs=44100, order=4):
    """Highpass filter to isolate ultrasonic bands."""
    nyq = 0.5 * fs
    cut = min(0.999, max(0.001, cutoff / nyq))
    sos = butter(order, cut, btype="highpass", output="sos")
    return sosfilt(sos, signal)


def apply_lowpass(signal, cutoff=2000, fs=44100, order=4):
    """Lowpass filter for mechanical/fan acoustic monitoring."""
    nyq = 0.5 * fs
    cut = min(0.999, max(0.001, cutoff / nyq))
    sos = butter(order, cut, btype="lowpass", output="sos")
    return sosfilt(sos, signal)


def compute_spectrogram_bins(signal_chunk, num_bins=64, window_type="hann"):
    """Converts raw audio/RF/thermal buffer into L2-normalized FFT energy bins."""
    n = len(signal_chunk)
    if n == 0:
        return np.zeros(num_bins, dtype=np.float32)

    if window_type == "hamming":
        w = np.hamming(n)
    elif window_type == "blackman":
        w = np.blackman(n)
    else:
        w = np.hanning(n)

    if np.iscomplexobj(signal_chunk):
        centered = signal_chunk - np.mean(signal_chunk)
        spec = np.abs(np.fft.fftshift(np.fft.fft(centered * w)))
    else:
        sig = np.asarray(signal_chunk, dtype=np.float64)
        if np.std(sig) > 0 and abs(np.mean(sig)) > 2.0 * np.std(sig):
            sig = sig - np.mean(sig)
        spec = np.abs(np.fft.rfft(sig * w))

    step = max(1, len(spec) // num_bins)
    if len(spec) < num_bins:
        arr = np.interp(
            np.linspace(0, max(1, len(spec) - 1), num_bins),
            np.arange(len(spec)),
            spec,
        ).astype(np.float32)
    else:
        bins = [np.mean(spec[i * step : (i + 1) * step]) for i in range(num_bins)]
        arr = np.array(bins, dtype=np.float32)
    norm = np.linalg.norm(arr) + 1e-9
    return arr / norm


def _bandwidth_at_drop(freqs: np.ndarray, power: np.ndarray, peak_idx: int, db_drop: float) -> float:
    if len(power) < 2:
        return 0.0
    threshold = power[peak_idx] * (10.0 ** (-db_drop / 10.0))
    left = peak_idx
    while left > 0 and power[left - 1] >= threshold:
        left -= 1
    right = peak_idx
    while right < len(power) - 1 and power[right + 1] >= threshold:
        right += 1
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 0.0
    return float(max(df, freqs[right] - freqs[left]))


def extract_spectral_features(signal_chunk, fs=44100):
    """
    Extracts core physical SIGINT telemetry features:
    - peak_freq_hz, snr_db, spectral_centroid, spectral_rolloff, spectral_flatness, energy
    """
    n = len(signal_chunk)
    if n < 32:
        return {
            "peak_freq_hz": 0.0,
            "snr_db": 0.0,
            "spectral_centroid": 0.0,
            "spectral_rolloff": 0.0,
            "spectral_flatness": 1.0,
            "energy": 0.0,
        }

    w = np.hanning(n)
    if np.iscomplexobj(signal_chunk):
        sig = signal_chunk - np.mean(signal_chunk)
        spec = np.abs(np.fft.fftshift(np.fft.fft(sig * w)))
        freqs = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs))
        abs_freqs = np.abs(freqs)
    else:
        sig = np.asarray(signal_chunk, dtype=np.float64)
        spec = np.abs(np.fft.rfft(sig * w))
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        abs_freqs = freqs

    power = spec ** 2
    peak_idx = int(np.argmax(power))
    peak_freq = float(abs_freqs[peak_idx])

    total_power = float(np.sum(power)) + 1e-12
    norm_power = power / total_power
    centroid = float(np.sum(abs_freqs * norm_power))

    cum_power = np.cumsum(norm_power)
    rolloff_idx = int(np.searchsorted(cum_power, 0.85))
    rolloff = float(abs_freqs[min(rolloff_idx, len(abs_freqs) - 1)])

    safe_power = power + 1e-12
    geom_mean = float(np.exp(np.mean(np.log(safe_power))))
    arith_mean = float(np.mean(safe_power))
    flatness = float(min(1.0, geom_mean / (arith_mean + 1e-12)))

    median_noise = float(np.median(power)) + 1e-12
    snr_db = float(10.0 * np.log10((power[peak_idx] + 1e-12) / median_noise))

    return {
        "peak_freq_hz": round(peak_freq, 3),
        "snr_db": round(max(0.0, snr_db), 2),
        "spectral_centroid": round(centroid, 2),
        "spectral_rolloff": round(rolloff, 2),
        "spectral_flatness": round(flatness, 4),
        "energy": float(np.mean(np.abs(signal_chunk) ** 2)),
    }


def detect_fsk_tone_pair(
    signal_chunk: np.ndarray,
    fs: float = 44100.0,
    band: Tuple[float, float] = (18000.0, 22000.0),
    min_sep_hz: float = 200.0,
    window_sec: float = 0.04,
) -> Dict[str, Any]:
    """
    Modulation-aware 2-FSK/4-FSK/FHSS tone-pair switching detector.
    Distinguishes true tone-switching covert channels from stationary interferers (e.g., 19 kHz pilot).
    """
    n = len(signal_chunk)
    if n < 64 or np.iscomplexobj(signal_chunk):
        return {
            "fsk_score": 0.0,
            "tone1_hz": 0.0,
            "tone2_hz": 0.0,
            "pair_snr_db": 0.0,
            "switching_balance": 0.0,
            "hop_diversity": 0,
        }

    sig = np.asarray(signal_chunk, dtype=np.float64)
    win_len = max(64, min(n // 2 if n >= 128 else n, int(round(fs * window_sec))))
    hop = max(32, win_len // 2)
    starts = list(range(0, max(1, n - win_len + 1), hop))
    if len(starts) < 2 and n >= 128:
        win_len = n // 2
        hop = max(32, win_len // 2)
        starts = list(range(0, n - win_len + 1, hop))

    freqs = np.fft.rfftfreq(win_len, d=1.0 / fs)
    mask = (freqs >= band[0]) & (freqs <= min(band[1], 0.495 * fs))
    if np.sum(mask) < 3:
        return {
            "fsk_score": 0.0,
            "tone1_hz": 0.0,
            "tone2_hz": 0.0,
            "pair_snr_db": 0.0,
            "switching_balance": 0.0,
            "hop_diversity": 0,
        }

    w = np.hanning(win_len)
    band_freqs = freqs[mask]
    frame_powers = []
    for st in starts:
        seg = sig[st : st + win_len]
        if len(seg) < win_len:
            continue
        p = np.abs(np.fft.rfft(seg * w)) ** 2
        frame_powers.append(p[mask])

    if not frame_powers:
        return {
            "fsk_score": 0.0,
            "tone1_hz": 0.0,
            "tone2_hz": 0.0,
            "pair_snr_db": 0.0,
            "switching_balance": 0.0,
            "hop_diversity": 0,
        }

    P = np.vstack(frame_powers)
    noise_floor = float(np.median(P)) + 1e-12
    agg_power = np.max(P, axis=0)
    idx1 = int(np.argmax(agg_power))
    f1 = float(band_freqs[idx1])

    sep_mask = np.abs(band_freqs - f1) >= min_sep_hz
    if not np.any(sep_mask):
        return {
            "fsk_score": 0.0,
            "tone1_hz": round(f1, 1),
            "tone2_hz": round(f1, 1),
            "pair_snr_db": 0.0,
            "switching_balance": 0.0,
            "hop_diversity": 1,
        }

    masked_agg = np.where(sep_mask, agg_power, -1.0)
    idx2 = int(np.argmax(masked_agg))
    f2 = float(band_freqs[idx2])

    p1 = P[:, idx1]
    p2 = P[:, idx2]
    snr1_db = float(10.0 * np.log10((np.percentile(p1, 90) + 1e-12) / noise_floor))
    snr2_db = float(10.0 * np.log10((np.percentile(p2, 90) + 1e-12) / noise_floor))
    pair_snr_db = float(min(snr1_db, snr2_db)) if min(snr1_db, snr2_db) > 3.0 else float(0.5 * (snr1_db + snr2_db))

    # Require 10 dB peak-to-median SNR and mutual-exclusivity switching so simultaneous fans don't trigger
    active_frames = np.maximum(p1, p2) > (noise_floor * 10.0)
    if np.sum(active_frames) >= 2:
        dom1 = int(np.sum((p1 > p2 * 2.2) & active_frames))
        dom2 = int(np.sum((p2 > p1 * 2.2) & active_frames))
        total_dom = dom1 + dom2
        switching_balance = float((2.0 * min(dom1, dom2) / total_dom)) if total_dom > 0 else 0.0
    else:
        switching_balance = 0.0

    frame_peak_idxs = np.argmax(P, axis=1)
    frame_peak_snrs = np.max(P, axis=1) / noise_floor
    active_peak_bins = set(int(frame_peak_idxs[t]) for t in range(len(starts)) if frame_peak_snrs[t] > 10.0)
    hop_diversity = len(active_peak_bins)

    # Gate above random noise extreme-value floor (~8.5 dB over ~90 FFT bins)
    snr_gate = float(np.tanh(max(0.0, pair_snr_db - 8.5) / 6.0))
    hop_bonus = min(1.0, max(0, hop_diversity - 1) / 2.0) * float(np.tanh(max(0.0, snr1_db - 9.5) / 6.0))
    fsk_score = float(np.clip(max(switching_balance * snr_gate, 0.80 * hop_bonus * (switching_balance + 0.35)), 0.0, 1.0))

    return {
        "fsk_score": round(fsk_score, 4),
        "tone1_hz": round(f1, 1),
        "tone2_hz": round(f2, 1),
        "pair_snr_db": round(max(0.0, pair_snr_db), 2),
        "switching_balance": round(switching_balance, 4),
        "hop_diversity": int(hop_diversity),
    }


def detect_ook_envelope(
    signal_chunk: np.ndarray,
    fs: float = 44100.0,
    band: Tuple[float, float] = (18000.0, 22000.0),
) -> Dict[str, Any]:
    """
    Modulation-aware OOK envelope detector via bandpass + Hilbert envelope.
    Distinguishes pulsed/keyed OOK signals from steady tones and broadband noise.
    """
    n = len(signal_chunk)
    if n < 64 or np.iscomplexobj(signal_chunk):
        return {"ook_score": 0.0, "env_cv": 0.0, "env_contrast": 0.0, "transition_rate_hz": 0.0, "band_snr_db": 0.0}

    sig = np.asarray(signal_chunk, dtype=np.float64)
    nyq = 0.5 * fs
    low = max(0.001, band[0] / nyq)
    high = min(0.99, band[1] / nyq)
    if low >= high:
        return {"ook_score": 0.0, "env_cv": 0.0, "env_contrast": 0.0, "transition_rate_hz": 0.0, "band_snr_db": 0.0}

    w = np.hanning(n)
    spec_p = np.abs(np.fft.rfft(sig * w)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    bmask = (freqs >= band[0]) & (freqs <= min(band[1], 0.495 * fs))
    band_med = float(np.median(spec_p[bmask])) + 1e-12 if np.any(bmask) else 1e-12
    band_peak = float(np.max(spec_p[bmask])) if np.any(bmask) else 0.0
    band_snr_db = float(max(0.0, 10.0 * np.log10((band_peak + 1e-12) / band_med)))

    bp = apply_bandpass(sig, lowcut=band[0], highcut=min(band[1], 0.49 * fs), fs=fs, order=4)
    env = np.abs(hilbert(bp))
    win = max(5, min(len(env) // 10, int(round(fs * 0.005))))
    if win > 1:
        env = np.convolve(env, np.ones(win) / win, mode="same")

    mean_e = float(np.mean(env)) + 1e-12
    env_cv = float(np.std(env) / mean_e)
    p10, p90 = np.percentile(env, [10, 90])
    env_contrast = float((p90 - p10) / (p90 + p10 + 1e-12))

    thresh = 0.5 * (p10 + p90)
    binary = env > thresh
    transitions = int(np.sum(binary[1:] != binary[:-1]))
    dur_sec = max(1e-3, n / float(fs))
    trans_rate = float(transitions / dur_sec)

    snr_gate = float(np.tanh(max(0.0, band_snr_db - 10.0) / 6.0))
    mod_gate = float(np.clip((env_contrast - 0.22) / 0.48, 0.0, 1.0))
    rate_gate = float(np.clip(trans_rate / 4.0, 0.0, 1.0))
    ook_score = float(np.clip(snr_gate * (0.65 * mod_gate + 0.35 * rate_gate) * float(env_contrast > 0.24), 0.0, 1.0))

    return {
        "ook_score": round(ook_score, 4),
        "env_cv": round(env_cv, 4),
        "env_contrast": round(env_contrast, 4),
        "transition_rate_hz": round(trans_rate, 2),
        "band_snr_db": round(band_snr_db, 2),
    }


def detect_cyclostationary_periodicity(
    signal_chunk: np.ndarray,
    fs: float = 44100.0,
    band: Tuple[float, float] = (18000.0, 22000.0),
    baud_range_hz: Tuple[float, float] = (4.0, 120.0),
) -> Dict[str, Any]:
    """
    Cyclostationary / envelope-autocorrelation periodicity detector.
    Reveals symbol-rate periodicity in 2-FSK, 4-FSK, OOK, BPSK, and spread signals.
    """
    n = len(signal_chunk)
    if n < 128 or np.iscomplexobj(signal_chunk):
        return {"cyclo_score": 0.0, "est_baud_hz": 0.0, "acf_peak": 0.0, "env_spec_snr_db": 0.0}

    sig = np.asarray(signal_chunk, dtype=np.float64)
    nyq = 0.5 * fs
    if band[1] < nyq * 0.99:
        bp = apply_bandpass(sig, lowcut=band[0], highcut=band[1], fs=fs, order=4)
    else:
        bp = apply_highpass(sig, cutoff=band[0], fs=fs, order=4)

    analytic = hilbert(bp)
    env = np.abs(analytic)
    decim = max(1, int(round(fs / 1000.0)))
    fs_env = fs / float(decim)
    env_dec = env[::decim]
    # Trim 5% edges to avoid filter step-response transients dominating spread metrics
    trim_e = max(2, len(env_dec) // 20)
    if len(env_dec) < 32 + 2 * trim_e:
        return {"cyclo_score": 0.0, "est_baud_hz": 0.0, "acf_peak": 0.0, "env_spec_snr_db": 0.0}

    inst_phase = np.unwrap(np.angle(analytic))
    inst_freq = np.diff(inst_phase) * (fs / (2.0 * np.pi))
    if len(inst_freq) > decim:
        if decim > 1:
            inst_freq = np.convolve(inst_freq, np.ones(decim) / decim, mode="same")
        if_dec = inst_freq[::decim][: len(env_dec)]
    else:
        if_dec = np.zeros_like(env_dec)

    env_core = env_dec[trim_e:-trim_e]
    if_core = if_dec[trim_e:-trim_e]
    env_med = float(np.median(env_core)) + 1e-12
    env_iqr = float((np.percentile(env_core, 85) - np.percentile(env_core, 15)) / env_med)
    if_med = float(np.median(if_core))
    if_spread = float(np.percentile(np.abs(if_core - if_med), 75))

    use_fm = (if_spread / 180.0) > (env_iqr / 0.30)
    observable = np.clip(if_core - if_med, -2000.0, 2000.0) if use_fm else (env_core - np.mean(env_core))
    mod_depth_gate = float(np.clip(max(max(0.0, env_iqr - 0.16) / 0.40, max(0.0, if_spread - 70.0) / 180.0), 0.0, 1.0))

    centered = observable - np.mean(observable)
    norm_denom = float(np.sum(centered ** 2)) + 1e-12
    n_fft = 1 << int(np.ceil(np.log2(2 * len(centered))))
    f_c = np.fft.rfft(centered, n=n_fft)
    acf = np.fft.irfft(f_c * np.conj(f_c), n=n_fft)[: len(centered)] / norm_denom

    min_lag = max(2, int(np.floor(fs_env / baud_range_hz[1])))
    max_lag = min(len(acf) - 2, int(np.ceil(fs_env / max(0.2, baud_range_hz[0]))))
    acf_peak = float(np.max(acf[min_lag : max_lag + 1])) if max_lag > min_lag else 0.0

    env_spec = np.abs(np.fft.rfft(centered * np.hanning(len(centered)))) ** 2
    env_freqs = np.fft.rfftfreq(len(centered), d=1.0 / fs_env)
    bmask = (env_freqs >= baud_range_hz[0]) & (env_freqs <= baud_range_hz[1])
    if np.sum(bmask) >= 3:
        sub_p = env_spec[bmask]
        sub_f = env_freqs[bmask]
        pk_i = int(np.argmax(sub_p))
        med_p = float(np.median(sub_p)) + 1e-12
        env_spec_snr_db = float(max(0.0, 10.0 * np.log10((sub_p[pk_i] + 1e-12) / med_p)))
        est_baud = float(sub_f[pk_i])
    else:
        env_spec_snr_db = 0.0
        est_baud = 0.0

    raw_spec = np.abs(np.fft.rfft(bp * np.hanning(len(bp)))) ** 2
    raw_med = float(np.median(raw_spec)) + 1e-12
    raw_snr_db = float(max(0.0, 10.0 * np.log10((np.max(raw_spec) + 1e-12) / raw_med)))

    spec_gate = float(np.tanh(max(0.0, env_spec_snr_db - 9.0) / 5.0))
    acf_gate = float(np.clip((acf_peak - 0.16) / 0.45, 0.0, 1.0))
    band_gate = float(np.tanh(max(0.0, raw_snr_db - 10.5) / 6.0))
    cyclo_score = float(np.clip(band_gate * mod_depth_gate * (0.6 * spec_gate + 0.4 * acf_gate), 0.0, 1.0))

    return {
        "cyclo_score": round(cyclo_score, 4),
        "est_baud_hz": round(est_baud, 2),
        "acf_peak": round(max(0.0, acf_peak), 4),
        "env_spec_snr_db": round(env_spec_snr_db, 2),
    }


def extract_comprehensive_features(
    signal: np.ndarray,
    fs: float = 44100.0,
    domain: str = "audio",
    settings: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Extracts unified spectral, harmonic, modulation, and temporal features across
    acoustic (44.1 kHz), RF I/Q, and thermal sensor modalities.
    """
    cfg = settings if settings is not None else load_settings()
    bands = get_vector_bands_hz(cfg)
    u_band = bands["ULTRASONIC_ACOUSTIC"]
    f_band = bands["FAN_PWM_ACOUSTIC"]
    th_band = bands["THERMAL_CPU_FLUX"]

    base = extract_spectral_features(signal, fs=fs)
    n = len(signal)
    if n < 16:
        base.update(
            {
                "domain": domain,
                "bandwidth_3db_hz": 0.0,
                "bandwidth_10db_hz": 0.0,
                "ultrasonic_band_ratio": 0.0,
                "ultrasonic_peak_freq_hz": 0.0,
                "ultrasonic_peak_snr_db": 0.0,
                "fan_band_ratio": 0.0,
                "fan_peak_freq_hz": 0.0,
                "fan_peak_snr_db": 0.0,
                "thermal_band_ratio": 0.0,
                "thermal_peak_snr_db": 0.0,
                "harmonic_ratio": 0.0,
                "duty_cycle": 0.0,
                "fsk_score": 0.0,
                "fan_fsk_score": 0.0,
                "ook_score": 0.0,
                "cyclo_score": 0.0,
                "periodicity": 0.0,
                "hop_diversity": 0,
                "modulation_est": "NONE",
            }
        )
        return base

    if domain == "thermal" or fs <= 10.0:
        sig = detrend(np.asarray(signal, dtype=np.float64))
        w = np.hanning(n)
        spec = np.abs(np.fft.rfft(sig * w)) ** 2
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        pk_idx = int(np.argmax(spec))
        th_mask = (freqs >= th_band[0]) & (freqs <= th_band[1])
        total_p = float(np.sum(spec)) + 1e-12
        th_ratio = float(np.sum(spec[th_mask]) / total_p) if np.any(th_mask) else 0.0
        th_med = float(np.median(spec)) + 1e-12
        th_peak = float(np.max(spec[th_mask])) if np.any(th_mask) else float(spec[pk_idx])
        th_snr_db = float(max(0.0, 10.0 * np.log10((th_peak + 1e-12) / th_med)))
        th_peak_f = float(freqs[th_mask][np.argmax(spec[th_mask])]) if np.any(th_mask) else float(freqs[pk_idx])
        bw3 = _bandwidth_at_drop(freqs, spec, pk_idx, 3.0)
        bw10 = _bandwidth_at_drop(freqs, spec, pk_idx, 10.0)
        periodicity = float(np.tanh(max(0.0, th_snr_db - 3.0) / 8.0))
        base.update(
            {
                "domain": "thermal",
                "peak_freq_hz": round(th_peak_f, 5),
                "snr_db": round(th_snr_db, 2),
                "bandwidth_3db_hz": round(bw3, 5),
                "bandwidth_10db_hz": round(bw10, 5),
                "ultrasonic_band_ratio": 0.0,
                "ultrasonic_peak_freq_hz": 0.0,
                "ultrasonic_peak_snr_db": 0.0,
                "fan_band_ratio": 0.0,
                "fan_peak_freq_hz": 0.0,
                "fan_peak_snr_db": 0.0,
                "thermal_band_ratio": round(th_ratio, 4),
                "thermal_peak_snr_db": round(th_snr_db, 2),
                "harmonic_ratio": 0.0,
                "duty_cycle": round(float(np.mean(sig > np.median(sig))), 3),
                "fsk_score": 0.0,
                "fan_fsk_score": 0.0,
                "ook_score": round(periodicity, 4),
                "cyclo_score": round(periodicity, 4),
                "periodicity": round(periodicity, 4),
                "hop_diversity": 1,
                "modulation_est": "THERMAL_OOK" if th_snr_db > 6.0 else "NONE",
            }
        )
        return base

    if domain == "rf_iq" or np.iscomplexobj(signal):
        iq = np.asarray(signal, dtype=np.complex128)
        iq_centered = iq - np.mean(iq)
        w = np.hanning(n)
        spec = np.abs(np.fft.fftshift(np.fft.fft(iq_centered * w))) ** 2
        freqs = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs))
        pk_idx = int(np.argmax(spec))
        med = float(np.median(spec)) + 1e-12
        rf_snr_db = float(max(0.0, 10.0 * np.log10((spec[pk_idx] + 1e-12) / med)))
        bw3 = _bandwidth_at_drop(freqs, spec, pk_idx, 3.0)
        bw10 = _bandwidth_at_drop(freqs, spec, pk_idx, 10.0)
        mag = np.abs(iq_centered)
        env_cv = float(np.std(mag) / (np.mean(mag) + 1e-12))
        periodicity = float(np.tanh(max(0.0, rf_snr_db - 4.0) / 10.0))
        base.update(
            {
                "domain": "rf_iq",
                "peak_freq_hz": round(float(abs(freqs[pk_idx])), 2),
                "snr_db": round(rf_snr_db, 2),
                "bandwidth_3db_hz": round(bw3, 2),
                "bandwidth_10db_hz": round(bw10, 2),
                "ultrasonic_band_ratio": 0.0,
                "ultrasonic_peak_freq_hz": 0.0,
                "ultrasonic_peak_snr_db": 0.0,
                "fan_band_ratio": 0.0,
                "fan_peak_freq_hz": 0.0,
                "fan_peak_snr_db": 0.0,
                "thermal_band_ratio": 0.0,
                "thermal_peak_snr_db": 0.0,
                "harmonic_ratio": 0.0,
                "duty_cycle": round(float(np.mean(mag > 0.5 * np.max(mag))), 3),
                "fsk_score": round(float(np.clip(periodicity * (1.0 - min(1.0, env_cv)), 0.0, 1.0)), 4),
                "fan_fsk_score": 0.0,
                "ook_score": round(float(np.clip(env_cv * periodicity, 0.0, 1.0)), 4),
                "cyclo_score": round(periodicity, 4),
                "periodicity": round(periodicity, 4),
                "hop_diversity": 1,
                "modulation_est": "RF_AM" if env_cv > 0.25 else "RF_FM",
            }
        )
        return base

    sig = np.asarray(signal, dtype=np.float64)
    w = np.hanning(n)
    spec = np.abs(np.fft.rfft(sig * w)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    total_p = float(np.sum(spec)) + 1e-12
    pk_idx = int(np.argmax(spec))
    bw3 = _bandwidth_at_drop(freqs, spec, pk_idx, 3.0)
    bw10 = _bandwidth_at_drop(freqs, spec, pk_idx, 10.0)

    def _band_stats(bmin: float, bmax: float) -> Tuple[float, float, float]:
        bmask = (freqs >= bmin) & (freqs <= min(bmax, 0.495 * fs))
        if not np.any(bmask):
            return 0.0, 0.0, 0.0
        sub_p = spec[bmask]
        sub_f = freqs[bmask]
        ratio = float(np.sum(sub_p) / total_p)
        local_pk = int(np.argmax(sub_p))
        pk_f = float(sub_f[local_pk])
        med = float(np.median(sub_p)) + 1e-12
        snr = float(max(0.0, 10.0 * np.log10((sub_p[local_pk] + 1e-12) / med)))
        return ratio, pk_f, snr

    u_ratio, u_peak_f, u_snr = _band_stats(u_band[0], u_band[1])
    f_ratio, f_peak_f, f_snr = _band_stats(f_band[0], f_band[1])

    harmonic_ratio = 0.0
    if f_peak_f >= f_band[0] and 2.0 * f_peak_f < 0.45 * fs:
        df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
        bw_bins = max(1, int(round(35.0 / max(1e-6, df))))

        def _local_energy(fc: float) -> float:
            idx = int(np.argmin(np.abs(freqs - fc)))
            lo = max(0, idx - bw_bins)
            hi = min(len(spec), idx + bw_bins + 1)
            return float(np.sum(spec[lo:hi]))

        e1 = _local_energy(f_peak_f) + 1e-12
        e2 = _local_energy(2.0 * f_peak_f)
        e3 = _local_energy(3.0 * f_peak_f) if 3.0 * f_peak_f < 0.45 * fs else 0.0
        harmonic_ratio = float(min(2.0, (e2 + e3) / e1))

    frame_len = max(64, int(round(fs * 0.02)))
    n_frames = max(1, n // frame_len)
    if n_frames >= 2:
        trimmed = sig[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
        med_rms = float(np.median(frame_rms)) + 1e-12
        duty_cycle = float(np.mean(frame_rms > 1.25 * med_rms))
    else:
        duty_cycle = 1.0

    u_fsk = detect_fsk_tone_pair(sig, fs=fs, band=u_band, min_sep_hz=200.0, window_sec=0.04)
    f_fsk = detect_fsk_tone_pair(sig, fs=fs, band=f_band, min_sep_hz=80.0, window_sec=0.18)
    u_ook = detect_ook_envelope(sig, fs=fs, band=u_band)
    u_cyc = detect_cyclostationary_periodicity(sig, fs=fs, band=u_band, baud_range_hz=(4.0, 120.0))
    f_cyc = detect_cyclostationary_periodicity(sig, fs=fs, band=f_band, baud_range_hz=(0.5, 10.0))

    periodicity = float(max(u_cyc["cyclo_score"], f_cyc["cyclo_score"]))
    mod_candidates = {
        "ULTRASONIC_FSK": u_fsk["fsk_score"] if u_snr >= 9.0 else 0.0,
        "ULTRASONIC_OOK": u_ook["ook_score"] if u_snr >= 9.0 else 0.0,
        "ULTRASONIC_CYCLO": u_cyc["cyclo_score"] if u_snr >= 9.0 else 0.0,
        "FAN_PWM_MOD": max(f_fsk["fsk_score"], 0.85 * f_cyc["cyclo_score"]) if f_snr >= 11.0 else 0.0,
    }
    best_mod, best_mod_score = max(mod_candidates.items(), key=lambda kv: kv[1])
    modulation_est = best_mod if best_mod_score >= 0.2 else "NONE"

    base.update(
        {
            "domain": "audio",
            "bandwidth_3db_hz": round(bw3, 2),
            "bandwidth_10db_hz": round(bw10, 2),
            "ultrasonic_band_ratio": round(u_ratio, 5),
            "ultrasonic_peak_freq_hz": round(u_peak_f, 1),
            "ultrasonic_peak_snr_db": round(u_snr, 2),
            "fan_band_ratio": round(f_ratio, 5),
            "fan_peak_freq_hz": round(f_peak_f, 1),
            "fan_peak_snr_db": round(f_snr, 2),
            "thermal_band_ratio": 0.0,
            "thermal_peak_snr_db": 0.0,
            "harmonic_ratio": round(harmonic_ratio, 4),
            "duty_cycle": round(duty_cycle, 3),
            "fsk_score": u_fsk["fsk_score"],
            "fan_fsk_score": f_fsk["fsk_score"],
            "ook_score": u_ook["ook_score"],
            "cyclo_score": round(periodicity, 4),
            "periodicity": round(periodicity, 4),
            "hop_diversity": u_fsk["hop_diversity"],
            "modulation_est": modulation_est,
        }
    )
    return base


class AdaptiveNoiseFloor:
    """
    Tracks ambient background noise and applies spectral subtraction with
    poison-resistant baseline adaptation (freezes when CUSUM rises; caps update rate).
    """

    def __init__(self, num_bins=64, alpha=0.94, max_step_delta=0.02, cusum_freeze_thresh=0.008):
        self.num_bins = num_bins
        self.alpha = max(0.90, float(alpha))
        self.max_step_delta = float(max_step_delta)
        self.cusum_freeze_thresh = float(cusum_freeze_thresh)
        self.baseline_floor = np.zeros(num_bins, dtype=np.float32)
        self.calibrated = False
        self._last_cusum = 0.0
        self.frozen_frames = 0
        self.total_updates = 0

    def update(
        self,
        bins,
        cusum_pos: float = 0.0,
        cusum_freeze_thresh: Optional[float] = None,
        is_anomaly: bool = False,
        max_step_delta: Optional[float] = None,
    ) -> bool:
        """
        Updates baseline spectral floor unless CUSUM is rising/elevated or an anomaly is active.
        Returns True if baseline updated, False if frozen.
        """
        bins_arr = np.asarray(bins, dtype=np.float32)
        if not self.calibrated:
            self.baseline_floor = bins_arr.copy()
            self.calibrated = True
            self._last_cusum = float(cusum_pos)
            self.total_updates += 1
            return True

        freeze_lim = self.cusum_freeze_thresh if cusum_freeze_thresh is None else float(cusum_freeze_thresh)
        cusum_rising = (cusum_pos > self._last_cusum + 1e-4) and (cusum_pos > 0.25 * freeze_lim)
        self._last_cusum = float(cusum_pos)

        if is_anomaly or cusum_pos > freeze_lim or cusum_rising:
            self.frozen_frames += 1
            return False

        step_cap = self.max_step_delta if max_step_delta is None else float(max_step_delta)
        raw_delta = (1.0 - self.alpha) * (bins_arr - self.baseline_floor)
        capped_delta = np.clip(raw_delta, -step_cap, step_cap)
        self.baseline_floor = np.maximum(0.0, self.baseline_floor + capped_delta).astype(np.float32)
        self.total_updates += 1
        return True

    def subtract_noise(self, bins, oversubtraction=1.2):
        if not self.calibrated:
            return bins
        sub = bins - oversubtraction * self.baseline_floor
        return np.maximum(sub, 0.0)


class SyntheticSignalGenerator:
    """
    Backwards-compatible DSP signal generator backed by the realistic `synth` engine.
    """

    def __init__(self, fs=44100, seed: Optional[int] = None):
        self.fs = fs
        self._rng = np.random.default_rng(seed)

    def generate_ambient_room(self, duration_sec=0.25):
        from synth.ambient import AmbientConfig, generate_ambient_room as _gen_amb

        cfg = AmbientConfig.sample_random(self._rng)
        audio, _ = _gen_amb(
            duration_sec=duration_sec,
            fs=self.fs,
            rng=self._rng,
            config=cfg,
            include_transients=duration_sec >= 0.4,
        )
        return audio.astype(np.float64)

    def inject_ultrasonic_burst(self, base_signal, freq_hz=20200, amplitude=0.75):
        samples = len(base_signal)
        t = np.arange(samples, dtype=np.float64) / float(self.fs)
        burst = amplitude * np.sin(2.0 * np.pi * float(freq_hz) * t)
        return base_signal + burst

    def inject_fsk_burst(self, base_signal, mark_hz=19500, space_hz=20500, bit=1, amplitude=0.8):
        freq = mark_hz if bit == 1 else space_hz
        return self.inject_ultrasonic_burst(base_signal, freq_hz=freq, amplitude=amplitude)

    def inject_fan_pwm_anomaly(self, base_signal, target_fan_hz=680, amplitude=0.9):
        samples = len(base_signal)
        t = np.arange(samples, dtype=np.float64) / float(self.fs)
        harmonic = amplitude * (
            0.65 * np.sin(2.0 * np.pi * target_fan_hz * t)
            + 0.30 * np.sin(2.0 * np.pi * (2.0 * target_fan_hz) * t)
        )
        return base_signal + harmonic
