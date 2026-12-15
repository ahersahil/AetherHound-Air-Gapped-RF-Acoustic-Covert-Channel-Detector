"""Unified deterministic synthesizer orchestrator, WAV/NPY/JSON writer, and batch dataset builder."""

from __future__ import annotations

import json
import os
import wave
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .ambient import AmbientConfig, generate_ambient_room
from .channel import ChannelConfig, apply_channel_impairments
from .evasion import (
    apply_slow_drift_amplitude,
    embed_low_duty_cycle,
    generate_frequency_hopping_ultrasonic,
    generate_spread_subnoise_ultrasonic,
)
from .framing import encode_frame
from .waveforms import (
    generate_fan_pwm_waveform,
    generate_rf_iq_waveform,
    generate_thermal_waveform,
    generate_ultrasonic_waveform,
)

ALL_VECTORS = (
    "ultrasonic_fsk",
    "ultrasonic_4fsk",
    "ultrasonic_ook",
    "ultrasonic_bpsk",
    "fan_fsk",
    "fan_morse",
    "rf_am",
    "rf_fm",
    "thermal",
    "clean",
    "hard_negative",
)


def _write_wav_mono(path: str, signal: np.ndarray, fs: int) -> None:
    clipped = np.clip(np.real(signal), -1.0, 1.0)
    pcm = np.int16(clipped * 32767.0)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(fs))
        wf.writeframes(pcm.tobytes())


def synthesize_clip(
    vector: str = "ultrasonic_fsk",
    snr_db: float = 10.0,
    seed: int = 42,
    payload: str = "KEY42",
    fec: str = "none",
    duration_sec: Optional[float] = None,
    fs: int = 44100,
    baud: Optional[float] = None,
    carrier_hz: Optional[float] = None,
    phase_continuous: bool = True,
    pulse_shaping: str = "rc",
    evasion: str = "none",
    hard_negative_kind: Optional[str] = None,
    ambient_config: Optional[AmbientConfig] = None,
    channel_config: Optional[ChannelConfig] = None,
    domain_randomize: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Synthesizes a deterministic test signal (acoustic float32, RF complex64, or thermal float32)
    along with a ground-truth sidecar dictionary.
    """
    rng = np.random.default_rng(int(seed))
    vec = vector.lower()
    if vec not in ALL_VECTORS:
        raise ValueError(f"Unsupported vector '{vector}'. Choose from {ALL_VECTORS}")

    if ambient_config is None:
        ambient_config = AmbientConfig.sample_random(rng) if domain_randomize else AmbientConfig()

    if channel_config is None:
        if domain_randomize:
            channel_config = ChannelConfig.sample_random(rng, snr_db=snr_db)
        else:
            channel_config = ChannelConfig(snr_db=snr_db)
    else:
        # Respect explicit snr_db argument if channel_config didn't override or keep synced
        channel_config = ChannelConfig(
            snr_db=snr_db if channel_config.snr_db is None else channel_config.snr_db,
            multipath_delays_ms=channel_config.multipath_delays_ms,
            multipath_gains=channel_config.multipath_gains,
            clock_drift_ppm=channel_config.clock_drift_ppm,
            mic_rolloff_hz=channel_config.mic_rolloff_hz,
            mic_rolloff_order=channel_config.mic_rolloff_order,
            adc_bits=channel_config.adc_bits,
            clip_level=channel_config.clip_level,
            interferers=channel_config.interferers,
        )

    # 1. Clean & Hard-Negative clips (acoustic)
    if vec in ("clean", "hard_negative"):
        dur = float(duration_sec) if duration_sec is not None else 4.0
        hn_kind = hard_negative_kind
        if vec == "hard_negative" and hn_kind is None:
            hn_kind = str(rng.choice(["pilot_19k", "switching_whine", "fan_ramp", "speech_slam"]))
        audio, amb_meta = generate_ambient_room(
            dur, fs=fs, rng=rng, config=ambient_config, include_transients=True, hard_negative=hn_kind
        )
        sidecar: Dict[str, Any] = {
            "vector": vec,
            "threat_class": "CLEAN",
            "label": 0,
            "is_hard_negative": vec == "hard_negative",
            "hard_negative_kind": hn_kind,
            "carrier_hz": amb_meta["hard_negative"].get("freq_hz") if amb_meta.get("hard_negative") else None,
            "baud": None,
            "payload": None,
            "packet_hex": None,
            "fec": fec,
            "start_sec": None,
            "end_sec": None,
            "duration_sec": round(float(len(audio)) / fs, 4),
            "sample_rate_hz": int(fs),
            "domain": "audio",
            "snr_db": None,
            "seed": int(seed),
            "evasion": "none",
            "ambient": amb_meta,
            "channel": None,
        }
        return audio.astype(np.float32), sidecar

    # Encode framed payload for covert attack vectors
    frame = encode_frame(payload, fec=fec)
    bits = frame["bits"]

    # 2. Thermal vector (low sample-rate sensor trace)
    if vec == "thermal":
        fs_th = 1.0
        bit_period = float(rng.uniform(25.0, 75.0)) if domain_randomize else 40.0
        if carrier_hz is not None and 0.001 <= carrier_hz <= 0.05:
            bit_period = 1.0 / (2.0 * float(carrier_hz))
        flux_ac, ambient_th, wf_meta = generate_thermal_waveform(
            bits[: min(len(bits), 32)],
            fs_thermal=fs_th,
            bit_period_sec=bit_period,
            rng=rng,
        )
        # Apply SNR mixing on AC thermal oscillation vs ambient drift+noise
        amb_ac = ambient_th - np.mean(ambient_th)
        amb_mean = float(np.mean(ambient_th))
        from .channel import mix_at_target_snr

        active_mask = np.ones(len(flux_ac), dtype=bool)
        mixed_ac, _, _, measured_snr = mix_at_target_snr(
            flux_ac, amb_ac, snr_db=snr_db, active_mask=active_mask, rng=rng, combined_rms=0.8
        )
        trace = (amb_mean + mixed_ac).astype(np.float32)
        sidecar = {
            "vector": "thermal",
            "threat_class": "THERMAL_CPU_FLUX",
            "label": 1,
            "is_hard_negative": False,
            "carrier_hz": wf_meta["oscillation_hz"],
            "baud": wf_meta["baud"],
            "payload": payload,
            "packet_hex": frame["packet_hex"],
            "fec": fec,
            "start_sec": 0.0,
            "end_sec": round(len(trace) / fs_th, 3),
            "duration_sec": round(len(trace) / fs_th, 3),
            "sample_rate_hz": fs_th,
            "domain": "thermal",
            "snr_db": round(measured_snr, 3),
            "target_snr_db": float(snr_db),
            "seed": int(seed),
            "evasion": evasion,
            "waveform": wf_meta,
            "channel": {"measured_snr_db": round(measured_snr, 3)},
        }
        return trace, sidecar

    # 3. RF I/Q vector
    if vec in ("rf_am", "rf_fm"):
        fs_rf = int(fs) if fs >= 100000 else 256000
        rf_baud = float(baud) if baud is not None else 500.0
        rf_carrier = float(carrier_hz) if carrier_hz is not None else float(rng.uniform(-0.35 * fs_rf, 0.35 * fs_rf) if domain_randomize else 35000.0)
        iq_sig, wf_meta = generate_rf_iq_waveform(
            bits,
            fs_rf=fs_rf,
            modulation="am" if vec == "rf_am" else "fm",
            baud=rf_baud,
            carrier_offset_hz=rf_carrier,
            rng=rng,
        )
        n_total = max(len(iq_sig), int(round((duration_sec or (len(iq_sig) / fs_rf + 0.1)) * fs_rf)))
        pad_pre = max(0, (n_total - len(iq_sig)) // 2)
        full_sig = np.zeros(n_total, dtype=np.complex128)
        full_sig[pad_pre : pad_pre + len(iq_sig)] = iq_sig
        active_mask = np.zeros(n_total, dtype=bool)
        active_mask[pad_pre : pad_pre + len(iq_sig)] = True
        start_sec = pad_pre / float(fs_rf)
        end_sec = (pad_pre + len(iq_sig)) / float(fs_rf)

        if evasion == "slow_drift":
            full_sig[active_mask], ev_meta = apply_slow_drift_amplitude(full_sig[active_mask])
            wf_meta.update(ev_meta)

        bg_iq = (rng.standard_normal(n_total) + 1j * rng.standard_normal(n_total)) / np.sqrt(2.0) * 0.1
        rf_ch = ChannelConfig(
            snr_db=snr_db,
            clock_drift_ppm=channel_config.clock_drift_ppm,
            mic_rolloff_hz=None,
            adc_bits=12 if domain_randomize else None,
            clip_level=1.0,
        )
        mixed_iq, ch_meta = apply_channel_impairments(full_sig, bg_iq, fs_rf, rf_ch, active_mask, rng)
        sidecar = {
            "vector": vec,
            "threat_class": "PARASITIC_RF_LEAKAGE",
            "label": 1,
            "is_hard_negative": False,
            "carrier_hz": rf_carrier,
            "baud": wf_meta["baud"],
            "payload": payload,
            "packet_hex": frame["packet_hex"],
            "fec": fec,
            "start_sec": round(start_sec, 4),
            "end_sec": round(end_sec, 4),
            "duration_sec": round(n_total / float(fs_rf), 4),
            "sample_rate_hz": int(fs_rf),
            "domain": "rf_iq",
            "snr_db": ch_meta["measured_snr_db"],
            "target_snr_db": float(snr_db),
            "seed": int(seed),
            "evasion": evasion,
            "waveform": wf_meta,
            "channel": ch_meta,
        }
        return mixed_iq.astype(np.complex64), sidecar

    # 4. Acoustic covert vectors (Ultrasonic & Fan PWM)
    if vec.startswith("ultrasonic_"):
        mod = vec.split("_", 1)[1]
        if mod == "fsk":
            mod = "2fsk"
        u_baud = float(baud) if baud is not None else 20.0
        u_carrier = float(carrier_hz) if carrier_hz is not None else float(rng.uniform(19200.0, 20600.0) if domain_randomize else 20000.0)

        if evasion == "fhss":
            burst_wave, wf_meta = generate_frequency_hopping_ultrasonic(bits, fs=fs, baud=u_baud, rng=rng)
        elif evasion == "spread":
            burst_wave, wf_meta = generate_spread_subnoise_ultrasonic(bits, fs=fs, carrier_hz=u_carrier, rng=rng)
        else:
            burst_wave, wf_meta = generate_ultrasonic_waveform(
                bits,
                fs=fs,
                modulation=mod,
                baud=u_baud,
                carrier_hz=u_carrier,
                phase_continuous=phase_continuous,
                pulse_shaping=pulse_shaping,
                rng=rng,
            )
        threat_class = "ULTRASONIC_ACOUSTIC"
    elif vec in ("fan_fsk", "fan_morse"):
        mod = "fsk" if vec == "fan_fsk" else "morse"
        f_baud = float(baud) if baud is not None else 2.5
        base_f = float(rng.uniform(350.0, 500.0)) if domain_randomize else 440.0
        shift_f = float(carrier_hz) if carrier_hz is not None else (base_f + float(rng.uniform(180.0, 420.0)) if domain_randomize else 720.0)
        # Keep frame concise for slow fan rates if needed
        fan_bits = bits[: min(len(bits), 24)]
        burst_wave, wf_meta = generate_fan_pwm_waveform(
            bits=fan_bits,
            payload_text=payload[:6],
            fs=fs,
            modulation=mod,
            baud=f_baud,
            base_freq_hz=base_f,
            shift_freq_hz=shift_f,
            inertia_tau_sec=float(rng.uniform(0.10, 0.35)) if domain_randomize else 0.16,
            rng=rng,
        )
        threat_class = "FAN_PWM_ACOUSTIC"
    else:
        raise ValueError(f"Unhandled vector {vec}")

    if evasion == "slow_drift":
        burst_wave, ev_meta = apply_slow_drift_amplitude(burst_wave)
        wf_meta.update(ev_meta)

    burst_dur = len(burst_wave) / float(fs)
    total_dur = float(duration_sec) if duration_sec is not None else max(burst_dur + 0.5, 2.0)
    total_samples = max(len(burst_wave), int(round(total_dur * fs)))

    if evasion == "low_duty":
        covert_padded, active_mask, duty_meta = embed_low_duty_cycle(
            burst_wave, total_samples=total_samples, fs=fs, duty_cycle=0.12, rng=rng
        )
        start_sec = duty_meta["start_sec"]
        end_sec = duty_meta["end_sec"]
        wf_meta.update(duty_meta)
    else:
        margin = total_samples - len(burst_wave)
        start_idx = int(rng.integers(0, margin)) if margin > 1 else 0
        covert_padded = np.zeros(total_samples, dtype=np.float64)
        covert_padded[start_idx : start_idx + len(burst_wave)] = burst_wave
        active_mask = np.zeros(total_samples, dtype=bool)
        active_mask[start_idx : start_idx + len(burst_wave)] = True
        start_sec = start_idx / float(fs)
        end_sec = (start_idx + len(burst_wave)) / float(fs)

    ambient_audio, amb_meta = generate_ambient_room(
        len(covert_padded) / float(fs), fs=fs, rng=rng, config=ambient_config, include_transients=True
    )

    mixed_audio, ch_meta = apply_channel_impairments(
        covert_padded, ambient_audio.astype(np.float64), fs=fs, config=channel_config, active_mask=active_mask, rng=rng
    )

    sidecar = {
        "vector": vec,
        "threat_class": threat_class,
        "label": 1,
        "is_hard_negative": False,
        "carrier_hz": wf_meta.get("carrier_hz"),
        "baud": wf_meta.get("baud"),
        "payload": payload,
        "packet_hex": frame["packet_hex"],
        "fec": fec,
        "start_sec": round(start_sec, 4),
        "end_sec": round(end_sec, 4),
        "duration_sec": round(len(mixed_audio) / float(fs), 4),
        "sample_rate_hz": int(fs),
        "domain": "audio",
        "snr_db": ch_meta["measured_snr_db"],
        "target_snr_db": float(snr_db),
        "seed": int(seed),
        "evasion": evasion,
        "waveform": wf_meta,
        "ambient": amb_meta,
        "channel": ch_meta,
    }
    return mixed_audio.astype(np.float32), sidecar


def save_generated_clip(signal: np.ndarray, sidecar: Dict[str, Any], out_path: str) -> Tuple[str, str]:
    """Writes signal (.wav or .npy) and its JSON sidecar to disk."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    stem, ext = os.path.splitext(out_path)
    ext_low = ext.lower()
    if ext_low == ".wav" and not np.iscomplexobj(signal):
        _write_wav_mono(out_path, signal, int(sidecar["sample_rate_hz"]))
    else:
        if ext_low == ".wav":
            out_path = stem + ".npy"
        np.save(out_path, signal)

    sidecar_path = os.path.splitext(out_path)[0] + ".json"
    with open(sidecar_path, "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2)
    return out_path, sidecar_path


def build_batch_dataset(
    out_dir: str = "data/synth",
    seed: int = 100,
    n_train_clean: int = 120,
    n_val_clean: int = 40,
    n_val_attack: int = 60,
    n_val_hard_neg: int = 32,
    n_test_clean: int = 60,
    n_test_attack: int = 120,
    n_test_hard_neg: int = 48,
) -> Dict[str, Any]:
    """
    Generates deterministic train/val/test splits into `out_dir`:
    - train: clean domain-randomized ambient audio (plus reference RF/thermal baselines)
    - val: clean, attack, and hard-negative clips for calibration
    - test: held-out splits with disjoint RNG seeds and randomized parameters
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    attack_vectors = [
        "ultrasonic_fsk",
        "ultrasonic_4fsk",
        "ultrasonic_ook",
        "ultrasonic_bpsk",
        "fan_fsk",
        "fan_morse",
        "rf_am",
        "rf_fm",
        "thermal",
    ]
    hard_neg_kinds = ["pilot_19k", "switching_whine", "fan_ramp", "speech_slam"]
    snrs = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    evasions = ["none", "none", "none", "low_duty", "fhss", "spread", "slow_drift"]

    def _emit_split(split_name: str, n_clean: int, n_attack: int, n_hn: int, seed_offset: int) -> Dict[str, Any]:
        split_dir = os.path.join(out_dir, split_name)
        manifest: List[Dict[str, Any]] = []
        idx = 0

        for category, count in (("clean", n_clean), ("attack", n_attack), ("hard_negative", n_hn)):
            cat_dir = os.path.join(split_dir, category)
            os.makedirs(cat_dir, exist_ok=True)
            for k in range(count):
                clip_seed = int(seed + seed_offset + idx * 17 + k)
                idx += 1
                if category == "clean":
                    sig, meta = synthesize_clip(
                        vector="clean",
                        seed=clip_seed,
                        duration_sec=3.0,
                        domain_randomize=True,
                    )
                    ext = ".wav"
                elif category == "hard_negative":
                    hn_kind = hard_neg_kinds[k % len(hard_neg_kinds)]
                    sig, meta = synthesize_clip(
                        vector="hard_negative",
                        seed=clip_seed,
                        duration_sec=3.0,
                        hard_negative_kind=hn_kind,
                        domain_randomize=True,
                    )
                    ext = ".wav"
                else:
                    vec = attack_vectors[k % len(attack_vectors)]
                    snr = snrs[(k // len(attack_vectors)) % len(snrs)]
                    ev = evasions[k % len(evasions)] if vec.startswith("ultrasonic_") else "none"
                    if vec == "ultrasonic_ook" and ev == "fhss":
                        ev = "none"
                    if vec == "ultrasonic_bpsk" and ev == "fhss":
                        ev = "none"
                    payload = f"MSG{k % 100:02d}"
                    sig, meta = synthesize_clip(
                        vector=vec,
                        snr_db=snr,
                        seed=clip_seed,
                        payload=payload,
                        fec="hamming74" if k % 3 == 0 else "none",
                        evasion=ev,
                        domain_randomize=True,
                    )
                    ext = ".npy" if meta["domain"] in ("rf_iq", "thermal") else ".wav"

                out_file = os.path.join(cat_dir, f"{category}_{k:04d}{ext}")
                sig_path, json_path = save_generated_clip(sig, meta, out_file)
                manifest.append(
                    {
                        "category": category,
                        "signal_path": os.path.relpath(sig_path, out_dir).replace("\\", "/"),
                        "sidecar_path": os.path.relpath(json_path, out_dir).replace("\\", "/"),
                        "vector": meta["vector"],
                        "threat_class": meta["threat_class"],
                        "domain": meta["domain"],
                        "snr_db": meta["snr_db"],
                        "seed": clip_seed,
                    }
                )

        manifest_path = os.path.join(split_dir, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({"split": split_name, "count": len(manifest), "items": manifest}, f, indent=2)
        return {"count": len(manifest), "manifest_path": manifest_path}

    summary = {
        "seed": int(seed),
        "train": _emit_split("train", n_train_clean, 0, 0, seed_offset=0),
        "val": _emit_split("val", n_val_clean, n_val_attack, n_val_hard_neg, seed_offset=100000),
        "test": _emit_split("test", n_test_clean, n_test_attack, n_test_hard_neg, seed_offset=200000),
    }
    return summary
