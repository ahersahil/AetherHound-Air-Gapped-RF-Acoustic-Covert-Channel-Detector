"""AetherHound Comprehensive Evaluation Suite (ROC/PR, SNR Curves, FAR/hr, Time-to-Detect, BER, Confusion Matrix, Ablation)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from config_loader import load_settings
from covert_demodulator import demodulate_framed_signal
from dsp_pipeline import extract_comprehensive_features
from model import BayesianEvidenceFusion, DeepSVDD, HybridEnsembleDetector, SpectrogramAutoencoder
from synth import synthesize_clip
from synth.framing import encode_frame
from threat_classifier import CLASS_NAMES, ThreatClassifier


def _compute_roc_pr(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-y_s, kind="mergesort")
    y_sorted = y_t[order]
    s_sorted = y_s[order]

    n_pos = int(np.sum(y_t == 1))
    n_neg = int(np.sum(y_t == 0))
    if n_pos == 0 or n_neg == 0:
        return {"auc_roc": 0.0, "average_precision": 0.0, "roc": [], "pr": []}

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / float(n_pos)])
    fpr = np.concatenate([[0.0], fps / float(n_neg)])
    thresholds = np.concatenate([[s_sorted[0] + 1e-6], s_sorted])

    auc_roc = float(np.trapezoid(tpr, fpr))

    precision = tps / np.maximum(1, tps + fps)
    recall = tps / float(n_pos)
    precision_ext = np.concatenate([[1.0], precision])
    recall_ext = np.concatenate([[0.0], recall])
    ap = float(np.sum((recall_ext[1:] - recall_ext[:-1]) * precision_ext[1:]))

    # Subsample up to 60 points for clean JSON/SVG export
    step = max(1, len(fpr) // 60)
    roc_pts = [
        {"fpr": round(float(fpr[i]), 5), "tpr": round(float(tpr[i]), 5), "threshold": round(float(thresholds[i]), 5)}
        for i in range(0, len(fpr), step)
    ]
    if roc_pts[-1]["fpr"] != 1.0 or roc_pts[-1]["tpr"] != 1.0:
        roc_pts.append({"fpr": 1.0, "tpr": 1.0, "threshold": round(float(thresholds[-1]), 5)})

    pr_pts = [
        {"recall": round(float(recall_ext[i]), 5), "precision": round(float(precision_ext[i]), 5)}
        for i in range(0, len(recall_ext), step)
    ]
    pr_pts.append({"recall": float(recall_ext[-1]), "precision": float(precision_ext[-1])})

    return {
        "auc_roc": round(auc_roc, 4),
        "average_precision": round(ap, 4),
        "roc": roc_pts,
        "pr": pr_pts,
    }


def _write_svg_curve(path: str, title: str, xlabel: str, ylabel: str, series_list: List[Tuple[str, str, List[Tuple[float, float]]]]) -> None:
    """Renders a lightweight standalone SVG line plot without external plotting dependencies."""
    w, h = 640, 420
    pad_l, pad_r, pad_t, pad_b = 64, 24, 44, 54
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="background:#0a0a0c;font-family:monospace;">',
        f'<text x="{w//2}" y="26" fill="#ffffff" font-size="14" font-weight="bold" text-anchor="middle">{title}</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#121218" stroke="#333344"/>',
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = pad_l + frac * pw
        gy = pad_t + (1.0 - frac) * ph
        lines.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l+pw}" y2="{gy:.1f}" stroke="#222230" stroke-dasharray="3,3"/>')
        lines.append(f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t+ph}" stroke="#222230" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{pad_l-8}" y="{gy+4:.1f}" fill="#9ca3af" font-size="10" text-anchor="end">{frac:.2f}</text>')
        lines.append(f'<text x="{gx:.1f}" y="{pad_t+ph+16}" fill="#9ca3af" font-size="10" text-anchor="middle">{frac:.2f}</text>')

    lines.append(f'<text x="{pad_l + pw//2}" y="{h-12}" fill="#e5e7eb" font-size="11" text-anchor="middle">{xlabel}</text>')
    lines.append(f'<text x="16" y="{pad_t + ph//2}" fill="#e5e7eb" font-size="11" text-anchor="middle" transform="rotate(-90 16 {pad_t + ph//2})">{ylabel}</text>')

    for idx, (label, color, pts) in enumerate(series_list):
        if not pts:
            continue
        poly = " ".join(f"{pad_l + x * pw:.1f},{pad_t + (1.0 - y) * ph:.1f}" for x, y in pts)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{poly}"/>')
        ly = pad_t + 16 + idx * 16
        lines.append(f'<line x1="{pad_l+12}" y1="{ly-4}" x2="{pad_l+30}" y2="{ly-4}" stroke="{color}" stroke-width="2.5"/>')
        lines.append(f'<text x="{pad_l+36}" y="{ly}" fill="#e5e7eb" font-size="10">{label}</text>')

    lines.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _load_detector(settings: Dict[str, Any], models_dir: str) -> Tuple[HybridEnsembleDetector, Dict[str, Any]]:
    num_bins = int(settings["system"]["fft_bins"])
    det_cfg = settings["detection"]

    ae = SpectrogramAutoencoder(input_dim=num_bins)
    ae_path = os.path.join(models_dir, "baseline_autoencoder.pth")
    if os.path.exists(ae_path):
        ae.load_state_dict(torch.load(ae_path, weights_only=True))
    ae.eval()

    svdd = None
    svdd_path = os.path.join(models_dir, "deep_svdd.pth")
    if os.path.exists(svdd_path):
        svdd = DeepSVDD(input_dim=num_bins, rep_dim=8)
        svdd.load_state_dict(torch.load(svdd_path, weights_only=True))
        svdd.eval()

    meta_path = os.path.join(models_dir, "baseline_metadata.json")
    meta: Dict[str, Any] = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

    fusion = BayesianEvidenceFusion.from_dict(meta["bayesian_fusion"]) if "bayesian_fusion" in meta else None
    detector = HybridEnsembleDetector(
        ae,
        base_threshold=float(meta.get("calibrated_base_threshold", det_cfg["base_threshold"])),
        z_factor=float(det_cfg["adaptive_z_factor"]),
        cfar_guard=int(det_cfg["cfar_guard_cells"]),
        cfar_train=int(det_cfg["cfar_training_cells"]),
        initial_mean=float(meta.get("mean_baseline_loss", 0.002)),
        initial_std=float(meta.get("std_baseline_loss", 0.001)),
        cusum_drift=float(det_cfg["cusum_drift_tolerance"]),
        cusum_threshold=float(det_cfg["cusum_threshold"]),
        cusum_freeze_thresh=float(det_cfg["cusum_freeze_threshold"]),
        one_class_model=svdd,
        one_class_stats=(float(meta.get("svdd_mean", 0.01)), float(meta.get("svdd_std", 0.005))),
        fusion=fusion,
        settings=settings,
    )
    ThreatClassifier.reload_model(os.path.join(models_dir, "threat_classifier.json"))
    return detector, meta


def _eval_clip_frames(
    detector: HybridEnsembleDetector,
    signal: np.ndarray,
    fs: float,
    domain: str,
    ablation_mode: str = "full",
    chunk_sec: float = 0.5,
) -> Tuple[bool, float, Dict[str, Any]]:
    """Evaluates a clip in realistic streaming frames (resetting detector state per independent test clip)."""
    detector.reset_state()
    if domain != "audio" or len(signal) <= int(round(chunk_sec * fs)):
        res = detector.evaluate_signal(signal, fs=fs, domain=domain, ablation_mode=ablation_mode)
        return bool(res["is_anomaly"]), float(res["anomaly_prob"]), res

    win = int(round(chunk_sec * fs))
    hop = max(win // 2, int(round(0.25 * fs)))
    best_prob = -1.0
    any_alarm = False
    best_res: Optional[Dict[str, Any]] = None

    for st in range(0, max(1, len(signal) - win + 1), hop):
        seg = signal[st : st + win]
        res = detector.evaluate_signal(seg, fs=fs, domain=domain, ablation_mode=ablation_mode)
        if res["is_anomaly"]:
            any_alarm = True
        if float(res["anomaly_prob"]) > best_prob:
            best_prob = float(res["anomaly_prob"])
            best_res = res

    assert best_res is not None
    return any_alarm, best_prob, best_res


def run_evaluation(
    test_seed_base: int = 200100,
    out_dir: str = "eval_results",
    models_dir: str = "models",
    ambient_stream_sec: float = 180.0,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    settings = load_settings()
    fs = int(settings["system"]["sample_rate_hz"])
    detector, train_meta = _load_detector(settings, models_dir)

    # 1. Build held-out test clips (disjoint seeds >= 200100)
    print("[1/6] Generating held-out test dataset (disjoint seeds)...")
    test_clips: List[Dict[str, Any]] = []
    idx = 0
    # 30 clean ambient clips + 24 hard-negative clips
    for k in range(30):
        s = test_seed_base + idx * 23
        idx += 1
        sig, meta = synthesize_clip("clean", seed=s, duration_sec=2.0, fs=fs, domain_randomize=True)
        test_clips.append({"sig": sig, "meta": meta, "y_bin": 0, "y_cls": "CLEAN", "group": "clean"})

    hn_kinds = ("pilot_19k", "switching_whine", "fan_ramp", "speech_slam")
    for k in range(24):
        s = test_seed_base + idx * 23
        idx += 1
        hn = hn_kinds[k % len(hn_kinds)]
        sig, meta = synthesize_clip("hard_negative", seed=s, duration_sec=2.0, fs=fs, hard_negative_kind=hn, domain_randomize=True)
        test_clips.append({"sig": sig, "meta": meta, "y_bin": 0, "y_cls": "CLEAN", "group": f"hard_neg:{hn}"})

    # Attacks across all 4 vector families & SNR sweep (-10..+30 dB) + evasion cases
    snr_grid = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    vector_specs = [
        ("ultrasonic_fsk", "ULTRASONIC_ACOUSTIC", "ultrasonic"),
        ("ultrasonic_4fsk", "ULTRASONIC_ACOUSTIC", "ultrasonic"),
        ("ultrasonic_ook", "ULTRASONIC_ACOUSTIC", "ultrasonic"),
        ("ultrasonic_bpsk", "ULTRASONIC_ACOUSTIC", "ultrasonic"),
        ("fan_fsk", "FAN_PWM_ACOUSTIC", "fan_modulation"),
        ("fan_morse", "FAN_PWM_ACOUSTIC", "fan_modulation"),
        ("rf_am", "PARASITIC_RF_LEAKAGE", "rf_memory_leakage"),
        ("rf_fm", "PARASITIC_RF_LEAKAGE", "rf_memory_leakage"),
        ("thermal", "THERMAL_CPU_FLUX", "thermal"),
    ]
    for vec, cls_name, family in vector_specs:
        for snr in snr_grid:
            s = test_seed_base + idx * 23
            idx += 1
            sig, meta = synthesize_clip(
                vector=vec,
                snr_db=snr,
                seed=s,
                payload="T9",
                baud=25.0 if vec.startswith("ultrasonic_") else (4.0 if vec.startswith("fan_") else None),
                fs=fs,
                domain_randomize=True,
            )
            test_clips.append({"sig": sig, "meta": meta, "y_bin": 1, "y_cls": cls_name, "family": family, "snr": snr})

    # Evasion test clips (at SNR 5 dB and 10 dB)
    evasion_results: Dict[str, Dict[str, Any]] = {}
    for ev in ("low_duty", "fhss", "spread", "slow_drift"):
        hits, total = 0, 0
        for rep in range(6):
            s = test_seed_base + idx * 23
            idx += 1
            snr_e = 5.0 if rep % 2 == 0 else 10.0
            if ev == "spread":
                snr_e = -3.0 if rep % 2 == 0 else 2.0
            sig, meta = synthesize_clip("ultrasonic_fsk" if ev != "spread" else "ultrasonic_bpsk", snr_db=snr_e, seed=s, payload="EV", baud=25.0, fs=fs, evasion=ev, domain_randomize=True)
            alarm, _, _ = _eval_clip_frames(detector, sig, fs=float(meta["sample_rate_hz"]), domain=meta["domain"], ablation_mode="full")
            hits += int(alarm)
            total += 1
        evasion_results[ev] = {"detected": hits, "total": total, "detection_rate": round(hits / float(total), 4)}

    # 2. Ablation & ROC/PR on the held-out test set
    print("[2/6] Running ablation (AE only, CFAR only, CUSUM only, Deep SVDD, Full Ensemble)...")
    ablation_modes = ("ae_only", "cfar_only", "cusum_only", "one_class_only", "full")
    ablation_table: Dict[str, Dict[str, Any]] = {}
    roc_svg_series = []
    pr_svg_series = []
    palette = {
        "ae_only": "#38bdf8",
        "cfar_only": "#a78bfa",
        "cusum_only": "#f472b6",
        "one_class_only": "#facc15",
        "full": "#ff6200",
    }

    y_true_all = np.array([c["y_bin"] for c in test_clips], dtype=np.int64)
    full_preds: List[Dict[str, Any]] = []

    for mode in ablation_modes:
        scores = []
        preds = []
        for c in test_clips:
            alarm, prob, res = _eval_clip_frames(
                detector,
                c["sig"],
                fs=float(c["meta"]["sample_rate_hz"]),
                domain=c["meta"]["domain"],
                ablation_mode=mode,
            )
            scores.append(prob)
            preds.append(int(alarm))
            if mode == "full":
                full_preds.append({"alarm": alarm, "prob": prob, "res": res, "clip": c})

        y_pred = np.array(preds, dtype=np.int64)
        y_score = np.array(scores, dtype=np.float64)
        curves = _compute_roc_pr(y_true_all, y_score)

        tp = int(np.sum((y_pred == 1) & (y_true_all == 1)))
        fp = int(np.sum((y_pred == 1) & (y_true_all == 0)))
        fn = int(np.sum((y_pred == 0) & (y_true_all == 1)))
        tn = int(np.sum((y_pred == 0) & (y_true_all == 0)))
        tpr = tp / float(max(1, tp + fn))
        fpr = fp / float(max(1, fp + tn))
        prec = tp / float(max(1, tp + fp))
        f1 = (2.0 * prec * tpr / (prec + tpr)) if (prec + tpr) > 0 else 0.0

        ablation_table[mode] = {
            "auc_roc": curves["auc_roc"],
            "pr_auc": curves["average_precision"],
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "curves": curves,
        }
        roc_svg_series.append((f"{mode} (AUC={curves['auc_roc']:.3f})", palette[mode], [(p["fpr"], p["tpr"]) for p in curves["roc"]]))
        pr_svg_series.append((f"{mode} (AP={curves['average_precision']:.3f})", palette[mode], [(p["recall"], p["precision"]) for p in curves["pr"]]))

    _write_svg_curve(os.path.join(out_dir, "roc_curve.svg"), "AetherHound Held-Out ROC Curves (Ablation)", "False Positive Rate", "True Positive Rate", roc_svg_series)
    _write_svg_curve(os.path.join(out_dir, "pr_curve.svg"), "AetherHound Held-Out Precision-Recall Curves", "Recall", "Precision", pr_svg_series)

    # 3. Detection Rate vs. SNR per Vector Family
    print("[3/6] Computing detection rate vs. SNR per vector...")
    det_vs_snr: Dict[str, Dict[str, float]] = {}
    for fam in ("ultrasonic", "fan_modulation", "rf_memory_leakage", "thermal"):
        det_vs_snr[fam] = {}
        for snr in snr_grid:
            subset = [fp_item for fp_item in full_preds if fp_item["clip"].get("family") == fam and fp_item["clip"].get("snr") == snr]
            rate = sum(int(x["alarm"]) for x in subset) / float(max(1, len(subset)))
            det_vs_snr[fam][str(int(snr))] = round(rate, 4)

    # 4. Confusion Matrix across Vectors (Full Ensemble + ThreatClassifier)
    print("[4/6] Building multi-vector confusion matrix...")
    cm_labels = list(CLASS_NAMES) + ["UNKNOWN"]
    cm: Dict[str, Dict[str, int]] = {true_l: {pred_l: 0 for pred_l in cm_labels} for true_l in CLASS_NAMES}
    for item in full_preds:
        c = item["clip"]
        true_cls = c["y_cls"]
        if not item["alarm"]:
            pred_cls = "CLEAN"
        else:
            cls_res = ThreatClassifier.classify(
                features=item["res"]["features"],
                settings=settings,
            )
            pred_cls = cls_res["threat_vector"]
        if pred_cls not in cm[true_cls]:
            pred_cls = "UNKNOWN"
        cm[true_cls][pred_cls] += 1

    # 5. False-Alarm Rate per Hour & Time-to-Detect
    print("[5/6] Measuring False-Alarm Rate / hour and Time-to-Detect...")
    far_results: Dict[str, Dict[str, Any]] = {}
    for stream_kind in ("ambient_only", "ambient_plus_hard_negatives"):
        detector.reset_state()
        total_frames = 0
        false_alarms = 0
        chunk_sec = 0.5
        n_segments = max(10, int(round(ambient_stream_sec / 6.0)))
        seg_dur = 6.0
        for s_i in range(n_segments):
            s_seed = test_seed_base + 500000 + s_i * 31 + (0 if stream_kind == "ambient_only" else 77777)
            if stream_kind == "ambient_only":
                sig, _ = synthesize_clip("clean", seed=s_seed, duration_sec=seg_dur, fs=fs, domain_randomize=True)
            else:
                hn = hn_kinds[s_i % len(hn_kinds)]
                sig, _ = synthesize_clip("hard_negative", seed=s_seed, duration_sec=seg_dur, fs=fs, hard_negative_kind=hn, domain_randomize=True)

            win = int(round(chunk_sec * fs))
            for st in range(0, len(sig) - win + 1, win):
                res = detector.evaluate_signal(sig[st : st + win], fs=fs, domain="audio", ablation_mode="full")
                total_frames += 1
                if res["is_anomaly"]:
                    false_alarms += 1

        total_hours = (total_frames * chunk_sec) / 3600.0
        far_per_hr = false_alarms / max(1e-6, total_hours)
        far_results[stream_kind] = {
            "simulated_seconds": round(total_frames * chunk_sec, 1),
            "total_frames": total_frames,
            "false_alarms": false_alarms,
            "false_alarm_rate_pct": round(100.0 * false_alarms / max(1, total_frames), 3),
            "false_alarms_per_hour": round(far_per_hr, 2),
        }

    # Time-to-detect on continuous streams with embedded burst at t=2.0s
    ttd_results: Dict[str, Dict[str, Any]] = {}
    for vec in ("ultrasonic_fsk", "ultrasonic_ook", "fan_fsk"):
        latencies: List[float] = []
        for rep in range(6):
            detector.reset_state()
            s_seed = test_seed_base + 700000 + rep * 41 + hash(vec) % 1000
            amb, _ = synthesize_clip("clean", seed=s_seed, duration_sec=2.0, fs=fs, domain_randomize=True)
            atk, meta = synthesize_clip(vec, snr_db=10.0, seed=s_seed + 1, payload="T0", baud=25.0 if vec.startswith("ultrasonic_") else 4.0, fs=fs, duration_sec=3.0)
            stream = np.concatenate([amb, atk])
            onset_sec = 2.0 + float(meta["start_sec"] or 0.0)
            win = int(round(0.5 * fs))
            hop = int(round(0.25 * fs))
            for st in range(0, len(stream) - win + 1, hop):
                t_end = (st + win) / float(fs)
                res = detector.evaluate_signal(stream[st : st + win], fs=fs, domain="audio", ablation_mode="full")
                if t_end >= onset_sec and res["is_anomaly"]:
                    latencies.append(max(0.0, t_end - onset_sec))
                    break
        ttd_results[vec] = {
            "detected_runs": len(latencies),
            "total_runs": 6,
            "mean_ttd_sec": round(float(np.mean(latencies)), 3) if latencies else None,
            "median_ttd_sec": round(float(np.median(latencies)), 3) if latencies else None,
        }

    # 6. Demodulation BER vs SNR (Raw vs Hamming(7,4) FEC)
    print("[6/6] Evaluating Demodulator BER & Packet Success vs. SNR...")
    ber_snrs = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    ber_results: Dict[str, Dict[str, Any]] = {}
    for mod_vec, demod_mod in (("ultrasonic_fsk", "2fsk"), ("ultrasonic_ook", "ook"), ("ultrasonic_bpsk", "bpsk"), ("fan_fsk", "fan_fsk")):
        ber_results[mod_vec] = {}
        for fec in ("none", "hamming74"):
            per_snr: Dict[str, Any] = {}
            for snr in ber_snrs:
                tot_bits = 0
                err_bits = 0
                crc_ok_cnt = 0
                n_trials = 6
                for rep in range(n_trials):
                    s_seed = test_seed_base + 800000 + rep * 17 + int(snr * 10)
                    payload = "K9"
                    frame = encode_frame(payload, fec=fec)
                    sig, meta = synthesize_clip(
                        mod_vec,
                        snr_db=snr,
                        seed=s_seed,
                        payload=payload,
                        fec=fec,
                        baud=25.0 if mod_vec.startswith("ultrasonic_") else 3.0,
                        fs=fs,
                    )
                    wf = meta["waveform"]
                    start_samp = int(round((meta["start_sec"] or 0.0) * fs))
                    dec = demodulate_framed_signal(
                        sig,
                        fs=fs,
                        modulation=demod_mod,
                        baud=meta["baud"],
                        carrier_hz=meta["carrier_hz"] or 20000.0,
                        mark_hz=wf.get("mark_hz"),
                        space_hz=wf.get("space_hz"),
                        base_freq_hz=wf.get("base_freq_hz", 440.0),
                        shift_freq_hz=wf.get("shift_freq_hz", 720.0),
                        fec=fec,
                        start_sample_hint=start_samp,
                    )
                    ref_bits = frame["bits"]
                    rec_bits = np.asarray(dec.get("bits", [])[: len(ref_bits)], dtype=np.uint8)
                    if len(rec_bits) == len(ref_bits):
                        err_bits += int(np.sum(rec_bits != ref_bits))
                        tot_bits += len(ref_bits)
                    else:
                        err_bits += len(ref_bits)
                        tot_bits += len(ref_bits)
                    crc_ok_cnt += int(bool(dec.get("ok")))
                per_snr[str(int(snr))] = {
                    "ber": round(err_bits / float(max(1, tot_bits)), 4),
                    "packet_crc_rate": round(crc_ok_cnt / float(n_trials), 3),
                }
            ber_results[mod_vec][fec] = per_snr

    report = {
        "evaluation_meta": {
            "train_seed": train_meta.get("train_seed", 100),
            "held_out_test_seed_base": test_seed_base,
            "total_test_clips": len(test_clips),
            "clean_clips": 30,
            "hard_negative_clips": 24,
            "attack_clips": len(test_clips) - 54,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        },
        "ablation": {
            k: {mk: mv for mk, mv in v.items() if mk != "curves"}
            for k, v in ablation_table.items()
        },
        "detection_rate_vs_snr": det_vs_snr,
        "evasion_scenarios": evasion_results,
        "false_alarm_rate": far_results,
        "time_to_detect": ttd_results,
        "demodulation_ber_vs_snr": ber_results,
        "confusion_matrix": cm,
        "curves": {k: v["curves"] for k, v in ablation_table.items()},
    }

    report_path = os.path.join(out_dir, "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Export ROC curve CSV for full ensemble
    with open(os.path.join(out_dir, "roc_full_ensemble.csv"), "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=["fpr", "tpr", "threshold"])
        writer.writeheader()
        writer.writerows(ablation_table["full"]["curves"]["roc"])

    # Generate concise Markdown summary
    md_lines = [
        "# AetherHound Evaluation Report",
        "",
        f"- **Held-out Test Set**: `{len(test_clips)}` clips (`30` clean ambient, `24` hard-negatives, `{len(test_clips) - 54}` attacks across `-10..+30 dB`), base seed `{test_seed_base}` (disjoint from train seed `{train_meta.get('train_seed', 100)}`).",
        "",
        "## Ablation Study (Held-Out Test Set)",
        "| Detector Configuration | AUC-ROC | PR-AUC | TPR | FPR | Precision | F1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in ablation_modes:
        m = ablation_table[mode]
        md_lines.append(
            f"| `{mode}` | {m['auc_roc']:.4f} | {m['pr_auc']:.4f} | {m['tpr']:.4f} | {m['fpr']:.4f} | {m['precision']:.4f} | {m['f1']:.4f} |"
        )
    md_lines.extend([
        "",
        "## False-Alarm Rate (Continuous Stream)",
        "| Stream Type | Simulated Duration | Frames | False Alarms | FA / Hour |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for sk, sv in far_results.items():
        md_lines.append(f"| `{sk}` | {sv['simulated_seconds']}s | {sv['total_frames']} | {sv['false_alarms']} | {sv['false_alarms_per_hour']} |")

    md_lines.extend([
        "",
        "## Detection Rate vs. SNR",
        "| Vector Family | " + " | ".join(f"{int(s)} dB" for s in snr_grid) + " |",
        "| :--- | " + " | ".join("---:" for _ in snr_grid) + " |",
    ])
    for fam, row in det_vs_snr.items():
        vals = " | ".join(f"{row[str(int(s))]:.2f}" for s in snr_grid)
        md_lines.append(f"| `{fam}` | {vals} |")

    md_lines.extend([
        "",
        "## Confusion Matrix (True Class -> Predicted Class)",
        "| True \\ Pred | " + " | ".join(cm_labels) + " |",
        "| :--- | " + " | ".join("---:" for _ in cm_labels) + " |",
    ])
    for t_cls in CLASS_NAMES:
        vals = " | ".join(str(cm[t_cls][p_cls]) for p_cls in cm_labels)
        md_lines.append(f"| `{t_cls}` | {vals} |")

    with open(os.path.join(out_dir, "evaluation_summary.md"), "w", encoding="utf-8") as mf:
        mf.write("\n".join(md_lines) + "\n")

    print("\n".join(md_lines))
    print(f"\n[+] Saved evaluation artifacts to '{out_dir}/'")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full AetherHound evaluation and ablation suite.")
    parser.add_argument("--seed", type=int, default=200100, help="Held-out test seed base")
    parser.add_argument("--out-dir", type=str, default="eval_results", help="Output directory")
    parser.add_argument("--ambient-sec", type=float, default=180.0, help="Seconds of continuous ambient stream for FAR/hr")
    args = parser.parse_args()
    run_evaluation(test_seed_base=args.seed, out_dir=args.out_dir, ambient_stream_sec=args.ambient_sec)
