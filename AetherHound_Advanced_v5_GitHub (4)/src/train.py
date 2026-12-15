"""AetherHound Neural Baseline, One-Class Deep SVDD, Bayesian Fusion & Classifier Training Pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from config_loader import load_settings
from dsp_pipeline import compute_spectrogram_bins, extract_comprehensive_features
from model import BayesianEvidenceFusion, DeepSVDD, HybridEnsembleDetector, SpectrogramAutoencoder
from synth import build_batch_dataset, synthesize_clip
from threat_classifier import CLASS_NAMES, CalibratedFeatureClassifier, ThreatClassifier, features_to_vector

CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}


def _slice_spectrogram_chunks(signal: np.ndarray, fs: int, chunk_sec: float = 0.25, hop_sec: float = 0.125, num_bins: int = 64) -> List[np.ndarray]:
    chunk_n = max(128, int(round(chunk_sec * fs)))
    hop_n = max(64, int(round(hop_sec * fs)))
    slices: List[np.ndarray] = []
    for start in range(0, max(1, len(signal) - chunk_n + 1), hop_n):
        seg = signal[start : start + chunk_n]
        if len(seg) == chunk_n:
            slices.append(compute_spectrogram_bins(seg, num_bins=num_bins))
    return slices


def generate_domain_randomized_baseline(num_clips: int = 60, seed: int = 100, fs: int = 44100, num_bins: int = 64) -> torch.Tensor:
    """Generates clean domain-randomized server-room ambient slices via src/synth."""
    all_bins: List[np.ndarray] = []
    for k in range(num_clips):
        audio, _ = synthesize_clip(
            vector="clean",
            seed=int(seed + k * 13),
            duration_sec=3.0,
            fs=fs,
            domain_randomize=True,
        )
        all_bins.extend(_slice_spectrogram_chunks(audio, fs=fs, num_bins=num_bins))
    arr = np.asarray(all_bins, dtype=np.float32)
    return torch.tensor(arr, dtype=torch.float32)


def _generate_labeled_clips(
    seed_base: int,
    n_clean: int,
    n_hard_neg: int,
    n_per_attack_vector: int,
    fs: int = 44100,
) -> List[Tuple[np.ndarray, float, str, str, int]]:
    """
    Generates labeled (signal, fs, domain, threat_class, binary_label) clips with domain randomization.
    Uses concise payloads for fast training/validation sweeps across -5..+25 dB.
    """
    items: List[Tuple[np.ndarray, float, str, str, int]] = []
    hn_kinds = ("pilot_19k", "switching_whine", "fan_ramp", "speech_slam")
    attack_specs = [
        ("ultrasonic_fsk", "ULTRASONIC_ACOUSTIC"),
        ("ultrasonic_4fsk", "ULTRASONIC_ACOUSTIC"),
        ("ultrasonic_ook", "ULTRASONIC_ACOUSTIC"),
        ("ultrasonic_bpsk", "ULTRASONIC_ACOUSTIC"),
        ("fan_fsk", "FAN_PWM_ACOUSTIC"),
        ("fan_morse", "FAN_PWM_ACOUSTIC"),
        ("rf_am", "PARASITIC_RF_LEAKAGE"),
        ("rf_fm", "PARASITIC_RF_LEAKAGE"),
        ("thermal", "THERMAL_CPU_FLUX"),
    ]
    snrs = (-5.0, 0.0, 5.0, 10.0, 15.0, 22.0)

    idx = 0
    for k in range(n_clean):
        sig, meta = synthesize_clip(
            vector="clean",
            seed=seed_base + idx * 19,
            duration_sec=2.0,
            fs=fs,
            domain_randomize=True,
        )
        items.append((sig, float(meta["sample_rate_hz"]), meta["domain"], "CLEAN", 0))
        idx += 1

    for k in range(n_hard_neg):
        sig, meta = synthesize_clip(
            vector="hard_negative",
            seed=seed_base + idx * 19,
            duration_sec=2.0,
            fs=fs,
            hard_negative_kind=hn_kinds[k % len(hn_kinds)],
            domain_randomize=True,
        )
        items.append((sig, float(meta["sample_rate_hz"]), meta["domain"], "CLEAN", 0))
        idx += 1

    for vec, cls_name in attack_specs:
        for k in range(n_per_attack_vector):
            snr = snrs[k % len(snrs)]
            ev = "fhss" if (vec == "ultrasonic_fsk" and k % 5 == 4) else ("spread" if (vec == "ultrasonic_bpsk" and k % 5 == 4) else "none")
            sig, meta = synthesize_clip(
                vector=vec,
                snr_db=snr,
                seed=seed_base + idx * 19,
                payload="K4",
                baud=25.0 if vec.startswith("ultrasonic_") else (4.0 if vec.startswith("fan_") else None),
                fs=fs,
                evasion=ev,
                domain_randomize=True,
            )
            items.append((sig, float(meta["sample_rate_hz"]), meta["domain"], cls_name, 1))
            idx += 1

    return items


def train_models(
    seed: int = 100,
    epochs: int = 60,
    train_one_class: bool = True,
    save_dataset: bool = False,
    out_dir: str = "models",
    data_dir: str = "data/synth",
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    cfg = load_settings()
    fs = int(cfg["system"]["sample_rate_hz"])
    num_bins = int(cfg["system"]["fft_bins"])

    print("==================================================================")
    print("     AETHERHOUND // DOMAIN-RANDOMIZED TRAINING & CALIBRATION      ")
    print("==================================================================")

    if save_dataset:
        print(f"[*] Building deterministic labeled dataset splits in '{data_dir}'...")
        build_batch_dataset(out_dir=data_dir, seed=seed)

    print("[*] Synthesizing domain-randomized clean ambient baseline slices...")
    train_data = generate_domain_randomized_baseline(num_clips=45, seed=seed, fs=fs, num_bins=num_bins)
    print(f"[+] Clean baseline slices: {train_data.shape[0]} x {train_data.shape[1]}")

    # 1. Autoencoder
    mlp_model = SpectrogramAutoencoder(input_dim=num_bins)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(mlp_model.parameters(), lr=0.0035, weight_decay=1e-5)

    mlp_model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = mlp_model(train_data)
        loss = criterion(outputs, train_data)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 20 == 0:
            print(f"    [MLP-AE] Epoch [{epoch+1}/{epochs}], MSE Loss: {loss.item():.6f}")

    mlp_path = os.path.join(out_dir, "baseline_autoencoder.pth")
    torch.save(mlp_model.state_dict(), mlp_path)

    mlp_model.eval()
    with torch.no_grad():
        recon_eval = mlp_model(train_data)
        sample_losses = torch.mean((recon_eval - train_data) ** 2, dim=-1).numpy()
        mean_loss = float(np.mean(sample_losses))
        std_loss = float(np.std(sample_losses))
        base_threshold = float(mean_loss + 3.0 * std_loss)

    # 2. One-Class Deep SVDD comparison model
    svdd_mean, svdd_std = 0.01, 0.005
    svdd_path = os.path.join(out_dir, "deep_svdd.pth")
    svdd_model = None
    if train_one_class:
        svdd_model = DeepSVDD(input_dim=num_bins, rep_dim=8)
        svdd_model.init_center(train_data)
        svdd_opt = torch.optim.Adam(svdd_model.parameters(), lr=0.003, weight_decay=1e-4)
        svdd_model.train()
        for epoch in range(epochs):
            svdd_opt.zero_grad()
            z = svdd_model(train_data)
            dist = torch.mean(torch.sum((z - svdd_model.center) ** 2, dim=-1))
            dist.backward()
            svdd_opt.step()
        svdd_model.eval()
        with torch.no_grad():
            svdd_scores = svdd_model.anomaly_score(train_data).numpy()
            svdd_mean = float(np.mean(svdd_scores))
            svdd_std = float(max(1e-5, np.std(svdd_scores)))
        torch.save(svdd_model.state_dict(), svdd_path)
        print(f"[+] DeepSVDD one-class model saved to '{svdd_path}' (mean dist={svdd_mean:.6f})")

    # 3. Feature Classifier + Platt/Temperature Calibration on train & val (disjoint seeds)
    print("[*] Synthesizing labeled train/val splits (including hard negatives) for classifier & fusion...")
    train_clips = _generate_labeled_clips(seed_base=seed + 10000, n_clean=16, n_hard_neg=16, n_per_attack_vector=6, fs=fs)
    val_clips = _generate_labeled_clips(seed_base=seed + 100000, n_clean=14, n_hard_neg=16, n_per_attack_vector=5, fs=fs)

    def _featurize(clips):
        X_cls, y_cls = [], []
        for sig, s_fs, dom, cls_name, _ in clips:
            feats = extract_comprehensive_features(sig, fs=s_fs, domain=dom, settings=cfg)
            X_cls.append(features_to_vector(feats))
            y_cls.append(CLASS_TO_IDX[cls_name])
        return np.vstack(X_cls), np.array(y_cls, dtype=np.int64)

    X_train_cls, y_train_cls = _featurize(train_clips)
    X_val_cls, y_val_cls = _featurize(val_clips)

    classifier = CalibratedFeatureClassifier()
    cls_metrics = classifier.fit(X_train_cls, y_train_cls, X_val_cls, y_val_cls)
    cls_path = os.path.join(out_dir, "threat_classifier.json")
    classifier.save(cls_path)
    ThreatClassifier.reload_model(cls_path)
    print(f"[+] Calibrated ThreatClassifier saved to '{cls_path}' (val_acc={cls_metrics['val_accuracy']}, T={cls_metrics['temperature']})")

    # 4. Calibrate BayesianEvidenceFusion on validation clips
    det = HybridEnsembleDetector(
        mlp_model,
        base_threshold=base_threshold,
        initial_mean=mean_loss,
        initial_std=std_loss,
        one_class_model=svdd_model,
        one_class_stats=(svdd_mean, svdd_std),
        settings=cfg,
    )
    fusion_X, fusion_y = [], []
    for sig, s_fs, dom, _, bin_y in val_clips:
        det.reset_state()
        # Evaluate up to 2 chunks so persistence has realistic context on audio clips
        if dom == "audio" and len(sig) > int(0.6 * s_fs):
            mid = len(sig) // 2
            det.evaluate_signal(sig[:mid], fs=s_fs, domain=dom)
            res = det.evaluate_signal(sig[mid:], fs=s_fs, domain=dom)
        else:
            res = det.evaluate_signal(sig, fs=s_fs, domain=dom)
        fusion_X.append(det.fusion.evidence_vector(res["detector_scores"]))
        fusion_y.append(bin_y)

    fusion = BayesianEvidenceFusion(prob_threshold=float(cfg["detection"].get("fusion_prob_threshold", 0.50)))
    fusion_fit = fusion.fit(np.vstack(fusion_X), np.array(fusion_y, dtype=np.float64))
    print(f"[+] BayesianEvidenceFusion calibrated (fitted={fusion_fit['fitted']})")

    metadata = {
        "model_type": "SpectrogramAutoencoder",
        "input_dim": num_bins,
        "mean_baseline_loss": round(mean_loss, 6),
        "std_baseline_loss": round(std_loss, 6),
        "calibrated_base_threshold": round(base_threshold, 6),
        "one_class_model_type": "DeepSVDD" if train_one_class else None,
        "svdd_mean": round(svdd_mean, 6),
        "svdd_std": round(svdd_std, 6),
        "trained_samples": int(train_data.shape[0]),
        "training_epochs": int(epochs),
        "train_seed": int(seed),
        "held_out_test_seed_start": int(seed + 200000),
        "classifier_metrics": cls_metrics,
        "bayesian_fusion": fusion.to_dict(),
    }
    meta_path = os.path.join(out_dir, "baseline_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"[+] Baseline calibration metadata saved to '{meta_path}'")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AetherHound baseline, one-class, and calibrated classifier models.")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--no-one-class", action="store_true", help="Skip DeepSVDD one-class model training")
    parser.add_argument("--save-dataset", action="store_true", help="Also export data/synth train/val/test files")
    args = parser.parse_args()
    train_models(
        seed=args.seed,
        epochs=args.epochs,
        train_one_class=not args.no_one_class,
        save_dataset=args.save_dataset,
    )
