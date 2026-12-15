import time
import json
import random
import os
import sys
import argparse
import yaml
import torch
import numpy as np
import threading
from rich.console import Console

# Optional local buzzer support
try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

def trigger_local_buzzer():
    """Triggers local hardware audio buzzer / speaker bell when anomaly detected (Week 3 Deliverable)."""
    try:
        if HAS_WINSOUND:
            winsound.Beep(2200, 100)
        else:
            sys.stdout.write('\a')
            sys.stdout.flush()
    except Exception:
        pass
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.live import Live
from rich.text import Text

from config_loader import get_vector_bands_hz, load_settings as _load_canonical_settings
from model import BayesianEvidenceFusion, DeepSVDD, HybridEnsembleDetector, SpectrogramAutoencoder
from dsp_pipeline import (
    AdaptiveNoiseFloor,
    SyntheticSignalGenerator,
    compute_spectrogram_bins,
    extract_comprehensive_features,
    extract_spectral_features,
)
from covert_demodulator import CovertDemodulationEngine
from threat_classifier import ThreatClassifier

console = Console()
DEFAULT_CONFIG_PATH = os.path.join("config", "settings.yaml")


def load_settings():
    return _load_canonical_settings(DEFAULT_CONFIG_PATH if os.path.exists(DEFAULT_CONFIG_PATH) else None)

def log_incident(incident_data, log_path="covert_channel_alerts.json"):
    logs = []
    if os.path.exists(log_path):
        try:
            with open(log_path, "r") as f:
                logs = json.load(f)
        except Exception:
            logs = []
    logs.append(incident_data)
    with open(log_path, "w") as f:
        json.dump(logs[-100:], f, indent=2)

def generate_waterfall_row_rich(bins):
    """Renders a colorful 64-bin spectral row using ANSI color tags."""
    # Gradient: space -> dark blue -> cyan -> green -> yellow -> red
    palette = [
        (" ", "dim blue"),
        ("░", "cyan"),
        ("▒", "bright_cyan"),
        ("▓", "green"),
        ("▓", "yellow"),
        ("█", "bright_yellow"),
        ("█", "bright_red")
    ]
    chars = []
    for val in bins:
        idx = min(int(val * len(palette)), len(palette) - 1)
        char, color = palette[idx]
        chars.append(f"[{color}]{char}[/{color}]")
    return "".join(chars)

def create_advanced_ui(waterfall, telemetry, detector_res, threat_info, demod_summary, incident_history):
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body", ratio=1),
        Layout(name="footer", size=3)
    )

    # Header
    status_style = "bold green" if not detector_res["is_anomaly"] else "bold white on red"
    status_label = "SECURE // SPECTRUM NOMINAL" if not detector_res["is_anomaly"] else f"COVERT EXFILTRATION DETECTED [{threat_info['threat_vector']}]"
    layout["header"].update(Panel(
        f"[bold cyan]AETHERHOUND ADVANCED v3.0[/bold cyan] | [dim white]SIGINT AIR-GAP DEFENSE[/dim white] | [{status_style}] {status_label} [/{status_style}]",
        border_style="cyan"
    ))

    # Split body into Top (Waterfall & Telemetry) and Bottom (Demodulation & Incident Log)
    layout["body"].split_column(
        Layout(name="upper_body", ratio=3),
        Layout(name="lower_body", ratio=2)
    )

    layout["body"]["upper_body"].split_row(
        Layout(name="waterfall_panel", ratio=3),
        Layout(name="telemetry_panel", ratio=2)
    )

    layout["body"]["lower_body"].split_row(
        Layout(name="demod_panel", ratio=3),
        Layout(name="incidents_panel", ratio=2)
    )

    # Upper Left: Spectral Waterfall
    wf_text = "\n".join(waterfall[-14:])
    freq_scale = "[dim white]0Hz      2kHz      6kHz      12kHz      18kHz    20kHz    22kHz[/dim white]"
    layout["body"]["upper_body"]["waterfall_panel"].update(Panel(
        f"{freq_scale}\n{wf_text}",
        title="[bold cyan]Multi-Band SIGINT Spectral Waterfall (0 - 22 kHz)[/bold cyan]",
        border_style="cyan"
    ))

    # Upper Right: Telemetry & Threat Classification Table
    telemetry_table = Table(show_header=False, expand=True, padding=(0, 1))
    telemetry_table.add_column("Key", style="bold white", width=18)
    telemetry_table.add_column("Value")

    loss_val = detector_res["loss"]
    thresh_val = detector_res["dynamic_threshold"]
    loss_color = "green" if loss_val <= thresh_val else "bold red"
    
    telemetry_table.add_row("Threat Class", f"[{'bold red' if detector_res['is_anomaly'] else 'green'}]{threat_info['threat_vector']}[/]")
    telemetry_table.add_row("MITRE ATT&CK", f"[yellow]{threat_info['mitre_attck_id']}[/yellow]")
    telemetry_table.add_row("Severity Level", f"[{'bold red' if threat_info['severity'] == 'CRITICAL' else 'yellow'}]{threat_info['severity']}[/]")
    telemetry_table.add_row("Peak Frequency", f"[bright_cyan]{telemetry['peak_freq_hz']:.1f} Hz[/bright_cyan]")
    telemetry_table.add_row("Signal SNR", f"[white]{telemetry['snr_db']:.2f} dB[/white]")
    telemetry_table.add_row("Recon Loss (MSE)", f"[{loss_color}]{loss_val:.6f}[/{loss_color}]")
    telemetry_table.add_row("Dynamic Threshold", f"[dim white]{thresh_val:.6f}[/dim white]")
    telemetry_table.add_row("Confidence", f"[{'bold red' if detector_res['confidence'] > 50 else 'green'}]{detector_res['confidence']:.1f}%[/]")
    telemetry_table.add_row("Flatness / Tonality", f"[white]{telemetry['spectral_flatness']:.4f}[/white]")

    layout["body"]["upper_body"]["telemetry_panel"].update(Panel(
        telemetry_table,
        title="[bold yellow]Neural & DSP Sensor Telemetry[/bold yellow]",
        border_style="yellow"
    ))

    # Lower Left: Covert Demodulation Stream
    demod_table = Table(show_header=False, expand=True)
    demod_table.add_column("Field", style="bold cyan", width=18)
    demod_table.add_column("Value")
    demod_table.add_row("Active Protocol", f"[bold green]{demod_summary['protocol']}[/bold green]")
    demod_table.add_row("Decoded Stream", f"[bold white on blue] {demod_summary['decoded_stream']} [/bold white on blue]")
    demod_table.add_row("Morse Buffer", f"[yellow]{demod_summary['morse_buffer'] or '<IDLE>'}[/yellow]")
    demod_table.add_row("Active Bitstream", f"[bright_magenta]{demod_summary['fsk_bits'] or '<NO_CARRIER>'}[/bright_magenta]")
    demod_table.add_row("Extracted Bytes", f"[white]{demod_summary['total_bytes_extracted']} bytes[/white]")

    layout["body"]["lower_body"]["demod_panel"].update(Panel(
        demod_table,
        title="[bold green]Real-Time Covert Demodulator & Protocol Decoder[/bold green]",
        border_style="green"
    ))

    # Lower Right: Recent Incident Audit Log
    inc_table = Table(show_header=True, expand=True, padding=(0, 1))
    inc_table.add_column("Time", style="dim", width=8)
    inc_table.add_column("Vector", style="bold red", width=12)
    inc_table.add_column("Freq", justify="right", width=9)
    inc_table.add_column("Conf", justify="right", width=6)

    for inc in incident_history[-4:]:
        t_str = inc.get("timestamp_utc", "")[-8:]
        v_str = inc.get("threat_vector", "ANOMALY")[:12]
        f_str = f"{inc.get('peak_frequency_khz', 0.0):.1f}k"
        c_str = f"{inc.get('confidence_score_pct', 0.0):.0f}%"
        inc_table.add_row(t_str, v_str, f_str, c_str)

    if not incident_history:
        inc_table.add_row("-", "NO INCIDENTS", "-", "-")

    layout["body"]["lower_body"]["incidents_panel"].update(Panel(
        inc_table,
        title="[bold red]Recent Threat Incidents[/bold red]",
        border_style="red"
    ))

    # Footer
    if not detector_res["is_anomaly"]:
        footer_msg = "[bold green]SCANNING PHYSICAL CARRIER... All acoustic and RF channels within calibrated neural baseline.[/bold green]"
    else:
        footer_msg = f"[bold white on red] ALARM: Covert burst active at {telemetry['peak_freq_hz']:.1f} Hz! Action: {threat_info['recommended_action']} [/bold white on red]"

    layout["footer"].update(Panel(footer_msg, border_style="red" if detector_res["is_anomaly"] else "green"))
    return layout

def run_monitor(mode="advanced", ticks=120, simulate_bursts=True, log_path="covert_channel_alerts.json", enable_buzzer=False):
    settings = load_settings()
    sys_cfg = settings.get("system", {})
    det_cfg = settings.get("detection", {})
    demod_cfg = settings.get("demodulation", {}).get("fsk", {})
    bands = get_vector_bands_hz(settings)

    fs = int(sys_cfg.get("sample_rate_hz", 44100))
    chunk_dur = float(sys_cfg.get("chunk_duration_sec", 0.25))
    num_bins = int(sys_cfg.get("fft_bins", 64))
    base_thresh = float(det_cfg.get("base_threshold", 0.018))
    z_factor = float(det_cfg.get("adaptive_z_factor", 2.8))

    # 1. Load trained neural model, optional DeepSVDD, and calibration metadata
    model = SpectrogramAutoencoder(input_dim=num_bins)
    model_path = os.path.join("models", "baseline_autoencoder.pth")
    svdd_path = os.path.join("models", "deep_svdd.pth")
    meta_path = os.path.join("models", "baseline_metadata.json")

    initial_mean = 0.004
    initial_std = 0.001
    svdd_mean, svdd_std = 0.01, 0.005
    fusion = None
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                base_thresh = float(meta.get("calibrated_base_threshold", base_thresh))
                initial_mean = float(meta.get("mean_baseline_loss", initial_mean))
                initial_std = float(meta.get("std_baseline_loss", initial_std))
                svdd_mean = float(meta.get("svdd_mean", svdd_mean))
                svdd_std = float(meta.get("svdd_std", svdd_std))
                if "bayesian_fusion" in meta:
                    fusion = BayesianEvidenceFusion.from_dict(meta["bayesian_fusion"])
        except Exception:
            pass

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    one_class_model = None
    if os.path.exists(svdd_path):
        try:
            one_class_model = DeepSVDD(input_dim=num_bins, rep_dim=8)
            one_class_model.load_state_dict(torch.load(svdd_path, weights_only=True))
            one_class_model.eval()
        except Exception:
            one_class_model = None

    detector = HybridEnsembleDetector(
        model,
        base_threshold=base_thresh,
        z_factor=z_factor,
        cfar_guard=int(det_cfg.get("cfar_guard_cells", 2)),
        cfar_train=int(det_cfg.get("cfar_training_cells", 8)),
        initial_mean=initial_mean,
        initial_std=initial_std,
        cusum_drift=float(det_cfg.get("cusum_drift_tolerance", 0.004)),
        cusum_threshold=float(det_cfg.get("cusum_threshold", 0.025)),
        cusum_freeze_thresh=float(det_cfg.get("cusum_freeze_threshold", 0.008)),
        one_class_model=one_class_model,
        one_class_stats=(svdd_mean, svdd_std),
        fusion=fusion,
        settings=settings,
    )
    demod_engine = CovertDemodulationEngine(fs=fs)
    noise_floor = AdaptiveNoiseFloor(
        num_bins=num_bins,
        alpha=float(det_cfg.get("baseline_alpha", 0.94)),
        max_step_delta=float(det_cfg.get("baseline_max_step_delta", 0.02)),
        cusum_freeze_thresh=float(det_cfg.get("cusum_freeze_threshold", 0.008)),
    )
    sig_gen = SyntheticSignalGenerator(fs=fs)

    waterfall = []
    incident_history = []

    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                incident_history = json.load(f)
        except Exception:
            pass

    fsk_mark = float(demod_cfg.get("mark_freq_hz", 19500))
    fsk_space = float(demod_cfg.get("space_freq_hz", 20500))
    u_lo, u_hi = bands["ULTRASONIC_ACOUSTIC"]
    f_lo, f_hi = bands["FAN_PWM_ACOUSTIC"]
    sim_bits = [0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1]  # 'S','E'
    bit_cursor = 0
    sim_time_sec = 0.0
    from collections import deque
    rolling_audio = deque(maxlen=3)  # 0.75s sliding audio context for modulation/classification

    if mode == "headless":
        print("[*] AetherHound Headless Mode started. Streaming JSON telemetry...")

    with Live(console=console, screen=(mode != "headless"), refresh_per_second=15) as live:
        iter_count = 0
        while True:
            iter_count += 1
            if ticks and iter_count > ticks:
                break

            chunk_start_sec = sim_time_sec
            sim_time_sec += chunk_dur
            chunk_end_sec = sim_time_sec

            # 1. Generate ambient audio chunk
            raw_audio = sig_gen.generate_ambient_room(duration_sec=chunk_dur)
            burst_mode = None

            # 2. Simulate realistic multi-bit covert burst
            if simulate_bursts and (iter_count % 18 in [0, 1, 2, 3]):
                from synth.waveforms import generate_fan_pwm_waveform, generate_ultrasonic_waveform

                burst_mode = ["ultrasonic_fsk", "fan_pwm", "ultrasonic_ook"][(iter_count // 18) % 3]
                chunk_bits = [sim_bits[(bit_cursor + b_i) % len(sim_bits)] for b_i in range(6)]
                bit_cursor += 6
                if burst_mode == "ultrasonic_fsk":
                    burst_w, _ = generate_ultrasonic_waveform(
                        chunk_bits, fs=fs, modulation="2fsk", baud=24.0, mark_hz=fsk_mark, space_hz=fsk_space, amplitude=0.90
                    )
                    raw_audio[: len(burst_w)] += burst_w[: len(raw_audio)]
                elif burst_mode == "fan_pwm":
                    fan_f = min(f_hi - 50.0, max(f_lo + 50.0, 680.0))
                    burst_w, _ = generate_fan_pwm_waveform(
                        bits=[0, 1, 0, 1], fs=fs, modulation="fsk", baud=16.0, base_freq_hz=420.0, shift_freq_hz=fan_f, inertia_tau_sec=0.05, amplitude=0.85
                    )
                    raw_audio[: len(burst_w)] += burst_w[: len(raw_audio)]
                else:
                    u_f = min(u_hi - 200.0, max(u_lo + 200.0, 20200.0))
                    burst_w, _ = generate_ultrasonic_waveform(
                        chunk_bits, fs=fs, modulation="ook", baud=24.0, carrier_hz=u_f, amplitude=0.90
                    )
                    raw_audio[: len(burst_w)] += burst_w[: len(raw_audio)]

            # 3. DSP Spectral & Modulation-Aware Evaluation
            bins = compute_spectrogram_bins(raw_audio, num_bins=num_bins)
            rolling_audio.append(raw_audio)
            ctx_audio = np.concatenate(list(rolling_audio)) if len(rolling_audio) > 1 else raw_audio
            detector_res = detector.evaluate_signal(raw_audio, fs=fs, domain="audio")
            telemetry = extract_spectral_features(raw_audio, fs=fs)
            ctx_features = (
                extract_comprehensive_features(ctx_audio, fs=fs, domain="audio", settings=settings)
                if len(ctx_audio) > len(raw_audio)
                else detector_res["features"]
            )
            # Merge instantaneous peak/SNR with contextual modulation features for accurate classification
            merged_features = dict(ctx_features)
            merged_features["peak_freq_hz"] = telemetry["peak_freq_hz"]
            merged_features["snr_db"] = telemetry["snr_db"]
            telemetry = merged_features
            noise_floor.update(
                bins,
                cusum_pos=detector_res["cusum"],
                is_anomaly=detector_res["is_anomaly"],
            )

            # 4. Real Demodulation (no synthetic placeholder characters)
            if detector_res["is_anomaly"] or burst_mode is not None:
                # Feed bit-rate sub-windows for FSK byte assembly when ultrasonic FSK active
                sub_len = max(256, int(fs / 24.0))
                for s_off in range(0, len(raw_audio) - sub_len + 1, sub_len):
                    demod_engine.feed(
                        raw_audio[s_off : s_off + sub_len],
                        energy_val=float(bins[min(2, len(bins) - 1)]),
                        peak_freq=telemetry["peak_freq_hz"],
                    )
            demod_summary = demod_engine.get_summary()

            # 5. Calibrated Feature-Based Threat Classification & Evidence Logging
            peak_khz = telemetry["peak_freq_hz"] / 1000.0
            threat_info = ThreatClassifier.classify(
                peak_freq_khz=peak_khz,
                snr_db=telemetry["snr_db"],
                loss=detector_res["loss"],
                threshold=detector_res["dynamic_threshold"],
                signal=raw_audio,
                fs=fs,
                domain="audio",
                features=telemetry,
                settings=settings,
            )

            if detector_res["is_anomaly"]:
                if enable_buzzer and (iter_count % 3 == 0):
                    threading.Thread(target=trigger_local_buzzer, daemon=True).start()

                conf_score = round(
                    threat_info["confidence_pct"] if threat_info["threat_vector"] != "UNKNOWN" else detector_res["confidence"],
                    1,
                )
                incident = {
                    "timestamp_epoch": time.time(),
                    "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                    "threat_vector": threat_info["threat_vector"],
                    "mitre_attck_id": threat_info["mitre_attck_id"],
                    "severity": threat_info["severity"],
                    "peak_frequency_khz": round(peak_khz, 2),
                    "reconstruction_loss_mse": round(detector_res["loss"], 6),
                    "dynamic_threshold": round(detector_res["dynamic_threshold"], 6),
                    "confidence_score_pct": conf_score,
                    "calibrated_probability": threat_info["calibrated_probability"],
                    "snr_db": telemetry["snr_db"],
                    "extracted_payload": demod_summary["decoded_stream"],
                    "triggered_detectors": detector_res["triggered_detectors"],
                    "detector_scores": detector_res["detector_scores"],
                    "feature_values": {
                        "peak_freq_hz": telemetry.get("peak_freq_hz", 0.0),
                        "bandwidth_3db_hz": telemetry.get("bandwidth_3db_hz", 0.0),
                        "spectral_flatness": telemetry.get("spectral_flatness", 1.0),
                        "harmonic_ratio": telemetry.get("harmonic_ratio", 0.0),
                        "duty_cycle": telemetry.get("duty_cycle", 0.0),
                        "periodicity": telemetry.get("periodicity", 0.0),
                        "fsk_score": telemetry.get("fsk_score", 0.0),
                        "ook_score": telemetry.get("ook_score", 0.0),
                        "modulation_est": telemetry.get("modulation_est", "NONE"),
                    },
                    "time_span_sec": {
                        "start_sec": round(chunk_start_sec, 3),
                        "end_sec": round(chunk_end_sec, 3),
                        "duration_sec": round(chunk_dur, 3),
                    },
                }
                log_incident(incident, log_path=log_path)
                incident_history.append(incident)

            # 6. Update Waterfall
            waterfall.append(generate_waterfall_row_rich(bins))
            if len(waterfall) > 30:
                waterfall.pop(0)

            # 7. Render UI
            if mode != "headless":
                ui = create_advanced_ui(waterfall, telemetry, detector_res, threat_info, demod_summary, incident_history)
                live.update(ui)
            else:
                out_record = {
                    "iteration": iter_count,
                    "anomaly": detector_res["is_anomaly"],
                    "anomaly_prob": detector_res["anomaly_prob"],
                    "loss": round(detector_res["loss"], 6),
                    "threshold": round(detector_res["dynamic_threshold"], 6),
                    "peak_hz": telemetry["peak_freq_hz"],
                    "threat": threat_info["threat_vector"],
                    "triggered_detectors": detector_res["triggered_detectors"],
                }
                print(json.dumps(out_record))

            time.sleep(0.08)

def main():
    parser = argparse.ArgumentParser(description="AetherHound Advanced v3.0 // SIGINT Covert Channel Monitor")
    parser.add_argument("--mode", choices=["advanced", "headless", "demod"], default="advanced", help="Runtime display mode")
    parser.add_argument("--ticks", type=int, default=100, help="Number of ticks to execute (0 for continuous)")
    parser.add_argument("--no-sim", action="store_true", help="Disable simulated adversary burst injection")
    parser.add_argument("--log-path", default="covert_channel_alerts.json", help="Path to write JSON alert logs")
    parser.add_argument("--buzzer", action="store_true", help="Trigger local hardware audio buzzer on anomaly detection")
    args = parser.parse_args()

    run_monitor(mode=args.mode, ticks=args.ticks, simulate_bursts=not args.no_sim, log_path=args.log_path, enable_buzzer=args.buzzer)

if __name__ == "__main__":
    main()
