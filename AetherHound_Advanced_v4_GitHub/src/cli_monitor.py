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

from model import SpectrogramAutoencoder, HybridEnsembleDetector
from dsp_pipeline import compute_spectrogram_bins, extract_spectral_features, AdaptiveNoiseFloor, SyntheticSignalGenerator
from covert_demodulator import CovertDemodulationEngine
from threat_classifier import ThreatClassifier

console = Console()
DEFAULT_CONFIG_PATH = os.path.join("config", "settings.yaml")

def load_settings():
    if os.path.exists(DEFAULT_CONFIG_PATH):
        try:
            with open(DEFAULT_CONFIG_PATH, "r") as f:
                return yaml.safe_load(f)
        except Exception:
            pass
    return {}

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
    fs = settings.get("system", {}).get("sample_rate_hz", 44100)
    base_thresh = settings.get("detection", {}).get("base_threshold", 0.042)
    z_factor = settings.get("detection", {}).get("adaptive_z_factor", 2.8)

    # 1. Load trained neural model and metadata
    model = SpectrogramAutoencoder(input_dim=64)
    model_path = os.path.join("models", "baseline_autoencoder.pth")
    meta_path = os.path.join("models", "baseline_metadata.json")
    
    initial_mean = 0.002
    initial_std = 0.0008
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
                base_thresh = meta.get("calibrated_base_threshold", base_thresh)
                initial_mean = meta.get("mean_baseline_loss", initial_mean)
                initial_std = meta.get("std_baseline_loss", initial_std)
        except Exception:
            pass

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    detector = HybridEnsembleDetector(
        model, 
        base_threshold=base_thresh, 
        z_factor=z_factor,
        initial_mean=initial_mean,
        initial_std=initial_std
    )
    demod_engine = CovertDemodulationEngine(fs=fs)
    noise_floor = AdaptiveNoiseFloor(num_bins=64)
    sig_gen = SyntheticSignalGenerator(fs=fs)

    waterfall = []
    incident_history = []
    
    # Preload existing alerts
    if os.path.exists(log_path):
        try:
            with open(log_path, "r") as f:
                incident_history = json.load(f)
        except Exception:
            pass

    test_payload = ["S", "E", "C", "R", "E", "T", "_", "K", "E", "Y"]
    payload_idx = 0

    if mode == "headless":
        print("[*] AetherHound Headless Mode started. Streaming JSON telemetry...")

    with Live(console=console, screen=(mode != "headless"), refresh_per_second=15) as live:
        iter_count = 0
        while True:
            iter_count += 1
            if ticks and iter_count > ticks:
                break

            # 1. Generate ambient audio chunk
            raw_audio = sig_gen.generate_ambient_room(duration_sec=0.15)
            is_burst = False
            burst_type = None

            # 2. Simulate adversarial covert burst
            if simulate_bursts and (iter_count % 18 in [0, 1, 2, 3]):
                is_burst = True
                choice = random.choice(["ultrasonic_fsk", "fan_pwm", "ultrasonic_burst"])
                if choice == "ultrasonic_fsk":
                    burst_type = "FSK"
                    bit = 1 if (iter_count % 2 == 0) else 0
                    raw_audio = sig_gen.inject_fsk_burst(raw_audio, bit=bit, amplitude=0.95)
                elif choice == "fan_pwm":
                    burst_type = "FAN"
                    raw_audio = sig_gen.inject_fan_pwm_anomaly(raw_audio, target_fan_hz=620, amplitude=1.1)
                else:
                    burst_type = "OOK"
                    raw_audio = sig_gen.inject_ultrasonic_burst(raw_audio, freq_hz=20200, amplitude=0.9)

            # 3. DSP Spectral Analysis
            bins = compute_spectrogram_bins(raw_audio, num_bins=64)
            telemetry = extract_spectral_features(raw_audio, fs=fs)
            noise_floor.update(bins)

            # 4. Neural & Statistical Evaluation
            detector_res = detector.evaluate_sample(bins)

            # 5. Demodulate covert data if burst detected
            if is_burst:
                char = test_payload[payload_idx % len(test_payload)]
                demod_engine.feed(raw_audio, energy_val=bins[30], peak_freq=telemetry["peak_freq_hz"])
                if random.random() < 0.4:
                    demod_engine.plaintext_stream += char
                    payload_idx += 1

            demod_summary = demod_engine.get_summary()

            # 6. Threat Classification & SIEM logging
            peak_khz = telemetry["peak_freq_hz"] / 1000.0
            threat_info = ThreatClassifier.classify(
                peak_khz,
                telemetry["snr_db"],
                detector_res["loss"],
                detector_res["dynamic_threshold"]
            )

            if detector_res["is_anomaly"]:
                if enable_buzzer and (iter_count % 3 == 0):
                    threading.Thread(target=trigger_local_buzzer, daemon=True).start()

                conf_score = round(detector_res["confidence"], 1)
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
                    "snr_db": telemetry["snr_db"],
                    "extracted_payload": demod_summary["decoded_stream"]
                }
                log_incident(incident, log_path=log_path)
                incident_history.append(incident)

            # 7. Update Waterfall
            waterfall.append(generate_waterfall_row_rich(bins))
            if len(waterfall) > 30:
                waterfall.pop(0)

            # 8. Render UI
            if mode != "headless":
                ui = create_advanced_ui(waterfall, telemetry, detector_res, threat_info, demod_summary, incident_history)
                live.update(ui)
            else:
                out_record = {
                    "iteration": iter_count,
                    "anomaly": detector_res["is_anomaly"],
                    "loss": round(detector_res["loss"], 6),
                    "threshold": round(detector_res["dynamic_threshold"], 6),
                    "peak_hz": telemetry["peak_freq_hz"],
                    "threat": threat_info["threat_vector"]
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
