"""CLI entry point: `python -m synth ...`."""

from __future__ import annotations

import argparse
import json
import sys

from .channel import ChannelConfig
from .generator import ALL_VECTORS, build_batch_dataset, save_generated_clip, synthesize_clip


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m synth",
        description="AetherHound realistic covert-channel test-signal synthesizer (defensive test-only).",
    )
    parser.add_argument("--vector", choices=ALL_VECTORS, default="ultrasonic_fsk", help="Target signal vector")
    parser.add_argument("--snr", type=float, default=10.0, help="Target SNR in dB (-10 to +30)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--payload", type=str, default="KEY42", help="Payload text to frame")
    parser.add_argument("--fec", choices=["none", "hamming74", "rep3"], default="none", help="Optional FEC")
    parser.add_argument("--baud", type=float, default=None, help="Symbol baud rate")
    parser.add_argument("--carrier", type=float, default=None, help="Carrier frequency in Hz")
    parser.add_argument("--duration", type=float, default=None, help="Clip duration in seconds")
    parser.add_argument("--fs", type=int, default=44100, help="Sample rate in Hz")
    parser.add_argument("--discontinuous", action="store_true", help="Disable phase continuity at symbol edges")
    parser.add_argument("--pulse", choices=["none", "rc", "rrc"], default="rc", help="Pulse shaping filter")
    parser.add_argument(
        "--evasion",
        choices=["none", "low_duty", "fhss", "spread", "slow_drift"],
        default="none",
        help="Evasion test mode",
    )
    parser.add_argument(
        "--hard-negative-kind",
        choices=["pilot_19k", "switching_whine", "fan_ramp", "speech_slam"],
        default=None,
        help="Hard-negative interferer type when --vector hard_negative",
    )
    parser.add_argument("--domain-randomize", action="store_true", help="Randomize room & channel parameters")
    parser.add_argument("--out", type=str, default="clip.wav", help="Output file path (.wav or .npy)")
    parser.add_argument("--batch", action="store_true", help="Generate labeled train/val/test dataset")
    parser.add_argument("--out-dir", type=str, default="data/synth", help="Dataset output directory for --batch")
    parser.add_argument("--n-train", type=int, default=120, help="Clean train clips for --batch")
    parser.add_argument("--n-val", type=int, default=60, help="Attack val clips for --batch")
    parser.add_argument("--n-test", type=int, default=120, help="Attack test clips for --batch")

    args = parser.parse_args(argv)

    if args.batch:
        summary = build_batch_dataset(
            out_dir=args.out_dir,
            seed=args.seed,
            n_train_clean=args.n_train,
            n_val_clean=max(20, args.n_val // 2),
            n_val_attack=args.n_val,
            n_val_hard_neg=max(16, args.n_val // 2),
            n_test_clean=max(30, args.n_test // 2),
            n_test_attack=args.n_test,
            n_test_hard_neg=max(24, int(args.n_test * 0.4)),
        )
        print(json.dumps(summary, indent=2))
        return 0

    ch_cfg = ChannelConfig(snr_db=args.snr)
    if args.domain_randomize:
        ch_cfg = None

    sig, sidecar = synthesize_clip(
        vector=args.vector,
        snr_db=args.snr,
        seed=args.seed,
        payload=args.payload,
        fec=args.fec,
        duration_sec=args.duration,
        fs=args.fs,
        baud=args.baud,
        carrier_hz=args.carrier,
        phase_continuous=not args.discontinuous,
        pulse_shaping=args.pulse,
        evasion=args.evasion,
        hard_negative_kind=args.hard_negative_kind,
        channel_config=ch_cfg,
        domain_randomize=args.domain_randomize,
    )
    out_path, sidecar_path = save_generated_clip(sig, sidecar, args.out)
    print(f"[+] Synthesized {args.vector} -> {out_path} (sidecar: {sidecar_path}, snr={sidecar['snr_db']} dB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
