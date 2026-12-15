"""Unit tests for the realistic AetherHound test-signal synthesizer (src/synth)."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from synth import (
    ALL_VECTORS,
    AmbientConfig,
    ChannelConfig,
    apply_channel_impairments,
    build_batch_dataset,
    crc16_ccitt,
    decode_frame,
    encode_frame,
    generate_ambient_room,
    mix_at_target_snr,
    save_generated_clip,
    synthesize_clip,
)
from synth.waveforms import generate_fan_pwm_waveform, generate_rf_iq_waveform, generate_ultrasonic_waveform


class TestSynthFraming(unittest.TestCase):
    def test_crc_and_framing_roundtrip(self):
        for fec in ("none", "hamming74", "rep3"):
            frame = encode_frame("TOP_SECRET_42", fec=fec)
            decoded = decode_frame(frame["bits"], fec=fec)
            self.assertTrue(decoded["ok"], f"Roundtrip failed for fec={fec}")
            self.assertEqual(decoded["payload_text"], "TOP_SECRET_42")
            self.assertEqual(decoded["crc_expected"], decoded["crc_computed"])

    def test_fec_corrects_single_bit_errors(self):
        for fec in ("hamming74", "rep3"):
            frame = encode_frame("KEY", fec=fec)
            corrupted = frame["bits"].copy()
            # Flip 1 bit inside the first FEC block after 32-bit preamble+sync
            corrupted[33] ^= 1
            corrupted[42] ^= 1
            decoded = decode_frame(corrupted, fec=fec)
            self.assertTrue(decoded["ok"], f"FEC {fec} failed to correct isolated bit errors")
            self.assertEqual(decoded["payload_text"], "KEY")
            self.assertGreaterEqual(decoded["fec_corrected_errors"], 2)

    def test_corrupted_crc_rejected(self):
        frame = encode_frame("SECRET", fec="none")
        corrupted = frame["bits"].copy()
        # Flip 2 bits in payload after preamble+sync+length (32+8=40)
        corrupted[41] ^= 1
        corrupted[45] ^= 1
        decoded = decode_frame(corrupted, fec="none")
        self.assertFalse(decoded["ok"])

    def test_inverted_polarity_bpsk_recovery(self):
        frame = encode_frame("INV_OK", fec="hamming74")
        inverted_bits = 1 - frame["bits"]
        decoded = decode_frame(inverted_bits, fec="hamming74", allow_inversion=True)
        self.assertTrue(decoded["ok"])
        self.assertTrue(decoded["inverted"])
        self.assertEqual(decoded["payload_text"], "INV_OK")


class TestSynthDeterminismAndSNR(unittest.TestCase):
    def test_determinism_by_seed(self):
        for vec in ("ultrasonic_fsk", "fan_morse", "rf_fm", "thermal", "hard_negative"):
            s1, m1 = synthesize_clip(vector=vec, snr_db=5.0, seed=1234, domain_randomize=True)
            s2, m2 = synthesize_clip(vector=vec, snr_db=5.0, seed=1234, domain_randomize=True)
            s3, _ = synthesize_clip(vector=vec, snr_db=5.0, seed=5678, domain_randomize=True)
            np.testing.assert_array_equal(s1, s2)
            self.assertEqual(m1["carrier_hz"], m2["carrier_hz"])
            self.assertFalse(np.array_equal(s1, s3))

    def test_snr_accuracy_within_half_db(self):
        rng = np.random.default_rng(77)
        fs = 44100
        t = np.arange(fs, dtype=np.float64) / fs
        sig = 0.5 * np.sin(2.0 * np.pi * 20000.0 * t)
        amb, _ = generate_ambient_room(1.0, fs=fs, rng=rng)
        mask = np.ones(fs, dtype=bool)

        for target_snr in (-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0):
            mixed, s_scaled, n_scaled, measured = mix_at_target_snr(
                sig, amb.astype(np.float64), snr_db=target_snr, active_mask=mask, rng=rng
            )
            independent_snr = 10.0 * np.log10(np.mean(s_scaled ** 2) / np.mean((mixed - s_scaled) ** 2))
            self.assertAlmostEqual(measured, target_snr, delta=0.5)
            self.assertAlmostEqual(independent_snr, target_snr, delta=0.5)

            _, sidecar = synthesize_clip(
                vector="ultrasonic_fsk",
                snr_db=target_snr,
                seed=99,
                payload="AB",
                channel_config=ChannelConfig(snr_db=target_snr, mic_rolloff_hz=None),
            )
            self.assertAlmostEqual(sidecar["snr_db"], target_snr, delta=0.5)


class TestSynthWaveformsAndImpairments(unittest.TestCase):
    def test_all_vectors_and_modulations(self):
        for vec in ALL_VECTORS:
            sig, meta = synthesize_clip(vector=vec, snr_db=10.0, seed=42, payload="TEST")
            self.assertGreater(len(sig), 0)
            self.assertEqual(meta["vector"], vec)
            self.assertIn("domain", meta)

    def test_phase_continuity_vs_discontinuity(self):
        bits = [1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
        w_cont, _ = generate_ultrasonic_waveform(
            bits, modulation="2fsk", phase_continuous=True, pulse_shaping="rc", rng=np.random.default_rng(1)
        )
        w_disc, _ = generate_ultrasonic_waveform(
            bits, modulation="2fsk", phase_continuous=False, pulse_shaping="none", rng=np.random.default_rng(1)
        )
        # Continuous-phase RC-shaped FSK has much lower out-of-band spectral splatter (10-17 kHz)
        freqs = np.fft.rfftfreq(len(w_cont), d=1.0 / 44100.0)
        oob_mask = (freqs >= 10000.0) & (freqs <= 17000.0)
        p_cont = np.abs(np.fft.rfft(w_cont * np.hanning(len(w_cont)))) ** 2
        p_disc = np.abs(np.fft.rfft(w_disc * np.hanning(len(w_disc)))) ** 2
        oob_ratio_cont = float(np.sum(p_cont[oob_mask]) / (np.sum(p_cont) + 1e-12))
        oob_ratio_disc = float(np.sum(p_disc[oob_mask]) / (np.sum(p_disc) + 1e-12))
        self.assertLess(oob_ratio_cont * 5.0, oob_ratio_disc)

    def test_fan_inertia_lag(self):
        w_fast, _ = generate_fan_pwm_waveform(bits=[0, 1, 0, 1], modulation="fsk", inertia_tau_sec=0.0, rng=np.random.default_rng(3))
        w_lag, _ = generate_fan_pwm_waveform(bits=[0, 1, 0, 1], modulation="fsk", inertia_tau_sec=0.35, rng=np.random.default_rng(3))
        self.assertEqual(len(w_fast), len(w_lag))
        self.assertFalse(np.allclose(w_fast, w_lag))

    def test_rf_iq_imbalance_and_dc_offset(self):
        iq, meta = generate_rf_iq_waveform(
            [1, 0, 1, 1, 0, 0],
            fs_rf=128000,
            modulation="fm",
            dc_offset=(0.08, -0.05),
            iq_gain_imbalance=0.1,
            iq_phase_imbalance_deg=6.0,
            rng=np.random.default_rng(5),
        )
        self.assertTrue(np.iscomplexobj(iq))
        self.assertAlmostEqual(float(np.mean(np.real(iq))), 0.08, delta=0.04)
        self.assertAlmostEqual(float(np.mean(np.imag(iq))), -0.05, delta=0.04)
        self.assertEqual(meta["vector"], "rf_memory_leakage")

    def test_channel_impairments_and_evasion(self):
        for ev in ("low_duty", "fhss", "spread", "slow_drift"):
            sig, meta = synthesize_clip(vector="ultrasonic_fsk", snr_db=5.0, seed=11, evasion=ev)
            self.assertEqual(meta["evasion"], ev)
            self.assertGreater(len(sig), 0)

        ch = ChannelConfig(
            snr_db=8.0,
            multipath_delays_ms=(2.0, 5.0),
            multipath_gains=(0.3, 0.15),
            clock_drift_ppm=120.0,
            mic_rolloff_hz=18000.0,
            adc_bits=12,
            clip_level=0.9,
            interferers=({"freq_hz": 19000.0, "amplitude": 0.1},),
        )
        sig, meta = synthesize_clip(vector="ultrasonic_bpsk", snr_db=8.0, seed=12, channel_config=ch)
        self.assertLessEqual(float(np.max(np.abs(sig))), 0.901)
        self.assertAlmostEqual(meta["snr_db"], 8.0, delta=0.5)


class TestSynthCLIAndBatch(unittest.TestCase):
    def test_cli_single_clip_and_batch(self):
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_out = os.path.join(tmpdir, "clip.wav")
            res = subprocess.run(
                [sys.executable, "-m", "synth", "--vector", "ultrasonic_fsk", "--snr", "5", "--seed", "42", "--out", wav_out],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(os.path.exists(wav_out))
            json_out = os.path.join(tmpdir, "clip.json")
            self.assertTrue(os.path.exists(json_out))
            with open(json_out, "r", encoding="utf-8") as f:
                sidecar = json.load(f)
            self.assertEqual(sidecar["vector"], "ultrasonic_fsk")
            self.assertEqual(sidecar["seed"], 42)
            self.assertAlmostEqual(sidecar["target_snr_db"], 5.0)
            with wave.open(wav_out, "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getframerate(), 44100)

            batch_dir = os.path.join(tmpdir, "batch")
            summary = build_batch_dataset(
                out_dir=batch_dir,
                seed=7,
                n_train_clean=4,
                n_val_clean=2,
                n_val_attack=4,
                n_val_hard_neg=2,
                n_test_clean=2,
                n_test_attack=4,
                n_test_hard_neg=2,
            )
            self.assertTrue(os.path.exists(summary["train"]["manifest_path"]))
            self.assertTrue(os.path.exists(summary["val"]["manifest_path"]))
            self.assertTrue(os.path.exists(summary["test"]["manifest_path"]))


if __name__ == "__main__":
    unittest.main()
