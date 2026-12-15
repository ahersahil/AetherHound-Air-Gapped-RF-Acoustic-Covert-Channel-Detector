import sys
import os
import unittest
import numpy as np
import torch

# Ensure src/ is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from model import (
    BayesianEvidenceFusion,
    DeepSVDD,
    HybridEnsembleDetector,
    SpectralPersistenceTracker,
    SpectrogramAutoencoder,
    TemporalConvAutoencoder,
    VariationalSpectrogramAE,
)
from dsp_pipeline import (
    AdaptiveNoiseFloor,
    SyntheticSignalGenerator,
    apply_bandpass,
    apply_highpass,
    apply_lowpass,
    compute_spectrogram_bins,
    detect_cyclostationary_periodicity,
    detect_fsk_tone_pair,
    detect_ook_envelope,
    extract_comprehensive_features,
    extract_spectral_features,
)
from config_loader import get_vector_bands_hz, load_settings
from covert_demodulator import CovertDemodulationEngine, FSKDemodulator, MorseDemodulator, demodulate_framed_signal
from synth import synthesize_clip
from synth.framing import encode_frame
from synth.waveforms import generate_fan_pwm_waveform, generate_ultrasonic_waveform
from threat_classifier import ATTACK_SIGNATURES, ThreatClassifier
from hardware_capture import UltrasonicAudioCapture, SDRCapture
from gnuradio_flowgraph import AetherHoundDSPFlowgraph
from dsp_fast import FastDSPEngine

class TestDSPPipeline(unittest.TestCase):
    def setUp(self):
        self.fs = 44100
        self.duration = 0.2
        self.samples = int(self.fs * self.duration)
        self.sig_gen = SyntheticSignalGenerator(fs=self.fs)

    def test_ambient_generation(self):
        audio = self.sig_gen.generate_ambient_room(self.duration)
        self.assertEqual(len(audio), self.samples)
        self.assertTrue(np.max(np.abs(audio)) > 0)

    def test_ultrasonic_burst_injection(self):
        audio = self.sig_gen.generate_ambient_room(self.duration)
        burst_audio = self.sig_gen.inject_ultrasonic_burst(audio, freq_hz=20000, amplitude=0.8)
        self.assertEqual(len(burst_audio), self.samples)
        
        # Verify spectral peak is around 20 kHz
        features = extract_spectral_features(burst_audio, fs=self.fs)
        self.assertAlmostEqual(features["peak_freq_hz"], 20000.0, delta=500.0)

    def test_fsk_injection(self):
        audio = self.sig_gen.generate_ambient_room(self.duration)
        fsk_audio = self.sig_gen.inject_fsk_burst(audio, mark_hz=19500, space_hz=20500, bit=1)
        features = extract_spectral_features(fsk_audio, fs=self.fs)
        self.assertAlmostEqual(features["peak_freq_hz"], 19500.0, delta=500.0)

    def test_bandpass_filtering(self):
        audio = self.sig_gen.generate_ambient_room(self.duration)
        filtered = apply_bandpass(audio, lowcut=18000, highcut=22000, fs=self.fs)
        self.assertEqual(len(filtered), len(audio))

    def test_spectrogram_bins_normalization(self):
        audio = self.sig_gen.generate_ambient_room(self.duration)
        bins = compute_spectrogram_bins(audio, num_bins=64)
        self.assertEqual(len(bins), 64)
        norm = np.linalg.norm(bins)
        self.assertAlmostEqual(norm, 1.0, places=3)

    def test_noise_floor_subtraction(self):
        noise = AdaptiveNoiseFloor(num_bins=64)
        bins1 = np.ones(64, dtype=np.float32) * 0.5
        noise.update(bins1)
        sub = noise.subtract_noise(bins1, oversubtraction=1.0)
        self.assertTrue(np.all(sub == 0.0))


class TestNeuralModels(unittest.TestCase):
    def test_spectrogram_autoencoder(self):
        model = SpectrogramAutoencoder(input_dim=64)
        x = torch.rand(4, 64)
        out = model(x)
        self.assertEqual(out.shape, (4, 64))
        score = model.anomaly_score(x)
        self.assertEqual(score.shape, (4,))

    def test_temporal_conv_autoencoder(self):
        model = TemporalConvAutoencoder(num_bins=64, window_len=8, latent_dim=16)
        x = torch.rand(2, 64, 8)
        out = model(x)
        self.assertEqual(out.shape, (2, 64, 8))

    def test_variational_autoencoder(self):
        model = VariationalSpectrogramAE(input_dim=64, latent_dim=8)
        x = torch.rand(3, 64)
        recon, mu, logvar = model(x)
        self.assertEqual(recon.shape, (3, 64))
        elbo = model.compute_elbo_anomaly(x)
        self.assertEqual(elbo.shape, (3,))

    def test_hybrid_ensemble_detector(self):
        model = SpectrogramAutoencoder(input_dim=64)
        detector = HybridEnsembleDetector(model, base_threshold=0.015)
        # Normal baseline evaluation
        bins = np.random.uniform(0.1, 0.3, 64).astype(np.float32)
        bins /= np.linalg.norm(bins)
        res = detector.evaluate_sample(bins)
        self.assertIn("loss", res)
        self.assertIn("is_anomaly", res)
        self.assertIn("confidence", res)


class TestCovertDemodulator(unittest.TestCase):
    def test_morse_demodulator(self):
        demod = MorseDemodulator()
        # Feed Morse 'S' (...)
        t = 1000.0
        # dot 1
        demod.process_sample(0.8, timestamp=t); t += 0.1
        demod.process_sample(0.1, timestamp=t); t += 0.1
        # dot 2
        demod.process_sample(0.8, timestamp=t); t += 0.1
        demod.process_sample(0.1, timestamp=t); t += 0.1
        # dot 3
        demod.process_sample(0.8, timestamp=t); t += 0.1
        demod.process_sample(0.1, timestamp=t); t += 0.5 # Pause to decode
        char = demod.process_sample(0.8, timestamp=t)
        self.assertEqual(char, "S")

    def test_fsk_demodulator(self):
        demod = FSKDemodulator(mark_freq=19500, space_freq=20500, fs=44100)
        # Generate Mark tone (bit 1)
        t = np.linspace(0, 0.05, int(44100 * 0.05), endpoint=False)
        tone_mark = np.sin(2 * np.pi * 19500 * t)
        bit, char = demod.demodulate_chunk(tone_mark)
        self.assertEqual(bit, 1)


class TestThreatClassifier(unittest.TestCase):
    def test_ultrasonic_classification(self):
        info = ThreatClassifier.classify(peak_freq_khz=20.2, snr_db=15.0, loss=0.035, threshold=0.015)
        self.assertEqual(info["threat_vector"], "ULTRASONIC_ACOUSTIC")
        self.assertEqual(info["mitre_attck_id"], "T1052.001")
        self.assertEqual(info["severity"], "CRITICAL")

    def test_fan_classification(self):
        info = ThreatClassifier.classify(peak_freq_khz=0.45, snr_db=12.0, loss=0.025, threshold=0.015)
        self.assertEqual(info["threat_vector"], "FAN_PWM_ACOUSTIC")
        self.assertEqual(info["severity"], "HIGH")

class TestHardwareAndGNUFlowgraph(unittest.TestCase):
    def test_audio_capture(self):
        mic = UltrasonicAudioCapture(chunk_size=512)
        chunk = mic.read_chunk()
        self.assertEqual(len(chunk), 512)
        mic.close()

    def test_sdr_capture(self):
        sdr = SDRCapture()
        samples = sdr.read_samples(num_samples=512)
        self.assertEqual(len(samples), 512)
        sdr.close()

    def test_gnuradio_flowgraph(self):
        fg = AetherHoundDSPFlowgraph(fft_size=512, num_bins=64)
        sig = np.sin(2 * np.pi * 20000 * np.linspace(0, 0.05, 512)).astype(np.float32)
        bins = fg.process_buffer(sig)
        self.assertEqual(len(bins), 64)
        self.assertAlmostEqual(np.linalg.norm(bins), 1.0, places=3)

class TestFastDSP(unittest.TestCase):
    def test_fast_dsp_engine(self):
        engine = FastDSPEngine()
        sig = np.random.uniform(-1, 1, 1024).astype(np.float32)
        w = engine.apply_hann(sig)
        self.assertEqual(len(w), 1024)
        spec = np.abs(np.fft.rfft(w)).astype(np.float32)
        bins = engine.aggregate_bins(spec, num_bins=64)
        self.assertEqual(len(bins), 64)
        norm = engine.normalize_l2(bins)
        self.assertAlmostEqual(np.linalg.norm(norm), 1.0, places=3)


class TestUpgradedDetectorsAndClassifier(unittest.TestCase):
    def test_modulation_aware_detectors_vs_pilot_tone(self):
        fs = 44100
        rng = np.random.default_rng(12)
        fsk_sig, _ = synthesize_clip("ultrasonic_fsk", snr_db=12.0, seed=12, payload="A1", fs=fs)
        ook_sig, _ = synthesize_clip("ultrasonic_ook", snr_db=12.0, seed=13, payload="A1", fs=fs)
        pilot_sig, _ = synthesize_clip(
            "hard_negative", seed=14, duration_sec=2.0, fs=fs, hard_negative_kind="pilot_19k"
        )

        fsk_on_fsk = detect_fsk_tone_pair(fsk_sig, fs=fs)
        fsk_on_pilot = detect_fsk_tone_pair(pilot_sig, fs=fs)
        self.assertGreater(fsk_on_fsk["fsk_score"], 0.35)
        self.assertLess(fsk_on_pilot["fsk_score"], 0.15)

        ook_on_ook = detect_ook_envelope(ook_sig, fs=fs)
        ook_on_pilot = detect_ook_envelope(pilot_sig, fs=fs)
        self.assertGreater(ook_on_ook["ook_score"], 0.35)
        self.assertLess(ook_on_pilot["ook_score"], 0.15)

        cyc_on_fsk = detect_cyclostationary_periodicity(fsk_sig, fs=fs)
        cyc_on_pilot = detect_cyclostationary_periodicity(pilot_sig, fs=fs)
        self.assertGreater(cyc_on_fsk["cyclo_score"], 0.25)
        self.assertLess(cyc_on_pilot["cyclo_score"], 0.20)

    def test_spectral_persistence_and_bayesian_fusion(self):
        tracker = SpectralPersistenceTracker(window_len=5, min_hits=2)
        r1 = tracker.update({"ultrasonic": True}, active_bins=[50])
        self.assertEqual(r1["persistent_bands"], [])
        r2 = tracker.update({"ultrasonic": True}, active_bins=[50])
        self.assertIn("ultrasonic", r2["persistent_bands"])
        self.assertGreater(r2["persistence_score"], 0.4)

        fusion = BayesianEvidenceFusion()
        p_clean, _ = fusion.predict_proba({"ae_z": 0.2, "cfar_ratio": 0.0, "fsk_score": 0.0})
        p_attack, _ = fusion.predict_proba(
            {"ae_z": 3.5, "cfar_ratio": 1.0, "cusum_ratio": 1.2, "fsk_score": 0.9, "persistence_score": 0.9, "band_snr_norm": 1.0}
        )
        self.assertLess(p_clean, 0.2)
        self.assertGreater(p_attack, 0.8)

    def test_deep_svdd_one_class_model(self):
        svdd = DeepSVDD(input_dim=64, rep_dim=8)
        x_norm = torch.rand(32, 64) * 0.1 + 0.1
        svdd.init_center(x_norm)
        scores = svdd.anomaly_score(x_norm)
        self.assertEqual(scores.shape, (32,))

    def test_poison_resistant_adaptivity_under_slow_ramp(self):
        floor = AdaptiveNoiseFloor(num_bins=64, alpha=0.94, max_step_delta=0.01, cusum_freeze_thresh=0.008)
        clean_bin = np.ones(64, dtype=np.float32) * 0.1
        floor.update(clean_bin, cusum_pos=0.0)
        initial_floor = floor.baseline_floor.copy()

        # Simulate rising CUSUM during slow attack ramp -> baseline must freeze
        poison_bin = np.ones(64, dtype=np.float32) * 0.8
        updated = floor.update(poison_bin, cusum_pos=0.012)
        self.assertFalse(updated)
        np.testing.assert_allclose(floor.baseline_floor, initial_floor)

        model = SpectrogramAutoencoder(input_dim=64)
        det = HybridEnsembleDetector(model, base_threshold=0.015, initial_mean=0.005, initial_std=0.001, cusum_freeze_thresh=0.008)
        # Force slow drift residuals -> CUSUM rises and freezes loss_history
        for step in range(1, 15):
            bins = np.zeros(64, dtype=np.float32)
            bins[58] = 0.2 + 0.05 * step
            bins /= np.linalg.norm(bins)
            det.evaluate_sample(bins)
        self.assertGreater(det.baseline_frozen_count, 0)

    def test_config_consistency_and_unknown_thermal_classification(self):
        cfg = load_settings()
        bands = get_vector_bands_hz(cfg)
        self.assertEqual(bands["FAN_PWM_ACOUSTIC"], (100.0, 1800.0))
        self.assertEqual(bands["ULTRASONIC_ACOUSTIC"], (18000.0, 22000.0))
        self.assertEqual(bands["THERMAL_CPU_FLUX"], (0.001, 0.05))
        self.assertEqual(ATTACK_SIGNATURES["FAN_PWM_ACOUSTIC"]["carrier_band_hz"], (100.0, 1800.0))
        self.assertEqual(ATTACK_SIGNATURES["THERMAL_CPU_FLUX"]["carrier_band_hz"], (0.001, 0.05))

        # Out-of-band 60 Hz hum must return UNKNOWN with low calibrated confidence, never ULTRASONIC
        unk = ThreatClassifier.classify(peak_freq_khz=0.06, snr_db=10.0, loss=0.03, threshold=0.015)
        self.assertEqual(unk["threat_vector"], "UNKNOWN")
        self.assertLess(unk["calibrated_probability"], 0.5)

        # Thermal trace classification
        th_sig, th_meta = synthesize_clip("thermal", snr_db=15.0, seed=55, payload="T1")
        th_feats = extract_comprehensive_features(th_sig, fs=th_meta["sample_rate_hz"], domain="thermal", settings=cfg)
        th_cls = ThreatClassifier.classify(features=th_feats, settings=cfg)
        self.assertEqual(th_cls["threat_vector"], "THERMAL_CPU_FLUX")

    def test_framed_end_to_end_demodulation(self):
        rng = np.random.default_rng(7)
        frame = encode_frame("OK", fec="hamming74")
        for mod in ("2fsk", "4fsk", "ook", "bpsk"):
            wave, meta = generate_ultrasonic_waveform(
                frame["bits"], modulation=mod, baud=40.0, carrier_hz=20000.0, rng=rng
            )
            res = demodulate_framed_signal(
                wave,
                fs=44100.0,
                modulation=mod,
                baud=meta["baud"],
                carrier_hz=meta["carrier_hz"],
                mark_hz=meta.get("mark_hz"),
                space_hz=meta.get("space_hz"),
                freqs_4=meta.get("freqs_hz"),
                fec="hamming74",
            )
            self.assertTrue(res["ok"], f"Framed demod failed for {mod}")
            self.assertEqual(res["payload_text"], "OK")


if __name__ == "__main__":
    unittest.main()
