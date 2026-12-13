import sys
import os
import unittest
import numpy as np
import torch

# Ensure src/ is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from model import SpectrogramAutoencoder, TemporalConvAutoencoder, VariationalSpectrogramAE, HybridEnsembleDetector
from dsp_pipeline import (
    apply_bandpass, apply_highpass, apply_lowpass, 
    compute_spectrogram_bins, extract_spectral_features, 
    AdaptiveNoiseFloor, SyntheticSignalGenerator
)
from covert_demodulator import MorseDemodulator, FSKDemodulator, CovertDemodulationEngine
from threat_classifier import ThreatClassifier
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

if __name__ == "__main__":
    unittest.main()
