"""Neural & Statistical Anomaly Detection Models, Persistence Tracking & Bayesian Evidence Fusion."""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize

try:
    from config_loader import get_vector_bands_hz, load_settings
    from dsp_pipeline import compute_spectrogram_bins, extract_comprehensive_features
except ImportError:
    from src.config_loader import get_vector_bands_hz, load_settings
    from src.dsp_pipeline import compute_spectrogram_bins, extract_comprehensive_features


class SpectrogramAutoencoder(nn.Module):
    """
    Standard Linear Bottleneck Autoencoder for fast baseline reconstruction.
    Preserves exact architecture backwards-compatibility.
    """

    def __init__(self, input_dim=64):
        super().__init__()
        self.input_dim = input_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def anomaly_score(self, x):
        with torch.no_grad():
            recon = self.forward(x)
            return torch.mean((recon - x) ** 2, dim=-1)


class TemporalConvAutoencoder(nn.Module):
    """
    1D Convolutional Autoencoder capturing temporal spectrogram evolution.
    Input shape: (batch_size, num_bins, temporal_window_len)
    """

    def __init__(self, num_bins=64, window_len=8, latent_dim=16):
        super().__init__()
        self.num_bins = num_bins
        self.window_len = window_len

        self.encoder = nn.Sequential(
            nn.Conv1d(num_bins, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(16 * (window_len // 2), latent_dim),
        )

        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 16 * (window_len // 2)),
            nn.LeakyReLU(0.2),
        )

        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose1d(16, 32, kernel_size=2, stride=2),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, num_bins, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        batch_size = x.size(0)
        latent = self.encoder(x)
        dec_fc = self.decoder_fc(latent)
        reshaped = dec_fc.view(batch_size, 16, self.window_len // 2)
        return self.decoder_conv(reshaped)


class VariationalSpectrogramAE(nn.Module):
    """
    Variational Autoencoder (VAE) for probabilistic anomaly detection.
    Computes both reconstruction fidelity and latent manifold KL divergence.
    """

    def __init__(self, input_dim=64, latent_dim=8):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        self.fc1 = nn.Linear(input_dim, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc_mu = nn.Linear(16, latent_dim)
        self.fc_logvar = nn.Linear(16, latent_dim)

        self.dec1 = nn.Linear(latent_dim, 16)
        self.dec2 = nn.Linear(16, 32)
        self.dec3 = nn.Linear(32, input_dim)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def encode(self, x):
        h = self.relu(self.fc1(x))
        h = self.relu(self.fc2(h))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.relu(self.dec1(z))
        h = self.relu(self.dec2(h))
        return self.sigmoid(self.dec3(h))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def compute_elbo_anomaly(self, x):
        with torch.no_grad():
            recon, mu, logvar = self.forward(x)
            recon_loss = torch.mean((recon - x) ** 2, dim=-1)
            kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
            return recon_loss + 0.001 * kl_div


class DeepSVDD(nn.Module):
    """
    One-Class Deep Support Vector Data Description (Ruff et al., 2018).
    Maps normal ambient spectra into a compact hypersphere around fixed center `c`
    without bias terms to prevent hypersphere collapse.
    """

    def __init__(self, input_dim: int = 64, rep_dim: int = 8):
        super().__init__()
        self.input_dim = input_dim
        self.rep_dim = rep_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32, bias=False),
            nn.LeakyReLU(0.1),
            nn.Linear(32, 16, bias=False),
            nn.LeakyReLU(0.1),
            nn.Linear(16, rep_dim, bias=False),
        )
        self.register_buffer("center", torch.zeros(rep_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def init_center(self, x: torch.Tensor, eps: float = 0.05) -> None:
        self.eval()
        with torch.no_grad():
            z = self.forward(x)
            c = torch.mean(z, dim=0)
            c[(torch.abs(c) < eps) & (c < 0)] = -eps
            c[(torch.abs(c) < eps) & (c >= 0)] = eps
            self.center.copy_(c)

    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            z = self.forward(x)
            return torch.sum((z - self.center) ** 2, dim=-1)


class SpectralPersistenceTracker:
    """
    Tracks multi-frame spectral persistence across frequency bands and bins so
    isolated ambient transients (door slam, keystroke) decay while sustained or
    recurring covert transmissions accumulate evidence.
    """

    def __init__(self, window_len: int = 6, min_hits: int = 2):
        self.window_len = max(2, int(window_len))
        self.min_hits = max(1, int(min_hits))
        self.history: deque[Dict[str, bool]] = deque(maxlen=self.window_len)
        self.bin_ema: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.history.clear()
        self.bin_ema = None

    def update(self, band_hits: Dict[str, bool], active_bins: Sequence[int] = (), num_bins: int = 64) -> Dict[str, Any]:
        self.history.append({k: bool(v) for k, v in band_hits.items()})

        if self.bin_ema is None or len(self.bin_ema) != num_bins:
            self.bin_ema = np.zeros(num_bins, dtype=np.float32)
        hit_vec = np.zeros(num_bins, dtype=np.float32)
        for b in active_bins:
            if 0 <= int(b) < num_bins:
                hit_vec[int(b)] = 1.0
        self.bin_ema = 0.65 * self.bin_ema + 0.35 * hit_vec

        band_counts: Dict[str, int] = {}
        for frame in self.history:
            for band, hit in frame.items():
                if hit:
                    band_counts[band] = band_counts.get(band, 0) + 1

        persistent_bands = [b for b, cnt in band_counts.items() if cnt >= self.min_hits]
        max_hits = max(band_counts.values()) if band_counts else 0
        # Also reward single-frame very strong persistence if window just started
        score = float(min(1.0, max_hits / float(max(2, self.min_hits + 1))))
        if float(np.max(self.bin_ema)) > 0.5:
            score = max(score, float(min(1.0, np.max(self.bin_ema))))

        return {
            "persistence_score": round(score, 4),
            "persistent_bands": persistent_bands,
            "max_hits": int(max_hits),
        }


class BayesianEvidenceFusion:
    """
    Log-likelihood / logistic Bayesian evidence fusion across neural, statistical,
    modulation-aware, and temporal persistence detectors.
    """

    FEATURE_NAMES = (
        "ae_z",
        "cfar_ratio",
        "cusum_ratio",
        "fsk_score",
        "ook_score",
        "cyclo_score",
        "persistence_score",
        "band_snr_norm",
    )

    def __init__(
        self,
        weights: Optional[Sequence[float]] = None,
        bias: float = -2.4,
        prob_threshold: float = 0.50,
    ):
        # Prior physical LLR weights; calibrated via fit() on validation data
        default_w = [0.65, 0.70, 0.55, 1.85, 1.45, 1.25, 1.10, 0.75]
        self.weights = np.array(weights if weights is not None else default_w, dtype=np.float64)
        self.bias = float(bias)
        self.prob_threshold = float(prob_threshold)

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clipped = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def evidence_vector(self, scores: Dict[str, float]) -> np.ndarray:
        return np.array([float(scores.get(name, 0.0)) for name in self.FEATURE_NAMES], dtype=np.float64)

    def predict_proba(self, scores: Dict[str, float]) -> Tuple[float, float]:
        x = self.evidence_vector(scores)
        llr = float(np.dot(self.weights, x) + self.bias)
        prob = float(self._sigmoid(np.array(llr)))
        return prob, llr

    def fit(self, X: np.ndarray, y: np.ndarray, l2_reg: float = 2.0) -> Dict[str, Any]:
        """MAP-calibrated logistic log-likelihood weights with prior toward physical detector weights."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if len(X_arr) < 10 or len(np.unique(y_arr)) < 2:
            return {"fitted": False}

        prior_w = self.weights.copy()

        def loss_fn(params: np.ndarray) -> float:
            w = params[:-1]
            b = params[-1]
            logits = X_arr @ w + b
            probs = self._sigmoid(logits)
            eps = 1e-9
            nll = -np.mean(y_arr * np.log(probs + eps) + (1.0 - y_arr) * np.log(1.0 - probs + eps))
            reg = 0.5 * l2_reg * float(np.sum((w - prior_w) ** 2)) / len(X_arr)
            return float(nll + reg)

        init_params = np.concatenate([self.weights, [self.bias]])
        bounds = [(0.15, 6.0)] * len(self.weights) + [(-8.0, 2.0)]
        res = minimize(loss_fn, init_params, method="L-BFGS-B", bounds=bounds)
        if res.success:
            self.weights = res.x[:-1].copy()
            self.bias = float(res.x[-1])
        return {"fitted": bool(res.success), "weights": self.weights.tolist(), "bias": self.bias}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_names": list(self.FEATURE_NAMES),
            "weights": [round(float(w), 5) for w in self.weights],
            "bias": round(float(self.bias), 5),
            "prob_threshold": round(float(self.prob_threshold), 4),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BayesianEvidenceFusion":
        return cls(
            weights=data.get("weights"),
            bias=float(data.get("bias", -2.4)),
            prob_threshold=float(data.get("prob_threshold", 0.50)),
        )


class HybridEnsembleDetector:
    """
    Hybrid Covert-Channel Anomaly Detector combining:
    1. Deep Neural Autoencoder (plus optional Deep SVDD one-class model)
    2. Band-Aware CA-CFAR Spectral Peak Detection
    3. Poison-Resistant CUSUM Temporal Drift Filter (freeze-on-rise + capped update)
    4. Modulation-Aware Detectors (FSK tone-pair, OOK envelope, cyclostationary periodicity)
    5. Multi-Frame Spectral Persistence + Bayesian Evidence Fusion
    """

    def __init__(
        self,
        model,
        base_threshold=0.018,
        z_factor=2.8,
        cfar_guard=2,
        cfar_train=8,
        initial_mean=0.004,
        initial_std=0.001,
        cusum_drift=0.004,
        cusum_threshold=0.025,
        cusum_freeze_thresh=0.008,
        one_class_model: Optional[DeepSVDD] = None,
        one_class_stats: Optional[Tuple[float, float]] = None,
        fusion: Optional[BayesianEvidenceFusion] = None,
        settings: Optional[Dict[str, Any]] = None,
    ):
        self.settings = settings if settings is not None else load_settings()
        det_cfg = self.settings.get("detection", {})

        self.model = model
        self.one_class_model = one_class_model
        self.one_class_mean = float(one_class_stats[0]) if one_class_stats else 0.01
        self.one_class_std = float(max(1e-5, one_class_stats[1])) if one_class_stats else 0.005

        self.base_threshold = float(base_threshold)
        self.z_factor = float(z_factor)
        self.cfar_guard = int(cfar_guard)
        self.cfar_train = int(cfar_train)
        self.cfar_factor = float(det_cfg.get("cfar_threshold_factor", 2.6))

        self.loss_history: List[float] = [float(initial_mean)] * 10
        self.initial_std = float(max(1e-5, initial_std))
        self.baseline_frozen_count = 0

        self.cusum_pos = 0.0
        self._prev_cusum = 0.0
        self.cusum_drift = float(cusum_drift)
        self.cusum_threshold = float(cusum_threshold)
        self.cusum_freeze_thresh = float(cusum_freeze_thresh)

        self.persistence = SpectralPersistenceTracker(
            window_len=int(det_cfg.get("persistence_window", 6)),
            min_hits=int(det_cfg.get("persistence_min_hits", 2)),
        )
        self.fusion = fusion if fusion is not None else BayesianEvidenceFusion(
            prob_threshold=float(det_cfg.get("fusion_prob_threshold", 0.50))
        )

    def reset_state(self) -> None:
        mean0 = float(np.mean(self.loss_history)) if self.loss_history else 0.004
        self.loss_history = [mean0] * 10
        self.cusum_pos = 0.0
        self._prev_cusum = 0.0
        self.baseline_frozen_count = 0
        self.persistence.reset()

    def update_cfar(self, bins, min_cell: int = 10, min_abs_floor: float = 0.28):
        """Cell-averaging CFAR over 1D frequency bins (preserves legacy signature)."""
        num_cells = len(bins)
        anomalies = []
        start_cell = max(min_cell, self.cfar_train + self.cfar_guard)
        max_cell = num_cells - (self.cfar_train + self.cfar_guard)
        for i in range(start_cell, max_cell):
            left_window = bins[i - self.cfar_train - self.cfar_guard : i - self.cfar_guard]
            right_window = bins[i + self.cfar_guard + 1 : i + self.cfar_guard + 1 + self.cfar_train]
            noise_est = (np.mean(left_window) + np.mean(right_window)) / 2.0
            threshold = noise_est * self.cfar_factor
            if bins[i] > threshold and bins[i] > min_abs_floor:
                anomalies.append(i)
        return anomalies

    def band_aware_cfar(
        self,
        signal: np.ndarray,
        fs: float = 44100.0,
        domain: str = "audio",
    ) -> Dict[str, Any]:
        """
        High-resolution band-aware CA-CFAR scanning fan (100-1800 Hz), ultrasonic (18-22 kHz),
        RF baseband, or thermal bands without blinding low-frequency bins.
        """
        bands = get_vector_bands_hz(self.settings)
        n = len(signal)
        if n < 32:
            return {"cfar_spikes": [], "cfar_ratio": 0.0, "band_hits": {}}

        w = np.hanning(n)
        if domain == "rf_iq" or np.iscomplexobj(signal):
            centered = signal - np.mean(signal)
            spec = np.abs(np.fft.fftshift(np.fft.fft(centered * w)))
            freqs = np.abs(np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs)))
            n_bins = 128
        else:
            sig = np.asarray(signal, dtype=np.float64)
            if domain == "thermal" or fs <= 10.0:
                sig = sig - np.mean(sig)
            spec = np.abs(np.fft.rfft(sig * w))
            freqs = np.fft.rfftfreq(n, d=1.0 / fs)
            n_bins = 256 if len(spec) >= 256 else max(16, len(spec))

        step = max(1, len(spec) // n_bins)
        hi_bins = np.array([float(np.mean(spec[i * step : (i + 1) * step])) for i in range(n_bins)], dtype=np.float64)
        bin_freqs = np.array([float(np.mean(freqs[i * step : (i + 1) * step])) for i in range(n_bins)], dtype=np.float64)
        hi_norm = hi_bins / (np.linalg.norm(hi_bins) + 1e-12)

        guard = max(1, min(3, n_bins // 32))
        train = max(3, min(10, n_bins // 16))
        spikes: List[int] = []
        max_ratio = 0.0
        band_hits = {"ultrasonic": False, "fan_modulation": False, "rf_memory_leakage": False, "thermal": False}

        u_lo, u_hi = bands["ULTRASONIC_ACOUSTIC"]
        f_lo, f_hi = bands["FAN_PWM_ACOUSTIC"]
        th_lo, th_hi = bands["THERMAL_CPU_FLUX"]

        for i in range(guard + train, n_bins - guard - train):
            f_hz = float(bin_freqs[i])
            if domain == "audio" and f_hz < f_lo:
                continue  # Ignore DC / 50-60 Hz mains hum
            left = hi_norm[i - train - guard : i - guard]
            right = hi_norm[i + guard + 1 : i + guard + 1 + train]
            noise_est = max(1e-6, 0.5 * (float(np.mean(left)) + float(np.mean(right))))
            ratio = float(hi_norm[i] / noise_est)
            if ratio > max_ratio:
                max_ratio = ratio
            if ratio > self.cfar_factor and hi_norm[i] > 0.06:
                spikes.append(i)
                if domain == "audio":
                    if u_lo <= f_hz <= u_hi:
                        band_hits["ultrasonic"] = True
                    elif f_lo <= f_hz <= f_hi:
                        band_hits["fan_modulation"] = True
                elif domain == "rf_iq":
                    band_hits["rf_memory_leakage"] = True
                elif domain == "thermal" and th_lo <= f_hz <= th_hi:
                    band_hits["thermal"] = True

        return {
            "cfar_spikes": spikes,
            "cfar_ratio": round(float(np.clip((max_ratio - 1.0) / 5.0, 0.0, 2.0)), 4),
            "raw_max_ratio": round(max_ratio, 3),
            "band_hits": band_hits,
        }

    def _update_baseline_guarded(self, loss: float, is_anomaly: bool) -> bool:
        """
        Freezes baseline loss history updates when CUSUM is rising or elevated,
        and caps per-step admission delta to resist slow-ramp baseline poisoning.
        """
        cusum_rising = (self.cusum_pos > self._prev_cusum + 1e-4) and (
            self.cusum_pos > 0.25 * self.cusum_freeze_thresh
        )
        if is_anomaly or self.cusum_pos > self.cusum_freeze_thresh or cusum_rising:
            self.baseline_frozen_count += 1
            return False

        mean_loss = float(np.mean(self.loss_history))
        std_loss = float(max(self.initial_std, np.std(self.loss_history)))
        max_delta = 0.35 * std_loss
        capped_loss = float(np.clip(loss, mean_loss - max_delta, mean_loss + max_delta))
        self.loss_history.append(capped_loss)
        if len(self.loss_history) > 40:
            self.loss_history.pop(0)
        return True

    def evaluate_sample(self, bins_array):
        """
        Evaluates a 1D normalized 64-bin FFT array (backwards-compatible entry point).
        """
        bins_np = np.asarray(bins_array, dtype=np.float32)
        tensor_in = torch.tensor(bins_np, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            recon = self.model(tensor_in)
            loss = float(torch.mean((recon - tensor_in) ** 2).item())

        mean_loss = float(np.mean(self.loss_history))
        std_loss = float(max(self.initial_std * 0.5, np.std(self.loss_history)))
        dynamic_threshold = max(self.base_threshold, mean_loss + self.z_factor * std_loss)

        self._prev_cusum = self.cusum_pos
        residual = loss - (mean_loss + self.cusum_drift)
        self.cusum_pos = max(0.0, self.cusum_pos + residual)

        cfar_spikes = self.update_cfar(bins_np)

        is_neural_anomaly = loss > dynamic_threshold
        is_cusum_anomaly = self.cusum_pos > self.cusum_threshold
        is_cfar_anomaly = len(cfar_spikes) > 0
        is_anomaly = bool(is_neural_anomaly or (is_cusum_anomaly and is_cfar_anomaly))

        self._update_baseline_guarded(loss, is_anomaly=is_anomaly)

        confidence = 0.0
        if is_anomaly:
            score = 0.0
            if is_neural_anomaly:
                score += 55.0 + min(35.0, ((loss - dynamic_threshold) / (dynamic_threshold + 1e-6)) * 60.0)
            if is_cusum_anomaly:
                score += 20.0
            if is_cfar_anomaly:
                score += 25.0
            confidence = min(99.9, max(50.0, score))

        triggered = []
        if is_neural_anomaly:
            triggered.append("neural_ae")
        if is_cusum_anomaly:
            triggered.append("cusum")
        if is_cfar_anomaly:
            triggered.append("cfar")

        return {
            "loss": loss,
            "dynamic_threshold": dynamic_threshold,
            "is_anomaly": is_anomaly,
            "confidence": confidence,
            "cfar_spikes": cfar_spikes,
            "cusum": self.cusum_pos,
            "mean_loss": mean_loss,
            "std_loss": std_loss,
            "triggered_detectors": triggered,
        }

    def evaluate_signal(
        self,
        signal: np.ndarray,
        fs: float = 44100.0,
        domain: str = "audio",
        ablation_mode: str = "full",
        features: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Full multi-detector evaluation on raw acoustic/RF/thermal samples:
        AE + One-Class Deep SVDD + Band-Aware CA-CFAR + CUSUM + Modulation-Aware +
        Multi-Frame Persistence + Bayesian Evidence Fusion.
        """
        bins = compute_spectrogram_bins(signal, num_bins=64)
        tensor_in = torch.tensor(bins, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            recon = self.model(tensor_in)
            ae_loss = float(torch.mean((recon - tensor_in) ** 2).item())

        svdd_score = 0.0
        svdd_z = 0.0
        if self.one_class_model is not None:
            svdd_score = float(self.one_class_model.anomaly_score(tensor_in).item())
            svdd_z = float(max(0.0, (svdd_score - self.one_class_mean) / (self.one_class_std + 1e-6)))

        mean_loss = float(np.mean(self.loss_history))
        std_loss = float(max(self.initial_std * 0.5, np.std(self.loss_history)))
        dynamic_threshold = max(self.base_threshold, mean_loss + self.z_factor * std_loss)
        ae_z = float(max(0.0, (ae_loss - mean_loss) / (std_loss + 1e-6)))

        # CUSUM update with clean bleed-down when sample is nominal (prevents tail false-alarms after burst ends)
        self._prev_cusum = self.cusum_pos
        residual = ae_loss - (mean_loss + self.cusum_drift)
        if residual < 0 and ae_loss <= dynamic_threshold:
            self.cusum_pos = max(0.0, 0.5 * self.cusum_pos + residual)
        else:
            self.cusum_pos = max(0.0, self.cusum_pos + residual)
        cusum_ratio = float(min(3.0, self.cusum_pos / max(1e-6, self.cusum_threshold)))

        cfar_res = self.band_aware_cfar(signal, fs=fs, domain=domain)
        feats = features if features is not None else extract_comprehensive_features(signal, fs=fs, domain=domain, settings=self.settings)

        # Modulation & SNR evidence
        fsk_score = float(max(feats.get("fsk_score", 0.0), feats.get("fan_fsk_score", 0.0)))
        ook_score = float(feats.get("ook_score", 0.0))
        cyclo_score = float(feats.get("cyclo_score", 0.0))
        band_snr_norm = float(
            min(
                2.0,
                max(
                    feats.get("ultrasonic_peak_snr_db", 0.0),
                    feats.get("fan_peak_snr_db", 0.0),
                    feats.get("thermal_peak_snr_db", 0.0),
                    feats.get("snr_db", 0.0) if domain == "rf_iq" else 0.0,
                )
                / 20.0,
            )
        )

        # Band hits for persistence tracking
        band_hits = dict(cfar_res["band_hits"])
        if feats.get("fsk_score", 0.0) > 0.25 or feats.get("ook_score", 0.0) > 0.25:
            band_hits["ultrasonic"] = True
        if feats.get("fan_fsk_score", 0.0) > 0.25 or (
            feats.get("fan_peak_snr_db", 0.0) > 10.0 and feats.get("harmonic_ratio", 0.0) > 0.15 and feats.get("cyclo_score", 0.0) > 0.2
        ):
            band_hits["fan_modulation"] = True
        if domain == "thermal" and feats.get("thermal_peak_snr_db", 0.0) > 8.0:
            band_hits["thermal"] = True
        if domain == "rf_iq" and feats.get("snr_db", 0.0) > 7.0:
            band_hits["rf_memory_leakage"] = True

        pers = self.persistence.update(band_hits, active_bins=cfar_res["cfar_spikes"], num_bins=256)

        evidence_scores = {
            "ae_z": round(min(5.0, ae_z), 4) if domain == "audio" else 0.0,
            "cfar_ratio": float(cfar_res["cfar_ratio"]),
            "cusum_ratio": round(cusum_ratio, 4) if domain == "audio" else 0.0,
            "fsk_score": round(fsk_score, 4),
            "ook_score": round(ook_score, 4),
            "cyclo_score": round(cyclo_score, 4),
            "persistence_score": float(pers["persistence_score"]),
            "band_snr_norm": round(band_snr_norm, 4),
        }

        fusion_prob, llr = self.fusion.predict_proba(evidence_scores)

        # Evaluate individual detectors & ablation modes
        flags = {
            "neural_ae": bool(ae_loss > dynamic_threshold) if domain == "audio" else False,
            "one_class_svdd": bool(svdd_z > self.z_factor) if (self.one_class_model is not None and domain == "audio") else False,
            "cfar": bool(len(cfar_res["cfar_spikes"]) > 0),
            "cusum": bool(self.cusum_pos > self.cusum_threshold) if domain == "audio" else False,
            "fsk_tone_pair": bool(fsk_score >= 0.22),
            "ook_envelope": bool(ook_score >= 0.25),
            "cyclostationary": bool(cyclo_score >= 0.25),
            "persistence": bool(len(pers["persistent_bands"]) > 0),
        }
        triggered = [name for name, active in flags.items() if active]

        if ablation_mode == "ae_only":
            score = float(1.0 / (1.0 + np.exp(-(ae_z - self.z_factor))))
            is_anomaly = flags["neural_ae"]
        elif ablation_mode == "cfar_only":
            score = float(min(1.0, cfar_res["cfar_ratio"]))
            is_anomaly = flags["cfar"]
        elif ablation_mode == "cusum_only":
            score = float(min(1.0, cusum_ratio / 1.5))
            is_anomaly = flags["cusum"]
        elif ablation_mode == "one_class_only":
            score = float(1.0 / (1.0 + np.exp(-(svdd_z - self.z_factor))))
            is_anomaly = flags["one_class_svdd"]
        else:
            score = fusion_prob
            is_anomaly = bool(fusion_prob >= self.fusion.prob_threshold)

        if domain == "audio":
            self._update_baseline_guarded(ae_loss, is_anomaly=is_anomaly)

        return {
            "loss": ae_loss,
            "svdd_score": svdd_score,
            "svdd_z": svdd_z,
            "dynamic_threshold": dynamic_threshold,
            "is_anomaly": is_anomaly,
            "anomaly_prob": round(score, 4),
            "llr": round(llr, 4),
            "confidence": round(score * 100.0, 1),
            "cfar_spikes": cfar_res["cfar_spikes"],
            "cusum": self.cusum_pos,
            "mean_loss": mean_loss,
            "std_loss": std_loss,
            "triggered_detectors": triggered,
            "detector_scores": evidence_scores,
            "persistence": pers,
            "features": feats,
        }
