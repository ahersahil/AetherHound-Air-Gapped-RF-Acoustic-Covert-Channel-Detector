import torch
import torch.nn as nn
import numpy as np

class SpectrogramAutoencoder(nn.Module):
    """
    Standard Linear Bottleneck Autoencoder for fast baseline reconstruction.
    Preserves exact architecture backwards-compatibility.
    """
    def __init__(self, input_dim=64):
        super(SpectrogramAutoencoder, self).__init__()
        self.input_dim = input_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8)
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def anomaly_score(self, x):
        with torch.no_grad():
            recon = self.forward(x)
            mse = torch.mean((recon - x) ** 2, dim=-1)
            return mse


class TemporalConvAutoencoder(nn.Module):
    """
    1D Convolutional Autoencoder capturing temporal spectrogram evolution.
    Input shape: (batch_size, num_bins, temporal_window_len)
    """
    def __init__(self, num_bins=64, window_len=8, latent_dim=16):
        super(TemporalConvAutoencoder, self).__init__()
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
            nn.Linear(16 * (window_len // 2), latent_dim)
        )
        
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 16 * (window_len // 2)),
            nn.LeakyReLU(0.2)
        )
        
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose1d(16, 32, kernel_size=2, stride=2),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, num_bins, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch_size = x.size(0)
        latent = self.encoder(x)
        dec_fc = self.decoder_fc(latent)
        reshaped = dec_fc.view(batch_size, 16, self.window_len // 2)
        recon = self.decoder_conv(reshaped)
        return recon


class VariationalSpectrogramAE(nn.Module):
    """
    Variational Autoencoder (VAE) for probabilistic anomaly detection.
    Computes both reconstruction fidelity and latent manifold KL divergence.
    """
    def __init__(self, input_dim=64, latent_dim=8):
        super(VariationalSpectrogramAE, self).__init__()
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
        """Returns reconstruction MSE + scaled KL divergence."""
        with torch.no_grad():
            recon, mu, logvar = self.forward(x)
            recon_loss = torch.mean((recon - x) ** 2, dim=-1)
            kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
            return recon_loss + 0.001 * kl_div


class HybridEnsembleDetector:
    """
    Military-grade hybrid anomaly detector combining:
    1. Deep Neural Autoencoder Reconstruction Error
    2. Statistical CFAR (Constant False Alarm Rate) Cell-Averaging
    3. CUSUM (Cumulative Sum) Temporal Drift Filter
    """
    def __init__(self, model, base_threshold=0.015, z_factor=2.5, cfar_guard=2, cfar_train=8, initial_mean=0.002, initial_std=0.0008):
        self.model = model
        self.base_threshold = base_threshold
        self.z_factor = z_factor
        self.cfar_guard = cfar_guard
        self.cfar_train = cfar_train
        
        # Seed loss history with nominal baseline to prevent threshold contamination
        self.loss_history = [initial_mean] * 10
        self.cusum_pos = 0.0
        self.cusum_drift = 0.004
        self.cusum_threshold = 0.025

    def update_cfar(self, bins):
        """Cell-averaging CFAR over frequency bins to find localized covert spikes.
        Ignores bins 0-10 (ambient mechanical/mains hum band)."""
        num_cells = len(bins)
        anomalies = []
        min_cell = max(10, self.cfar_train + self.cfar_guard)
        max_cell = num_cells - (self.cfar_train + self.cfar_guard)
        for i in range(min_cell, max_cell):
            left_window = bins[i - self.cfar_train - self.cfar_guard : i - self.cfar_guard]
            right_window = bins[i + self.cfar_guard + 1 : i + self.cfar_guard + 1 + self.cfar_train]
            noise_est = (np.mean(left_window) + np.mean(right_window)) / 2.0
            threshold = noise_est * 2.6
            if bins[i] > threshold and bins[i] > 0.28:
                anomalies.append(i)
        return anomalies

    def evaluate_sample(self, bins_array):
        """
        Evaluates a 1D normalized FFT bins array.
        Returns:
            dict with loss, dynamic_threshold, is_anomaly, confidence, cfar_spikes
        """
        tensor_in = torch.tensor(bins_array, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            recon = self.model(tensor_in)
            loss = float(torch.mean((recon - tensor_in) ** 2).item())

        mean_loss = float(np.mean(self.loss_history))
        std_loss = float(np.std(self.loss_history))
        dynamic_threshold = max(self.base_threshold, mean_loss + self.z_factor * std_loss)

        # CUSUM drift accumulation
        residual = loss - (mean_loss + self.cusum_drift)
        self.cusum_pos = max(0.0, self.cusum_pos + residual)

        # CFAR frequency spike inspection
        cfar_spikes = self.update_cfar(bins_array)

        # Multi-factor anomaly verdict
        is_neural_anomaly = loss > dynamic_threshold
        is_cusum_anomaly = self.cusum_pos > self.cusum_threshold
        is_cfar_anomaly = len(cfar_spikes) > 0

        # Anomaly is verified if neural loss breaches threshold OR joint CUSUM + CFAR spike
        is_anomaly = is_neural_anomaly or (is_cusum_anomaly and is_cfar_anomaly)

        # Update historical baseline only if sample was nominal (prevents attack poisoning)
        if not is_anomaly:
            self.loss_history.append(loss)
            if len(self.loss_history) > 40:
                self.loss_history.pop(0)

        # Weighted confidence score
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

        return {
            "loss": loss,
            "dynamic_threshold": dynamic_threshold,
            "is_anomaly": is_anomaly,
            "confidence": confidence,
            "cfar_spikes": cfar_spikes,
            "cusum": self.cusum_pos,
            "mean_loss": mean_loss,
            "std_loss": std_loss
        }
