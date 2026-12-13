import torch
import torch.nn as nn
import numpy as np
import os
import json
from model import SpectrogramAutoencoder, TemporalConvAutoencoder
from dsp_pipeline import compute_spectrogram_bins, SyntheticSignalGenerator

def generate_multi_component_baseline(num_samples=3000, num_bins=64, fs=44100):
    """
    Generates realistic ambient background dataset directly through the DSP ingestion pipeline:
    - Ambient room pink noise, HVAC rumble, and baseline cooling fan hum
    - Processed through Hanning windowing and FFT normalization
    """
    sig_gen = SyntheticSignalGenerator(fs=fs)
    data = []
    for _ in range(num_samples):
        # Generate realistic audio chunk with slight duration / noise jitter
        dur = np.random.uniform(0.12, 0.20)
        audio = sig_gen.generate_ambient_room(duration_sec=dur)
        bins = compute_spectrogram_bins(audio, num_bins=num_bins)
        data.append(bins)
        
    return torch.tensor(np.array(data), dtype=torch.float32)

def train_models():
    os.makedirs("models", exist_ok=True)
    print("==================================================================")
    print("      AETHERHOUND // NEURAL BASELINE SPECTRUM TRAINING PIPELINE    ")
    print("==================================================================")
    
    print("[*] Generating synthetic multi-component server room baseline dataset...")
    train_data = generate_multi_component_baseline(num_samples=3200, num_bins=64)
    print(f"[+] Dataset generated: {train_data.shape[0]} spectrogram slices")

    # 1. Train Standard MLP Autoencoder
    print("\n[*] Training Baseline MLP Spectrogram Autoencoder...")
    mlp_model = SpectrogramAutoencoder(input_dim=64)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(mlp_model.parameters(), lr=0.0035, weight_decay=1e-5)

    mlp_model.train()
    for epoch in range(50):
        optimizer.zero_grad()
        outputs = mlp_model(train_data)
        loss = criterion(outputs, train_data)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"    [MLP-AE] Epoch [{epoch+1}/50], MSE Loss: {loss.item():.6f}")

    mlp_path = os.path.join("models", "baseline_autoencoder.pth")
    torch.save(mlp_model.state_dict(), mlp_path)
    print(f"[+] MLP Autoencoder weights saved to '{mlp_path}'")

    # Evaluate baseline losses to compute statistical thresholds
    mlp_model.eval()
    with torch.no_grad():
        recon_eval = mlp_model(train_data)
        sample_losses = torch.mean((recon_eval - train_data) ** 2, dim=-1).numpy()
        mean_loss = float(np.mean(sample_losses))
        std_loss = float(np.std(sample_losses))
        base_threshold = float(mean_loss + 3.0 * std_loss)

    metadata = {
        "model_type": "SpectrogramAutoencoder",
        "input_dim": 64,
        "mean_baseline_loss": round(mean_loss, 6),
        "std_baseline_loss": round(std_loss, 6),
        "calibrated_base_threshold": round(base_threshold, 6),
        "trained_samples": train_data.shape[0],
        "training_epochs": 50
    }
    
    meta_path = os.path.join("models", "baseline_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[+] Baseline calibration metadata saved to '{meta_path}'")
    print(f"    - Baseline Mean Loss : {mean_loss:.6f}")
    print(f"    - Standard Deviation : {std_loss:.6f}")
    print(f"    - Base Anomaly Limit : {base_threshold:.6f}")
    print("\n[+] Training successfully completed!")

if __name__ == "__main__":
    train_models()
