import numpy as np
from scipy.signal import butter, sosfilt

def apply_bandpass(signal, lowcut=18000, highcut=22000, fs=44100, order=5):
    """Butterworth bandpass filter using Second-Order Sections (SOS) for numerical stability."""
    nyq = 0.5 * fs
    low = max(0.001, lowcut / nyq)
    high = min(0.999, highcut / nyq)
    if low >= high:
        return signal
    sos = butter(order, [low, high], btype='bandpass', output='sos')
    return sosfilt(sos, signal)

def apply_highpass(signal, cutoff=15000, fs=44100, order=4):
    """Highpass filter to isolate ultrasonic bands."""
    nyq = 0.5 * fs
    cut = min(0.999, cutoff / nyq)
    sos = butter(order, cut, btype='highpass', output='sos')
    return sosfilt(sos, signal)

def apply_lowpass(signal, cutoff=2000, fs=44100, order=4):
    """Lowpass filter for mechanical/fan acoustic monitoring."""
    nyq = 0.5 * fs
    cut = min(0.999, cutoff / nyq)
    sos = butter(order, cut, btype='lowpass', output='sos')
    return sosfilt(sos, signal)

def compute_spectrogram_bins(signal_chunk, num_bins=64, window_type='hann'):
    """Converts raw audio/RF buffer into normalized FFT energy bins."""
    n = len(signal_chunk)
    if n == 0:
        return np.zeros(num_bins, dtype=np.float32)
        
    if window_type == 'hamming':
        w = np.hamming(n)
    elif window_type == 'blackman':
        w = np.blackman(n)
    else:
        w = np.hanning(n)

    spectrum = np.abs(np.fft.rfft(signal_chunk * w))
    step = max(1, len(spectrum) // num_bins)
    bins = [np.mean(spectrum[i * step:(i + 1) * step]) for i in range(num_bins)]
    arr = np.array(bins, dtype=np.float32)
    norm = np.linalg.norm(arr) + 1e-9
    return arr / norm

def extract_spectral_features(signal_chunk, fs=44100):
    """
    Extracts deep physical SIGINT telemetry features:
    - peak_freq_hz
    - snr_db
    - spectral_centroid
    - spectral_rolloff
    - spectral_flatness
    - energy
    """
    n = len(signal_chunk)
    if n < 32:
        return {
            "peak_freq_hz": 0.0,
            "snr_db": 0.0,
            "spectral_centroid": 0.0,
            "spectral_rolloff": 0.0,
            "spectral_flatness": 1.0,
            "energy": 0.0
        }

    w = np.hanning(n)
    rfft = np.abs(np.fft.rfft(signal_chunk * w))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    power = rfft ** 2

    # Peak Carrier Frequency
    peak_idx = np.argmax(power)
    peak_freq = float(freqs[peak_idx])

    # Total and band energy
    total_power = np.sum(power) + 1e-12
    norm_power = power / total_power

    # Spectral Centroid (Center of Mass of spectrum)
    centroid = float(np.sum(freqs * norm_power))

    # Spectral Rolloff (85% energy concentration)
    cum_power = np.cumsum(norm_power)
    rolloff_idx = np.searchsorted(cum_power, 0.85)
    rolloff = float(freqs[min(rolloff_idx, len(freqs) - 1)])

    # Spectral Flatness (Wiener entropy: ratio of geometric to arithmetic mean)
    # Measures tonality: pure tone -> 0.0, white noise -> 1.0
    safe_power = power + 1e-12
    geom_mean = np.exp(np.mean(np.log(safe_power)))
    arith_mean = np.mean(safe_power)
    flatness = float(min(1.0, geom_mean / (arith_mean + 1e-12)))

    # Estimated SNR (Peak tone to median noise floor)
    median_noise = np.median(power) + 1e-12
    snr_db = float(10.0 * np.log10((power[peak_idx] + 1e-12) / median_noise))

    return {
        "peak_freq_hz": round(peak_freq, 1),
        "snr_db": round(max(0.0, snr_db), 2),
        "spectral_centroid": round(centroid, 1),
        "spectral_rolloff": round(rolloff, 1),
        "spectral_flatness": round(flatness, 4),
        "energy": float(np.mean(signal_chunk ** 2))
    }

class AdaptiveNoiseFloor:
    """Tracks ambient background noise and applies spectral subtraction."""
    def __init__(self, num_bins=64, alpha=0.92):
        self.num_bins = num_bins
        self.alpha = alpha
        self.baseline_floor = np.zeros(num_bins, dtype=np.float32)
        self.calibrated = False

    def update(self, bins):
        if not self.calibrated:
            self.baseline_floor = bins.copy()
            self.calibrated = True
        else:
            self.baseline_floor = self.alpha * self.baseline_floor + (1 - self.alpha) * bins

    def subtract_noise(self, bins, oversubtraction=1.2):
        if not self.calibrated:
            return bins
        sub = bins - oversubtraction * self.baseline_floor
        return np.maximum(sub, 0.0)

class SyntheticSignalGenerator:
    """
    Simulates high-fidelity acoustic, ultrasonic, and RF environments.
    Supports ambient server room acoustics, fan hum, and adversary covert bursts.
    """
    def __init__(self, fs=44100):
        self.fs = fs

    def generate_ambient_room(self, duration_sec=0.25):
        """Pink noise + 60Hz mains hum + server HVAC rumble."""
        samples = int(self.fs * duration_sec)
        t = np.linspace(0, duration_sec, samples, endpoint=False)
        # Low frequency rumble (30-180 Hz)
        rumble = 0.3 * np.sin(2 * np.pi * 60 * t) + 0.15 * np.sin(2 * np.pi * 120 * t)
        # Server fan baseline (~450 Hz with slight jitter)
        fan_base = 0.25 * np.sin(2 * np.pi * 450 * t + np.random.uniform(0, 0.2))
        # White / Gaussian noise floor
        noise = np.random.normal(0, 0.08, samples)
        return rumble + fan_base + noise

    def inject_ultrasonic_burst(self, base_signal, freq_hz=20200, amplitude=0.75):
        """Injects inaudible ultrasonic carrier into audio buffer."""
        samples = len(base_signal)
        duration_sec = samples / self.fs
        t = np.linspace(0, duration_sec, samples, endpoint=False)
        burst = amplitude * np.sin(2 * np.pi * freq_hz * t)
        return base_signal + burst

    def inject_fsk_burst(self, base_signal, mark_hz=19500, space_hz=20500, bit=1, amplitude=0.8):
        """Injects Frequency-Shift Keying tone (1 = mark, 0 = space)."""
        freq = mark_hz if bit == 1 else space_hz
        return self.inject_ultrasonic_burst(base_signal, freq_hz=freq, amplitude=amplitude)

    def inject_fan_pwm_anomaly(self, base_signal, target_fan_hz=680, amplitude=0.9):
        """Simulates CPU load forcing fan PWM oscillation."""
        samples = len(base_signal)
        t = np.linspace(0, samples / self.fs, samples, endpoint=False)
        harmonic = amplitude * (
            0.6 * np.sin(2 * np.pi * target_fan_hz * t) +
            0.3 * np.sin(2 * np.pi * (2 * target_fan_hz) * t)
        )
        return base_signal + harmonic
