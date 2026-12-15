"""AetherHound Covert Demodulators: Streaming + Framed Packet Recovery (2-FSK, 4-FSK, OOK, BPSK, Fan/Morse)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

try:
    from config_loader import load_settings
    from dsp_pipeline import apply_bandpass
    from synth.framing import decode_frame
except ImportError:
    from src.config_loader import load_settings
    from src.dsp_pipeline import apply_bandpass
    from src.synth.framing import decode_frame

MORSE_TABLE = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E",
    "..-.": "F", "--.": "G", "....": "H", "..": "I", ".---": "J",
    "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O",
    ".--.": "P", "--.-": "Q", ".-.": "R", "...": "S", "-": "T",
    "..-": "U", "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y",
    "--..": "Z", "-----": "0", ".----": "1", "..---": "2", "...--": "3",
    "....-": "4", ".....": "5", "-....": "6", "--...": "7", "---..": "8",
    "----.": "9", ".-.-.-": ".", "--..--": ",", "..--..": "?", "-.-.--": "!",
}


class MorseDemodulator:
    """
    Recovers Morse-coded transmissions from acoustic fan oscillation
    or ultrasonic On-Off Keying (OOK).
    Includes Schmitt trigger hysteresis and adaptive timing recovery.
    """

    def __init__(self, low_thresh=0.25, high_thresh=0.55):
        self.low_thresh = low_thresh
        self.high_thresh = high_thresh
        self.current_state = False
        self.state_start_time = time.time()
        self.symbol_durations: List[float] = []
        self.current_symbol_buffer: List[str] = []
        self.decoded_text = ""
        self.dot_duration_est = 0.15

    def process_sample(self, signal_energy, timestamp=None):
        if timestamp is None:
            timestamp = time.time()

        new_char = None
        duration = timestamp - self.state_start_time

        if not self.current_state and signal_energy > self.high_thresh:
            self.current_state = True
            self.state_start_time = timestamp
            if duration > self.dot_duration_est * 2.5:
                if self.current_symbol_buffer:
                    code = "".join(self.current_symbol_buffer)
                    new_char = MORSE_TABLE.get(code, f"[{code}]")
                    self.decoded_text += new_char
                    self.current_symbol_buffer.clear()
            if duration > self.dot_duration_est * 6.0:
                if not self.decoded_text.endswith(" "):
                    self.decoded_text += " "

        elif self.current_state and signal_energy < self.low_thresh:
            self.current_state = False
            self.state_start_time = timestamp
            if duration < self.dot_duration_est * 2.0:
                self.current_symbol_buffer.append(".")
                self.dot_duration_est = 0.8 * self.dot_duration_est + 0.2 * max(0.05, duration)
            else:
                self.current_symbol_buffer.append("-")
                self.dot_duration_est = 0.8 * self.dot_duration_est + 0.2 * (duration / 3.0)

        return new_char

    def flush(self):
        if self.current_symbol_buffer:
            code = "".join(self.current_symbol_buffer)
            char = MORSE_TABLE.get(code, f"[{code}]")
            self.decoded_text += char
            self.current_symbol_buffer.clear()
            return char
        return None


def _goertzel_power(samples: np.ndarray, target_freq: float, fs: float) -> float:
    n = len(samples)
    if n == 0:
        return 0.0
    t = np.arange(n, dtype=np.float64) / float(fs)
    ref = np.exp(-1j * 2.0 * np.pi * float(target_freq) * t)
    corr = np.dot(samples, ref)
    return float(np.abs(corr) ** 2) / float(n)


class FSKDemodulator:
    """
    Binary Frequency-Shift Keying (2-FSK) Demodulator.
    Discriminates Mark frequency (bit 1) vs Space frequency (bit 0)
    in the ultrasonic band (defaults driven by config/settings.yaml).
    """

    def __init__(self, mark_freq=None, space_freq=None, fs=44100):
        cfg = load_settings().get("demodulation", {}).get("fsk", {})
        self.mark_freq = float(mark_freq if mark_freq is not None else cfg.get("mark_freq_hz", 19500))
        self.space_freq = float(space_freq if space_freq is not None else cfg.get("space_freq_hz", 20500))
        self.fs = int(fs)
        self.bit_stream: List[int] = []
        self.decoded_payload = ""
        self.active_byte: List[str] = []

    def demodulate_chunk(self, signal_chunk):
        n = len(signal_chunk)
        if n == 0:
            return None

        w = np.hanning(n)
        spectrum = np.abs(np.fft.rfft(signal_chunk * w))
        freqs = np.fft.rfftfreq(n, d=1.0 / self.fs)

        mark_idx = int(np.argmin(np.abs(freqs - self.mark_freq)))
        space_idx = int(np.argmin(np.abs(freqs - self.space_freq)))

        mark_power = float(spectrum[mark_idx])
        space_power = float(spectrum[space_idx])
        noise_floor = float(np.median(spectrum)) + 1e-6

        if mark_power < noise_floor * 2.0 and space_power < noise_floor * 2.0:
            return None

        bit = 1 if mark_power > space_power else 0
        self.bit_stream.append(bit)
        self.active_byte.append(str(bit))

        new_char = None
        if len(self.active_byte) == 8:
            byte_str = "".join(self.active_byte)
            val = int(byte_str, 2)
            new_char = chr(val) if 32 <= val <= 126 else f"\\x{val:02x}"
            self.decoded_payload += new_char
            self.active_byte.clear()

        return bit, new_char


def _zero_phase_bandpass(signal: np.ndarray, lowcut: float, highcut: float, fs: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    lo = max(0.001, lowcut / nyq)
    hi = min(0.995, highcut / nyq)
    if lo >= hi or len(signal) < 24:
        return signal
    sos = butter(order, [lo, hi], btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal)


def demodulate_framed_signal(
    signal: np.ndarray,
    fs: float = 44100.0,
    modulation: str = "2fsk",
    baud: float = 20.0,
    carrier_hz: float = 20000.0,
    mark_hz: Optional[float] = None,
    space_hz: Optional[float] = None,
    freqs_4: Optional[Sequence[float]] = None,
    fec: str = "none",
    base_freq_hz: float = 440.0,
    shift_freq_hz: float = 720.0,
    start_sample_hint: Optional[int] = None,
) -> Dict[str, Any]:
    """
    End-to-end framed packet demodulator for 2-FSK, 4-FSK, OOK, BPSK, and Fan-FSK.
    Uses zero-phase bandpass filtering and symbol timing search to recover CRC-16 + FEC packets.
    """
    mod = modulation.lower()
    sig = np.asarray(signal, dtype=np.float64)
    sps = max(8, int(round(fs / float(baud))))

    if mod in ("2fsk", "ultrasonic_fsk"):
        f_mark = float(mark_hz if mark_hz is not None else carrier_hz + 250.0)
        f_space = float(space_hz if space_hz is not None else carrier_hz - 250.0)
        f_lo = max(100.0, min(f_mark, f_space) - 600.0)
        f_hi = min(0.49 * fs, max(f_mark, f_space) + 600.0)
        bp = _zero_phase_bandpass(sig, f_lo, f_hi, fs, order=4)
        step = max(1, sps // 8)
        offsets = [start_sample_hint % sps] if start_sample_hint is not None else list(range(0, sps, step))
        allow_inv = False
    elif mod in ("4fsk", "ultrasonic_4fsk"):
        tone_list = list(freqs_4) if freqs_4 is not None else [carrier_hz + off * 500.0 for off in (-1.5, -0.5, 0.5, 1.5)]
        f_lo = max(100.0, min(tone_list) - 650.0)
        f_hi = min(0.49 * fs, max(tone_list) + 650.0)
        bp = _zero_phase_bandpass(sig, f_lo, f_hi, fs, order=4)
        step = max(1, sps // 8)
        offsets = [start_sample_hint % sps] if start_sample_hint is not None else list(range(0, sps, step))
        allow_inv = False
    elif mod in ("ook", "ultrasonic_ook"):
        f_lo = max(100.0, carrier_hz - 1200.0)
        f_hi = min(0.49 * fs, carrier_hz + 1200.0)
        bp = _zero_phase_bandpass(sig, f_lo, f_hi, fs, order=4)
        env = np.abs(hilbert(bp))
        step = max(1, sps // 8)
        offsets = [start_sample_hint % sps] if start_sample_hint is not None else list(range(0, sps, step))
        allow_inv = False
    elif mod in ("bpsk", "ultrasonic_bpsk"):
        f_lo = max(100.0, carrier_hz - 1200.0)
        f_hi = min(0.49 * fs, carrier_hz + 1200.0)
        bp = _zero_phase_bandpass(sig, f_lo, f_hi, fs, order=4)
        step = max(1, sps // 8)
        offsets = [start_sample_hint % sps] if start_sample_hint is not None else list(range(0, sps, step))
        allow_inv = True
    elif mod in ("fan_fsk",):
        f_lo = max(40.0, min(base_freq_hz, shift_freq_hz) - 120.0)
        f_hi = min(0.45 * fs, max(base_freq_hz, shift_freq_hz) + 120.0)
        bp = _zero_phase_bandpass(sig, f_lo, f_hi, fs, order=4)
        step = max(1, sps // 6)
        offsets = [start_sample_hint % sps] if start_sample_hint is not None else list(range(0, sps, step))
        allow_inv = False
    else:
        return {"ok": False, "bits": [], "payload_text": None, "error": f"Unsupported mod {modulation}"}

    best_bits: List[int] = []
    best_res: Optional[Dict[str, Any]] = None
    trim = max(0, sps // 6)

    for off in offsets:
        n_syms = (len(bp) - off) // sps
        if n_syms < 36:
            continue

        bits_out: List[int] = []
        if mod in ("2fsk", "ultrasonic_fsk"):
            for k in range(n_syms):
                seg = bp[off + k * sps + trim : off + (k + 1) * sps - trim]
                p_m = _goertzel_power(seg, f_mark, fs)
                p_s = _goertzel_power(seg, f_space, fs)
                bits_out.append(1 if p_m >= p_s else 0)
        elif mod in ("4fsk", "ultrasonic_4fsk"):
            for k in range(n_syms):
                seg = bp[off + k * sps + trim : off + (k + 1) * sps - trim]
                powers = [_goertzel_power(seg, f, fs) for f in tone_list]
                sym = int(np.argmax(powers))
                bits_out.extend([(sym >> 1) & 1, sym & 1])
        elif mod in ("ook", "ultrasonic_ook"):
            sym_e = np.array([float(np.mean(env[off + k * sps : off + (k + 1) * sps])) for k in range(n_syms)])
            lo_q, hi_q = np.percentile(sym_e, [20, 80])
            thr = 0.5 * (lo_q + hi_q)
            bits_out = [1 if v >= thr else 0 for v in sym_e]
        elif mod in ("bpsk", "ultrasonic_bpsk"):
            # Coherent quadrature carrier lock + phase grid search for unknown phi0
            t_seg = np.arange(n_syms * sps, dtype=np.float64) / float(fs)
            cropped = bp[off : off + n_syms * sps]
            lo_cos = np.cos(2.0 * np.pi * carrier_hz * t_seg)
            lo_sin = np.sin(2.0 * np.pi * carrier_hz * t_seg)
            i_sym = np.sum((cropped * lo_cos).reshape(n_syms, sps), axis=1)
            q_sym = np.sum((cropped * lo_sin).reshape(n_syms, sps), axis=1)
            # Estimate carrier phase modulo pi using squared complex baseband sum (Costas-style)
            cpx = i_sym + 1j * q_sym
            phi_est = 0.5 * float(np.angle(np.sum(cpx ** 2)))
            proj = np.real(cpx * np.exp(-1j * phi_est))
            bits_out = [1 if val >= 0.0 else 0 for val in proj]
        elif mod == "fan_fsk":
            # Sample the latter 65% of each symbol to mitigate mechanical fan inertia lag
            trim = int(0.35 * sps)
            for k in range(n_syms):
                seg = bp[off + k * sps + trim : off + (k + 1) * sps]
                p_hi = _goertzel_power(seg, shift_freq_hz, fs)
                p_lo = _goertzel_power(seg, base_freq_hz, fs)
                bits_out.append(1 if p_hi >= p_lo else 0)

        dec = decode_frame(bits_out, fec=fec, allow_inversion=allow_inv)
        if dec["ok"]:
            dec["bits"] = bits_out
            dec["offset_samples"] = off
            return dec
        if best_res is None:
            best_res = dec
            best_bits = bits_out

    if best_res is None:
        return {"ok": False, "bits": [], "payload_text": None, "fec_corrected_errors": 0}
    best_res["bits"] = best_bits
    return best_res


class CovertDemodulationEngine:
    """
    Master demodulation supervisor supporting both streaming chunk decoding
    and framed packet recovery.
    """

    def __init__(self, fs=44100):
        self.morse = MorseDemodulator()
        self.fsk = FSKDemodulator(fs=fs)
        self.fs = int(fs)
        self.active_protocol = "AUTO_DETECT"
        self.plaintext_stream = ""
        self.recent_events: List[str] = []

    def feed(self, signal_chunk, energy_val=None, peak_freq=None):
        fsk_res = self.fsk.demodulate_chunk(signal_chunk)
        if fsk_res and fsk_res[1]:
            self.active_protocol = "ULTRASONIC_2FSK"
            self.plaintext_stream += fsk_res[1]
            self.recent_events.append(f"[FSK] Decoded byte: '{fsk_res[1]}'")
            return fsk_res[1]

        if energy_val is not None:
            morse_char = self.morse.process_sample(energy_val)
            if morse_char:
                self.active_protocol = "ACOUSTIC_MORSE_OOK"
                self.plaintext_stream += morse_char
                self.recent_events.append(f"[MORSE] Decoded symbol: '{morse_char}'")
                return morse_char

        return None

    def demodulate_packet(self, signal: np.ndarray, **kwargs) -> Dict[str, Any]:
        res = demodulate_framed_signal(signal, fs=self.fs, **kwargs)
        if res.get("ok") and res.get("payload_text"):
            self.active_protocol = str(kwargs.get("modulation", "FRAMED")).upper()
            self.plaintext_stream += res["payload_text"]
            self.recent_events.append(f"[{self.active_protocol}] CRC-OK packet: '{res['payload_text']}'")
        return res

    def get_summary(self):
        return {
            "protocol": self.active_protocol,
            "decoded_stream": self.plaintext_stream[-36:] if self.plaintext_stream else "<AWAITING_CARRIER>",
            "morse_buffer": "".join(self.morse.current_symbol_buffer),
            "fsk_bits": "".join(self.fsk.active_byte),
            "total_bytes_extracted": len(self.plaintext_stream),
        }
