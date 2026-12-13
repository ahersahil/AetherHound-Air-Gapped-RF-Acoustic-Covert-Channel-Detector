import numpy as np
import time

# Standard International Morse Code Mapping
MORSE_TABLE = {
    '.-': 'A', '-...': 'B', '-.-.': 'C', '-..': 'D', '.': 'E',
    '..-.': 'F', '--.': 'G', '....': 'H', '..': 'I', '.---': 'J',
    '-.-': 'K', '.-..': 'L', '--': 'M', '-.': 'N', '---': 'O',
    '.--.': 'P', '--.-': 'Q', '.-.': 'R', '...': 'S', '-': 'T',
    '..-': 'U', '...-': 'V', '.--': 'W', '-..-': 'X', '-.--': 'Y',
    '--..': 'Z', '-----': '0', '.----': '1', '..---': '2', '...--': '3',
    '....-': '4', '.....': '5', '-....': '6', '--...': '7', '---..': '8',
    '----.': '9', '.-.-.-': '.', '--..--': ',', '..--..': '?', '-.-.--': '!'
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
        self.current_state = False  # False = Silence, True = Tone/Burst
        self.state_start_time = time.time()
        
        self.symbol_durations = []
        self.current_symbol_buffer = []  # List of '.' and '-'
        self.decoded_text = ""
        self.dot_duration_est = 0.15     # Initial estimated dot duration (seconds)

    def process_sample(self, signal_energy, timestamp=None):
        """
        Feeds energy of active band into state machine.
        Returns newly decoded character (or None).
        """
        if timestamp is None:
            timestamp = time.time()

        new_char = None
        duration = timestamp - self.state_start_time

        # State transition: Silence -> Tone
        if not self.current_state and signal_energy > self.high_thresh:
            self.current_state = True
            self.state_start_time = timestamp
            # Silence duration may indicate letter boundary
            if duration > self.dot_duration_est * 2.5:
                if self.current_symbol_buffer:
                    code = "".join(self.current_symbol_buffer)
                    new_char = MORSE_TABLE.get(code, f"[{code}]")
                    self.decoded_text += new_char
                    self.current_symbol_buffer.clear()
            if duration > self.dot_duration_est * 6.0:
                if not self.decoded_text.endswith(" "):
                    self.decoded_text += " "

        # State transition: Tone -> Silence
        elif self.current_state and signal_energy < self.low_thresh:
            self.current_state = False
            self.state_start_time = timestamp
            
            # Determine dot vs dash
            if duration < self.dot_duration_est * 2.0:
                self.current_symbol_buffer.append('.')
                self.dot_duration_est = 0.8 * self.dot_duration_est + 0.2 * max(0.05, duration)
            else:
                self.current_symbol_buffer.append('-')
                self.dot_duration_est = 0.8 * self.dot_duration_est + 0.2 * (duration / 3.0)

        return new_char

    def flush(self):
        """Flushes any remaining symbols in buffer."""
        if self.current_symbol_buffer:
            code = "".join(self.current_symbol_buffer)
            char = MORSE_TABLE.get(code, f"[{code}]")
            self.decoded_text += char
            self.current_symbol_buffer.clear()
            return char
        return None


class FSKDemodulator:
    """
    Binary Frequency-Shift Keying (2-FSK) Demodulator.
    Discriminates Mark frequency (bit 1) vs Space frequency (bit 0)
    in the inaudible ultrasonic band (18 kHz - 22 kHz).
    """
    def __init__(self, mark_freq=19500, space_freq=20500, fs=44100):
        self.mark_freq = mark_freq
        self.space_freq = space_freq
        self.fs = fs
        self.bit_stream = []
        self.decoded_payload = ""
        self.active_byte = []

    def demodulate_chunk(self, signal_chunk):
        """
        Extracts Goertzel/FFT power at Mark vs Space frequency.
        Returns: bit (0 or 1), or None if energy too low (noise).
        """
        n = len(signal_chunk)
        if n == 0:
            return None

        w = np.hanning(n)
        spectrum = np.abs(np.fft.rfft(signal_chunk * w))
        freqs = np.fft.rfftfreq(n, d=1.0 / self.fs)

        mark_idx = np.argmin(np.abs(freqs - self.mark_freq))
        space_idx = np.argmin(np.abs(freqs - self.space_freq))

        mark_power = spectrum[mark_idx]
        space_power = spectrum[space_idx]
        noise_floor = np.median(spectrum) + 1e-6

        # Check if either tone exceeds noise threshold
        if mark_power < noise_floor * 2.0 and space_power < noise_floor * 2.0:
            return None

        bit = 1 if mark_power > space_power else 0
        self.bit_stream.append(bit)
        self.active_byte.append(str(bit))

        new_char = None
        if len(self.active_byte) == 8:
            byte_str = "".join(self.active_byte)
            val = int(byte_str, 2)
            if 32 <= val <= 126:
                new_char = chr(val)
            else:
                new_char = f"\\x{val:02x}"
            self.decoded_payload += new_char
            self.active_byte.clear()

        return bit, new_char


class CovertDemodulationEngine:
    """
    Master demodulation supervisor.
    Monitors all active channels and maintains streaming decrypted plaintext.
    """
    def __init__(self, fs=44100):
        self.morse = MorseDemodulator()
        self.fsk = FSKDemodulator(fs=fs)
        self.active_protocol = "AUTO_DETECT"
        self.plaintext_stream = ""
        self.recent_events = []

    def feed(self, signal_chunk, energy_val=None, peak_freq=None):
        """Processes incoming buffer and updates demodulation stream."""
        # 1. Process FSK if in ultrasonic range
        fsk_res = self.fsk.demodulate_chunk(signal_chunk)
        if fsk_res and fsk_res[1]:
            self.active_protocol = "ULTRASONIC_2FSK"
            self.plaintext_stream += fsk_res[1]
            self.recent_events.append(f"[FSK] Decoded byte: '{fsk_res[1]}'")
            return fsk_res[1]

        # 2. Process Morse / OOK if energy provided
        if energy_val is not None:
            morse_char = self.morse.process_sample(energy_val)
            if morse_char:
                self.active_protocol = "ACOUSTIC_MORSE_OOK"
                self.plaintext_stream += morse_char
                self.recent_events.append(f"[MORSE] Decoded symbol: '{morse_char}'")
                return morse_char

        return None

    def get_summary(self):
        return {
            "protocol": self.active_protocol,
            "decoded_stream": self.plaintext_stream[-36:] if self.plaintext_stream else "<AWAITING_CARRIER>",
            "morse_buffer": "".join(self.morse.current_symbol_buffer),
            "fsk_bits": "".join(self.fsk.active_byte),
            "total_bytes_extracted": len(self.plaintext_stream)
        }
