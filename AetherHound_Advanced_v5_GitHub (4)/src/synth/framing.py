"""Covert-channel protocol framing, CRC-16-CCITT, and optional FEC (Hamming(7,4) / Rep-3)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

DEFAULT_PREAMBLE = [1, 0] * 8  # 16 bits (0xAAAA)
DEFAULT_SYNC_WORD = 0x2DD4     # 16-bit sync word with sharp autocorrelation peak

# Hamming(7,4) generator and parity-check matrices (systematic [d0 d1 d2 d3 p0 p1 p2])
_G_HAMMING = np.array(
    [
        [1, 0, 0, 0, 1, 1, 0],
        [0, 1, 0, 0, 1, 0, 1],
        [0, 0, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ],
    dtype=np.uint8,
)
_H_HAMMING = np.array(
    [
        [1, 1, 0, 1, 1, 0, 0],
        [1, 0, 1, 1, 0, 1, 0],
        [0, 1, 1, 1, 0, 0, 1],
    ],
    dtype=np.uint8,
)
# Map 3-bit syndrome tuple -> single-bit flip position in 7-bit codeword
_SYNDROME_TO_POS = {
    tuple(_H_HAMMING[:, col].tolist()): col for col in range(7)
}


def crc16_ccitt(data: bytes, init: int = 0xFFFF, poly: int = 0x1021) -> int:
    """Computes standard 16-bit CRC-16-CCITT checksum."""
    crc = init
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ poly) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def bytes_to_bits(data: bytes) -> List[int]:
    bits: List[int] = []
    for byte in data:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    return bits


def bits_to_bytes(bits: Sequence[int]) -> bytes:
    n_bytes = len(bits) // 8
    out = bytearray()
    for i in range(n_bytes):
        val = 0
        for b in bits[i * 8 : (i + 1) * 8]:
            val = (val << 1) | (int(b) & 1)
        out.append(val)
    return bytes(out)


def hamming74_encode_bits(bits: Sequence[int]) -> List[int]:
    """Encodes bit sequence using Hamming(7,4) block code (pads to nibble boundary)."""
    padded = list(bits)
    while len(padded) % 4 != 0:
        padded.append(0)
    encoded: List[int] = []
    for i in range(0, len(padded), 4):
        nibble = np.array(padded[i : i + 4], dtype=np.uint8)
        codeword = (nibble @ _G_HAMMING) % 2
        encoded.extend(int(b) for b in codeword)
    return encoded


def hamming74_decode_bits(bits: Sequence[int]) -> Tuple[List[int], int]:
    """Decodes Hamming(7,4) bits, correcting up to 1 bit error per 7-bit block."""
    n_blocks = len(bits) // 7
    decoded: List[int] = []
    corrected = 0
    for i in range(n_blocks):
        cw = np.array([int(b) & 1 for b in bits[i * 7 : (i + 1) * 7]], dtype=np.uint8)
        syndrome = tuple(((_H_HAMMING @ cw) % 2).tolist())
        if syndrome != (0, 0, 0) and syndrome in _SYNDROME_TO_POS:
            cw[_SYNDROME_TO_POS[syndrome]] ^= 1
            corrected += 1
        decoded.extend(int(b) for b in cw[:4])
    return decoded, corrected


def rep3_encode_bits(bits: Sequence[int]) -> List[int]:
    """Encodes each bit by 3x repetition."""
    out: List[int] = []
    for b in bits:
        v = int(b) & 1
        out.extend([v, v, v])
    return out


def rep3_decode_bits(bits: Sequence[int]) -> Tuple[List[int], int]:
    """Majority-vote decodes rate-1/3 repetition bits."""
    n_blocks = len(bits) // 3
    decoded: List[int] = []
    corrected = 0
    for i in range(n_blocks):
        trio = [int(b) & 1 for b in bits[i * 3 : (i + 1) * 3]]
        ones = sum(trio)
        bit = 1 if ones >= 2 else 0
        if ones in (1, 2):
            corrected += 1
        decoded.append(bit)
    return decoded, corrected


def _apply_fec_encode(bits: Sequence[int], fec: str) -> List[int]:
    if fec == "none":
        return [int(b) & 1 for b in bits]
    if fec == "hamming74":
        return hamming74_encode_bits(bits)
    if fec == "rep3":
        return rep3_encode_bits(bits)
    raise ValueError(f"Unsupported FEC mode: {fec}")


def _apply_fec_decode(bits: Sequence[int], fec: str) -> Tuple[List[int], int]:
    if fec == "none":
        return [int(b) & 1 for b in bits], 0
    if fec == "hamming74":
        return hamming74_decode_bits(bits)
    if fec == "rep3":
        return rep3_decode_bits(bits)
    raise ValueError(f"Unsupported FEC mode: {fec}")


def _coded_len_for_raw_bytes(raw_byte_count: int, fec: str) -> int:
    raw_bits = raw_byte_count * 8
    if fec == "none":
        return raw_bits
    if fec == "hamming74":
        return ((raw_bits + 3) // 4) * 7
    if fec == "rep3":
        return raw_bits * 3
    raise ValueError(f"Unsupported FEC mode: {fec}")


def encode_frame(
    payload: Union[bytes, str],
    fec: str = "none",
    preamble_bits: Optional[Sequence[int]] = None,
    sync_word: int = DEFAULT_SYNC_WORD,
) -> Dict[str, Any]:
    """
    Encodes a framed covert packet:
    [preamble (16b)] [sync_word (16b)] [FEC(length (1B) + payload (N B) + CRC-16 (2B))]
    """
    payload_bytes = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    if len(payload_bytes) > 255:
        raise ValueError("Frame length byte supports at most 255 payload bytes")

    crc = crc16_ccitt(payload_bytes)
    body_bytes = bytes([len(payload_bytes)]) + payload_bytes + crc.to_bytes(2, "big")
    body_bits_raw = bytes_to_bits(body_bytes)
    coded_body_bits = _apply_fec_encode(body_bits_raw, fec)

    preamble = list(preamble_bits) if preamble_bits is not None else list(DEFAULT_PREAMBLE)
    sync_bits = bytes_to_bits(sync_word.to_bytes(2, "big"))
    full_bits = np.array(preamble + sync_bits + coded_body_bits, dtype=np.uint8)

    return {
        "bits": full_bits,
        "payload_bytes": payload_bytes,
        "payload_text": payload_bytes.decode("utf-8", errors="replace"),
        "crc16": crc,
        "fec": fec,
        "preamble_len": len(preamble),
        "sync_len": len(sync_bits),
        "total_bits": int(len(full_bits)),
        "packet_hex": body_bytes.hex(),
    }


def decode_frame(
    bits: Sequence[int],
    fec: str = "none",
    sync_word: int = DEFAULT_SYNC_WORD,
    max_sync_hamming: int = 1,
    allow_inversion: bool = True,
) -> Dict[str, Any]:
    """
    Searches a received bitstream for the sync word, decodes FEC + length + payload + CRC-16.
    Checks polarity inversion as well when `allow_inversion=True` (for BPSK phase ambiguity).
    """
    arr = np.array([int(b) & 1 for b in bits], dtype=np.uint8)
    sync_bits = np.array(bytes_to_bits(sync_word.to_bytes(2, "big")), dtype=np.uint8)
    sync_len = len(sync_bits)

    if len(arr) < sync_len + _coded_len_for_raw_bytes(3, fec):
        return {
            "ok": False,
            "payload_bytes": None,
            "payload_text": None,
            "crc_expected": None,
            "crc_computed": None,
            "fec_corrected_errors": 0,
            "sync_offset": -1,
            "inverted": False,
        }

    polarities = [(arr, False)]
    if allow_inversion:
        polarities.append((1 - arr, True))

    best_candidate: Optional[Tuple[int, int, np.ndarray, bool]] = None
    for candidate_arr, inverted in polarities:
        for offset in range(0, len(candidate_arr) - sync_len - _coded_len_for_raw_bytes(3, fec) + 1):
            window = candidate_arr[offset : offset + sync_len]
            dist = int(np.sum(window != sync_bits))
            if dist <= max_sync_hamming:
                if best_candidate is None or dist < best_candidate[0]:
                    best_candidate = (dist, offset, candidate_arr, inverted)
                if dist == 0:
                    break
        if best_candidate is not None and best_candidate[0] == 0:
            break

    if best_candidate is None:
        return {
            "ok": False,
            "payload_bytes": None,
            "payload_text": None,
            "crc_expected": None,
            "crc_computed": None,
            "fec_corrected_errors": 0,
            "sync_offset": -1,
            "inverted": False,
        }

    _, sync_offset, chosen_arr, inverted = best_candidate
    body_start = sync_offset + sync_len
    rem_bits = chosen_arr[body_start:]

    # Decode first byte (length)
    len_coded_bits = _coded_len_for_raw_bytes(1, fec)
    if len(rem_bits) < len_coded_bits:
        return {
            "ok": False,
            "payload_bytes": None,
            "payload_text": None,
            "crc_expected": None,
            "crc_computed": None,
            "fec_corrected_errors": 0,
            "sync_offset": sync_offset,
            "inverted": inverted,
        }

    len_bits, len_err = _apply_fec_decode(rem_bits[:len_coded_bits], fec)
    payload_len = bits_to_bytes(len_bits[:8])[0]
    total_coded = _coded_len_for_raw_bytes(1 + payload_len + 2, fec)
    if len(rem_bits) < total_coded:
        return {
            "ok": False,
            "payload_bytes": None,
            "payload_text": None,
            "crc_expected": None,
            "crc_computed": None,
            "fec_corrected_errors": len_err,
            "sync_offset": sync_offset,
            "inverted": inverted,
        }

    raw_bits, total_err = _apply_fec_decode(rem_bits[:total_coded], fec)
    body_bytes = bits_to_bytes(raw_bits[: (1 + payload_len + 2) * 8])
    payload_bytes = body_bytes[1 : 1 + payload_len]
    crc_expected = int.from_bytes(body_bytes[1 + payload_len : 3 + payload_len], "big")
    crc_computed = crc16_ccitt(payload_bytes)
    ok = crc_expected == crc_computed

    return {
        "ok": ok,
        "payload_bytes": payload_bytes if ok else payload_bytes,
        "payload_text": payload_bytes.decode("utf-8", errors="replace"),
        "crc_expected": crc_expected,
        "crc_computed": crc_computed,
        "fec_corrected_errors": total_err,
        "sync_offset": int(sync_offset),
        "inverted": inverted,
    }
