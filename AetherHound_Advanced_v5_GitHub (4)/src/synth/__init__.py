"""AetherHound synthetic covert-channel and realistic ambient test-signal generator."""

from .ambient import AmbientConfig, generate_ambient_room, generate_hard_negative_interferer
from .channel import ChannelConfig, apply_channel_impairments, mix_at_target_snr
from .framing import crc16_ccitt, decode_frame, encode_frame
from .generator import ALL_VECTORS, build_batch_dataset, save_generated_clip, synthesize_clip

__all__ = [
    "ALL_VECTORS",
    "AmbientConfig",
    "ChannelConfig",
    "apply_channel_impairments",
    "build_batch_dataset",
    "crc16_ccitt",
    "decode_frame",
    "encode_frame",
    "generate_ambient_room",
    "generate_hard_negative_interferer",
    "mix_at_target_snr",
    "save_generated_clip",
    "synthesize_clip",
]
