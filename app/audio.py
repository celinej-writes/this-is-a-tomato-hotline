"""Audio helpers for Twilio Media Streams.

Twilio sends and accepts 8 kHz, 8-bit mu-law, mono. Speech providers hand back
PCM (usually 16-bit, 24 kHz), so the bridge needs three small primitives:
mu-law decode/encode, a rough energy measure for endpointing, and a resampler.
They are pure Python on purpose: no build step, no native dependency, and the
whole pipeline stays testable offline.
"""

from __future__ import annotations

import io
import struct
import wave

SAMPLE_RATE = 8000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 160 samples per 20 ms frame
FRAME_BYTES = FRAME_SAMPLES  # one byte per mu-law sample

# mu-law -> 16-bit PCM lookup table (ITU G.711)
_ULAW_BIAS = 0x84
_ULAW_CLIP = 32635


def _build_decode_table() -> list[int]:
    table: list[int] = []
    for value in range(256):
        u = ~value & 0xFF
        sign = u & 0x80
        exponent = (u >> 4) & 0x07
        mantissa = u & 0x0F
        sample = ((mantissa << 3) + _ULAW_BIAS) << exponent
        sample -= _ULAW_BIAS
        if sign:
            sample = -sample
        table.append(max(-32768, min(32767, sample)))
    return table


_DECODE = _build_decode_table()


def ulaw_to_pcm16(data: bytes) -> bytes:
    """Decode mu-law bytes to little-endian 16-bit PCM."""
    out = bytearray(len(data) * 2)
    for index, byte in enumerate(data):
        sample = _DECODE[byte]
        out[index * 2] = sample & 0xFF
        out[index * 2 + 1] = (sample >> 8) & 0xFF
    return bytes(out)


def _encode_sample(sample: int) -> int:
    sign = 0x80 if sample < 0 else 0
    if sample < 0:
        sample = -sample
    sample = min(sample, _ULAW_CLIP) + _ULAW_BIAS
    exponent = 7
    mask = 0x4000
    while exponent > 0 and not (sample & mask):
        exponent -= 1
        mask >>= 1
    mantissa = (sample >> (exponent + 3)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa)) & 0xFF


def pcm16_to_ulaw(data: bytes) -> bytes:
    """Encode little-endian 16-bit PCM to mu-law."""
    count = len(data) // 2
    samples = struct.unpack("<%dh" % count, data[: count * 2])
    return bytes(_encode_sample(sample) for sample in samples)


def rms_energy(pcm16: bytes) -> int:
    """Root-mean-square level of a PCM buffer, 0..32767-ish."""
    count = len(pcm16) // 2
    if count == 0:
        return 0
    samples = struct.unpack("<%dh" % count, pcm16[: count * 2])
    total = 0
    for sample in samples:
        total += sample * sample
    return int((total / count) ** 0.5)


def ulaw_rms(data: bytes) -> int:
    return rms_energy(ulaw_to_pcm16(data))


def resample_pcm16(data: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Linear-interpolation resample of mono 16-bit PCM."""
    if src_rate == dst_rate or not data:
        return data
    count = len(data) // 2
    if count == 0:
        return b""
    samples = struct.unpack("<%dh" % count, data[: count * 2])
    ratio = dst_rate / float(src_rate)
    out_count = max(1, int(count * ratio))
    out = bytearray(out_count * 2)
    for index in range(out_count):
        position = index / ratio
        left = int(position)
        right = min(left + 1, count - 1)
        weight = position - left
        value = samples[left] * (1 - weight) + samples[right] * weight
        struct.pack_into("<h", out, index * 2, int(max(-32768, min(32767, value))))
    return bytes(out)


def pcm16_to_wav(pcm16: bytes, rate: int = SAMPLE_RATE, channels: int = 1) -> bytes:
    """Wrap PCM in a RIFF/WAV container (needed by most STT APIs)."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm16)
    return buffer.getvalue()


def ulaw_to_wav(data: bytes, rate: int = SAMPLE_RATE) -> bytes:
    return pcm16_to_wav(ulaw_to_pcm16(data), rate=rate, channels=1)


def silence_ulaw(ms: int) -> bytes:
    """mu-law silence (0x7F is +0 in G.711)."""
    return b"\x7f" * max(0, int(SAMPLE_RATE * ms / 1000))


def frame_chunks(data: bytes, size: int = FRAME_BYTES) -> list[bytes]:
    return [data[i : i + size] for i in range(0, len(data), size)] or [b""]
