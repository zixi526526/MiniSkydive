"""Bounded overlap for chunks of mono PCM16 at 16 kHz."""

import numpy as np


def context_offset(pcm: bytes | bytearray, consumed: int) -> int:
    """Retain the start of a sound crossing the cut, up to five seconds.

    Return a byte offset. Keep every unconsumed sample. Do not use read
    timestamps here since capture can deliver buffered samples in bursts.
    """
    if consumed < 0 or consumed > len(pcm) or consumed % 2:
        raise ValueError("Invalid PCM cursor")
    frame = 640  # 20 ms
    start = max(0, consumed - 250 * frame)
    default = max(0, consumed - 12000)
    count = (consumed - start) // frame
    if count < 21:
        return default
    chunks = (
        np.frombuffer(
            pcm,
            dtype="<i2",
            offset=consumed - count * frame,
            count=count * (frame // 2),
        )
        .reshape(count, -1)
        .astype(np.float32)
    )
    quiet = np.mean(chunks * chunks, axis=1) < 350**2
    # A pause of 420 ms splits utterances. Preserve 140 ms of pre-roll.
    pauses = np.flatnonzero(
        np.convolve(quiet, np.ones(21, dtype=np.int32), "valid") == 21
    )
    if not len(pauses):
        return start
    return min(default, consumed - (count - int(pauses[-1]) - 21 + 7) * frame)


def window_offset(
    pcm: bytes | bytearray, consumed: int, *, continuous: bool, paired: bool
) -> int:
    """Pair recent sound with visual history without truncating unread audio."""
    if consumed < 0 or consumed > len(pcm) or consumed % 2 or len(pcm) % 2:
        raise ValueError("Invalid PCM cursor or incomplete samples")
    start = context_offset(pcm, consumed) if continuous else max(0, consumed - 12000)
    return min(start, max(0, len(pcm) - 8 * 32000)) if paired else start
