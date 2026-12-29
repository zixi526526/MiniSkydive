"""Thread-safe bounded LRU cache for encoded Gemini wire images.

Keyed by ``(len(raw), blake2b_12(raw), fmt, effective_max_edge, quality)`` so
pixel-space calls (``allow_downscale=False``) never collide with normalized-space
downscaled entries (``allow_downscale=True``).
"""
from __future__ import annotations

import base64
import hashlib
import io
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Final

from PIL import Image, UnidentifiedImageError, features

DEFAULT_CACHE_MAXSIZE: Final[int] = 64

_FORMAT_ALIASES: Final[dict[str, str]] = {
    "jpg": "jpeg",
    "jpeg": "jpeg",
    "image/jpg": "jpeg",
    "image/jpeg": "jpeg",
    "webp": "webp",
    "image/webp": "webp",
    "png": "png",
    "image/png": "png",
}

_FORMAT_MIMES: Final[dict[str, str]] = {
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "png": "image/png",
}

_PIL_FORMATS: Final[dict[str, str]] = {
    "jpeg": "JPEG",
    "webp": "WEBP",
    "png": "PNG",
}

_WEBP_SUPPORTED: bool | None = None


def supports_webp() -> bool:
    """Return True if the installed Pillow build supports WebP encoding."""
    global _WEBP_SUPPORTED
    if _WEBP_SUPPORTED is None:
        try:
            _WEBP_SUPPORTED = bool(features.check("webp"))
        except Exception:
            _WEBP_SUPPORTED = False
    return _WEBP_SUPPORTED


@dataclass(frozen=True)
class EncodedWireImage:
    """Encoded image payload ready for Gemini ``inlineData``."""

    mime_type: str
    raw_bytes: bytes
    b64: str
    width: int
    height: int


CacheKey = tuple[int, str, str, int, int]


def _blake2b_12(raw: bytes) -> str:
    return hashlib.blake2b(raw, digest_size=12).hexdigest()


def _sniff_mime(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return "image/jpeg"


def decode_image_input(src: str | bytes | bytearray | memoryview) -> tuple[bytes, str]:
    """Accept a ``data:<mime>;base64,<b64>`` URL or raw image bytes."""
    if isinstance(src, (bytes, bytearray, memoryview)):
        raw = bytes(src)
        return raw, _sniff_mime(raw)
    if isinstance(src, str):
        s = src.strip()
        if not s.startswith("data:"):
            raise ValueError("Expected data:<mime>;base64,<payload> URL or raw bytes")
        header, sep, payload = s.partition(",")
        if not sep or ";base64" not in header.lower():
            raise ValueError("Only base64 data URLs are supported")
        mime = header[5:].split(";", 1)[0].strip().lower() or "image/jpeg"
        raw = base64.b64decode(payload, validate=False)
        return raw, mime
    raise TypeError(f"Unsupported image input type: {type(src).__name__}")


def _resolve_format(fmt: str | None) -> str:
    norm = _FORMAT_ALIASES.get((fmt or "jpeg").strip().lower(), "jpeg")
    if norm == "webp" and not supports_webp():
        return "jpeg"
    return norm


def _encode_pil(img: Image.Image, fmt: str, quality: int) -> tuple[bytes, str]:
    pil_fmt = _PIL_FORMATS[fmt]
    buf = io.BytesIO()
    if fmt == "jpeg":
        work = img.convert("RGB") if img.mode != "RGB" else img
        work.save(buf, format=pil_fmt, quality=quality)
        return buf.getvalue(), "image/jpeg"
    if fmt == "webp":
        work = img if img.mode in ("RGB", "RGBA") else img.convert("RGB")
        try:
            work.save(buf, format=pil_fmt, quality=quality)
            return buf.getvalue(), "image/webp"
        except (OSError, KeyError, ValueError):
            # Runtime fallback when WebP encoder is unavailable despite feature check.
            buf = io.BytesIO()
            rgb = img.convert("RGB") if img.mode != "RGB" else img
            rgb.save(buf, format="JPEG", quality=quality)
            return buf.getvalue(), "image/jpeg"
    # PNG fallback
    img.save(buf, format=pil_fmt)
    return buf.getvalue(), "image/png"


class ImageWireCache:
    """Thread-safe bounded LRU cache for encoded wire images."""

    def __init__(self, maxsize: int = DEFAULT_CACHE_MAXSIZE) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be > 0")
        self.maxsize = int(maxsize)
        self._lock = threading.Lock()
        self._entries: OrderedDict[CacheKey, EncodedWireImage] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0

    def encode(
        self,
        src: str | bytes | bytearray | memoryview,
        *,
        fmt: str = "jpeg",
        max_edge: int = 0,
        quality: int = 75,
        allow_downscale: bool = False,
    ) -> EncodedWireImage:
        """Return a cached or freshly encoded ``EncodedWireImage``.

        Downscaling ONLY happens when ``max_edge > 0`` AND ``allow_downscale=True``
        (pass ``allow_downscale=(coord_space == "normalized")`` for coordinate safety).
        """
        raw, src_mime = decode_image_input(src)
        target_fmt = _resolve_format(fmt)
        effective_max_edge = int(max_edge) if (allow_downscale and max_edge and int(max_edge) > 0) else 0
        clamped_quality = max(1, min(100, int(quality)))
        key: CacheKey = (len(raw), _blake2b_12(raw), target_fmt, effective_max_edge, clamped_quality)

        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                self.hits += 1
                return cached
            self.misses += 1

        encoded = self._encode_miss(raw, src_mime, target_fmt, effective_max_edge, clamped_quality)
        with self._lock:
            self._entries[key] = encoded
            self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)
        return encoded

    @staticmethod
    def _encode_miss(
        raw: bytes,
        src_mime: str,
        target_fmt: str,
        effective_max_edge: int,
        quality: int,
    ) -> EncodedWireImage:
        try:
            with Image.open(io.BytesIO(raw)) as img:
                width, height = img.size
                if effective_max_edge > 0 and max(width, height) > effective_max_edge:
                    scale = effective_max_edge / float(max(width, height))
                    new_w = max(1, round(width * scale))
                    new_h = max(1, round(height * scale))
                    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    out_bytes, out_mime = _encode_pil(resized, target_fmt, quality)
                    width, height = new_w, new_h
                else:
                    out_bytes, out_mime = _encode_pil(img, target_fmt, quality)
        except (UnidentifiedImageError, OSError):
            # Pass through non-decodable bytes (e.g. opaque mock payloads in unit tests).
            out_bytes = raw
            out_mime = src_mime or _FORMAT_MIMES.get(target_fmt, "image/jpeg")
            width, height = 0, 0

        b64 = base64.b64encode(out_bytes).decode("ascii")
        return EncodedWireImage(
            mime_type=out_mime,
            raw_bytes=out_bytes,
            b64=b64,
            width=width,
            height=height,
        )


DEFAULT_IMAGE_CACHE = ImageWireCache(maxsize=DEFAULT_CACHE_MAXSIZE)


def encode_wire_image(
    src: str | bytes | bytearray | memoryview,
    *,
    cache: ImageWireCache | None = None,
    fmt: str = "jpeg",
    max_edge: int = 0,
    quality: int = 75,
    allow_downscale: bool = False,
) -> EncodedWireImage:
    """Convenience wrapper using ``DEFAULT_IMAGE_CACHE`` when no cache is supplied."""
    target = cache if cache is not None else DEFAULT_IMAGE_CACHE
    return target.encode(
        src,
        fmt=fmt,
        max_edge=max_edge,
        quality=quality,
        allow_downscale=allow_downscale,
    )
