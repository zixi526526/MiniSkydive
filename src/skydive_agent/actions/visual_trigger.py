"""Local, edge-triggered change detection for a temporary visual binding."""

from PIL import Image, ImageChops


class VisualTrigger:
    """Watch a box with center and half-extents in thousandths of each axis.

    Threshold is the mean strongest RGB channel change, scaled to [0, 1].
    The latest score is available even for suppressed edges.
    A return below half threshold rearms the detector. Edges during cooldown
    are consumed so a held change cannot produce a delayed action.
    """

    def __init__(
        self,
        x: int,
        y: int,
        radius: int,
        *,
        threshold: float = 0.16,
        cooldown_ms: int = 250,
    ):
        if not (0 <= x <= 1000 and 0 <= y <= 1000 and 0 < radius <= 1000):
            raise ValueError("Expected center in 0..1000 and radius in 1..1000")
        if not 0 < threshold <= 1 or cooldown_ms < 0:
            raise ValueError("Invalid threshold or cooldown")
        self._x, self._y, self._radius = x, y, radius
        self._threshold = threshold
        self._cooldown = cooldown_ms / 1000
        self.reset()

    def reset(self) -> None:
        self.score = 0.0
        self._size = None
        self._baseline = None
        self._active = False
        self._ready_at = float("-inf")

    def update(self, image: Image.Image, now: float) -> bool:
        """Sample one frame at monotonic time now (seconds)."""
        if image.size != self._size:
            self.reset()
            self._size = image.size
            w, h = image.size
            x, y, r = self._x, self._y, self._radius
            self._box = (
                max(0, (x - r) * w // 1000),
                max(0, (y - r) * h // 1000),
                min(w, ((x + r) * w + 999) // 1000),
                min(h, ((y + r) * h + 999) // 1000),
            )

        patch = image.crop(self._box).convert("RGB")
        # Average before differencing to reduce fine noise and bound work.
        patch.thumbnail((64, 64), Image.Resampling.BOX)
        if self._baseline is None:
            self._baseline = patch
            return False

        red, green, blue = ImageChops.difference(patch, self._baseline).split()
        peak = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        # Weight by area so a few high-contrast cursor pixels have little effect.
        total = sum(i * count for i, count in enumerate(peak.histogram()))
        self.score = total / (255 * peak.width * peak.height)
        if self._active:
            if self.score <= self._threshold / 2:
                self._active = False
            return False
        if self.score < self._threshold:
            return False
        self._active = True
        if now < self._ready_at:
            return False
        self._ready_at = now + self._cooldown
        return True
