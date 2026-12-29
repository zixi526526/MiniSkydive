import io
import json
from dataclasses import fields, replace
from pathlib import Path
from threading import Event, current_thread

import numpy as np
import pytest
from PIL import Image

from skydive_agent.context.history_store import HistoryStore
from skydive_agent.types import ScreenFrame, masked_frame_diff


def make_frame(seq=1, pixels=None):
    image = Image.new("RGB", (128, 72), "white") if pixels is None else Image.fromarray(pixels)
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return ScreenFrame(
        buf.getvalue(),
        *image.size,
        seq=seq,
        ts=1700000000.125 + seq,
        mime_type="image/png",
        display_bounds=(0, 0, 1920, 1080),
        display_id="1",
    )


def test_cache_preserves_value_semantics():
    frame = make_frame()
    other = replace(frame)
    original = repr(frame), hash(frame)
    assert frame.data_url().startswith("data:image/png;base64,")
    assert frame.data_url() is frame.__dict__["_cached_data_url"]
    thumb = frame.thumb_gray_64x36()
    assert thumb is frame.thumb_gray_64x36()
    assert thumb.shape == (36, 64) and thumb.dtype == np.int16
    assert np.all(thumb == 255)
    small = frame.downscale_cached(64)
    assert small is frame.downscale_cached(64, 65)
    assert (small.width, small.height, small.seq, small.ts) == (64, 36, frame.seq, frame.ts)
    assert (small.display_bounds, small.display_id) == (frame.display_bounds, frame.display_id)
    assert small.mime_type == "image/jpeg" and small.saved_path is None
    assert frame.downscale_cached(64, 80) is not small
    frame.downscale_cached(32)
    assert len(frame._downscale_cache) == 2
    assert frame.downscale_cached(128) is frame
    assert frame == other and (repr(frame), hash(frame)) == original
    assert set(vars(other)) == {f.name for f in fields(frame)}


def test_mask_threshold_roi_and_invalid_data():
    pixels = np.zeros((36, 64), dtype=np.uint8)
    prev = make_frame(pixels=pixels)
    pixels[0] = 255
    pixels[1] = 14
    pixels[27:, 16:48] = 15
    curr = make_frame(pixels=pixels)
    assert masked_frame_diff(curr, prev) == pytest.approx(9 * 32 / (35 * 64))
    assert masked_frame_diff(prev, curr, roi_norm=(.5, .875, .25, .125)) == 1
    assert masked_frame_diff(prev, curr, roi_norm=(0, 0, .2, .01)) == 0
    assert masked_frame_diff(prev, curr, threshold=16) == 0
    bad = ScreenFrame(b"bad", 128, 72)
    assert bad.thumb_gray_64x36() is None
    assert bad.downscale_cached(32) is bad
    assert masked_frame_diff(None, curr) == masked_frame_diff(bad, curr) == 1


@pytest.fixture
def store(tmp_path):
    history = HistoryStore(tmp_path)
    yield history
    history.close()


def events(store):
    return [json.loads(line) for line in store.events_path.read_text().splitlines()]


def test_fifo_and_overload(store, monkeypatch):
    assert store._io_executor is None
    started, release = Event(), Event()
    original = store.save_frame
    workers = set()

    def blocked(frame, *, label):
        workers.add(current_thread().name)
        started.set()
        if not release.wait(5):
            raise OSError("test timeout")
        return original(frame, label=label)

    monkeypatch.setattr(store, "save_frame", blocked)
    frame = make_frame()
    try:
        saved = store.save_frame_async(frame, label="initial")
        assert started.wait(2)
        store.flush(timeout_s=0)
        assert not Path(saved.saved_path).exists()
        for seq in range(2, 68):
            label = {2: "watch", 3: "after_step_1", 4: "during_think"}.get(seq, "watch")
            store.save_frame_async(replace(frame, seq=seq), label=label)
        assert len(store._pending_futures) == 64
    finally:
        release.set()
    store.close()
    assert not store._pending_futures and store._io_executor is None
    assert len(workers) == 1 and workers.pop().startswith("skydive-io")
    assert Path(saved.saved_path).read_bytes() == frame.jpeg_bytes
    expected = [1, 3, *range(6, 68)]
    assert [e["seq"] for e in events(store)] == expected
    lines = store.history_path.read_text().splitlines()
    assert [int(line.split("seq=")[1].split()[0]) for line in lines if "seq=" in line] == expected


def test_disk_failure_and_read_barriers(store, monkeypatch):
    original = store.save_frame

    def fail_once(frame, *, label):
        if frame.seq == 1:
            raise OSError("disk full")
        return original(frame, label=label)

    monkeypatch.setattr(store, "save_frame", fail_once)
    store.save_frame_async(make_frame())
    store.save_frame_async(make_frame(2))
    assert store.time_bounds()
    store.save_frame_async(make_frame(3))
    assert "screenshots=2" in store.session_index()
    saved = store.save_frame_async(ScreenFrame(b"jpeg", 1, 1, seq=4))
    result = store.recall_window(range_kind="seq", range_start=4, range_end=4)
    assert result.total_matched_frames == 1
    assert Path(saved.saved_path).read_bytes() == b"jpeg"
    assert [e["seq"] for e in events(store)] == [2, 3, 4]
