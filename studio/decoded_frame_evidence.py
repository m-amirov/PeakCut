"""Bounded, exact CFR frame evidence shared by caption and subject checks."""
from __future__ import annotations

import re
import subprocess
from fractions import Fraction

import numpy as np

WIDTH, HEIGHT = 540, 960
MAX_FRAMES = 24


def read_frames(path, indices, *, ffmpeg="ffmpeg", timeout=90):
    indices = sorted(set(indices))
    if not indices or len(indices) > MAX_FRAMES or any(type(n) is not int or n < 0 for n in indices):
        raise ValueError("invalid bounded frame selection")
    # Select by decoded frame index, not approximate input seek timestamps.
    select = "+".join(f"eq(n\\,{n})" for n in indices)
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-threads", "2", "-i", str(path),
           "-map", "0:v:0", "-an", "-sn", "-dn", "-filter_threads", "1",
           "-vf", f"select={select},scale={WIDTH}:{HEIGHT}:flags=area,format=rgb24",
           "-fps_mode", "passthrough", "-frames:v", str(len(indices)),
           "-c:v", "rawvideo", "-threads", "1", "-f", "rawvideo", "pipe:1"]
    result = subprocess.run(cmd, capture_output=True, timeout=timeout, check=True)
    frame_bytes = WIDTH * HEIGHT * 3
    if len(result.stdout) != len(indices) * frame_bytes:
        raise ValueError("decoded frame count mismatch")
    frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape(len(indices), HEIGHT, WIDTH, 3)
    return dict(zip(indices, frames))


def video_stream_sha256(path, *, ffmpeg="ffmpeg", timeout=30):
    """Hash the actual encoded video packets, independent of audio/container."""
    result = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
                             "-map", "0:v:0", "-c:v", "copy", "-f", "hash",
                             "-hash", "sha256", "pipe:1"], capture_output=True,
                            text=True, timeout=timeout, check=True)
    match = re.fullmatch(r"SHA256=([a-fA-F0-9]{64})", result.stdout.strip())
    if not match:
        raise ValueError("video stream hash unavailable")
    return match.group(1).lower()


def frame_clock(path, *, ffprobe="ffprobe", timeout=30):
    """Return the encoded CFR clock used by bounded decoded-frame evidence."""
    result = subprocess.run(
        [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames,nb_frames,avg_frame_rate,r_frame_rate,duration,width,height",
         "-of", "default=noprint_wrappers=1:nokey=0", str(path)],
        capture_output=True, text=True, timeout=timeout, check=True)
    values = {}
    for line in result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator:
            values[key.strip()] = value.strip()
    frame_value = values.get("nb_read_frames") or values.get("nb_frames")
    try:
        frame_count = int(frame_value or 0)
        rate = Fraction(values.get("avg_frame_rate") or values.get("r_frame_rate") or "0/1")
        fps = float(rate)
        duration = float(values.get("duration") or 0.0)
        width = int(values.get("width") or 0)
        height = int(values.get("height") or 0)
    except (TypeError, ValueError, ZeroDivisionError):
        raise ValueError("encoded frame clock unavailable")
    if frame_count < 1 or fps <= 0 or width <= 0 or height <= 0:
        raise ValueError("encoded frame clock unavailable")
    return {"frame_count": frame_count, "fps": round(fps, 9),
            "duration": round(duration, 9), "width": width, "height": height}
