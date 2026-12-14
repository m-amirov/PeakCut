"""Bounded, exact CFR frame evidence shared by caption and subject checks."""
from __future__ import annotations

import re
import subprocess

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
