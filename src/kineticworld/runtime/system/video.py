"""Video writer: pipes frames to FFmpeg using NVENC or VideoToolbox when available, otherwise libx264 or OpenCV mp4v. H.264 output is suitable for browsers and media players."""

from __future__ import annotations

import shutil
import subprocess

import cv2
import numpy as np


def _encoders() -> str:
    try:
        return subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10
        ).stdout
    except Exception:
        return ""


def _select_ffmpeg_codec(prefer, size, fps):
    import logging

    logger = logging.getLogger(__name__)

    if not shutil.which("ffmpeg"):
        return None

    try:
        enc = _encoders() or ""
    except (OSError, subprocess.SubprocessError):
        enc = ""

    candidates = []

    if prefer in ("auto", "nvenc") and "h264_nvenc" in enc:
        candidates.append(["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "20"])

    if prefer in ("auto", "videotoolbox") and "h264_videotoolbox" in enc:
        candidates.append(["-c:v", "h264_videotoolbox", "-q:v", "65"])

    candidates.append(["-c:v", "libx264", "-preset", "medium", "-crf", "20"])

    width, height = size
    frame = bytes(width * height * 3)

    for codec in candidates:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            *codec,
            "-frames:v",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "null",
            "-",
        ]

        try:
            result = subprocess.run(
                cmd, input=frame, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=15
            )

            if result.returncode == 0:
                logger.info("Video encoder verified: %s", codec[1])
                return codec

            logger.warning(
                "Video encoder %s unavailable: %s",
                codec[1],
                result.stderr.decode(errors="replace")[-400:],
            )

        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("Video encoder %s unavailable: %s", codec[1], exc)

    logger.warning("No usable FFmpeg encoder; using OpenCV")
    return None


class VideoWriter:
    def __init__(self, path: str, fps: float, size: tuple[int, int], prefer: str = "auto"):
        self.size = size
        self.proc = None
        self.cv = None
        codec = _select_ffmpeg_codec(prefer, size, fps)
        if codec is not None:
            self.codec = codec[1]
            self.proc = subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    f"{size[0]}x{size[1]}",
                    "-r",
                    f"{fps}",
                    "-i",
                    "-",
                    *codec,
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    path,
                ],
                stdin=subprocess.PIPE,
            )
        else:
            self.codec = "mp4v"
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame_bgr: np.ndarray) -> None:
        if self.proc is not None:
            rc = self.proc.poll()
            if rc is not None:
                raise RuntimeError(f"VideoWriter ffmpeg exited unexpectedly with code {rc}")
            try:
                self.proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
            except OSError as exc:
                raise RuntimeError(f"VideoWriter ffmpeg pipe write failed: {exc}") from exc
        elif self.cv is not None:
            self.cv.write(frame_bgr)
        else:
            raise RuntimeError("VideoWriter called after release")

    def release(self) -> None:
        if self.proc is not None:
            proc = self.proc
            self.proc = None
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        elif self.cv is not None:
            cv = self.cv
            self.cv = None
            cv.release()
