"""
sampler/ffmpeg_extractor.py
────────────────────────────
ADR-002: Event-Driven Frame Sampling — FFmpegExtractor

Given an ExtractionRequest (session_id, trigger_timestamp_ms, window config),
locates the correct video chunk(s) on disk, calls FFmpeg to extract the
requested frames, and returns a serialisable result dict.

Prototype storage: local filesystem under LOCAL_VIDEO_DIR / session_id /
Production:        same interface, but video paths come from Cloudflare R2
                   (pre-signed URLs fetched before extraction).

FFmpeg is invoked via subprocess — no Python bindings needed.
"""

from __future__ import annotations

import os
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)


# ─────────────────────────────────────────────
# Request / Result types
# ─────────────────────────────────────────────

@dataclass
class ExtractionRequest:
    extraction_id: str
    session_id: str
    trigger_event_id: str
    trigger_event_type: str
    trigger_timestamp_ms: int
    window_before_ms: int
    window_after_ms: int
    frame_count: int
    priority: str


@dataclass
class ExtractedFrame:
    frame_path: str
    frame_timestamp_ms: int
    offset_from_event_ms: int  # negative = before event


# ─────────────────────────────────────────────
# Extractor
# ─────────────────────────────────────────────

class FFmpegExtractor:
    """
    Wraps FFmpeg subprocess calls to extract specific frames from video files.

    Frame naming convention:
        {frames_dir}/{session_id}/{extraction_id}/frame_{N:04d}.jpg

    Timestamp mapping:
        Given trigger at T ms, window [T - before_ms .. T + after_ms],
        frames are evenly spaced across that window.
    """

    def __init__(self) -> None:
        self.video_dir = Path(
            os.getenv("LOCAL_VIDEO_DIR", "./session_data/videos")
        )
        self.frames_dir = Path(
            os.getenv("LOCAL_FRAMES_DIR", "./session_data/frames")
        )
        self._ffmpeg = self._find_ffmpeg()

    def _find_ffmpeg(self) -> str:
        import shutil
        path = shutil.which("ffmpeg")
        if path:
            return path
        # Common install locations
        for candidate in ["/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"]:
            if Path(candidate).exists():
                return candidate
        logger.warning(
            "ffmpeg not found on PATH — frame extraction will use placeholder frames"
        )
        return "ffmpeg"

    def _locate_video(self, session_id: str, timestamp_ms: int) -> Path | None:
        """
        Find the video chunk file that contains the given timestamp.
        Chunks are named chunk_00000.webm, chunk_00001.webm, …
        Each chunk is assumed to be VIDEO_CHUNK_DURATION_S seconds long (default 10s).
        """
        session_dir = self.video_dir / session_id
        if not session_dir.exists():
            logger.warning("No video dir for session", session_id=session_id)
            return None

        chunk_duration_ms = int(
            os.getenv("VIDEO_CHUNK_DURATION_S", "10")
        ) * 1000

        # Find earliest chunk timestamp from directory listing
        chunks = sorted(session_dir.glob("chunk_*.webm"))
        if not chunks:
            return None

        # Use chunk index derived from timestamp (relative to session start)
        # In prototype: session start is approximated from first chunk mtime
        session_start_ms = int(chunks[0].stat().st_mtime * 1000)
        relative_ms = max(0, timestamp_ms - session_start_ms)
        chunk_index = relative_ms // chunk_duration_ms
        target = session_dir / f"chunk_{chunk_index:05d}.webm"

        if target.exists():
            return target

        # Fallback to latest available chunk
        logger.debug(
            "Exact chunk not found, falling back to latest",
            session_id=session_id,
            chunk_index=chunk_index,
        )
        return chunks[-1]

    def _extract_frames_ffmpeg(
        self,
        video_path: Path,
        output_dir: Path,
        start_s: float,
        duration_s: float,
        frame_count: int,
    ) -> list[Path]:
        """
        Call FFmpeg to extract `frame_count` frames from video_path
        starting at start_s seconds, over duration_s seconds.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        output_pattern = str(output_dir / "frame_%04d.jpg")

        # fps = frames / duration  (at least 0.5 fps)
        fps = max(0.5, frame_count / max(duration_s, 0.1))

        cmd = [
            self._ffmpeg,
            "-y",                         # overwrite
            "-ss", str(max(0.0, start_s)),
            "-i", str(video_path),
            "-t", str(duration_s),
            "-vf", f"fps={fps:.3f}",
            "-q:v", "3",                  # JPEG quality 1-31, lower = better
            "-frames:v", str(frame_count),
            output_pattern,
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode != 0:
                logger.error(
                    "FFmpeg failed",
                    stderr=result.stderr[-500:],
                    video=str(video_path),
                )
                return []
        except subprocess.TimeoutExpired:
            logger.error("FFmpeg timed out", video=str(video_path))
            return []
        except FileNotFoundError:
            logger.error("FFmpeg binary not found — install ffmpeg")
            return []

        return sorted(output_dir.glob("frame_*.jpg"))

    def _create_placeholder_frames(
        self, output_dir: Path, frame_count: int
    ) -> list[Path]:
        """
        Creates tiny placeholder JPEG files when no real video is available.
        Allows the rest of the pipeline to run without real session data.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        placeholders = []
        # Minimal valid 1×1 white JPEG
        tiny_jpeg = bytes([
            0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00,
            0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB,
            0x00, 0x43, 0x00, 0x08, 0x06, 0x06, 0x07, 0x06, 0x05, 0x08, 0x07,
            0x07, 0x07, 0x09, 0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D, 0x0C, 0x0B,
            0x0B, 0x0C, 0x19, 0x12, 0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E,
            0x1D, 0x1A, 0x1C, 0x1C, 0x20, 0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C,
            0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29, 0x2C, 0x30, 0x31, 0x34, 0x34,
            0x34, 0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32, 0x3C, 0x2E, 0x33, 0x34,
            0x32, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01,
            0x01, 0x11, 0x00, 0xFF, 0xC4, 0x00, 0x1F, 0x00, 0x00, 0x01, 0x05,
            0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
            0x09, 0x0A, 0x0B, 0xFF, 0xC4, 0x00, 0xB5, 0x10, 0x00, 0x02, 0x01,
            0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05, 0x04, 0x04, 0x00, 0x00,
            0x01, 0x7D, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
            0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32,
            0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1,
            0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18,
            0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36,
            0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
            0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64,
            0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77,
            0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A,
            0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4,
            0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
            0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8,
            0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
            0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1,
            0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0xFF, 0xDA,
            0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0xFB, 0xD4, 0xFF,
            0xD9,
        ])
        for i in range(frame_count):
            p = output_dir / f"frame_{i + 1:04d}.jpg"
            p.write_bytes(tiny_jpeg)
            placeholders.append(p)
        return placeholders

    # ── Public interface ──────────────────────────────────────────────────────

    def extract(self, req: ExtractionRequest) -> dict:
        """
        Main entry point called by consumer.py.
        Returns a dict suitable for publishing to Kafka frames topic.
        """
        t0 = time.monotonic()

        output_dir = self.frames_dir / req.session_id / req.extraction_id
        total_window_ms = req.window_before_ms + req.window_after_ms
        start_trigger_ms = req.trigger_timestamp_ms - req.window_before_ms

        video_path = self._locate_video(req.session_id, req.trigger_timestamp_ms)

        if video_path:
            # Compute offset from video file start
            session_dir = self.video_dir / req.session_id
            chunks = sorted(session_dir.glob("chunk_*.webm"))
            session_start_ms = int(chunks[0].stat().st_mtime * 1000) if chunks else 0
            start_s = max(0.0, (start_trigger_ms - session_start_ms) / 1000.0)
            duration_s = total_window_ms / 1000.0

            frame_paths = self._extract_frames_ffmpeg(
                video_path=video_path,
                output_dir=output_dir,
                start_s=start_s,
                duration_s=duration_s,
                frame_count=req.frame_count,
            )
        else:
            frame_paths = []

        # Fall back to placeholder frames if no video or FFmpeg failed
        if not frame_paths:
            logger.info(
                "Using placeholder frames (no video available)",
                session_id=req.session_id,
                extraction_id=req.extraction_id,
            )
            frame_paths = self._create_placeholder_frames(output_dir, req.frame_count)

        # Build frame list with timestamps
        frames = []
        n = len(frame_paths)
        for i, fp in enumerate(frame_paths):
            if n > 1:
                fraction = i / (n - 1)
            else:
                fraction = 0.5
            frame_ts = int(start_trigger_ms + fraction * total_window_ms)
            offset = frame_ts - req.trigger_timestamp_ms
            frames.append(
                {
                    "frame_path": str(fp),
                    "frame_timestamp_ms": frame_ts,
                    "offset_from_event_ms": offset,
                }
            )

        elapsed_ms = int((time.monotonic() - t0) * 1000)

        logger.info(
            "Extraction complete",
            extraction_id=req.extraction_id,
            session_id=req.session_id,
            frames=len(frames),
            elapsed_ms=elapsed_ms,
        )

        return {
            "extraction_id": req.extraction_id,
            "session_id": req.session_id,
            "trigger_event_id": req.trigger_event_id,
            "trigger_event_type": req.trigger_event_type,
            "trigger_timestamp_ms": req.trigger_timestamp_ms,
            "frames": frames,
            "priority": req.priority,
            "extraction_latency_ms": elapsed_ms,
        }
