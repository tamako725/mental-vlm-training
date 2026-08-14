from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def resolve_media_path(path: str, base_dir: str = "") -> str:
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return str(candidate)
    bases: list[Path] = []
    if base_dir:
        base = Path(base_dir).resolve()
        bases.extend([base, *base.parents])
    bases.append(Path.cwd())
    for base in bases:
        resolved = base / candidate
        if resolved.exists():
            return str(resolved)
    return path


def find_media_tool(name: str) -> str | None:
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    if conda_prefix:
        prefix = Path(conda_prefix)
        candidates = [
            prefix / "Library" / "bin" / f"{name}.exe",
            prefix / "Scripts" / f"{name}.exe",
            prefix / "bin" / name,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    return shutil.which(name)


def require_ffmpeg() -> str:
    ffmpeg = find_media_tool("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for video inputs but was not found on PATH")
    return ffmpeg


def video_duration_seconds(path: str | Path) -> float:
    ffprobe = find_media_tool("ffprobe")
    if not ffprobe:
        return 0.0
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=nokey=1:noprint_wrappers=1",
        str(path),
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return float(result.stdout.strip() or 0.0)
    except Exception:
        return 0.0


def extract_video_frames_to_directory(
    path: str | Path,
    output_dir: str | Path,
    max_frames: int,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> tuple[list[str], list[float]]:
    ffmpeg = require_ffmpeg()
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    duration = video_duration_seconds(source)
    start = max(0.0, float(start_seconds))
    end = duration if end_seconds is None else min(duration, max(start, float(end_seconds)))
    window_duration = max(0.0, end - start)
    count = max(1, int(max_frames))
    timestamps = (
        [
            round(start + index * max(window_duration - 0.15, 0.0) / (count - 1), 2)
            for index in range(count)
        ]
        if window_duration > 0 and count > 1
        else [start]
    )
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    kept: list[float] = []
    for index, timestamp in enumerate(timestamps):
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{timestamp:.3f}",
            "-i",
            str(source),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ]
        try:
            result = subprocess.run(command, check=True, capture_output=True)
        except Exception:
            continue
        if not result.stdout:
            continue
        frame_path = target_dir / f"frame_{index:03d}_{timestamp:.2f}s.png"
        frame_path.write_bytes(result.stdout)
        paths.append(str(frame_path.resolve()))
        kept.append(timestamp)
    if not paths:
        raise RuntimeError(f"No frames could be decoded from video: {path}")
    return paths, kept


def extract_video_segment(
    path: str | Path,
    output_path: str | Path,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> str:
    ffmpeg = require_ffmpeg()
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    start = max(0.0, float(start_seconds))
    duration = None
    if end_seconds is not None:
        end = float(end_seconds)
        if end <= start:
            raise ValueError("end_seconds must be greater than start_seconds")
        duration = end - start
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(source),
    ]
    if duration is not None:
        command.extend(["-t", f"{duration:.3f}"])
    command.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(target),
        ]
    )
    subprocess.run(command, check=True, capture_output=True)
    if not target.is_file() or target.stat().st_size <= 0:
        raise RuntimeError(f"Video segment could not be created: {target}")
    return str(target.resolve())


def extract_audio_wav(
    path: str | Path,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> Path | None:
    """Extract mono 16 kHz audio for a future ASR stage."""

    ffmpeg = find_media_tool("ffmpeg")
    source = Path(path)
    if not ffmpeg or not source.is_file():
        return None
    out_dir = Path(tempfile.mkdtemp(prefix="mental_vlm_audio_"))
    target = out_dir / (source.stem + ".wav")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, float(start_seconds)):.3f}",
        "-i",
        str(source),
    ]
    if end_seconds is not None and float(end_seconds) > float(start_seconds):
        command.extend(["-t", f"{float(end_seconds) - float(start_seconds):.3f}"])
    command.extend(["-vn", "-ac", "1", "-ar", "16000", str(target)])
    try:
        subprocess.run(command, check=True, capture_output=True)
    except Exception:
        return None
    return target if target.is_file() and target.stat().st_size > 0 else None
