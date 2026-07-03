"""CLI entrypoint for the video-driven 3D acoustic spatializer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np
import typer

from spatializer.dsp.engine import SpatializerDSPConfig, SpatializerDSPEngine
from spatializer.hud import render_hud_frame
from spatializer.media_io import (
    mux_binaural_output,
    probe_video,
    read_mono_audio,
    stream_video_frames,
)
from spatializer.vision.kinematics import TrajectorySample, extract_smooth_trajectory
from spatializer.vision.tracker import Detection, ObjectTracker

app = typer.Typer(add_completion=False, help="Video-driven 3D acoustic spatializer CLI.")


def _parse_bbox(bbox_str: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    if bbox_str is None:
        return None
    parts = [float(p.strip()) for p in bbox_str.split(",")]
    if len(parts) != 4:
        raise typer.BadParameter("--bbox must have 4 comma-separated numbers: x,y,w,h")
    return parts[0], parts[1], parts[2], parts[3]


def _track_video(
    video_path: Path,
    init_bbox: Optional[Tuple[float, float, float, float]],
) -> Tuple[List[Detection], object]:
    meta = probe_video(video_path)
    tracker = ObjectTracker(init_bbox=init_bbox)
    detections: List[Detection] = []

    frame_iter = stream_video_frames(video_path, meta)
    try:
        first = next(frame_iter)
    except StopIteration:
        raise RuntimeError(f"Video {video_path} contains zero frames")

    second = next(frame_iter, None)
    detections.append(tracker.update(first, next_frame=second))
    if second is not None:
        detections.append(tracker.update(second))
    for frame in frame_iter:
        detections.append(tracker.update(frame))

    return detections, meta


def _write_trajectory_json(
    path: Path,
    trajectory: List[TrajectorySample],
    fps: float,
    width: int,
    height: int,
    fov_x_deg: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fps": fps,
        "width": width,
        "height": height,
        "fov_x_deg": fov_x_deg,
        "frames": [
            {
                "t": s.t,
                "x": s.x,
                "y": s.y,
                "z": s.z,
                "vx": s.vx,
                "vy": s.vy,
                "vz": s.vz,
                "r": s.r,
                "theta": s.theta,
                "phi": s.phi,
                "v_r": s.v_r,
            }
            for s in trajectory
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

@app.command()
def process(
    video: Path = typer.Option(..., '--video'),
    audio: Path = typer.Option(..., '--audio'),
    output: Path = typer.Option(..., '--output'),
) -> None:
    detections, meta = _track_video(video, init_bbox=None)
    _ = extract_smooth_trajectory(detections, meta.fps, meta.width, meta.height, 60.0, 1.0)
    raise NotImplementedError('DSP wiring pending')


def main() -> None:
    app()
