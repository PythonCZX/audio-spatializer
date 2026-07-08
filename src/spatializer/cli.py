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
    video_pos: Optional[Path] = typer.Argument(None, help="Input video file path."),
    audio_pos: Optional[Path] = typer.Argument(None, help="Input dry mono audio WAV path."),
    video: Optional[Path] = typer.Option(None, "--video", help="Input video file path."),
    audio: Optional[Path] = typer.Option(None, "--audio", help="Input dry mono audio WAV path."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output spatialized MP4 path."),
    fov: float = typer.Option(60.0, "--fov", help="Camera horizontal FOV in degrees."),
    ref_width: float = typer.Option(1.0, "--ref-width", help="Reference target width in meters."),
    sofa: Path = typer.Option(Path("assets/kemar_hrtf.sofa"), "--sofa", "--hrtf", help="Path to SOFA HRIR file."),
    target_lufs: float = typer.Option(-16.0, "--target-lufs", help="Target integrated loudness (LUFS)."),
    hud: bool = typer.Option(False, "--hud/--no-hud", help="Render diagnostic HUD overlay."),
    trajectory_out: Optional[Path] = typer.Option(None, "--trajectory-out", help="Optional trajectory JSON output."),
    bbox: Optional[str] = typer.Option(None, "--bbox", help="Optional initial bbox 'x,y,w,h'."),
    block_size: int = typer.Option(256, "--block-size", help="DSP processing block size in samples."),
) -> None:
    """Process input video and mono audio into a binaural spatialized MP4."""
    video_path = video if video is not None else video_pos
    audio_path = audio if audio is not None else audio_pos
    if video_path is None or audio_path is None or output is None:
        raise typer.BadParameter("Must supply video, audio, and --output/-o (either positionally or via --video/--audio).")

    init_bbox = _parse_bbox(bbox)

    # 1. Vision tracking + 6-state Kalman kinematics strictly from video pixels
    detections, meta = _track_video(video_path, init_bbox=init_bbox)
    trajectory = extract_smooth_trajectory(
        detections=detections,
        fps=meta.fps,
        frame_width=meta.width,
        frame_height=meta.height,
        fov_x_deg=fov,
        ref_width_m=ref_width,
    )

    if trajectory_out is not None:
        _write_trajectory_json(
            trajectory_out,
            trajectory,
            fps=meta.fps,
            width=meta.width,
            height=meta.height,
            fov_x_deg=fov,
        )

    # 2. Demux 48 kHz float32 mono PCM and run streaming DSP engine
    mono_pcm = read_mono_audio(audio_path, sample_rate=48000)
    dsp_cfg = SpatializerDSPConfig(
        sofa_path=sofa,
        sample_rate=48000,
        block_size=block_size,
        ref_distance_m=1.0,
    )
    engine = SpatializerDSPEngine(dsp_cfg)
    stereo_pcm = engine.process(mono_pcm, trajectory)

    # 3. Mux output MP4 via FFmpeg pipes with two-pass loudnorm (and optional HUD)
    hud_iter: Optional[Iterator[np.ndarray]] = None
    if hud:
        def _hud_generator() -> Iterator[np.ndarray]:
            for idx, frame in enumerate(stream_video_frames(video_path, meta)):
                s = trajectory[min(idx, len(trajectory) - 1)]
                det = detections[min(idx, len(detections) - 1)]
                yield render_hud_frame(frame, s, det.bbox, fov_x_deg=fov)

        hud_iter = _hud_generator()

    mux_binaural_output(
        video_path=video_path,
        stereo_pcm=stereo_pcm,
        output_path=output,
        sample_rate=48000,
        target_lufs=target_lufs,
        hud_frames=hud_iter,
        video_meta=meta if hud else None,
    )


def main() -> None:
    """Console script entrypoint."""
    app()


if __name__ == "__main__":
    main()
