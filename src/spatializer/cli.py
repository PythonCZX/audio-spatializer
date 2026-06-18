"""CLI entrypoint for the video-driven 3D acoustic spatializer."""

from pathlib import Path
from typing import Optional
import typer

app = typer.Typer(add_completion=False, help="Video-driven 3D acoustic spatializer CLI.")


@app.command()
def process(
    video: Path = typer.Option(..., "--video", help="Input video file path."),
    audio: Path = typer.Option(..., "--audio", help="Input dry mono audio WAV path."),
    output: Path = typer.Option(..., "--output", help="Output spatialized MP4 path."),
    fov: float = typer.Option(60.0, "--fov", help="Camera horizontal FOV in degrees."),
    ref_width: float = typer.Option(1.0, "--ref-width", help="Reference target width in meters."),
    sofa: Path = typer.Option(Path("assets/kemar_hrtf.sofa"), "--sofa", help="Path to SOFA HRIR file."),
    target_lufs: float = typer.Option(-16.0, "--target-lufs", help="Target integrated loudness (LUFS)."),
    hud: bool = typer.Option(False, "--hud/--no-hud", help="Render diagnostic HUD overlay."),
    trajectory_out: Optional[Path] = typer.Option(None, "--trajectory-out", help="Optional trajectory JSON output."),
    bbox: Optional[str] = typer.Option(None, "--bbox", help="Optional initial bbox 'x,y,w,h'."),
    block_size: int = typer.Option(256, "--block-size", help="DSP processing block size in samples."),
) -> None:
    """Process input video and mono audio into a binaural spatialized MP4."""
    raise NotImplementedError("Spatializer pipeline is not yet implemented.")


def main() -> None:
    app()
