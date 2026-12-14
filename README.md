# Acoustic Spatializer

https://github.com/user-attachments/assets/985c47e4-a76a-4c23-aaee-b8647bb5a10e

Acoustic Spatializer tracks a moving target in video and runs a physically derived 3D binaural audio pipeline. It features:
- Fractional-delay Doppler shifting
- Distance-based air absorption
- Inverse-square attenuation
- SOFA HRTF convolution computed from the object's estimated trajectory.

Audio Spatializer is built in Python with OpenCV and FFmpeg. It streams raw frames and PCM audio through subprocess pipes without writing intermediate files to disk. Verified against a synthetic corpus with prescribed kinematics, ensuring precise object tracking accuracy, physically accurate Doppler frequency shifts, and non-zero interaural time delays free of clipping or zipper artifacts.

## Requirements

* Python 3.10+
* FFmpeg

## Usage

```bash
pip install -e .
spatializer <video> <audio> --hrtf <path.sofa> -o <output.mp4> [--hud]
```

## Attribution
Demo video uses footage by Matti Blume ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:18._ADAC_Stormarn_Classic,_Luetjensee_(P1045374).webm), CC BY-SA 4.0).

## License
MIT
