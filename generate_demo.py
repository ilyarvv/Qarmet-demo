#!/usr/bin/env python3
"""Generate two synthetic metal-strip videos and zero-based frame labels."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

WIDTH, HEIGHT, FPS = 640, 360, 12
ROI = (40, 65, 600, 295)
LAYOUT = [
    ("clean", 24), ("scratch", 36), ("clean", 24),
    ("pits", 36), ("glare", 36), ("clean", 12),
    ("offline", 24), ("clean", 24),
]
SEEDS = {"setup": 1407, "sample": 2153}
Y, X = np.ogrid[:HEIGHT, :WIDTH]


def make_frames(seed: int):
    rng = np.random.default_rng(seed)
    brush = rng.normal(0, 2.3, (HEIGHT, 1)).astype(np.float32)
    fine = rng.normal(0, 1, (HEIGHT, WIDTH)).astype(np.float32)
    x0 = int(rng.integers(146, 192))
    x1 = x0 + int(rng.integers(221, 254))
    y0 = int(rng.integers(151, 177))
    slope = rng.choice((-1, 1)) * rng.uniform(0.025, 0.056)
    pit_x = int(rng.integers(255, 313))
    pit_y = int(rng.integers(149, 176))
    pits = [
        (pit_x + dx, pit_y + dy, int(rng.integers(6, 10)))
        for dx, dy in ((0, 1), (29, -11), (51, 9), (14, 26), (43, 35))
    ]
    light_x = int(rng.integers(290, 340))
    light_y = int(rng.integers(165, 202))
    frame = 0
    for label, length in LAYOUT:
        scene_start = frame
        for n in range(length):
            if label == "offline":
                yield np.zeros((HEIGHT, WIDTH), dtype=np.uint8), None
                frame += 1
                continue
            shift = int((n - length / 2) / 4)
            texture = np.roll(fine, frame // 2, axis=1)
            background = (
                149.0 + 8 * np.sin((X - frame * 1.8) / 84.0)
                + 6 * np.cos((Y + frame * 0.27) / 47.0)
                + brush + 3 * texture
                + rng.normal(0, 1.5, (HEIGHT, WIDTH)).astype(np.float32)
            )
            x = X - shift
            if label == "scratch":
                line = y0 + slope * (x - x0) + 1.65 * np.sin((x - x0) / 41)
                edge = np.clip(np.minimum(x - x0, x1 - x) / 12, 0, 1)
                dark = np.exp(-0.5 * ((Y - line) / 1.65) ** 2) * edge
                highlight = np.exp(-0.5 * ((Y - line - 3.6) / 0.72) ** 2) * edge
                background += 16 * highlight - 92 * dark
            elif label == "pits":
                for cx, cy, radius in pits:
                    # A weak opposite rim makes these resemble shallow depressions.
                    d = np.hypot(x - cx, Y - cy)
                    dark = 1 / (1 + np.exp(np.minimum((d - (radius - 0.7)) * 2, 60)))
                    rim = np.exp(-0.5 * ((d - radius - 1.1) / 0.9) ** 2)
                    background += 12 * rim - 91 * dark
            elif label == "glare":
                # Saturated strip spans substantially more than 12% of ROI.
                x_dist = (X - light_x - 2 * shift) / 146
                y_dist = (Y - light_y) / 107
                beam = 215 * np.exp(-0.5 * (x_dist ** 4 + y_dist ** 4))
                background += beam
            outside = (X < 29) | (X >= 611) | (Y < 47) | (Y >= 313)
            background[outside] = np.clip(40 + background[outside] * 0.10, 0, 255)
            # Upper/lower strip edge is visible but stays outside the fixed ROI.
            edge_rows = ((Y >= 47) & (Y < 51)) | ((Y >= 309) & (Y < 313))
            background[edge_rows[:, 0], 29:611] = 190
            yield np.clip(background, 0, 255).astype(np.uint8), None
            frame += 1
        scene = {"start": scene_start, "end": frame, "label": label}
        drift = length // 8 + 1
        if label == "scratch":
            yy = np.array([y0, y0 + slope * (x1 - x0)])
            lo, hi = int(yy.min()) - 5, int(yy.max()) + 7
            scene["bbox"] = [x0 - drift, lo, x1 - x0 + drift * 2 + 1, hi - lo]
        if label == "pits":
            boxes = [
                [cx - r - drift, cy - r, 2 * (r + drift) + 1, 2 * r + 1]
                for cx, cy, r in pits
            ]
            scene["bboxes"] = boxes
            l, t = min(b[0] for b in boxes), min(b[1] for b in boxes)
            r, b = max(b[0]+b[2] for b in boxes), max(b[1]+b[3] for b in boxes)
            scene["bbox"] = [l, t, r-l, b-t]
        yield None, scene


def write_video(directory: Path, name: str, ffmpeg: str) -> None:
    video = directory / f"{name}.mp4"
    partial = directory / f"{name}.generated.mp4"
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "gray", "-video_size", f"{WIDTH}x{HEIGHT}",
        "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(partial),
    ]
    scenes = []
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            assert encoder.stdin
            for image, scene in make_frames(SEEDS[name]):
                if scene is not None:
                    scenes.append(scene)
                else:
                    assert image is not None
                    encoder.stdin.write(image.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(f"FFmpeg failed creating {name}; verify libx264 availability")
        partial.replace(video)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    annotation = {
        "source": "synthetic, generated; no Qarmet footage",
        "seed": SEEDS[name], "clip": name, "fps": FPS,
        "width": WIDTH, "height": HEIGHT, "roi_xyxy": ROI, "scenes": scenes,
    }
    (directory / f"{name}.json").write_text(
        json.dumps(annotation, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{video}: {scenes[-1]['end']} frames at {FPS} fps")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("FFmpeg with libx264 support is required for generation")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in SEEDS:
        write_video(args.output, name, ffmpeg)


if __name__ == "__main__":
    main()
