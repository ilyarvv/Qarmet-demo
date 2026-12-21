"""Run the baseline over a recorded clip and export an offline replay."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

LABELS = ("scratch", "pits", "glare", "offline")
DEFECTS = {"scratch", "pits"}


def aggregate(frames, fps):
    """Confirm a state after 3 observations; tolerate up to 2 dropped observations."""
    events = []
    for label in LABELS:
        first = last = confirmed = None
        hits = 0

        def close():
            if confirmed is not None:
                events.append({
                    "label": label, "start_frame": first, "end_frame": last + 1,
                    "confirmed_frame": confirmed, "start": first / fps,
                    "end": (last + 1) / fps, "confirmed": confirmed / fps,
                })

        for i, frame in enumerate(frames):
            status = frame["status"]
            active = (status == label if label not in DEFECTS else
                      status == "suspect" and any(box["label"] == label for box in frame["boxes"]))
            if last is not None and i - last > 3:
                close()
                first = last = confirmed = None
                hits = 0
            if active:
                if first is None:
                    first = i
                last = i
                hits += 1
                if hits == 3:
                    confirmed = i
        close()
    return sorted(events, key=lambda e: (e["start_frame"], e["label"]))


def evaluate(events, scenes, fps):
    """Match events by class and overlapping time, one prediction per truth event."""
    out = {}
    for name, classes in (("defects", DEFECTS), ("visibility", {"glare", "offline"})):
        truth = [s for s in scenes if s["label"] in classes]
        predictions = [e for e in events if e["label"] in classes]
        pairs = []
        for gi, g in enumerate(truth):
            for pi, p in enumerate(predictions):
                if g["label"] != p["label"] or not g["start"] <= p["confirmed_frame"] < g["end"]:
                    continue
                intersection = min(g["end"], p["end_frame"]) - max(g["start"], p["start_frame"])
                if intersection > 0:
                    union = max(g["end"], p["end_frame"]) - min(g["start"], p["start_frame"])
                    pairs.append((intersection / union, gi, pi))
        matched_g, matched_p, latencies = set(), set(), []
        for _, gi, pi in sorted(pairs, reverse=True):
            if gi in matched_g or pi in matched_p:
                continue
            matched_g.add(gi)
            matched_p.add(pi)
            latencies.append((predictions[pi]["confirmed_frame"] - truth[gi]["start"]) / fps)
        out[name] = {
            "tp": len(matched_g), "fp": len(predictions) - len(matched_p),
            "fn": len(truth) - len(matched_g),
            "latency_seconds": round(mean(latencies), 3) if latencies else None,
        }
    return out


def process(video, labels=None):
    import cv2
    from detector import SteelDetector

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Не удалось открыть видео: {video}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        expected = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Не удалось определить FPS.")
        detector = SteelDetector()
        frames = []
        width, height = 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            frames.append(detector.process(frame))
    finally:
        cap.release()
    if not frames or (expected > 0 and len(frames) < expected):
        raise ValueError(f"Контроль недоступен: декодировано {len(frames)} из {expected} кадров.")
    events = aggregate(frames, fps)
    results = {"fps": fps, "width": width, "height": height, "frames": frames, "events": events}
    if labels:
        meta = json.loads(labels.read_text(encoding="utf-8"))
        if not math.isclose(meta["fps"], fps, abs_tol=0.05) or (meta["width"], meta["height"]) != (width, height):
            raise ValueError("Разметка не соответствует частоте или размеру кадров.")
        scenes = meta["scenes"]
        if any(not (0 <= s["start"] < s["end"] <= len(frames)) for s in scenes):
            raise ValueError("Разметка выходит за границы видео.")
        score = evaluate(events, scenes, fps)
        results["metrics"] = score["defects"]
        results["visibility_metrics"] = score["visibility"]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--out", type=Path, default=Path("result.js"))
    parser.add_argument("--csv", type=Path, default=Path("events.csv"))
    args = parser.parse_args()
    try:
        data = process(args.video, args.labels)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    args.out.write_text("window.DEMO_RESULTS = " + json.dumps(data, separators=(",", ":")) + ";\n",
                        encoding="utf-8")
    with args.csv.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["label", "start", "end", "confirmed"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data["events"])
    print(f"{len(data['frames'])} frames; {len(data['events'])} events")
    if "metrics" in data:
        print("Defects:", data["metrics"])
        print("Visibility:", data["visibility_metrics"])


if __name__ == "__main__":
    main()
