"""Interpretable OpenCV baseline for suspicious marks on a steel strip.

This intentionally does not identify real-world defect types or determine
product grade. Shape labels refer to visual patterns in the demo only.
"""
import math

import cv2
import numpy as np


class SteelDetector:
    """Analyze a BGR frame and return quality state, candidates, and the ROI."""

    def __init__(self) -> None:
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (29, 29))

    @staticmethod
    def _roi(width: int, height: int) -> list[int]:
        x0, x1 = round(width * 40 / 640), round(width * 600 / 640)
        y0, y1 = round(height * 65 / 360), round(height * 295 / 360)
        return [x0, y0, x1 - x0, y1 - y0]

    @staticmethod
    def _cluster(rects: list[tuple[int, int, int, int]]) -> list[list]:
        # Single-linkage clustering makes adjacent pits one group on a frame.
        clusters: list[list] = []
        for rect in sorted(rects):
            x, y, w, h = rect
            cx, cy = x + w / 2, y + h / 2
            touching = []
            for index, group in enumerate(clusters):
                if any(math.hypot(cx - (gx + gw / 2), cy - (gy + gh / 2)) <= 56
                       for gx, gy, gw, gh in group):
                    touching.append(index)
            merged = [rect]
            for index in reversed(touching):
                merged.extend(clusters.pop(index))
            clusters.append(merged)
        return sorted(clusters, key=lambda g: min(g))

    def process(self, frame: np.ndarray | None) -> dict:
        if frame is None or frame.size == 0 or frame.shape[0] < 32 or frame.shape[1] < 32:
            return {"status": "offline", "boxes": [], "roi": [0, 0, 0, 0]}
        height, width = frame.shape[:2]
        roi = self._roi(width, height)
        x, y, rw, rh = roi

        # Normalize to one working scale so cutoffs are independent of input size.
        gray = cv2.cvtColor(frame[y:y + rh, x:x + rw], cv2.COLOR_BGR2GRAY)
        if np.count_nonzero(gray <= 8) / gray.size >= 0.98:
            return {"status": "offline", "boxes": [], "roi": roi}
        if np.count_nonzero(gray >= 248) / gray.size > 0.12:
            return {"status": "glare", "boxes": [], "roi": roi}
        normalized = cv2.resize(gray, (560, 230), interpolation=cv2.INTER_LINEAR)
        stable = cv2.medianBlur(normalized, 3)
        residual = cv2.morphologyEx(stable, cv2.MORPH_BLACKHAT, self._close_kernel)
        mask = cv2.threshold(residual, 28, 255, cv2.THRESH_BINARY)[1]
        # Do not allow edges of the inspected strip to become candidates.
        edge = 7
        mask[:edge, :] = mask[-edge:, :] = 0
        mask[:, :edge] = mask[:, -edge:] = 0
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        scratch_rects: list[tuple[int, int, int, int]] = []
        pit_rects: list[tuple[int, int, int, int]] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 30:
                continue
            bounds = cv2.boundingRect(contour)
            _, dimensions, _ = cv2.minAreaRect(contour)
            short, long = sorted(dimensions)
            if long >= 37 and long / max(short, 1.0) >= 4:
                scratch_rects.append(bounds)
                continue
            perimeter = cv2.arcLength(contour, True)
            compactness = 4 * math.pi * area / max(perimeter ** 2, 1)
            if 4 <= short <= long <= 31 and long / short <= 2.0 and compactness >= 0.40:
                pit_rects.append(bounds)

        def map_box(label: str, rects: list) -> dict:
            x0 = min(bx for bx, _, _, _ in rects)
            y0 = min(by for _, by, _, _ in rects)
            x1 = max(bx + bw for bx, _, bw, _ in rects)
            y1 = max(by + bh for _, by, _, bh in rects)
            x0, x1 = x + math.floor(x0 * rw / 560), x + math.ceil(x1 * rw / 560)
            y0, y1 = y + math.floor(y0 * rh / 230), y + math.ceil(y1 * rh / 230)
            return {"label": label, "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}

        boxes = [map_box("scratch", [rect]) for rect in sorted(scratch_rects)]
        boxes.extend(map_box("pits", cluster) for cluster in self._cluster(pit_rects))
        return {"status": "suspect" if boxes else "ok", "boxes": boxes, "roi": roi}
