"""Context-aware crops used to prepare verifier inputs."""

import cv2
import numpy as np

DEFAULT_DETECTOR_PAD_RATIO = 0.2


def clamp(value, low, high):
    return max(low, min(high, value))


def undo_detector_padding(bbox_xyxy, frame_w, frame_h, pad_ratio):
    x1e, y1e, x2e, y2e = [float(v) for v in bbox_xyxy]
    ew = max(1.0, x2e - x1e)
    eh = max(1.0, y2e - y1e)
    scale = 1.0 + 2.0 * float(pad_ratio)
    ow = ew / scale
    oh = eh / scale
    dx = (ew - ow) * 0.5
    dy = (eh - oh) * 0.5
    x1 = clamp(x1e + dx, 0.0, frame_w - 1.0)
    y1 = clamp(y1e + dy, 0.0, frame_h - 1.0)
    x2 = clamp(x2e - dx, x1 + 1.0, float(frame_w))
    y2 = clamp(y2e - dy, y1 + 1.0, float(frame_h))
    return [x1, y1, x2, y2]


def dynamic_margin_ratio_axis(
    coverage_ratio,
    min_margin=0.04,
    max_margin=0.45,
    small_thr=0.04,
    large_thr=0.38,
):
    r = float(coverage_ratio)
    if r <= small_thr:
        return max_margin
    if r >= large_thr:
        return min_margin
    t = (r - small_thr) / (large_thr - small_thr)
    return max_margin + (min_margin - max_margin) * t


def build_smart_bbox(base_bbox_xyxy, frame_w, frame_h):
    x1, y1, x2, y2 = [float(v) for v in base_bbox_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    frame_area = max(1.0, float(frame_w * frame_h))

    rx = bw / max(1.0, float(frame_w))
    ry = bh / max(1.0, float(frame_h))
    mx = dynamic_margin_ratio_axis(rx)
    my = dynamic_margin_ratio_axis(ry)

    aspect = bw / max(1.0, bh)
    if aspect > 1.0:
        fac = min(1.8, aspect) ** 0.22
        mx = max(0.03, mx / fac)
        my = min(0.55, my * fac)
    else:
        fac = min(1.8, 1.0 / max(1e-6, aspect)) ** 0.22
        my = max(0.03, my / fac)
        mx = min(0.55, mx * fac)

    min_ctx_px = 10.0
    pad_x = max(bw * mx, min_ctx_px)
    pad_y = max(bh * my, min_ctx_px)

    sx1 = clamp(x1 - pad_x, 0.0, frame_w - 1.0)
    sy1 = clamp(y1 - pad_y, 0.0, frame_h - 1.0)
    sx2 = clamp(x2 + pad_x, sx1 + 1.0, float(frame_w))
    sy2 = clamp(y2 + pad_y, sy1 + 1.0, float(frame_h))

    max_area = 0.90 * frame_area
    cur_area = max(1.0, (sx2 - sx1) * (sy2 - sy1))
    if cur_area > max_area:
        shrink = (max_area / cur_area) ** 0.5
        cx = 0.5 * (sx1 + sx2)
        cy = 0.5 * (sy1 + sy2)
        half_w = 0.5 * (sx2 - sx1) * shrink
        half_h = 0.5 * (sy2 - sy1) * shrink
        sx1 = clamp(cx - half_w, 0.0, frame_w - 1.0)
        sy1 = clamp(cy - half_h, 0.0, frame_h - 1.0)
        sx2 = clamp(cx + half_w, sx1 + 1.0, float(frame_w))
        sy2 = clamp(cy + half_h, sy1 + 1.0, float(frame_h))

    return [sx1, sy1, sx2, sy2]


def crop_with_context(frame, bbox_xyxy, context_ratio, detector_pad_ratio=DEFAULT_DETECTOR_PAD_RATIO):
    frame_h, frame_w = frame.shape[:2]
    base_bbox = undo_detector_padding(bbox_xyxy, frame_w, frame_h, detector_pad_ratio)
    sx1, sy1, sx2, sy2 = build_smart_bbox(base_bbox, frame_w, frame_h)

    # Optional extra fixed expansion after smart crop.
    if context_ratio and context_ratio > 0:
        sw = max(1.0, sx2 - sx1)
        sh = max(1.0, sy2 - sy1)
        sx1 = clamp(sx1 - sw * context_ratio, 0.0, frame_w - 1.0)
        sy1 = clamp(sy1 - sh * context_ratio, 0.0, frame_h - 1.0)
        sx2 = clamp(sx2 + sw * context_ratio, sx1 + 1.0, float(frame_w))
        sy2 = clamp(sy2 + sh * context_ratio, sy1 + 1.0, float(frame_h))

    crop_x1 = int(round(sx1))
    crop_y1 = int(round(sy1))
    crop_x2 = int(round(sx2))
    crop_y2 = int(round(sy2))

    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    if crop.size == 0:
        return None
    return crop


def resize_crop(crop, size=128):
    resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return np.transpose(rgb, (2, 0, 1))
