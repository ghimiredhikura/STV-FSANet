import math
import numpy as np


def bbox_to_geom_features(boxes, image_width, image_height, k_window=5, frame_indices=None, fps=None):
    eps = 1e-6
    T = len(boxes)
    if image_width <= 0:
        image_width = 1.0
    if image_height <= 0:
        image_height = 1.0
    cx_list, cy_list, wn_list, hn_list, area_list, aspect_list = [], [], [], [], [], []

    for x1, y1, x2, y2 in boxes:
        w = max(x2 - x1, 0.0)
        h = max(y2 - y1, 0.0)
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        cx_n = cx / image_width
        cy_n = cy / image_height
        w_n = w / image_width
        h_n = h / image_height
        area_n = (w * h) / float(image_width * image_height)
        aspect = w / (h + eps)
        cx_list.append(cx_n)
        cy_list.append(cy_n)
        wn_list.append(w_n)
        hn_list.append(h_n)
        area_list.append(area_n)
        aspect_list.append(aspect)

    feats = []
    for t in range(T):
        cx_n = cx_list[t]
        cy_n = cy_list[t]
        w_n = wn_list[t]
        h_n = hn_list[t]
        area_n = area_list[t]
        aspect = aspect_list[t]
        if t == 0:
            dcx = dcy = dw = dh = darea = daspect = motion_mag = upward_motion = 0.0
        else:
            delta_t = 1.0
            if frame_indices is not None and len(frame_indices) == T:
                frame_gap = max(1, int(frame_indices[t]) - int(frame_indices[t - 1]))
                if fps and fps > 0:
                    delta_t = max(frame_gap / float(fps), eps)
                else:
                    delta_t = max(float(frame_gap), eps)
            dcx = (cx_list[t] - cx_list[t - 1]) / delta_t
            dcy = (cy_list[t] - cy_list[t - 1]) / delta_t
            dw = (wn_list[t] - wn_list[t - 1]) / delta_t
            dh = (hn_list[t] - hn_list[t - 1]) / delta_t
            darea = (area_list[t] - area_list[t - 1]) / delta_t
            daspect = (aspect_list[t] - aspect_list[t - 1]) / delta_t
            motion_mag = math.sqrt(dcx * dcx + dcy * dcy)
            upward_motion = -dcy
        s = max(0, t - k_window + 1)
        std_area = float(np.std(area_list[s:t + 1])) if t > 0 else 0.0
        std_cx = float(np.std(cx_list[s:t + 1])) if t > 0 else 0.0
        std_cy = float(np.std(cy_list[s:t + 1])) if t > 0 else 0.0
        std_aspect = float(np.std(aspect_list[s:t + 1])) if t > 0 else 0.0
        feats.append([
            cx_n, cy_n, w_n, h_n, area_n, aspect,
            dcx, dcy, dw, dh, darea, daspect,
            motion_mag, upward_motion,
            std_area, std_cx, std_cy, std_aspect,
        ])
    return np.asarray(feats, dtype=np.float32)
