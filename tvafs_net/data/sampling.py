"""Frame-index-based temporal sampling for FSAV tracks."""


def select_sample_indexes(num_frames, frame_indices, fps, sampling_mode, sample_stride, target_fps):
    if num_frames <= 0:
        return []

    if sampling_mode == "all":
        return list(range(num_frames))

    if sampling_mode == "stride":
        stride = max(1, int(sample_stride))
        return list(range(0, num_frames, stride))

    if sampling_mode == "target_fps":
        if not target_fps or target_fps <= 0:
            return list(range(num_frames))
        if not fps or fps <= 0:
            stride = max(1, int(round(sample_stride)))
            return list(range(0, num_frames, stride))

        selected = [0]
        last_kept_frame = frame_indices[0]
        min_gap = max(1.0 / float(target_fps), 1e-6)

        for idx in range(1, num_frames):
            dt = (frame_indices[idx] - last_kept_frame) / float(fps)
            if dt + 1e-9 >= min_gap:
                selected.append(idx)
                last_kept_frame = frame_indices[idx]

        if selected[-1] != num_frames - 1:
            selected.append(num_frames - 1)
        return selected

    raise ValueError(f"Unsupported sampling_mode: {sampling_mode}")
