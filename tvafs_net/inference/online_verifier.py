"""Batched recurrent verification of newly observed candidate boxes."""
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from tvafs_net.data.crops import crop_with_context, resize_crop
from tvafs_net.data.geometry import bbox_to_geom_features


@dataclass
class TrackState:
    boxes: deque
    frame_indices: deque
    app_recent: deque
    geo_recent: deque
    app_hidden: torch.Tensor | None = None
    geo_hidden: torch.Tensor | None = None
    observations: int = 0


class OnlineTemporalVerifier:
    def __init__(self, model, device, minimum=5, geometry_window=5, image_size=128):
        self.model = model.eval().to(device)
        self.device = device
        self.minimum = minimum
        self.geometry_window = geometry_window
        self.image_size = image_size
        self.states = {}

    def _new_state(self):
        history = max(2, self.geometry_window)
        recent = self.model.app_recent.k_recent
        return TrackState(deque(maxlen=history), deque(maxlen=history), deque(maxlen=recent), deque(maxlen=recent))

    def forget(self, track_ids):
        for track_id in track_ids:
            self.states.pop(track_id, None)

    def _step(self, gru, sequences, states, hidden_field, recent_field):
        hidden = [
            getattr(state, hidden_field) if getattr(state, hidden_field) is not None
            else sequences.new_zeros(1, 1, gru.hidden_size)
            for state in states
        ]
        _, next_hidden = gru(sequences.unsqueeze(1), torch.cat(hidden, dim=1))
        for index, state in enumerate(states):
            current = next_hidden[:, index : index + 1, :]
            setattr(state, hidden_field, current)
            if self.model.use_recent_pooling:
                getattr(state, recent_field).append(current[0])

    def _fused(self, state):
        app_default = torch.zeros(1, self.model.app_hidden_dim, device=self.device)
        geo_default = torch.zeros(1, self.model.geo_hidden_dim, device=self.device)
        app_long = state.app_hidden[-1] if self.model.use_appearance else app_default
        geo_long = state.geo_hidden[-1] if self.model.use_geometry else geo_default
        features = [app_long, geo_long]
        if self.model.use_recent_pooling:
            app_recent = torch.stack(list(state.app_recent)).mean(dim=0) if state.app_recent else app_default
            geo_recent = torch.stack(list(state.geo_recent)).mean(dim=0) if state.geo_recent else geo_default
            features += [app_recent, geo_recent]
        return torch.cat(features, dim=1)

    @torch.inference_mode()
    def update(self, frame, frame_index, fps, tracks):
        height, width = frame.shape[:2]
        ids, states, images, geometry = [], [], [], []
        for track_id, bbox in tracks:
            if self.model.use_appearance:
                crop = crop_with_context(frame, bbox, context_ratio=0.0, detector_pad_ratio=0.0)
                if crop is None:
                    continue
                images.append(resize_crop(crop, self.image_size))

            if track_id not in self.states:
                self.states[track_id] = self._new_state()
            state = self.states[track_id]
            state.boxes.append(bbox)
            state.frame_indices.append(frame_index)
            state.observations += 1
            ids.append(track_id)
            states.append(state)
            if self.model.use_geometry:
                values = bbox_to_geom_features(
                    state.boxes, width, height, k_window=self.geometry_window,
                    frame_indices=state.frame_indices, fps=fps,
                )[-1]
                values[list(self.model.geom_zero_indices)] = 0
                geometry.append(values)

        if not states:
            return {}
        if images:
            batch = torch.from_numpy(np.stack(images)).to(self.device, dtype=torch.float32) / 255
            self._step(self.model.app_gru, self.model.crop_encoder(batch), states, "app_hidden", "app_recent")
        if geometry:
            batch = torch.from_numpy(np.stack(geometry)).to(self.device)
            self._step(self.model.geo_gru, self.model.geom_proj(batch), states, "geo_hidden", "geo_recent")

        ready = [(track_id, state) for track_id, state in zip(ids, states) if state.observations >= self.minimum]
        if not ready:
            return {}
        logits = self.model.classifier(torch.cat([self._fused(state) for _, state in ready]))
        probabilities = logits.softmax(dim=1).cpu().tolist()
        return {track_id: probs for (track_id, _), probs in zip(ready, probabilities)}
