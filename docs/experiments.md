# Experiments and inference

## Training and evaluation

- **Configs** match the built context of 32, 64, or 96 observations. [Build flags and configs](dataset.md#3-match-the-training-config)
- **Results** include accuracy, macro-F1 over three classes, and a confusion matrix. Keep `build.json` and `config_used.yaml` with your results to record the source videos and settings.
- **Repeat a run** with a new `output_dir`. To resume the 32-observation example, use `python train.py --config configs/ctx32.yaml --resume runs/ctx32/last.pt`.
- **Train without a backbone download** by setting `model.pretrained_backbone` and `train.freeze_backbone_initial` to `false` in the config.

## Online video inference

Use a checkpoint you trained. The tool groups candidate boxes into tracks and writes timestamped predictions and class probabilities to JSON Lines.

### Use precomputed boxes

```bash
python infer_video.py --video path/to/video.mp4 --detections path/to/candidates.jsonl --config configs/ctx32.yaml --checkpoint runs/ctx32/best.pt --output runs/ctx32/video_predictions.jsonl
```

Use one object per frame, ordered by zero-based frame index. You can omit frames with no candidates. Boxes use pixel coordinates in `[x1, y1, x2, y2]` order.

```json
{"frame_index": 12, "detections": [{"bbox_xyxy": [20, 30, 110, 150], "confidence": 0.82, "label": "smoke"}]}
```

### Use your own fire/smoke detector

Set the class IDs to match your detector. [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)

```bash
python -m pip install "ultralytics>=8.3,<9"
python infer_video.py --video path/to/video.mp4 --detector-weights path/to/your_detector.pt --fire-class-id 0 --smoke-class-id 1 --config configs/ctx32.yaml --checkpoint runs/ctx32/best.pt --output runs/ctx32/video_predictions.jsonl
```
