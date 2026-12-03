# YOLO11l fire and smoke detector

This standalone checkpoint is the detector used in the STV-FSANet study’s end-to-end demo. It has two classes, `0` for fire and `1` for smoke. The download contains inference weights and YOLO model structure. [Download the detector and checksum](https://github.com/ghimiredhikura/STV-FSANet/releases/tag/yolo11l-v1.0.0)

## License and source

The YOLO detector and this folder’s detector-specific source are distributed under [AGPL-3.0](LICENSE). The study checkpoint was fine-tuned from Ultralytics `yolo11l.pt` with Ultralytics 8.3.218. [Pinned Ultralytics source](https://github.com/ultralytics/ultralytics/tree/8da29ee37a7d7bd8e8d2a02d2fe706d319c2da62) · [Ultralytics licensing](https://www.ultralytics.com/license)

## Run the standalone detector

```bash
python -m pip install -r detector/requirements.txt
yolo detect predict model=models/detector/yolo11l-fire-smoke.pt source=demo/house4.mp4
```

For tracking and temporal verification, run the [end-to-end demo](../demo/README.md).

## Training and export

[train.yaml](train.yaml) records the training settings from the original checkpoint with portable output paths. Supply a YOLO-format fire/smoke image dataset you are authorized to use, with the class IDs above. The study’s original detector training images and split lists are outside this release.

```bash
yolo detect train cfg=detector/train.yaml model=yolo11l.pt data=path/to/fire-smoke.yaml
python detector/export_inference.py --checkpoint runs/detector/yolo11l-fire-smoke/weights/best.pt --output models/detector/yolo11l-fire-smoke.pt
```
