# STV-FSANet

**[STV-FSANet: Track-Level Spatio-Temporal Verification for Fire and Smoke Alarm Validation in Video Surveillance](https://www.mdpi.com/1424-8220/26/15/4970)**

Deepak Ghimire · Donghoon Kim · Yeonho Jo · Eunhee Lee · Sunghwan Jeong · Byoungjun Kim

*Sensors* **26**(15), article 4970 · 5 August 2026 · [DOI 10.3390/s26154970](https://doi.org/10.3390/s26154970)

STV-FSANet classifies tracked regions in surveillance video as **fire**, **smoke**, or **false fire/smoke**.

[Run the inference demo](#run-the-inference-demo) · [Train on the sample](#quick-start) · [Build and train](#build-the-dataset-and-train) · [Cite the paper](#citation)

![Animated FSAV sample with train, validation, and test rows and groups for fire, smoke, and false fire or smoke.](assets/fsav-sample-montage.gif)

*27 tracklets from FIRESENSE and Furg. [Sample details and attribution](docs/sample.md)*

## Run the inference demo

Download the [STV-FSANet verifier](https://github.com/ghimiredhikura/STV-FSANet/releases/download/v1.0.0/stv-fsanet-ctx32.pt) into `models/verifier/` and the [YOLO11l detector](https://github.com/ghimiredhikura/STV-FSANet/releases/download/yolo11l-v1.0.0/yolo11l-fire-smoke.pt) into `models/detector/`. Run from the repository root.

```bash
python -m pip install -r requirements.txt "ultralytics>=8.3,<9"
python infer_video.py --video demo/house4.mp4 --checkpoint models/verifier/stv-fsanet-ctx32.pt --detector-weights models/detector/yolo11l-fire-smoke.pt --output runs/demo/house4.jsonl
```

The command writes timestamped track labels and boxes to `runs/demo/house4.jsonl`. [All four demo clips and observed outputs](demo/README.md) · [Detector source and AGPL-3.0 terms](detector/README.md)

## Quick start

From the repository root, use Python 3.11–3.13. For GPU training, install matching CUDA wheels for PyTorch and torchvision first. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt
python train.py --config configs/sample.yaml
python eval.py --config configs/sample.yaml --checkpoint runs/sample/best.pt --split test
```

The sample runs for one epoch using the bundled PNG crops. It works on CPU with no video or weight downloads.

## Build the dataset and train

The release includes labels and frame-level boxes for **32,053 parent tracks from 730 videos** across five public collections. [Annotation inventory](annotations/inventory.json)

### 1. Get the original videos

| Start with | Extract to |
| --- | --- |
| [FIRESENSE](https://zenodo.org/records/836749) · `fire_videos.1406.zip` and `smoke_videos.1407.zip` | `source-videos/firesense/` |
| [Furg Fire Dataset](https://github.com/steffensbola/furg-fire-dataset) · Clone or extract the repository | `source-videos/furg/` |

Keep the original video filenames and bytes. The [dataset guide](docs/dataset.md) covers all five sources and unavailable clips.

### 2. Verify and build

```bash
python -m fsav.build --video-root source-videos --source firesense --source furg --context 32 --verify-only
python -m fsav.build --video-root source-videos --source firesense --source furg --context 32
```

The first command checks file hashes. The second writes crops, split manifests, and `build.json` under `data/fsav-32/`. Each video stays in one split.

### 3. Train and evaluate

```bash
python train.py --config configs/ctx32.yaml
python eval.py --config configs/ctx32.yaml --checkpoint runs/ctx32/best.pt --split test
```

Find accuracy, macro-F1, and the confusion matrix in `runs/ctx32/eval/`. For a larger temporal context, match the [build flag to the training config](docs/dataset.md#3-match-the-training-config).

**Reproducibility.** The full study dataset and its original splits remain withheld. The training workflow uses a public-source subset. The video demo uses the study’s custom YOLO11l detector and trained 3.2 s verifier.

[MIT project code license](LICENSE) · [CC BY 4.0 annotation license](annotations/LICENSE.md) · [Source attribution](docs/sample.md#source-attribution)

## Citation

> Ghimire, D., Kim, D., Jo, Y., Lee, E., Jeong, S., & Kim, B. (2026). STV-FSANet: Track-Level Spatio-Temporal Verification for Fire and Smoke Alarm Validation in Video Surveillance. *Sensors, 26*(15), 4970. [DOI 10.3390/s26154970](https://doi.org/10.3390/s26154970)

<details>
<summary>BibTeX</summary>

```bibtex
@article{ghimire2026stvfsanet,
  author  = {Ghimire, Deepak and Kim, Donghoon and Jo, Yeonho and Lee, Eunhee
             and Jeong, Sunghwan and Kim, Byoungjun},
  title   = {{STV-FSANet}: Track-Level Spatio-Temporal Verification for Fire
             and Smoke Alarm Validation in Video Surveillance},
  journal = {Sensors},
  year    = {2026},
  volume  = {26},
  number  = {15},
  pages   = {4970},
  doi     = {10.3390/s26154970}
}
```

</details>

[Citation metadata](CITATION.cff)

### Earlier video fire detection papers

- Kim, B., & Lee, J. (2019). A Video-Based Fire Detection Using Deep Learning Models. *Applied Sciences, 9*(14), 2862. [DOI 10.3390/app9142862](https://doi.org/10.3390/app9142862)
- Kim, B., & Lee, J. (2021). A Bayesian Network-Based Information Fusion Combined with DNNs for Robust Video Fire Detection. *Applied Sciences, 11*(16), 7624. [DOI 10.3390/app11167624](https://doi.org/10.3390/app11167624)
