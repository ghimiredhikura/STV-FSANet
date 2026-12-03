# End-to-end video demo

| Scenario | File in `demo/` | Observed verifier output |
| --- | --- | --- |
| Vehicle fire | `Car1.mp4` | `fire` |
| Outdoor smoke plume | `testpos01.817.avi` | `smoke` |
| Fire and smoke in a structure | `house4.mp4` | `fire`, `smoke` |
| Headlight glare at night | `negsVideo2.859.avi` | `false_firesmoke` |

Save the [3.2 s verifier checkpoint](https://github.com/ghimiredhikura/STV-FSANet/releases/download/v1.0.0/stv-fsanet-ctx32.pt) as `models/verifier/stv-fsanet-ctx32.pt`. It is available for noncommercial educational use. [Verifier license](../models/verifier/STV-FSANet-Weights-LICENSE.md) · [SHA-256](../models/verifier/SHA256SUMS)

## Run from the repository root

Save the [YOLO11l detector](https://github.com/ghimiredhikura/STV-FSANet/releases/download/yolo11l-v1.0.0/yolo11l-fire-smoke.pt) as `models/detector/yolo11l-fire-smoke.pt`. It uses class IDs 0 for fire and 1 for smoke. [Detector source and AGPL-3.0 license](../detector/README.md)

```bash
python -m pip install -r requirements.txt "ultralytics>=8.3,<9"
python infer_video.py --video demo/house4.mp4 --config configs/ctx32.yaml --checkpoint models/verifier/stv-fsanet-ctx32.pt --detector-weights models/detector/yolo11l-fire-smoke.pt --fire-class-id 0 --smoke-class-id 1 --output runs/demo/house4.jsonl
```

Change `--video` and `--output` for each clip. The output contains timestamps, track IDs, boxes, labels, and probabilities. The table reports observed outputs from the study’s YOLO11l detector and 3.2 s verifier. For a detector-free replay with your own candidate boxes, see [inference with precomputed boxes](../docs/experiments.md#use-precomputed-boxes).

## Video credits

- `Car1.mp4` and `house4.mp4` are original files from the CC0 1.0 Furg Fire Dataset. [Source repository and license](https://github.com/steffensbola/furg-fire-dataset/blob/master/LICENSE)
- `testpos01.817.avi` and `negsVideo2.859.avi` are original files from the FIRESENSE database by Nikos Grammalidis, Kosmas Dimitropoulos, and Enis Cetin (2017), available under CC BY 4.0. [Dataset DOI 10.5281/zenodo.836749](https://zenodo.org/records/836749)
