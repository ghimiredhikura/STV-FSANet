# Prepare the FSAV public-source dataset

The builder uses the [released annotations](../annotations/inventory.json) to crop videos locally. [Train immediately on the bundled sample](../README.md#quick-start)

## 1. Download the source videos

Create `source-videos/` under the repository root and use the following subfolders. Preserve filenames and file bytes. Nested archive folders are fine.

| Collection | Subfolder | Files to extract |
| --- | --- | --- |
| FIRESENSE | `firesense/` | `fire_videos.1406.zip` and `smoke_videos.1407.zip`. [Zenodo](https://zenodo.org/records/836749) |
| Furg Fire Dataset | `furg/` | Repository ZIP or Git clone. [Furg repository](https://github.com/steffensbola/furg-fire-dataset) |
| KMU Fire & Smoke | `kmu/` | All four category ZIPs. The provider permits downloads for academic research. [KMU download page](https://cvpr.kmu.ac.kr/Dataset/Dataset.htm) |
| Bilkent VisiFire | `bilkent-visifire/` | Original files from the [clip-by-clip download list](visifire-videos.md), including notes on five unverified variants. |
| SmokeNet-ProjectX | `smokenet-projectx/` | The `raw_data/` folder from `smokenet-projectx.zip` (about 23 GB). [Internet Archive](https://archive.org/details/smokenet-projectx) |

List the expected filenames with `python -m fsav.annotations --source firesense`. Substitute another subfolder name to list that collection.

## 2. Verify and build

Run these commands from the repository root to build with all five collections.

```bash
python -m fsav.build --video-root source-videos --context 32 --verify-only
python -m fsav.build --video-root source-videos --context 32
```

- **Choose fewer collections** by adding `--source` once per collection to both commands. [Two-source example](../README.md#build-the-dataset-and-train)
- **Handle missing clips** with `--allow-missing` on both commands. The build logs missing filenames in `build.json`. For a checksum mismatch, obtain the exact original file.
- **Build into a new folder** with `--output`. Update `data.train_manifest`, `data.val_manifest`, and `data.test_manifest` in your config to point at the new manifests.

The default build writes local crops and split manifests to `data/fsav-32/`. The largest builds can take hours and use tens of gigabytes.

## 3. Match the training config

| Build flag | Maximum observations at nominal 10 fps | Config |
| --- | ---: | --- |
| `--context 32` | 32 (3.2 s) | [ctx32.yaml](../configs/ctx32.yaml) |
| `--context 64` | 64 (6.4 s) | [ctx64.yaml](../configs/ctx64.yaml) |
| `--context 96` | 96 (9.6 s) | [ctx96.yaml](../configs/ctx96.yaml) |

Use the matching config in the [training and evaluation commands](../README.md#3-train-and-evaluate). Check the split and class counts in the generated `build.json` before training.

<details>
<summary>Annotation format and split rules</summary>

The [annotations directory](../annotations/) contains one gzip-compressed JSON Lines file per source, with one record per video. The export follows the public-video inventory in the paper and omits 57 tracks marked for deletion. [Inventory and checksums](../annotations/inventory.json) · [Paper, Section 4 and Table 3](https://www.mdpi.com/1424-8220/26/15/4970)

| Field | Meaning |
| --- | --- |
| `schema_version` | Annotation format version |
| `source`, `video` | Source ID and relative video filename |
| `sha256`, `size_bytes` | Original video checksum and size |
| `video_info` | Native dimensions, frame rate, and frame count |
| `tracks[].track_id` | Parent-track ID within the video |
| `tracks[].label` | Fire (0), smoke (1), or false fire/smoke (2) |
| `tracks[].observations` | `[frame_index, x1, y1, x2, y2]` with zero-based frame indices and original pixel coordinates |

The builder samples windows at nominal 10 fps, keeps sequences with at least five observations, and crops to 128 × 128 pixels. It groups byte-identical files in the same split. The target train, validation, and test proportions are 65%, 15%, and 20% before eligibility filtering, using seed 42 by default.

</details>
