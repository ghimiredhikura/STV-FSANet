# FSAV sample

The repo includes 27 tracklets from 23 FIRESENSE and Furg videos. Each split has three fire, three smoke, and three false fire/smoke tracklets. Videos stay within one split. [Sample counts](../sample/build.json)

[Train and evaluate on the sample](../README.md#quick-start)

Each tracklet includes lossless 128 × 128 RGB crops and a `meta.json` containing its class, parent track, source filename and checksum, native frame indices, and bounding boxes. The split manifests link to these metadata files.

## Regenerate the sample

Download FIRESENSE and Furg into `source-videos/` using the [dataset guide](dataset.md).

```bash
python -m fsav.build --video-root source-videos --sample --context 32 --seed 42 --output data/rebuilt-sample
```

## Source attribution

- **FIRESENSE database of videos for flame and smoke detection**, Nikos Grammalidis, Kosmas Dimitropoulos, and Enis Cetin (2017), DOI 10.5281/zenodo.836749. The sample and montage use selected, cropped, and resized frames. [Source record](https://zenodo.org/records/836749) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Furg Fire Dataset**, provided by `steffensbola/furg-fire-dataset`. The sample and montage use selected, cropped, and resized frames. [Source repository](https://github.com/steffensbola/furg-fire-dataset) · [Upstream CC0 1.0 license](https://github.com/steffensbola/furg-fire-dataset/blob/master/LICENSE)

Use `dataset_name` in the tracklet metadata to identify the source of each crop. STV-FSANet labels and boxes follow the [annotation license](../annotations/LICENSE.md).
