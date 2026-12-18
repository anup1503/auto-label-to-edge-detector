# Auto-label to Edge Detector

Use a zero-shot vision model (Grounding DINO) to label images automatically, train a small YOLO detector on those labels, then export it to ONNX and TensorRT and benchmark speed against accuracy. Topic: vehicles (car, bus, truck, motorcycle).

## What this shows
- Auto-labeling with a foundation model, and measuring how good those labels are against human labels
- Training a detector on imperfect labels and testing it on trusted human labels
- Deployment optimization: PyTorch vs ONNX Runtime vs TensorRT, with real numbers

## Pipeline

    COCO images -> Grounding DINO (one prompt per class, NMS) -> auto-labels
    auto-labels -> YOLO11s training -> best.pt
    best.pt -> ONNX / TensorRT FP16 / INT8 -> speed and accuracy benchmark

Training set: 240 images with auto-labels. Validation set: 60 images with human (COCO) labels, so reported accuracy is measured against trusted labels.

## Auto-label quality (vs COCO human labels, IoU 0.5, 300 images)

**v1: all class words in one prompt**

_not run_

**v2: one class per prompt, duplicates removed**

_not run_

**v3: per-class thresholds (lower for truck and motorcycle)**

| class      |   TP |   FP |   FN |   precision |   recall |
|:-----------|-----:|-----:|-----:|------------:|---------:|
| car        |  438 |  155 |  216 |       0.739 |    0.67  |
| bus        |   97 |   40 |   17 |       0.708 |    0.851 |
| truck      |   91 |  104 |   58 |       0.467 |    0.611 |
| motorcycle |  140 |   99 |   41 |       0.586 |    0.773 |

## Detector results (trained on auto-labels, tested on human labels)

| model              |   mAP50 |   mAP50-95 |   AP50 car |   AP50 bus |   AP50 truck |   AP50 motorcycle |
|:-------------------|--------:|-----------:|-----------:|-----------:|-------------:|------------------:|
| yolo_autolabels_v1 |   0.477 |      0.32  |      0.524 |      0.619 |        0.305 |             0.458 |
| yolo_autolabels_v2 |   0.493 |      0.327 |      0.509 |      0.722 |        0.281 |             0.461 |
| yolo_autolabels_v3 |   0.538 |      0.365 |      0.472 |      0.866 |        0.228 |             0.586 |

mAP50 on the human-labeled validation set: yolo_autolabels_v1 0.477; yolo_autolabels_v2 0.493; yolo_autolabels_v3 0.538

Training curves: ![curves](results/results.png)

## Deployment benchmark (Google Colab T4, not a Jetson)

| format                  |   inference_ms |   end_to_end_FPS |   mAP50 |   mAP50-95 |   size_MB |
|:------------------------|---------------:|-----------------:|--------:|-----------:|----------:|
| PyTorch FP32            |          10.9  |             46.1 |   0.486 |      0.319 |      19.2 |
| PyTorch FP16            |          13.11 |             40.2 |   0.486 |      0.318 |      19.2 |
| ONNX Runtime FP32 (GPU) |           9.09 |             45.6 |   0.495 |      0.327 |      37.9 |
| TensorRT FP16           |           4.63 |             61   |   0.496 |      0.327 |      95   |
| TensorRT INT8           |           4.93 |             61.3 |   0.48  |      0.302 |      56   |

inference_ms is model time only; end_to_end_FPS includes image loading and post-processing.

![benchmark](results/benchmark.png)

## Sample predictions

![predictions](results/predictions.png)

## Failure analysis of the auto-labeler

- Misses second instances: a second person behind a window and several chairs when only one was found.
- With a fixed word list the model forces objects into the nearest listed word (teddy bears labeled as person, car or chair).
- Touching objects can get a single merged box; a near-identical image once returned no detections.
- ADD: what you saw in the Cell 8 red/green images (for example small distant vehicles missed, trucks labeled as cars).

## Limitations
- Small validation set (60 images) and a single training run per model, so differences of a few points may be noise.
- COCO labels many tiny, distant vehicles, which lowers every recall number.
- Truck recall is the weakest class for the auto-labeler.
- Benchmarks ran on a Colab T4. Jetson numbers will differ.

## How to reproduce
1. Open the notebook in Google Colab with a T4 GPU and mount Google Drive.
2. Run the cells in order: setup, COCO subset download, auto-labeling, evaluation, dataset build, training, export, benchmark.
3. Trained weights are in models/best.pt.

## Credits and license
- Images and annotations: COCO dataset (Lin et al.), annotations under CC BY 4.0; images are not redistributed here.
- Grounding DINO: IDEA-Research, via Hugging Face transformers.
- Detector and export tooling: Ultralytics (AGPL-3.0), so this repository is released under AGPL-3.0.
