# Segmenting teeth in rendered jaw views

These models operate on 2D renders of a dental surface. Stage I uses an occlusal view looking down on the arch. Stage II uses a cylindrical projection that unfolds the surface into a wide image. Each recipe consumes its own projection and polygon annotations. Training Stage II does not require a Stage I prediction.

This page describes the data contract, the network, the training objective and how the recipes differ. Commands are in the [README](README.md). Recipe numbers come from `recipes/<family>/<release>/train.yaml`. Statements about the network and its loss were checked against Ultralytics 8.4.89, the version pinned in [requirements.txt](requirements.txt).

```mermaid
flowchart TD
    A["Dental geometry renderer"] --> B["Occlusal or cylindrical image and color mask"]
    B --> C["Map tooth colors to instances and six classes"]
    C --> D["RGB image plus YOLO polygon labels"]
    D --> E["Patient-disjoint train and validation lists"]
    E --> F["Fine-tune YOLO26l-seg"]
    F --> G["best.pt, last.pt, optional per-epoch files"]
    G --> H["Box and mask AP"]
    G --> I["Class IoU, boundary IoU, overlays"]
```

## Data contract

**Labels.** Each label row is a zero-based class ID followed by normalized x/y polygon vertices. Every tooth has its own row, even when adjacent teeth share a class. Tooth numbering is a separate downstream step.

**Classes.** All recipes use the same six classes in this order.

| ID | Class | FDI numbers |
|---|---|---|
| 0 | `molar` | 16–18, 26–28, 36–38, 46–48 |
| 1 | `premolar` | 14, 15, 24, 25, 34, 35, 44, 45 |
| 2 | `canine` | 13, 23, 33, 43 |
| 3 | `upper_central_incisor` | 11, 21 |
| 4 | `upper_lateral_incisor` | 12, 22 |
| 5 | `lower_incisor` | 31, 32, 41, 42 |

**Images.** The preparation step writes 3-channel 8-bit RGB images. A grayscale or depth render is copied into all three channels and an alpha channel is dropped. An input that is not 8-bit is rescaled between its 1st and 99th percentile, computed over non-background pixels (`input.normalize`). A render's projection and pixel encoding are part of the model's input contract: the gray and color cylindrical recipes are not interchangeable.

**Polygons.** Color masks are converted to one polygon per tooth: the largest contour is kept, contours under 15 px² are discarded and the outline is simplified with a tolerance of 1 px (`mask_to_polygon`). An unknown mask color stops the preparation.

**Splits.** Keep crops, rotations, upper and lower views and other derivatives of one patient in one partition. To replay a historical run, supply the original train and validation lists, the same class order and the same initial weights. Matching hyperparameters alone cannot recover the historical sample lists.

## Network

All recipes fine-tune `yolo26l-seg`, a one-stage instance-segmentation network.

- The backbone reduces the image to feature maps at strides 8, 16 and 32. A top-down and bottom-up neck mixes the three scales.
- The head predicts, for every location of the three maps, a box, six class scores and 32 mask coefficients. A prototype branch produces 32 prototype masks from the fused features. An instance mask is the coefficient-weighted sum of the prototypes, cropped to the predicted box.
- The head is end-to-end (`end2end: True` in the Ultralytics model definition). It has a one-to-one branch that yields the final predictions and a one-to-many branch that exists for training.
- During training the prototype branch also predicts a per-class semantic map. This auxiliary output is removed when the model is fused for inference.

The network predicts an anatomical class per instance. It does not predict an FDI number.

## Training objective

Ultralytics computes the same set of terms for the one-to-many and the one-to-one branch and adds the two sums. The one-to-many sum starts with weight 0.8 and the one-to-one sum with 0.2. The weights move linearly, once per epoch, to 0.1 and 0.9 at the last epoch. The values printed during training and stored in `results.csv` are those of the one-to-one branch.

| Logged name | Term | Gain in the recipes |
|---|---|---|
| `box_loss` | Complete-IoU loss between predicted and assigned boxes | `box: 7.5` |
| `cls_loss` | Binary cross-entropy between class scores and the assigned target scores | `cls: 0.5` |
| `dfl_loss` | L1 distance between predicted and target box-side offsets, normalized by image size. YOLO26 sets `reg_max: 1`, so no distribution focal loss is involved despite the name | `dfl: 1.5` |
| `seg_loss` | Binary cross-entropy between each instance mask and its target, restricted to the target box and divided by the box area | `box: 7.5` |
| `sem_loss` | Binary cross-entropy plus Dice loss, in equal parts, on the auxiliary semantic map | `box: 7.5` |

The mask terms have no gain of their own and are scaled by `box`. Target masks are downsampled by `mask_ratio: 4`. Predictions are matched to targets by the Ultralytics task-aligned assigner.

## Recipes

Shared by all recipes: seed 42, mixed precision, weight decay 5e-4, translation 0.1, and no flips, mosaic, mixup, copy-paste, erasing, shear, perspective, hue or saturation jitter. Flips stay off because left and right carry meaning in a dental view.

| | Occlusal V1, V2, V3 | Occlusal V4 | Cylindrical V1, V2, V3 color | Cylindrical V3 gray |
|---|---|---|---|---|
| Initial weights | `yolo26l-seg.pt` | checkpoint of the predecessor recipe | `yolo26l-seg.pt` | `yolo26l-seg.pt` |
| Image size | 1024, square batches | 1024, square batches | 1280, rectangular batches | 1280, rectangular batches |
| Batch | 14 | 14 | 36 | 36 |
| Epochs, patience | 150, 40 | 30, 5 | 100, 30 | 100, 30 |
| Optimizer | `auto` | MuSGD, `lr0` 3e-4, `lrf` 0.1, momentum 0.9 | `auto` | `auto` |
| Warm-up, epochs | 3 | 0.5 | 3 | 3 |
| Rotation, degrees | 180 | 180 | 10 | 10 |
| Scale | 0.3 | 0.3 | 0.1 | 0.1 |
| Value jitter `hsv_v` | 0 | 0 | 0 | 0.2 |
| Checkpoint per epoch | no | yes | no | no |
| Boundary band, px | 3 | 3 | 6 | 6 |

Notes on this table:

- **`optimizer: auto`.** Ultralytics ignores the recipe's `lr0` and `momentum` in this mode. It selects MuSGD with learning rate 0.01 and momentum 0.9 when the run has more than 10,000 iterations, and AdamW with learning rate 0.001 for six classes otherwise. The iteration count is `ceil(training images / max(batch, 64)) * epochs`, so the choice depends on the size of the training list. Check the optimizer line in the training log when you reproduce a run.
- **Rectangular batches.** With `rect: true` Ultralytics keeps the wide aspect ratio of the cylindrical images and turns off shuffling of the training order.
- **Rotation.** An occlusal view is trained with any in-plane rotation. A cylindrical view keeps its orientation and is rotated by at most 10°.
- **Occlusal V4** is a short fine-tune. Its initial weights come from the [predecessor recipe](recipes/predecessors/corrected_occlusal_pretrain/train.yaml), which trains `yolo26l-seg.pt` for up to 100 epochs with patience 10 and also saves every epoch. The historical release used `epoch14.pt`, the fifteenth epoch. Keep the per-epoch files when reproducing this selection.
- **Versions within a family** share hyperparameters and differ in their data YAML.

## Checkpoints

Ultralytics validates on the `val` entry of the training data YAML after every epoch.

- `weights/best.pt` is the epoch with the highest fitness. For segmentation, fitness is box mAP50-95 plus mask mAP50-95.
- `patience` stops the run after that many epochs without a fitness improvement.
- `weights/last.pt` is the latest state. It can be resumed only while it still holds the training state, that is, after an interrupted run. When a run finishes, including an early stop by `patience`, Ultralytics removes the optimizer state from `last.pt` and `best.pt` and resets the epoch counter, and refuses to resume from them.
- `weights/epochN.pt` exists when `save_period` is set. `N` counts from zero. These files keep the full training state.

A later evaluation on another list does not change which epoch was saved as `best.pt`. Record the file name of the checkpoint you release.

## What the validation report measures

The evaluator ([evaluate.py](tooth_yolo/evaluate.py)) writes the JSON report named by `evaluate.report_path` (`runs/<recipe>/evaluation/report.json` in the bundled recipes) with two groups of numbers.

**Ultralytics metrics.** `ultralytics_results` holds six aggregates: `box_map`, `box_map50`, `box_map75`, `seg_map`, `seg_map50` and `seg_map75`, where `map` is mAP50-95. Precision, recall and per-class AP are not written to the JSON: Ultralytics prints them to the console and saves its plots under `<train.project>/val/`. These are instance metrics: two neighboring molars merged into one prediction lower them.

**Pixel metrics.** For each image the evaluator predicts with `evaluate.conf: 0.25` and `evaluate.iou: 0.7`, merges all instances of a class into one mask and accumulates intersections and unions over the list.

- `per_class_iou` is the resulting IoU per class. Two merged neighbors of the same class still score well here, so read it together with mask AP and the overlays.
- `boundary_iou` is the same computation restricted to a band of `evaluate.boundary_width_px` pixels along the mask edges, averaged over classes. Keep the band width and image scale fixed when comparing runs.

The evaluator scores the model's detections as returned. The instance filter under `predict.instance_filter` (mask NMS at IoU 0.8, minimum 32 visible pixels) is applied by [predict.py](tooth_yolo/predict.py) when it writes instance masks.

Inspect `results.csv`, the evaluation report and the saved overlays together. See also [dataset preparation](tooth_yolo/annotations.py), [image conversion](tooth_yolo/image_io.py) and the [training entry point](tooth_yolo/train.py).
