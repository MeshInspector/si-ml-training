# Estimating the upper jaw transform

The target is a single rigid transform of the upper jaw in the lower jaw's coordinate frame: a rotation and a translation in millimetres. Both releases predict it from one depth image of the two jaws.

This page describes the input, the two networks, the training objective and how the releases differ. Commands are in the [README](README.md). Numbers come from `recipes/articulation_model_v1/train.yaml` and `recipes/articulation_model_v2/train.yaml`.

```mermaid
flowchart TD
    A["16-bit PNG and JSON metadata"] --> B["Decode upper and lower depth, surface masks, tooth IDs"]
    B --> C["V1: four channels stacked into one ResNet34"]
    B --> D["V2: upper and lower stems, shared ResNet34 stages"]
    C --> E["Average pool to a 4 x 4 grid"]
    D --> F["Fuse the jaws at strides 16 and 32, masked pool to a 4 x 4 grid"]
    E --> G["Shared layer, rotation head and translation head"]
    F --> G
    G --> H["Move sampled upper-surface points by the predicted pose"]
    H --> I["Compare with the same points moved by the target pose"]
```

## Input and target

**Image.** A sample is a 640 × 640, 16-bit, three-channel PNG read in OpenCV BGR order. Blue stores the upper-jaw depth, green the lower-jaw depth and red the tooth numbers of both jaws, packed as `upper_fdi * 1000 + lower_fdi * 10`. A depth value of zero means no surface. Only permanent teeth are accepted. Keep the original 16-bit values: an 8-bit preview loses the depth precision.

**Metadata.** The JSON next to the image defines the projection. Depth in millimetres is `(max_level - value) / level_stride * mm_per_level`. `mm_per_pixel` and `label_frame.origin_canvas_mm` convert pixel positions and depth to coordinates in the label frame.

**Network input.** Both recipes feed four channels: upper depth, lower depth, upper mask and lower mask. Depth is expressed relative to the label-frame origin and divided by 15 mm (`features.depth_scale_mm`), and it is zero outside the mask. Tooth numbers are not a network input in these recipes. The loaders use them to validate the sample.

**Target.** A quaternion and a translation in millimetres. A point `p` of the upper jaw in the label frame moves to `R p + t`.

**Geometry points.** For the geometry loss and the surface metric, the loader samples pixels of the upper surface and converts them to 3D points in the label frame: 1,024 points per sample in training and 4,096 in evaluation. Keep the evaluation budget fixed when comparing runs.

## Architecture

### V1: one encoder for both jaws

V1 ([model.py](v1/articulation/model.py)) stacks the four channels and passes them through an ImageNet-pretrained ResNet34. The first convolution is rebuilt for four channels. The two depth channels start from the mean of the pretrained RGB filters multiplied by 1.5, and the two mask channels start at zero. The final feature map is average-pooled to a 4 × 4 grid, which gives 8,192 values.

### V2: one stem per jaw, shared backbone

V2 ([model.py](v2/articulation_v2/model.py), `architecture: dual_jaw`) keeps the jaws apart until their features are fused.

1. Each jaw has its own stem that reads two channels, its depth and its mask. The stem is the ResNet stem (7 × 7 convolution, batch norm, ReLU, max-pool) with the depth filter initialized to three times the mean pretrained RGB filter and the mask filter at zero.
2. The four residual stages of one ResNet34 process both jaws with shared weights. Features are taken at stride 16 (40 × 40) and stride 32 (20 × 20) and projected to 256 channels.
3. An MLP of the physical X and Y coordinates of each cell is added to the features of both jaws at both scales (`position_encoding.xy_enabled: true`).
4. At each scale the upper and lower maps are concatenated and fused by a 1 × 1 and a 3 × 3 convolution with group norm and GELU (`interaction.mode: conv`).
5. The coarse map is upsampled to 40 × 40, concatenated with the fine map and fused again. Cells without any surface are set to zero.
6. The map is divided into a 4 × 4 grid of regions. Each region is averaged over its cells that contain surface (`pooling.mode: spatial_masked_avg`). The result is joined with 32 occupancy values, the share of upper and of lower surface in each region, which gives 4,128 values.

The model file also contains branches that the released recipe leaves off: cross-attention between the jaws, relative position bias, a jaw embedding, attention displacement, pairwise features, local correlation and tooth tokens.

### Heads, shared by V1 and V2

A linear layer maps the pooled features to 512 values, followed by ReLU and dropout 0.1. Two heads follow, each with one hidden layer of 256 units. The rotation head outputs four values that are normalized to a unit quaternion. The translation head outputs three values that are multiplied by 10 mm (`translation_scale_mm`). The last layer of each head starts with small random weights (std 0.001) and zero bias, and the first quaternion bias is set to 1, so initial predictions are close to the identity transform.

## Training objective

Both recipes use the same three terms with the same weights (`losses` in [v1/articulation/geometry.py](v1/articulation/geometry.py) and [v2/articulation_v2/geometry.py](v2/articulation_v2/geometry.py)). The loss is evaluated in full precision.

| Term | Definition | Weight |
|---|---|---|
| Geometry | Each sampled upper-surface point is moved by the predicted pose and by the target pose. With `e` the distance between the two positions in millimetres and `u = e / 1 mm`, the point contributes `0.5 u^2` when `u <= 1` and `u - 0.5` otherwise. The mean is taken over points, then over samples | 1.0 |
| Rotation | Squared Frobenius distance between the predicted and target rotation matrices, divided by 8. This equals `(1 - cos(angle)) / 2` and lies between 0 and 1 | 0.1 |
| Translation | Smooth L1 of the translation error divided by 10 mm. The penalty is quadratic for errors below 10 mm per axis and linear above | 0.1 |

The geometry term carries ten times the weight of the other two and is the only term that depends on rotation and translation together. The rotation and translation terms supervise each head on its own.

V2 also implements contact weighting of the geometry term, a signed-gap term and a penetration term. All three are disabled in the released recipe and add nothing to the loss.

## Optimization and augmentation

| | V1 | V2 |
|---|---|---|
| Epochs | 100 | 200 |
| Early-stopping patience, epochs | 20 | 40 |
| Batch size | 80 | 80 |
| Optimizer | AdamW, learning rate 6e-4, weight decay 1e-4 | same |
| Schedule | linear warm-up over 5 epochs, then cosine decay to 1e-6 | same |
| Precision, gradient clip | mixed precision, 1.0 | same |
| Augmentation | none | upper-jaw in-plane warp |

**Upper-jaw in-plane warp (V2).** For half of the samples of an epoch, the upper-jaw depth, mask and tooth numbers are rotated about the viewing axis by up to ±6° and shifted by up to ±3 mm in X and Y. The lower jaw is untouched. The target pose is composed with the inverse of the warp, so the final position of the upper jaw stays the same, and the geometry points are resampled from the warped surface. A draw that keeps less than 80% of the upper surface inside the frame is repeated up to four times before the sample is left unchanged. The decision and the parameters are a deterministic function of seed, epoch and sample. The recipe also defines tooth dropout, which is disabled.

## Checkpoints and evaluation

Validation runs after every epoch in full precision.

| File | Criterion, lower is better |
|---|---|
| `best.pt` | `case_mean_surface_error_mm`. Early stopping counts epochs without improvement of this value |
| `best_angle.pt` | Mean rotation error per case, in degrees |
| `best_translation.pt` | Mean translation error per case, in millimetres |
| `last.pt` | Latest state, used for resume |

The three best files can come from different epochs. Record which one you release.

**Surface error.** For one sample, the 4,096 upper-surface points are moved by the predicted pose and by the target pose, and the distances are averaged. Samples of one case are averaged, and `case_mean_surface_error_mm` is the mean over cases.

The evaluation report also contains:

- the distribution of case surface error, rotation error and translation error (mean, median, p95, max), with the translation error also given per axis;
- `case_success_rates`, the share of cases with surface error at most 0.5, 1 and 2 mm;
- two baselines, an identity pose and the mean training pose, with the paired difference per case and a bootstrap interval that resamples whole patients (2,000 repeats, 95%);
- subgroups such as samples cropped by the frame, samples with clipped depth, jaws with fewer than 12 visible teeth and targets rotated by more than 30°.

Keep all samples of a patient in one partition. The bootstrap interval describes patient sampling. It does not measure the variation between training seeds.

See the [input decoder](v2/articulation_v2/data.py), the [V1 trainer](v1/articulation/engine.py) and the [V2 trainer](v2/articulation_v2/engine.py).
