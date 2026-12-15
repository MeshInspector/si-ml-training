# From tooth geometry to a final pose

A prediction is one rigid motion per present tooth. A case supplies the starting geometry and a target revision. The target is used for supervision and evaluation only. At inference the model sees the starting geometry, tooth identity, anatomical axes and an optional set of locked teeth.

This page describes the model, the training objective and how the five releases differ. Commands are in the [README](README.md). Numbers come from `recipes/<release>/train.yaml`. Code references point to `pnnext_v15_v4`, the package of the newest release, unless a release is named.

```mermaid
flowchart TD
    A["Per tooth: 1,024 centered points, center, occlusal and buccal axes, lock flag"] --> B["PointNeXt encoder, shared by all teeth: 512-d code"]
    B --> C["Tooth token, 256-d: code and center plus tooth, jaw, axis and lock embeddings"]
    C --> D["Jaw-local stage: 3 residual 1D convolution blocks along each arch"]
    D --> E["Cross-jaw attention 1"]
    E --> F["4 global attention blocks with distance bias and two jaw tokens"]
    F --> G["Cross-jaw attention 2"]
    G --> H["Rotation head: unit quaternion. Translation head: center displacement"]
    H --> I["Hard lock: identity motion for locked teeth"]
```

The diagram shows the v15 block order. The other orders are listed under [Decoder](#decoder).

## Inputs, targets and outputs

**Slots.** A case is a tensor of 32 tooth slots. Slot `i` holds the tooth labelled `i + 1`; slots 0–15 are the upper jaw and 16–31 the lower jaw. A presence mask marks the teeth that exist. Every per-tooth quantity below has this slot layout.

**Clouds.** Each tooth is represented by 1,024 surface points. The v9.1, v15.1 and v15.2 recipes set `use_fps: false`: the loader takes the first 1,024 points of the stored cloud and pads a shorter cloud by repeating random points, so the stored clouds must already be sampled. The v2 and v8.1 recipes run farthest-point sampling with a random start instead. The tooth center is the mean of the sampled points, and the cloud is stored relative to that center.

**Normalization.** All releases use `normalization_mode: fixed` with `fixed_scale: 80.0`. Every coordinate is divided by 80 mm and no shift is applied, so one normalized unit is 80 mm.

**Axes.** Each tooth has an occlusal and a buccal direction vector read from `bases.json`.

**Target.** The target revision stores a rigid transform `x -> R x + b` per tooth in world millimetres. The target rotation is the quaternion of `R` in `wxyz` order. The target translation is the displacement of the tooth center, `(R c + b - c) / 80`. From v8.1 on, a present tooth without a transform in the revision receives an identity target (`missing_revision_target_policy: identity`).

**Output.** For each slot the model returns a unit quaternion `q` and a center displacement `delta` in normalized units. In normalized coordinates a point `x` of a tooth with input center `c` moves to `R(q) (x - c) + c + delta`. For a point of the original scan in millimetres this is `x_mm' = R(q) (x_mm - c_mm) + c_mm + 80 delta`: only the predicted displacement is multiplied by 80.

**Raw and final outputs.** With `hard_lock_outputs` (v15) the model returns the head outputs as `raw_rotations` and `raw_translations`, and a second pair, `rotations` and `translations`, in which locked teeth are overwritten with the identity quaternion and zero displacement. The losses read the raw pair. Exported predictions use the final pair.

## Architecture

### Tooth encoder

The encoder is the same file in all five packages ([pointnext.py](pnnext_v15_v4/modeling/pointnext.py)) and its weights are shared by all teeth.

1. Set abstraction 1 samples 256 points by farthest-point sampling, groups 32 nearest neighbours around each, applies a two-layer shared MLP to the relative coordinates (128 channels, batch norm, GELU) and max-pools over the neighbours. Three residual MLP blocks follow (layer norm, expansion 4, dropout 0.1).
2. Set abstraction 2 repeats this with 64 points and 256 channels, again followed by three residual blocks.
3. The mean and the maximum over the 64 points are concatenated and projected to a 512-d code.

Farthest-point sampling inside the encoder starts from a random point in training and in evaluation. Repeated evaluations of one checkpoint can therefore differ slightly; treat small differences between runs as noise.

### Tooth token

The 512-d code and the normalized center are projected to 256 dimensions. Added to this are a learned tooth-slot embedding, an MLP of the center, an MLP of the two axis vectors and a learned jaw embedding. In v15 a learned `locked_embedding`, initialized to zero, is added to the tokens of locked teeth.

### Decoder

The decoder ([model.py](pnnext_v15_v4/modeling/model.py)) is built from three kinds of blocks.

**Jaw-local blocks** (all releases). Three residual blocks per arch, with separate weights for the upper and lower arch. Each block is layer norm, 1D convolution with kernel 3, GELU, dropout and a second convolution. The convolution runs along the slot order, so a tooth exchanges information with its immediate neighbours in the same arch.

**Global blocks** (four, 8 heads, feed-forward width 1,024).

- v2 uses standard post-norm transformer encoder layers over the 32 tooth tokens.
- From v8.1 on, the blocks are pre-norm and the attention logits receive an additive bias `alpha * MLP(distance between tooth centers)`. `alpha` is a learned scalar initialized to zero, so training starts from plain attention. Two jaw tokens join the sequence. Each is the mean of the tooth tokens of its jaw plus a learned vector, placed at the mean center of that jaw. After the blocks, the state of each jaw token is concatenated to every tooth of its jaw as input to the heads.

**Cross-jaw blocks** (two, 4 heads, feed-forward width 512, from v8.1 on). Upper teeth attend to lower teeth and lower teeth to upper teeth. Each head adds a bias computed by a small MLP from the distance `d` between tooth centers in world millimetres, using the features `d`, `log d` and `1 / (1 + d)`. v15 adds the horizontal and vertical parts of that distance, measured against the case occlusal normal, which is the sign-aligned mean of the tooth occlusal axes (`cross_jaw_bias_feature_mode: dist_h_v_decomposed`). The block output is blended with its input through a learned gate, `h + sigmoid(g) * (block(h) - h)`. In v15, locked teeth are visible to the other jaw as context, but their own tokens are not updated by cross-jaw attention (`cross_jaw_locked_query_mode: key_value_only`). A case with one jaw passes through unchanged.

| Release | Block order |
|---|---|
| v2 | jaw-local, then 4 global |
| v8.1, v9.1 | jaw-local, 4 global with the jaw tokens built once, then 2 cross-jaw |
| v15.1, v15.2 | jaw-local, cross-jaw, 4 global, cross-jaw. Jaw tokens are rebuilt from the current tooth tokens before each global block |

### Heads

Each tooth feeds two MLPs with hidden sizes 192, 256 and 64. Their input is the decoder token, the jaw-token state of its jaw (from v8.1 on) and a skip connection carrying the encoder code and center. The rotation head outputs four values normalized to a unit quaternion. The translation head outputs the center displacement directly, without `tanh` or scaling.

## Training objective

The loss is a weighted sum of the terms below ([losses.py](pnnext_v15_v4/modeling/losses.py), `combined_qt_loss`). The weights shown are those of v15.2. The [release table](#release-differences) gives the other releases.

A tooth is supervised when it is present and has a target. In v15 (`locked_supervision_mode: replace_identity`) locked teeth are removed from the first three terms and from the two progress terms and are supervised by the locked-identity term instead.

Several terms compare the **clearance** of a tooth pair. For every point of one tooth, take the distance to the nearest point of the other tooth; average the 8 smallest of these distances; do the same in the other direction and average the two results. Clearance is computed in world millimetres on a fixed subsample of each cloud.

| Term | What it measures | Weight | Function |
|---|---|---|---|
| Rotation | Geodesic angle between predicted and target quaternion, in radians | 0.3 | `quaternion_geodesic_loss` |
| Translation | Euclidean norm of the center-displacement error in normalized units. An error of 1 mm contributes 0.0125 | 1.0 | `translation_l2_loss` |
| Pointwise | Mean squared coordinate difference between the cloud moved by the prediction and the cloud moved by the target, in normalized units | 100 | `pointwise_mse_loss` |
| Bite tight | Upper and lower teeth closer than in the target. Pairs are formed from each tooth and its nearest tooth of the other jaw in the target pose. Penalty per pair: `max(0, max(c_target - 0.2, 0.02) - c_pred)^2`, on 128 points per tooth (64 in v15.1). Only the two largest penalties of each case enter the mean | 0.01 | `bite_tight_loss` |
| Asymmetric shift progress | For teeth whose target moves at least 0.5 mm: predicted center displacement projected on the target direction, minus the target distance. Smooth L1 of the error over 1 mm, doubled when the tooth stops short | 0.02 | `asymmetric_shift_progress_loss` |
| Asymmetric rotation progress | For teeth whose target rotates at least 3°: predicted rotation vector projected on the target axis, minus the target angle. Smooth L1 of the error over 5°, doubled for undershoot | 0.01 | `asymmetric_rot_progress_loss` |
| Locked identity | For locked teeth: smooth L1 of the center displacement over 1 mm, plus 0.3 times smooth L1 of the rotation angle over 5° | 0.1 | `locked_identity_loss` |
| Locked-neighbor collision | A movable tooth next to a locked tooth in the same arch, closer than in the target: `max(0, max(c_target - 0.03, 0.02) - c_pred)^2`, 64 points per tooth | 0.02 | `locked_neighbor_collision_loss` |
| Intra-arch contact | Two adjacent movable teeth of one arch. Too close: `max(0, max(c_target - 0.03, 0.02) - c_pred)^2`. Too open, weighted 0.25: `max(0, c_pred - (c_target + 0.10))^2` | 0.01 | `intra_arch_neighbor_contact_loss` |

The last five terms exist only in the v15 packages. Bite tight uses the same formula in v8.1, v9.1 and v15. For the bite and neighbor terms, v15 places locked teeth in their input pose before measuring clearance (`use_hard_locked_geometry_for_bite_collision`).

**Per-tooth weights.** The rotation and translation terms are weighted means over teeth. Two factors are multiplied:

- Difficulty (from v8.1 on): `1 + clamp((shift_mm - 0.5) / 0.5, 0, 1) + clamp((angle_deg - 5) / 5, 0, 1)`, where shift and angle describe the target motion of the tooth. The result is limited to 1–3 and rescaled to a mean of one over the supervised teeth.
- Social six: teeth labelled 6–11 and 22–27 are multiplied by 5 (by 3 in v2).

The pointwise term and the geometric terms are not weighted per tooth.

**Weight warm-up.** Four weights ramp linearly from zero to their value. The validation loss uses the weights of the current epoch, so the total loss is not comparable between epochs while a ramp is active.

| Term | v2 | v8.1, v9.1 | v15.1 | v15.2 |
|---|---|---|---|---|
| Pointwise | epochs 4–8 | epochs 4–8 | epochs 4–8 | full from epoch 1 |
| Bite tight | — | epochs 12–23 | epochs 12–23 | full from epoch 1 |
| Locked-neighbor collision, intra-arch contact | — | — | epochs 5–19 | full from epoch 1 |

**Terms that do not train the model.** `w_collision` is 0 in every recipe. The v9.1 recipe enables occlusal projection overlap, occlusal distance uniformity and anterior axis alignment with weight 0, so they are logged as metrics only. The v15 recipes disable the horizontal bite vector and `paper_l_uni` terms.

## Training-time augmentation

Augmentation applies to training data only. Validation data is loaded without it. The loader applies the steps in the order of this table.

| Step | Effect | Recipes |
|---|---|---|
| Mirror | Reflects the case left to right: `x` changes sign, slots are reversed within each arch and quaternions become `(w, x, -y, -z)`. The decision is a deterministic function of seed, epoch and case | v15.2, probability 0.25 |
| Locked teeth | With probability 0.3, one to three teeth are locked. Candidates are teeth whose target motion is at most 0.5 mm and 5°. Molars are preferred (sampling weights 2.0 molar, 1.25 premolar, 0.25 anterior) and the jaw is chosen with equal probability. In 20% of these draws a run of two or three adjacent teeth is locked instead. A locked tooth is placed in its target pose, its target becomes identity and its lock flag is set | v15.1, v15.2 |
| Target-pose synthesis | The input pose is replaced by a synthetic one derived from the target. Each tooth is rotated by a random angle within ±20° about a random axis and shifted by Gaussian noise with a standard deviation of 1.5 mm per axis, capped at 2.2 mm. The target becomes the motion that undoes this change. A draw in which two tooth centers come within 0.5 mm is repeated up to 8 times before the original sample is kept. Teeth chosen for locking are not perturbed | v9.1 probability 0.3, v15.1 0.5, v15.2 0.2 |
| Center jitter | Gaussian noise with a standard deviation of 0.15 mm, clipped at 0.55 mm, is added to tooth centers in 40% of samples. The target displacement is corrected so that the final position is unchanged | v8.1 and later |
| Point jitter | Gaussian noise with a standard deviation of 0.0015 normalized units (0.12 mm), clipped at 0.01, is added to the points in 70% of samples | v8.1 and later |

## Optimization and checkpoints

All recipes use AdamW with weight decay 1e-4, full precision and seed 42.

| Release | Epochs | Batch | Learning rate | Gradient clip | Early-stopping patience |
|---|---|---|---|---|---|
| v2 | 60 | 24 | 1e-4, constant | none | 20 |
| v8.1 | 80 | 24 | 1e-4, constant | none | 30 |
| v9.1 | 120 | 24 | 5e-5, cosine to 1e-6 | 1.0 | 40 |
| v15.1 | 120 | 20 | 5e-5, cosine to 1e-6 | 1.0 | 35 |
| v15.2 | 20 | 20 | 3e-5, cosine to 1e-6 | 1.0 | 10 |

v15.2 is a warm start. It loads model weights from an earlier checkpoint, requires the same model and preprocessing settings and starts with a new optimizer, scheduler and epoch counter. The stage that produced that checkpoint is described by `recipes/predecessors/`: 120 epochs at 5e-5, target-pose probability 0.5, no mirroring and the v15.1 warm-up schedule.

Each validation can update several checkpoints. They follow different criteria and often come from different epochs.

| File | Criterion, lower is better | Saved by |
|---|---|---|
| `best.pt` | Validation total loss. Early stopping counts validations without improvement of this value | all |
| `best_task.pt` | `0.3 * rot_mean / 5° + 0.3 * center_mean / 1 mm + 0.2 * rot_p90 / 10° + 0.2 * center_p90 / 2 mm` | v8.1 and later |
| `best_task_2.pt` | The same four errors with weights 0.24, 0.24, 0.18, 0.18, plus `0.10 * max(0, 0.2 mm - d_p10) / 0.2 mm + 0.06 * collision_rate / 0.3` | v9.1 and later |
| `best_task_3.pt` | A further variant with occlusal and anterior metrics | v9.1 only |

The errors in these scores are measured on validation teeth that need to move: target displacement of at least 0.5 mm or target rotation of at least 3°. Center error is in world millimetres and rotation error in degrees. `d_p10` is the 10th percentile over cases of the smallest point distance between any upper and any lower tooth in the predicted pose. `collision_rate` is the share of cases in which that distance is at most 0.1 mm.

Record the file name, epoch and hash of the checkpoint you release. A model selected by one criterion is not interchangeable with a model selected by another.

## Reading an evaluation report

`workflow_v4/evaluate_experiment.py` writes `evaluation_summary.json` with one block per split.

- `model_metrics` holds center error in millimetres and rotation error in degrees (mean, median, p90, max) for `all_teeth` and for `non_identity_teeth`.
- `identity_baseline_metrics` holds the same errors for a prediction that leaves every tooth in place. `improvements_vs_identity` compares the two.
- `cross_jaw_clearance_proxy_mm` and `inter_arch_collision_rate` describe how close the predicted arches come, using a 0.1 mm threshold by default.
- `motion_undershoot_diagnostics` reports how much of the target motion the prediction covers.

Keep these points in mind when comparing numbers.

- The evaluator's default definition of a non-identity tooth is 1.0 mm or 5°. The training scores and the sweep recipe use 0.5 mm or 3°. Pass `--identity-shift-mm-threshold` and `--identity-rot-deg-threshold` to make the subsets match.
- Clearance and collision values are computed on sampled points. They depend on the number of points per tooth and do not establish mesh intersection.
- Compare models on the same split, sampling settings and thresholds. A locked scenario also needs its manifest.

## Release differences

A dash means the recipe has no such setting.

| | v2 | v8.1 | v9.1 | v15.1 | v15.2 |
|---|---|---|---|---|---|
| Package | `pnnext_v2` | `pnnext_v8` | `pnnext_v9` | `pnnext_v15` | `pnnext_v15_v4` |
| Evaluator | `workflow_v2` | `workflow_v4` | `workflow_v4` | `workflow_v4` | `workflow_v4` |
| Case layout | `xyz_obs/`, `revisions/Revision_2.json` | `clouds/`, `Revision_target.json` | same as v8.1 | same as v8.1 | same as v8.1 |
| Point sampling in the loader | FPS, random start | FPS, random start | first 1,024 points | first 1,024 points | first 1,024 points |
| Global attention | standard | distance bias | distance bias | distance bias | distance bias |
| Jaw tokens, cross-jaw blocks | — | yes | yes | yes | yes |
| Cross-jaw before and after the global blocks | — | — | — | yes | yes |
| Horizontal and vertical cross-jaw distance features | — | — | — | yes | yes |
| Lock embedding and hard lock | — | — | — | yes | yes |
| Rotation, translation, pointwise weights | 0.3, 1, 100 | 0.3, 1, 100 | 0.3, 1, 100 | 0.3, 1, 100 | 0.3, 1, 100 |
| Social-six multiplier | 3 | 5 | 5 | 5 | 5 |
| Difficulty weighting | — | yes | yes | yes | yes |
| Bite-tight weight | — | 0.003 | 0.003 | 0.007 | 0.01 |
| Shift and rotation progress weights | — | — | — | 0.02, 0.01 | 0.02, 0.01 |
| Locked identity, locked-neighbor, intra-arch weights | — | — | — | 0.1, 0.02, 0.01 | 0.1, 0.02, 0.01 |
| Point and center jitter | off | on | on | on | on |
| Target-pose synthesis probability | — | — | 0.3 | 0.5 | 0.2 |
| Locked-teeth probability | — | — | — | 0.3 | 0.3 |
| Mirror probability | — | — | — | — | 0.25 |
| Initialization | from scratch | from scratch | from scratch | from scratch | warm start |

The v9.1 and v15 recipes also carry a tooth-graph branch with `tooth_graph_integration_mode: none`, which leaves it inactive.

## Where to look in the code

| Topic | File |
|---|---|
| Encoder | [pnnext_v15_v4/modeling/pointnext.py](pnnext_v15_v4/modeling/pointnext.py) |
| Tokens, decoder, heads, hard lock | [pnnext_v15_v4/modeling/model.py](pnnext_v15_v4/modeling/model.py) |
| Loss terms and their sum | [pnnext_v15_v4/modeling/losses.py](pnnext_v15_v4/modeling/losses.py) |
| Per-tooth weights, warm-up, validation scores, checkpoint selection | [pnnext_v15_v4/engine/train.py](pnnext_v15_v4/engine/train.py) |
| Sampling, centering, normalization | [pnnext_v15_v4/data/preprocessing.py](pnnext_v15_v4/data/preprocessing.py) |
| Targets, target-pose synthesis, locked teeth | [pnnext_v15_v4/data/datasets.py](pnnext_v15_v4/data/datasets.py) |
| Mirror | [pnnext_v15_v4/data/mirror.py](pnnext_v15_v4/data/mirror.py) |
| Evaluation report | [workflow_v4/evaluate_experiment.py](workflow_v4/evaluate_experiment.py) |
| Release settings | [recipes/pnnext_v15_v2_aws/train.yaml](recipes/pnnext_v15_v2_aws/train.yaml) and its siblings |
