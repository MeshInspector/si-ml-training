# Tooth instance segmentation

Choose an occlusal recipe for a top-down view of the arch or a cylindrical recipe for an unwrapped surface. Each predicts an instance mask and anatomical class for every detected tooth. Prepare paired images and polygon labels in the appropriate projection before choosing the initial weights.

See the [model architecture, training pipeline and release differences](PIPELINE.md).

Train from `segmentation/`. The [catalog](../catalog.json) lists occlusal
height-map and cylindrical projection recipes. Each input image has a
corresponding instance polygon label in YOLO format. Supply a local
`data.yaml` with train/val paths and class names. Keep all views of a patient
in the same partition and preserve image/label pairs.

If starting from renders and color masks, copy
[the preparation template](tooth_yolo/configs/tooth_yolo.yaml) to
`prepare.local.yaml`. Set `data.cases_root`, `data.legend_path` and
`data.yolo_dataset_dir`. Run
`python -B -m tooth_yolo.runs.run_prepare_tooth_yolo --config prepare.local.yaml`.
The resulting dataset YAML and labels are local artifacts.

## Train and evaluate

```bash
recipe=recipes/cylindrical/stage2_cylindrical_v3_gray/train.yaml
cp -n "$recipe" train.local.yaml
# Set train.data, train.model, train.project and train.name.
python -B -m tooth_yolo.runs.run_train_tooth_yolo --config train.local.yaml

cp -n train.local.yaml evaluate.local.yaml
# Set evaluate.weights to the checkpoint and choose fresh report and overlay paths.
python -B -m tooth_yolo.runs.run_evaluate_tooth_yolo --config evaluate.local.yaml
```

Paths such as `train.data` resolve from the current working directory.
Use the same prepared view for evaluation. For historical recovery, reuse
the exact train and val inventories from your private backup, including the
lists from directory-based V1 recipes. Run against a working copy of the
dataset because Ultralytics may create label caches. If using the experiment
runner, update `experiment.train_data` and `experiment.custom_eval_data` too.

The pipeline CLI can run training and evaluation together. In that case
leave `evaluate.weights` empty to evaluate the newly trained checkpoint.
For resume, supply the full `last.pt` as `train.model`, enable
`train.resume` and restore the dataset YAML and outputs expected by the
checkpoint. For Stage I V4 warm-start training, use the checkpoint produced
by the [predecessor recipe](recipes/predecessors/corrected_occlusal_pretrain/train.yaml).

## Dataset utilities

Mixed-dataset utilities use the domain labels `reference` and `secondary`.
The group modes `secondary_patient_prefix` and `secondary_patient_id` derive
patient groups from jaw-specific filenames in the secondary input format.
When using threshold calibration, set `dataset_domain: reference` on each
release entry. Hard replay requires `source.secondary_dataset_root` to
identify the dataset it may sample from. Domain labels are part of the
deterministic selection rules for newly generated splits. Supply existing
lists directly to replay a historical training split.
