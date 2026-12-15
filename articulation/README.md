# Jaw articulation

The prediction moves the upper jaw relative to the lower jaw. V1 encodes the jaw channels together in a single ResNet. V2 starts with separate upper and lower stems, shares backbone weights and fuses the resulting spatial features. Validate the pose in the same lower-jaw frame used to encode the targets.

See the [model architecture, training pipeline and release differences](PIPELINE.md).

The [catalog](../catalog.json) lists both releases. Inputs are prepared depth
PNG and JSON pairs with projection, scale and target rigid transforms. Keep a
patient-level split and its matching manifest with your data. Relative data
paths resolve from `v1/` or `v2/`. Run the examples from `articulation/`.

## V2

Copy the recipe, set `data.root`, `data.split_file` and
`data.manifest_file`, and choose `experiment.name` and an output directory.
The recipe uses ImageNet pretrained ResNet34 weights. On an offline machine,
supply the appropriate cached weights or pass a local backbone checkpoint
with `--backbone-checkpoint`.

```bash
cp -n recipes/articulation_model_v2/train.yaml train.local.yaml
# Fill in the data and output paths.
python -B v2/run.py prepare --config train.local.yaml
python -B v2/run.py train --config train.local.yaml
# Set run to the directory created by training.
run="$PWD/runs/articulation/run-01"
python -B v2/run.py evaluate --config train.local.yaml \
  --checkpoint "$run/best.pt" --split val --output "$PWD/runs/validation-01"
```

`prepare` validates input data and the split. To resume V2, use the
resolved config from the run and `train --resume /path/to/last.pt`. V2
also provides `generate-dataset` for offline augmentation of prepared inputs.

## V1

Set `data.root` and `data.split_file` in a local copy. The split's companion
manifest must be next to it with the expected basename and `.manifest.json`
suffix. Preserve the input file sizes and modification times when restoring a
backup. If timestamps changed, verify the original content against the
manifest and regenerate file metadata on a private copy of the split.

```bash
cp -n recipes/articulation_model_v1/train.yaml train-v1.local.yaml
recipe="$PWD/train-v1.local.yaml"
(cd v1 && python -B -m articulation train --config "$recipe")
# Use an absolute checkpoint path and a separate output directory for validation.
weights="$PWD/inputs/weights/v1/best.pt"
output="$PWD/runs/validation-v1"
(cd v1 && python -B -m articulation evaluate --config "$recipe" \
  --checkpoint "$weights" --split val --output "$output")
```

Evaluate with a full training checkpoint and matching inputs. Serving bundles
may use a different checkpoint format.
