# Tooth positioning

Each tooth contributes a geometry token to a case-wide prediction. The encoder samples the surface of each tooth, and the decoder uses its neighbors and the opposing arch to predict a rotation and displacement. When moving between releases, keep the tooth order, sampling policy, target revision and checkpoint selector together.

See the [model architecture, training pipeline and release differences](PIPELINE.md).

This package predicts target tooth poses from prepared tooth point clouds.
The [catalog](../catalog.json) maps each release to its package and recipe.
Run these commands from `positioning/` with the root environment active.

## Data and training

Each case provides point clouds, anatomical directions and a target revision.
Use the layout specified by the chosen recipe, such as `clouds/`,
`bases.json` and `Revision_target.json`. Keep the coordinate convention,
tooth order and preprocessing settings consistent with your inputs.
An external split is a JSON object with `train_case_ids` and
`val_case_ids`. For example, a synthetic split can be written as
`{"train_case_ids": ["demo-train"], "val_case_ids": ["demo-val"]}`.
For historical runs, use the original lists and checkpoint from your archive.

```bash
recipe=recipes/pnnext_v15_v2_aws
cp -n "$recipe/train.yaml" train.local.yaml
# Set dataset.data_root and training.case_split_path.
# Set the matching training.warm_start_from_checkpoint and a fresh training.run_name.
python -B -m pnnext_v15_v4.cli.train_real --config train.local.yaml
```

Relative dataset and checkpoint paths in PNNeXt YAML resolve from the package
directory, for example `pnnext_v15_v4/`. Absolute paths in a local config are
also accepted. Set `dataset.precomputed_root` when using cached tensors. To
create precomputed data, copy the package's `config/default_precompute.yaml`,
edit the input and output paths, and pass it to
`python -B -m pnnext_v15_v4.cli.precompute_dataset --config precompute.local.yaml`.

For a sweep, copy `$recipe/sweep.yaml` to `sweep.local.yaml`, point
`base_train_config` to the local training config and choose a fresh
`sweep_name`. Validate before launching.

```bash
python -B workflow_v4/run_experiments.py --sweep sweep.local.yaml --dry-run
python -B workflow_v4/run_experiments.py --sweep sweep.local.yaml
```

## Evaluate

Copy the release's `evaluate.yaml` and set its dataset paths. Pass the
checkpoint, its own configuration snapshot and the split explicitly. Use
`workflow_v2/evaluate_experiment.py` for PNNeXt v2 and the workflow below for
the other variants. Set the module directory to the package named in the
catalog.

```bash
cp -n "$recipe/evaluate.yaml" evaluate.local.yaml
# Substitute the checkpoint and snapshot files from the same run.
weights="$PWD/inputs/weights/best_task.pt"
snapshot="$PWD/inputs/weights/config_snapshot.json"
split="$PWD/inputs/splits/validation.json"
python -B workflow_v4/evaluate_experiment.py --workspace-root . \
  --module-dir pnnext_v15_v4 --config evaluate.local.yaml \
  --checkpoint "$weights" --config-snapshot "$snapshot" \
  --case-split "$split" --splits val --output-dir runs/evaluation-01
```

For locked evaluation, pass `--locked-eval-manifests` with a JSON object
mapping `val_locked_snap_to_target` and `val_locked_bridge_posterior` to
absolute paths. Use the corresponding validation split for each manifest.
The evaluator writes `evaluation_summary.json` and
`generated_evaluation_final.yaml` to the selected output directory.

## Resume and predecessor stages

The v15.2 recipe uses warm-start training. The two configurations under
`recipes/predecessors/` describe the initial stage and its continuation.
Use the archived split and checkpoint for any historical recovery. In a local
resume config set `training.resume_from_checkpoint`, clear
`training.warm_start_from_checkpoint` and choose fresh output directories.
For older checkpoints also supply `training.resume_source_run_dir` containing
the original summary, metrics and configuration snapshot. Preserve the
checkpoint's dataset layout and resume state. For newer checkpoints keep
`last.pt` and its associated `.resume/best/` files together.
