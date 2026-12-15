# Dental ML training

Training and evaluation code for tooth positioning, jaw articulation and tooth
segmentation. The [recipe catalog](catalog.json) maps model variants to their
training packages and configuration templates.

| Task | Training and evaluation commands | Architecture and release differences |
|---|---|---|
| Tooth positioning | [positioning/](positioning/README.md) | [Pipeline diagram and model guide](positioning/PIPELINE.md) |
| Jaw articulation | [articulation/](articulation/README.md) | [Pipeline diagram and model guide](articulation/PIPELINE.md) |
| Tooth segmentation | [segmentation/](segmentation/README.md) | [Pipeline diagram and model guide](segmentation/PIPELINE.md) |

## Set up the environment

The GPU recipes target Linux, Python 3.10 and an NVIDIA driver compatible with
PyTorch CUDA 12.8. Run these commands from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel ninja
python -m pip install -r requirements-gpu.txt

# Install the requirements for the task you want to run.
python -m pip install -r positioning/requirements.txt
python -m pip install -r articulation/requirements.txt
python -m pip install -r segmentation/requirements.txt
python -m pip check
```

Positioning also needs PyTorch3D. With Torch already installed, build its CPU
extension using a C++ compiler. The CUDA Torch wheel can still run the model
on the GPU.

```bash
FORCE_CUDA=0 PYTORCH3D_FORCE_NO_CUDA=1 python -m pip install --no-build-isolation \
  'pytorch3d @ git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47'
```

Install the system libraries required by your OpenCV wheel, such as
`libGL` on Ubuntu, if the wheel cannot import them.

## Configure a run

1. Enter the task directory and copy a complete recipe to `train.local.yaml`.
   Set the dataset, split, initial weights and output paths in that copy. Absolute
   paths are supported in local configs.
2. Supply prepared inputs and any required snapshots or weights. Large datasets
   can live on another disk. Small input manifests can go under the task's
   `inputs/` directory. The default output location is the task's `runs/`.
3. Run the task's documented CLI with `--config train.local.yaml`. Give each run
   a fresh output location. Keep its resolved config, exact split and full
   training checkpoint together if you plan to resume it.

For historical reproduction, restore the original split membership and order
from your private backup. For a new run, keep all samples of the same patient
in one partition. Dataset tools with `reference` and `secondary` source labels
use neutral identifiers when generating new splits. Store the new split with
the run.

Segmentation uses Ultralytics 8.4.89. Review the applicable AGPL-3.0 or
Enterprise terms before distribution or deployment. [Ultralytics licensing](https://www.ultralytics.com/license)

# License

The source code in this repository is licensed under the GNU General Public License v3.0 only (`GPL-3.0-only`). The full text is in [LICENSE](LICENSE).
