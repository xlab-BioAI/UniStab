<div align="center">

# UniStab

### A unified predictor of protein stability changes across all mutation types

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Lightning](https://img.shields.io/badge/Lightning-792EE5?logo=lightning&logoColor=white)
[![Hydra](https://img.shields.io/badge/Hydra-1e90ff?logo=dropbox&logoColor=white)](https://github.com/facebookresearch/hydra)
[![Chemical Science](https://img.shields.io/badge/Chemical%20Science-10.1039%2FD6SC02103D-B31B1B)](https://doi.org/10.1039/D6SC02103D)
[![Container preview](https://img.shields.io/badge/GHCR-preview-2496ED?logo=docker&logoColor=white)](https://github.com/users/xtanh/packages/container/package/unistab)
[![Checks](https://github.com/xlab-BioAI/UniStab/actions/workflows/ci.yml/badge.svg)](https://github.com/xlab-BioAI/UniStab/actions/workflows/ci.yml)

**[Paper](https://doi.org/10.1039/D6SC02103D) · [Model weights](https://drive.google.com/file/d/1NEe60FXqpmwLi445SJ93d9_Dpqhdy7YA/view?usp=sharing) · [Quick start](#quick-start) · [Training](#training-and-development) · [HPC guide](docs/containers.md)**

</div>

UniStab predicts protein stability changes from wild-type and mutant sequences across **single-point**, **multi-point**, and **indel** mutations.

![UniStab model overview](assets/model.png)

**Negative predicted ΔΔG means increased stability.**

## Quick start

Use the public [container preview](https://github.com/users/xtanh/packages/container/package/unistab) on a Linux amd64 GPU host with an NVIDIA driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

**1. Get the code and image**

```bash
git clone https://github.com/xlab-BioAI/UniStab.git
cd UniStab
docker pull ghcr.io/xtanh/unistab:1.1.0-preview.20261125
mkdir -p weights cache results
```

**2. Download the weights**

Save the [UniStab checkpoint](https://drive.google.com/file/d/1NEe60FXqpmwLi445SJ93d9_Dpqhdy7YA/view?usp=sharing) as `weights/unistab.ckpt`. The first prediction downloads ESMFold/ESM-2 weights (approximately 8 GB) into `cache/`; subsequent runs reuse them.

**3. Run a prediction**

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/weights:/weights:ro" -v "$PWD/cache:/cache" \
  -v "$PWD/examples:/input:ro" -v "$PWD/results:/output" \
  ghcr.io/xtanh/unistab:1.1.0-preview.20261125 \
  predict --checkpoint /weights/unistab.ckpt \
  --data /input/mutations.csv --output /output
```

Predictions are saved to **`results/Test_predictions.csv`**. No OpenFold CUDA compilation is required.

See the [container guide](docs/containers.md) for offline and HPC use, and the [validation record](docs/validation.md) for tested configurations.

## Local installation

**Python 3.10 · PyTorch 2.2.2 / CUDA 12.1 · Lightning 1.9.5**

```bash
conda env create -f env.yaml
conda activate unistab
bash scripts/install.sh
unistab predict --checkpoint weights/unistab.ckpt \
  --data examples/mutations.csv --output results
```

## Input and output

Required columns: `wt_seq` and `mut_seq`, containing full uppercase sequences (standard amino acids and `X`). Names, labels and metadata are optional:

```csv
WT_name,wt_seq,mut_seq
example,ACDEFGHIK,ACNEFGHIK
```

The output preserves input columns and row order, adding `predicted_ddg`. Experimental labels in `ddG_ML` are evaluated in `Test_metrics.json`. Use `--label-sign positive-stabilizing` if positive experimental values indicate stabilization; the default is negative-stabilizing. See [labeled.csv](examples/labeled.csv) for a positive-stabilizing example.

Prediction uses the first visible GPU and batch size 1. Select a GPU with `--device cuda:0`. Keep batch size 1 for consistent comparisons: padding mixed sequence lengths can affect predictions.

Run `unistab predict --help` for all options.

## Training and development

Run from the repository root. The default configuration reads `data/mega/all.csv` and `data/mega/splits.pkl`.

```bash
# Default four-GPU configuration
python -m src.train_lightning --config config/default.yaml

# Single GPU
python -m src.train_lightning --config config/default.yaml \
  --overrides hardware.devices=1 hardware.strategy=auto train.batch_size=2

# Run tests
pytest -q
```

Training requires at least two samples per batch for BatchNorm. The loader converts MegaScale labels to the negative-stabilizing convention.

## Troubleshooting

| Issue | What to check |
| --- | --- |
| Docker cannot access the GPU | Install/configure NVIDIA Container Toolkit on the host and check the NVIDIA driver |
| OpenFold import or extension error | Run `python scripts/install_openfold.py` to install the pinned, patched version |
| Checkpoint key or shape mismatch | Use the published checkpoint and dependencies from `scripts/install.sh` |
| GPU out of memory | Use batch size 1; longer sequences require more memory |
| Offline weight download error | Prepare the complete cache using the [container guide](docs/containers.md) |

## Acknowledgments

Parts of this codebase are adapted from [ESMFold](https://www.science.org/doi/10.1126/science.ade2574) and [ThermoMPNN-D](https://www.pnas.org/doi/abs/10.1073/pnas.2314853121).

## Citation

```bibtex
@article{10.1039/d6sc02103d,
    author = {Tan, Hong and Lin, Shenggeng and Xiong, Yi},
    title = {A unified predictor of protein stability changes across all mutation types via implicit structure learning},
    journal = {Chemical Science},
    year = {2026},
    doi = {10.1039/d6sc02103d},
}
```

## License

MIT. See [third-party notices](docs/third-party.md) for bundled dependencies.
