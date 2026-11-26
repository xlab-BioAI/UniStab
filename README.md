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

UniStab predicts protein stability changes from wild-type and mutant sequences across **single-point**, **multi-point**, and **indel** mutations. It combines a pretrained protein folding model with implicit structure learning in an end-to-end framework.

![UniStab model overview](assets/model.png)

| 🧬 Sequence input | 🐳 Ready-to-use environment | 📊 Flexible prediction |
| --- | --- | --- |
| Supply wild-type and mutant sequences | Pull the container with dependencies included | Predict with or without experimental labels |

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

Find your predictions in **`results/Test_predictions.csv`**. The default batch size is 1 and OpenFold runs without compiling CUDA extensions.

For offline use, cache preparation and Apptainer/Singularity commands, see the [container guide](docs/containers.md). Environment comparisons and preview validation results are in the [validation record](docs/validation.md).

## Local installation

The local environment uses **Python 3.10 · PyTorch 2.2.2 / CUDA 12.1 · Lightning 1.9.5**.

```bash
conda env create -f env.yaml
conda activate unistab
bash scripts/install.sh
unistab predict --checkpoint weights/unistab.ckpt \
  --data examples/mutations.csv --output results
```

The installer applies the pinned dependencies in `requirements.lock` and the [OpenFold compatibility patch](patches/openfold-native-attention.patch). Use it to set up ESMFold and OpenFold together. The previous environment is available in the [historical environment snapshot](docs/environment-legacy.yaml).

<details>
<summary><strong>Build the container locally</strong></summary>

```bash
docker build --platform linux/amd64 -t unistab:local .
```

Use `unistab:local` in place of the GHCR image in the prediction command above.

</details>

## Input and output

Provide a CSV with full, uppercase amino-acid sequences:

```csv
WT_name,wt_seq,mut_seq
example,ACDEFGHIK,ACNEFGHIK
```

| Column | Required | Description |
| --- | --- | --- |
| `wt_seq` | Yes | Wild-type sequence; standard amino acids and `X` |
| `mut_seq` | Yes | Mutant sequence; insertions and deletions change its length |
| `WT_name` | No | Sample identifier |
| `ddG_ML` | No | Experimental label for evaluation |
| Other columns | No | Metadata preserved in the prediction output |

See [mutations.csv](examples/mutations.csv) for single-point, double-point and insertion examples. Invalid sequences are reported with their row numbers.

For labeled data, use `--label-sign negative-stabilizing` (default) or `--label-sign positive-stabilizing` to match your experimental convention. This controls evaluation; predictions always use negative values for increased stability. The supplied [labeled example](examples/labeled.csv) uses `--label-sign positive-stabilizing`.

| Output | Contents |
| --- | --- |
| `Test_predictions.csv` | Input columns and row order preserved, with `predicted_ddg` added |
| `Test_metrics.json` | Evaluation on labeled rows, with explanations for undefined metrics |
| `Test_results.npz` | Prediction, target and metric arrays in the legacy format |
| `Test_run.json` | Device, backend, timing and peak GPU memory |
| `checkpoint.txt` | Checkpoint path |

Use `--name` to change the `Test` prefix and a separate output directory for each run. Use `--device cuda:0` to choose a GPU; otherwise, the first visible GPU is selected. **Keep batch size 1 for consistent comparisons:** padding mixed sequence lengths in larger batches can affect predictions with the released model.

<details>
<summary><strong>Attention backends and optional CUDA extensions</strong></summary>

| Option | Behavior |
| --- | --- |
| `--backend auto` | Default; uses native PyTorch when an optional kernel is unavailable or incompatible |
| `--backend torch` | Uses native PyTorch for custom-kernel calls |
| `--backend cuda` | Requires the optional compiled extension |

For training, select the backend with `UNISTAB_ATTENTION_BACKEND`. To build the optional extension in a CUDA development environment, set `TORCH_CUDA_ARCH_LIST` for your GPU and run:

```bash
UNISTAB_BUILD_CUDA=1 python scripts/install_openfold.py
```

Use a CUDA toolkit matching PyTorch. The standard installer and container use the compilation-free path.

</details>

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

Adjust the training batch size to your sequence lengths and GPU memory; BatchNorm requires more than one sample per training batch. The training loader converts MegaScale labels to the model's negative-stabilizing convention.

The legacy commands `python src/inference.py ...`, `bash infe.sh ...`, and `python src/train_lightning.py ...` remain available. The `unistab/` package handles prediction, while model definitions retain the class paths used by existing checkpoints.

## Troubleshooting

| Issue | What to check |
| --- | --- |
| Docker cannot access the GPU | Install/configure NVIDIA Container Toolkit on the host and check the NVIDIA driver |
| OpenFold import or extension error | Run `python scripts/install_openfold.py` to install the pinned, patched version |
| Checkpoint key or shape mismatch | Use the published checkpoint and dependencies from `scripts/install.sh` |
| GPU out of memory | Use batch size 1; longer sequences require more memory |
| Offline weight download error | Prepare the complete cache using the [container guide](docs/containers.md) |

## Acknowledgments

We gratefully acknowledge the following projects and their contributions:

- **ThermoMPNN-D**: Transfer learning framework for protein stability prediction ([Dieckhaus et al., 2024](https://www.pnas.org/doi/abs/10.1073/pnas.2314853121))
- **ESMFold**: Evolutionary-scale protein structure prediction ([Lin et al., 2023](https://www.science.org/doi/10.1126/science.ade2574))

Parts of the codebase are adapted from these excellent works.

## Citation

```bibtex
@article{10.1039/d6sc02103d,
    author = {Tan, Hong and Lin, Shenggeng and Xiong, Yi},
    title = {A unified predictor of protein stability changes across all mutation types via implicit structure learning},
    journal = {Chemical Science},
    year = {2026},
    month = {08},
    issn = {2041-6520},
    doi = {10.1039/d6sc02103d},
    url = {https://doi.org/10.1039/d6sc02103d},
    eprint = {https://pubs.rsc.org/sc/article-pdf/doi/10.1039/d6sc02103d/13623148/d6sc02103d.pdf},
}
```

<details>
<summary><strong>Related references</strong></summary>

```bibtex
@article{lin2023evolutionary,
  title={Evolutionary-scale prediction of atomic-level protein structure with a language model},
  author={Lin, Zeming and Akin, Halil and Rao, Roshan and Hie, Brian and Zhu, Zhongkai and Lu, Wenting and Smetanin, Nikita and Verkuil, Robert and Kabeli, Ori and Shmueli, Yaniv and others},
  journal={Science},
  volume={379},
  number={6637},
  pages={1123--1130},
  year={2023},
  publisher={American Association for the Advancement of Science}
}

@article{dieckhaus2025protein,
  title={Protein stability models fail to capture epistatic interactions of double point mutations},
  author={Dieckhaus, Henry and Kuhlman, Brian},
  journal={Protein Science},
  volume={34},
  number={1},
  pages={e70003},
  year={2025},
  publisher={Wiley Online Library}
}
```

</details>

## License

MIT. See [third-party notices](docs/third-party.md) for bundled dependencies.
