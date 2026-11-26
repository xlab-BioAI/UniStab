# UniStab: protein stability changes across all mutation types

UniStab predicts stability changes from wild-type and mutant protein sequences, including single substitutions, multiple substitutions, insertions and deletions. **Negative predicted ΔΔG means increased stability.**

![UniStab overview](assets/model.png)

## Quick start: container

The new container distribution is under validation. Modern-environment inference runs. The maintainer accepted the observed maximum prediction difference of 0.0027635843 across the three regression examples; the original fixed tolerance check still fails. Standard Docker GPU startup remains to be verified; see the validation record. A preview has been uploaded as `ghcr.io/xtanh/unistab:1.1.0-preview.20261125`. The [package](https://github.com/users/xtanh/packages/container/package/unistab) is public; anonymous registry access was verified on 2026-11-26. See [the validation record](docs/validation.md). Build locally with:

```bash
git clone https://github.com/xlab-BioAI/UniStab.git
cd UniStab
docker build --platform linux/amd64 -t unistab:local .
mkdir -p weights cache results
```

Download the [published UniStab checkpoint](https://drive.google.com/file/d/1NEe60FXqpmwLi445SJ93d9_Dpqhdy7YA/view?usp=sharing) into `weights/unistab.ckpt`. Then:

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/weights:/weights:ro" -v "$PWD/cache:/cache" \
  -v "$PWD/examples:/input:ro" -v "$PWD/results:/output" \
  unistab:local predict --checkpoint /weights/unistab.ckpt \
  --data /input/mutations.csv --output /output --batch-size 1
```

The first run downloads ESMFold/ESM-2 base weights (approximately 8 GB) into the mounted cache. The UniStab checkpoint is separate. Container execution requires an NVIDIA driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) configured on the host; a host CUDA compiler is unnecessary. See [containers and HPC](docs/containers.md) for caching, offline runs and Apptainer/Singularity.

Use the public prebuilt preview instead of building locally (no GitHub login required):

```bash
docker pull ghcr.io/xtanh/unistab:1.1.0-preview.20261125
```

Replace `unistab:local` in the prediction command with `ghcr.io/xtanh/unistab:1.1.0-preview.20261125`. No `latest` tag is published. Prefer an explicit version or the digest recorded in the validation record.

## Local installation

The migration baseline is Linux x86-64, Python 3.10, PyTorch 2.2.2/CUDA 12.1 and Lightning 1.9.5. See the validation record for checks actually completed.

```bash
conda env create -f env.yaml
conda activate unistab
bash scripts/install.sh
unistab predict --checkpoint weights/unistab.ckpt \
  --data examples/mutations.csv --output results
```

The tested transitive dependency versions are recorded in `requirements.lock` and applied as installation constraints. Python 3.10 is the supported interpreter for this release.

The installer pins OpenFold to `4b41059694619831a7db195b7e0988fc4ff3a307` and applies [the reviewed compatibility patch](patches/openfold-native-attention.patch). Its default build does not compile CUDA extensions or inspect GPU architecture. Installing `fair-esm[esmfold]` independently can replace this dependency setup; use the repository installer.

The old Python 3.7/PyTorch 1.12 environment is retained in [the historical environment snapshot](docs/environment-legacy.yaml), for reference and regression comparisons, not the recommended installation path.

## Input and output

Supply a CSV with full, uppercase amino-acid sequences, not mutation descriptions:

```csv
WT_name,wt_seq,mut_seq
example,ACDEFGHIK,ACNEFGHIK
```

- Required: `wt_seq`, `mut_seq`. The 20 standard residues and `X` are accepted; gaps, lowercase letters and empty sequences are rejected with row numbers.
- Optional: `WT_name`, experimental `ddG_ML`, and arbitrary metadata columns. `predicted_ddg` is reserved for output.
- Indels are represented by sequences of different lengths. See [the example input](examples/mutations.csv) for single, double and insertion examples drawn from the supplied data.
- Labels are optional. `--label-sign negative-stabilizing` is the default; use `--label-sign positive-stabilizing` when positive experimental values indicate stabilization. This changes evaluation targets only; the original input columns and model output stay unchanged. MegaScale labels supplied here use the latter convention, as in the training loader. Try `--data examples/labeled.csv --label-sign positive-stabilizing` to evaluate the small labeled example.

Each successful run writes:

| File | Contents |
| --- | --- |
| `Test_predictions.csv` | Every input row and original column, with `predicted_ddg` added |
| `Test_metrics.json` | Metrics from labeled rows; undefined correlations are `null` with an explanation |
| `Test_results.npz` | Legacy prediction, target and metric arrays |
| `Test_run.json` | Device, version, backend observations, timing and GPU peak allocation |
| `checkpoint.txt` | Checkpoint path |

Use `--name` to change the `Test` prefix. Use a fresh output directory for each run; successful runs overwrite matching names. Failed batches abort without writing new prediction outputs. NPZ includes a legacy object-valued metrics field; JSON is the portable metrics format. Scatter plots are no longer generated automatically.

`--device cuda:0` selects a GPU explicitly. The default is the first visible CUDA GPU, and `--batch-size` defaults to 1. CPU full-model inference remains experimental. **For comparable predictions, keep batch size 1:** historical pooling does not consume padding masks, so batching mixed sequence lengths can change predictions. This release preserves that model behavior and existing weights.

## Attention backends

`--backend auto` is the default. Standard OpenFold attention already uses PyTorch; custom-kernel calls fall back to native matrix multiplication and softmax when the extension is unavailable or has a recognized binary incompatibility. The environment variable `UNISTAB_ATTENTION_BACKEND` provides the same selection for training.

`--backend torch` forces native custom-kernel fallback. `--backend cuda` explicitly requires the optional compiled extension and fails if unavailable; it is not included in the default image. OOM and other calculation errors are never silently swallowed. Native fallback supports autograd; its memory/speed tradeoffs are measured separately from the ordinary ESMFold forward path.

For developers only, the optional extension can be built in a CUDA development environment with `UNISTAB_BUILD_CUDA=1 python scripts/install_openfold.py`. Set `TORCH_CUDA_ARCH_LIST` for the target GPU and use a toolkit matching PyTorch. Optional extension builds are not required for supported inference.

## Training and development

```bash
# Original four-GPU configuration and hyperparameters
python -m src.train_lightning --config config/default.yaml

# Single GPU; reduce batch size to fit the sequence lengths and available memory
python -m src.train_lightning --config config/default.yaml \
  --overrides hardware.devices=1 hardware.strategy=auto train.batch_size=2

pytest -q
```

Run training from the repository root. The default configuration uses `data/mega/all.csv` and `data/mega/splits.pkl`. `MegaDataset` negates the source label to match the model convention. BatchNorm in the regression head requires training batches with more than one sample. Full retraining and cross-hardware reproducibility are not implied by an inference smoke test.

Installed legacy entrypoints still work: `python src/inference.py ...`, `bash infe.sh ...`, and `python src/train_lightning.py ...`. Old checkpoint class paths are retained. New user-facing orchestration is in `unistab/`; existing model definitions keep their import paths and state dictionary keys.

## Troubleshooting

- **No CUDA GPU in Docker:** check host driver and NVIDIA Container Toolkit; Docker installation alone is insufficient.
- **Missing OpenFold extension:** rerun `scripts/install_openfold.py`; the patched build permits its absence. Do not install an unrelated OpenFold version.
- **Missing checkpoint keys or mismatched tensor shapes:** verify the pinned dependencies and original published checkpoint. Required parameters are never ignored to make loading succeed.
- **Out of memory:** use batch size 1 and shorter sequences. This ESMFold-based model has substantial memory requirements; measured examples are not a guarantee for arbitrary protein lengths.
- **Offline downloads:** prepare and verify the complete weight cache first; see [the HPC instructions](docs/containers.md).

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
    abstract = { Prediction of protein stability change caused by amino acid substitutions or indels (insertions/deletions) is crucial for protein engineering. While current models excel at single-point substitutions, they struggle with multi-point mutations and indels due to simplistic additivity assumptions and the inability to model backbone conformational changes. To address these limitations, we introduce UniStab, an end-to-end framework for predicting stability changes across all mutation types. By leveraging the implicit geometric reasoning of a pre-trained folding model, UniStab effectively captures non-additive epistatic interactions and local backbone rearrangements without the prohibitive cost of explicit structure generation. Evaluated on a comprehensive benchmark, UniStab demonstrates state-of-the-art performance, particularly in the challenging scenarios of multi-point mutations and indels. Beyond predictive accuracy, UniStab provides interpretable structural insights and effectively guides the design of stabilized variants, facilitating its potential utility in rational protein engineering. },
    issn = {2041-6520},
    doi = {10.1039/d6sc02103d},
    url = {https://doi.org/10.1039/d6sc02103d},
    eprint = {https://pubs.rsc.org/sc/article-pdf/doi/10.1039/d6sc02103d/13623148/d6sc02103d.pdf},
}
```

## Reference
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


## License
```
MIT
```