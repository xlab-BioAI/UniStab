# Validation record — 2026-11-25

## Hardware and reference

- Linux x86-64, NVIDIA RTX 4090 (24 GiB), driver 570.172.08.
- Original repository revision: `27e454a90448132960af8634fd50a68b0bf266b7`.
- The project author confirmed that the tested `best-epoch=10-val_pcc=0.8011.ckpt` is the published checkpoint. Its SHA-256 is `f2478fb5147f9f2939ae617fae7755849fd0c7ad4c0ef2d6fe5089629bdfe899`.
- [Weight manifest](weight-manifest.json) includes the locally tested ESMFold and ESM-2 resources; [regression baseline](regression-baseline.json) contains exact input sequences and original predictions for batch sizes 1 and 2.

## Completed checks

| Check | Result |
| --- | --- |
| Original Python 3.7 / Torch 1.12.1+cu113 / Lightning 1.5.10 prediction | Three samples: single substitution, double substitution and insertion |
| Refactored entrypoint, same old environment and batch size 1 | Exact array equality; maximum absolute prediction difference **0** |
| Original batch size 2 | Separate reference recorded; mixed-length padding changes historical predictions |
| Lightweight tests in old environment | 27 passed, including a tiny Lightning train/validation loop |
| Native attention vs real old CUDA extension | Float32 and bfloat16 forward/gradient comparisons passed for square inputs |
| Native attention gradcheck | Float64 numerical gradient check and broadcast biases passed |
| OpenFold build without CUDA toolkit discovery | Pure Python `openfold-1.0.0-py3-none-any.whl` built with `CUDA_HOME=/nonexistent` and no nvcc in PATH; no native binaries in wheel; upstream LICENSE included |

The old CUDA backward kernel assumes square attention; incompatible shapes use native autograd in automatic mode. The production UniStab path uses ordinary OpenFold PyTorch attention, so removing mandatory extension imports does not itself change that calculation.

An illustrative old-environment RTX 4090 attention microbenchmark (shape `[1,4,128,32]`, float32, forward+backward, 20 iterations) measured 0.45 ms and 1,377,280 peak allocated bytes for native operators versus 0.40 ms and 721,920 bytes for the extension. These small-shape measurements are not a full-model performance claim.

## Modern environment: executed checks

Python 3.10.22, PyTorch 2.2.2+cu121, Lightning 1.9.5, NumPy 1.26.4, pinned/patched OpenFold; no OpenFold CUDA extension installed. The complete resolved package constraints are in `requirements.lock`.

- 28 lightweight tests passed; two optional-extension comparisons skipped because the extension is intentionally absent. The old environment separately passed those extension comparisons.
- Published checkpoint loads strictly and predicts all three examples on RTX 4090. No parameter-key exceptions or parameter remapping were needed. Lightning's metadata migration is in memory; the source checkpoint is not rewritten.
- One real-model GPU training batch and one validation batch completed, including TensorBoard scalar/hyperparameter logging. This is a smoke test, not a retraining reproducibility claim. Historical reentrant checkpoint/LoRA gradient behavior is retained.
- Inference completed with Python socket connections forbidden, using the existing weight cache. Its predictions exactly match the ordinary modern-environment run. Container network isolation remains a separate check.
- Batch sizes 1 and 2 completed and preserved every input row. Wheel and source-distribution builds passed; installed CLI help works outside the checkout; `pip check` reports no broken requirements.
- The no-compiler OpenFold build also avoids eager training-only utility imports and handles the structure module's separate CUDA softmax import.

## Numerical regression: observed difference accepted by maintainer

The same old environment produces **bit-identical** predictions after refactoring. Across old/new environments at batch size 1, the maximum absolute prediction difference is **0.0027635843**, exceeding the unchanged `atol=1e-3, rtol=1e-3` gate for two of three examples. On 2026-11-25 the maintainer accepted this observed migration difference. The original tolerance check remains failed; this acceptance does not establish numerical equivalence or extend validation beyond the tested examples.

[Per-stage diagnostics](numerical-drift.json) show the first observed difference in the pretrained ESM half-precision representations (max absolute difference 0.015625), before the trunk. The installed fair-esm source trees are identical; both environments use PyTorch LayerNorm and have matmul TF32 disabled. Disabling FP16 reduced-precision reduction in the modern environment produces identical modern activations/predictions and does not resolve the difference. This localizes the issue to runtime numerical differences rather than the new CSV/interface code, but does not isolate a single CUDA primitive. No tolerance was relaxed and no model calibration or parameter changes were introduced.

[Prediction records](prediction-validation.json) include both batch sizes, timing and memory. The three short examples use approximately 8.60 GB peak allocated GPU memory at batch size 1; this is not a capacity guarantee for longer sequences. Measurements include model loading and are not controlled performance benchmarks.

Reproduce diagnostics with `scripts/diagnose_regression.py` in each environment and `scripts/compare_predictions.py` for the fixed acceptance gate.

## Container / publication status

- Built local image `unistab:validation`, Linux amd64, approximately 5.82 GB, image ID `sha256:8beba36c850b1e8042bbe4c69c4d3775be26cabca15d6d934a6feb62f89a12cd`.
- The base image is `nvidia/cuda:12.1.1-base-ubuntu22.04`, pinned to index digest `sha256:457a4076c56025f51217bff647ca631c7880ad3dbf546b03728ba98297ebbc22`. Its CUDA runtime libraries come from the pinned PyTorch wheels. Python inside the image is Ubuntu's 3.10.12; Torch/Lightning/NumPy match the modern local baseline.
- Initial daemon pulls failed because its configured proxy refused connections. The same base image was retrieved with an independent registry client and loaded locally. Validation used the matching local base tag and a local mirror of the already verified wheels; daemon settings were not changed.
- Container CLI help and `pip check` passed. Actual GPU tensors and published-checkpoint prediction passed on RTX 4090 with explicit device/driver-library mounts, using a non-root UID, read-only checkpoint/cache mounts, and `--network none`. All three predictions are **bit-identical to the local modern run**.
- Standard `docker run --gpus device=0` failed with `could not select device driver ... capabilities: [[gpu]]`: the host lacks NVIDIA Container Toolkit/runtime configuration. The normal README launcher remains unverified on a correctly configured host. The manual-mount test does not claim that this host supports `--gpus`.
- Apptainer/Singularity executables were not found; HPC instructions remain unexecuted. GitHub CI and publication workflows were authored but not run remotely.

**Preview uploaded:** `ghcr.io/xtanh/unistab:1.1.0-preview.20261125` on 2026-11-25. Remote digest: `sha256:6299eaf8b806fdbadd9e3ef822a93c423c94c3431ba2262416149e64c0bec672`. This is the tested local image with preview/source labels added; its source is the uncommitted working tree, explicitly marked `27e454a90448132960af8634fd50a68b0bf266b7-dirty`. Documentation acceptance/publication updates made after the image build are recorded here, not inside the image.

The package is **public** as verified on 2026-11-26. With an empty temporary Docker credential configuration, anonymous registry requests retrieved the matching digest, the 19-layer manifest and the Linux amd64 image configuration. GitHub also reports public visibility. This access check did not re-download all image layers or repeat GPU inference. No `latest` tag was published. The original organization upload was denied with `permission_denied: create_package`; the maintainer authorized using the personal namespace.

The maintainer accepted the observed numerical migration difference. Standard Docker GPU startup remains unverified. The validated-release workflow still targets the organization namespace and enforces its original gates; it was not used for this personal preview upload. See [the release procedure](containers.md).
