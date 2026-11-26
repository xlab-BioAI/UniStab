# Containers, caches and HPC

## Image contents and mounts

The Docker image uses a digest-pinned CUDA base image and obtains the CUDA/cuDNN runtime libraries from the pinned PyTorch wheels, avoiding duplicate toolkit libraries. It contains Python, locked dependencies, patched OpenFold and UniStab source. It excludes weights, datasets and CUDA compilers. The default UID is 10001; override with your UID/GID if needed. Mount writable output and cache directories and read-only inputs and weights. `TORCH_HOME=/cache/torch` means base weights live in `/cache/torch/hub/checkpoints`.

Before first use, install and configure [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on the Docker host and verify that `docker run --rm --gpus all --entrypoint nvidia-smi unistab:local` sees a GPU. This host configuration is not changed by the repository installer.

## Prepare resources and validate checksums

Download the published UniStab checkpoint from the README link. In a local installed environment:

```bash
export TORCH_HOME="$PWD/cache/torch"
python scripts/prepare_weights.py --checkpoint weights/unistab.ckpt \
  --download --manifest weights/manifest.json
python scripts/prepare_weights.py --checkpoint weights/unistab.ckpt \
  --verify --manifest weights/manifest.json
```

The script obtains three upstream files: `esmfold_3B_v1.pt`, `esm2_t36_3B_UR50D.pt`, and `esm2_t36_3B_UR50D-contact-regression.pt`. The manifest records SHA-256 for these files and the UniStab checkpoint. A locally generated manifest detects subsequent changes; it does not independently establish authenticity. Compare against the validated release manifest when available.

To prepare through Docker, override the entrypoint with `python` and run `/opt/unistab/scripts/prepare_weights.py`, using the same cache and weights mounts. The manifest destination must be writable.

Once cached, run the README prediction command with `--network none` to verify offline operation. On HPC, transfer the image, checkpoint, manifest and complete cache together. A container without cached weights still needs network access on first use.

## Apptainer / Singularity

Use a published, validated release tag in place of `<release-tag>`:

```bash
apptainer pull unistab.sif docker://ghcr.io/xlab-bioai/unistab:<release-tag>
apptainer exec --nv \
  --bind "$PWD/weights:/weights:ro,$PWD/cache:/cache,$PWD/examples:/input:ro,$PWD/results:/output" \
  --env TORCH_HOME=/cache/torch \
  unistab.sif unistab predict --checkpoint /weights/unistab.ckpt \
  --data /input/mutations.csv --output /output --batch-size 1
```

Use `singularity` instead of `apptainer` where appropriate. In an offline cluster, pull the SIF on a connected compatible Linux host and transfer it. These commands require separate HPC runtime validation; consult the validation record before assuming they were executed.

## Release procedure

1. Run CI and build the image from the exact candidate commit. Resolve every failing check.
2. Run the published checkpoint on RTX 4090, compare legacy/new predictions with `scripts/compare_predictions.py`, test native attention gradients, training smoke, batch sizes and offline inference. Record versions, weight hashes, timing, memory and limitations.
3. Update `docs/release-validation.json` only for checks actually passed, commit the validation record and dependency lock, create the version tag, and configure the GitHub `container-release` environment with required reviewers.
4. Dispatch `Publish validated image` with the existing version tag and validation evidence URL. The workflow publishes that version and `latest` to GHCR and embeds the source revision. Make the GHCR package publicly readable after its first creation.
5. Verify anonymous image pull and repeat the prediction example using the published digest. Add the tested tag/digest to the README.

The workflow refuses publication while required checks in `docs/release-validation.json` are false. It also requires a successful Checks workflow for the exact tagged revision and repository package-write permission. Merely adding the workflow does not publish an image. Do not dispatch it while required validation remains incomplete.
