"""Download base ESMFold resources and record/verify SHA-256 checksums.

The UniStab checkpoint must be downloaded separately from the README link.
"""
import argparse
import hashlib
import json
from pathlib import Path

FILES = {
    "esmfold_3B_v1.pt": "https://dl.fbaipublicfiles.com/fair-esm/models/esmfold_3B_v1.pt",
    "esm2_t36_3B_UR50D.pt": "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t36_3B_UR50D.pt",
    "esm2_t36_3B_UR50D-contact-regression.pt": "https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t36_3B_UR50D-contact-regression.pt",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Compare with an existing manifest instead of writing one")
    args = parser.parse_args()
    import torch
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = cache / name
        if not target.exists() and args.download:
            temporary = target.with_suffix(".partial")
            torch.hub.download_url_to_file(url, str(temporary))
            temporary.replace(target)
        if not target.is_file():
            parser.error(f"Missing cached resource: {target}. Run with --download on a connected machine.")
    paths = {name: cache / name for name in FILES}
    paths["unistab.ckpt"] = args.checkpoint
    manifest = {name: sha256(path) for name, path in paths.items()}
    if args.verify:
        if manifest != json.loads(args.manifest.read_text()):
            parser.error("Weight checksums do not match the manifest")
        print("All weight checksums match")
    else:
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Recorded local checksums in {args.manifest}; compare with a trusted manifest before deployment")


if __name__ == "__main__":
    main()
