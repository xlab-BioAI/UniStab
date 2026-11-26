"""Build the pinned OpenFold source with UniStab's reviewed compatibility patch."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

REVISION = "4b41059694619831a7db195b7e0988fc4ff3a307"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel-dir", help="Build a wheel without installing it")
    args = parser.parse_args()
    patch = Path(__file__).resolve().parents[1] / "patches/openfold-native-attention.patch"
    with tempfile.TemporaryDirectory(prefix="unistab-openfold-") as directory:
        def run(*cmd):
            subprocess.run(cmd, cwd=directory, check=True)
        run("git", "init", "-q")
        run("git", "fetch", "--depth=1", "https://github.com/aqlaboratory/openfold.git", REVISION)
        run("git", "checkout", "--detach", "FETCH_HEAD")
        run("git", "apply", "--check", str(patch))
        run("git", "apply", str(patch))
        if args.wheel_dir:
            run(sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", ".", "-w", str(Path(args.wheel_dir).resolve()))
        else:
            run(sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", ".")


if __name__ == "__main__":
    main()
