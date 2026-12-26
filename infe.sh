#!/usr/bin/env bash
# Example: bash infe.sh --checkpoint weights/unistab.ckpt --data examples/mutations.csv
set -euo pipefail
unistab predict "$@"
