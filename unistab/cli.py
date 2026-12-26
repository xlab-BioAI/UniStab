"""Small CLI: --help works without loading model dependencies."""
import argparse
import logging


def prediction_parser(parser):
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="CSV containing wt_seq and mut_seq")
    parser.add_argument("--output", default="results")
    parser.add_argument("--name", default="Test")
    parser.add_argument("--batch-size", "--batch_size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", help="Default: first available CUDA GPU")
    parser.add_argument("--backend", choices=["auto", "torch", "cuda"], default="auto")
    parser.add_argument("--label-sign", choices=["negative-stabilizing", "positive-stabilizing"], default="negative-stabilizing")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="unistab")
    sub = parser.add_subparsers(dest="command", required=True)
    prediction_parser(sub.add_parser("predict", help="Predict stability from sequence pairs"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    from .prediction import run_inference
    try:
        run_inference(args.checkpoint, args.data, args.output, args.name, args.batch_size,
                      args.device, args.num_workers, args.backend, args.label_sign)
    except (ValueError, FileNotFoundError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"unistab: {exc}\n")
