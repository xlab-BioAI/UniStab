"""Run a cached prediction with Python network connections forbidden."""
import argparse
import socket


def deny_network(*args, **kwargs):
    raise RuntimeError("Offline validation attempted a network connection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="examples/mutations.csv")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    socket.socket.connect = deny_network
    socket.create_connection = deny_network
    from unistab.prediction import run_inference
    run_inference(args.checkpoint, args.data, args.output, device="cuda:0", backend="torch")
    print("Cached inference passed with Python network connections forbidden")


if __name__ == "__main__":
    main()
