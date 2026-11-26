"""Historical script entry point; install UniStab before running this file."""
from unistab.prediction import run_inference


def main():
    import sys
    from unistab.cli import main as cli_main
    cli_main(["predict", *sys.argv[1:]])


if __name__ == "__main__":
    main()
