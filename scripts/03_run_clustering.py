"""R3 — Run clustering. Entry point scaffold; chưa thực nghiệm."""
import argparse
from _bootstrap import ROOT


def main():
    parser = argparse.ArgumentParser(description="Run clustering (TODO)")
    parser.add_argument("--config", default=str(ROOT / "configs/config.yaml"))
    args = parser.parse_args()
    raise SystemExit(f"TODO R3: implement 03_run_clustering using {args.config}")


if __name__ == "__main__":
    main()
