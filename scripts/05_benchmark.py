"""R1 — Aggregate verified benchmark. Entry point scaffold; chưa thực nghiệm."""
import argparse
from _bootstrap import ROOT


def main():
    parser = argparse.ArgumentParser(description="Aggregate verified benchmark (TODO)")
    parser.add_argument("--config", default=str(ROOT / "configs/config.yaml"))
    args = parser.parse_args()
    raise SystemExit(f"TODO R1: implement 05_benchmark using {args.config}")


if __name__ == "__main__":
    main()
