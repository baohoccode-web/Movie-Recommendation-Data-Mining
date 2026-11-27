"""R2 — Prepare data, split and manifest. Entry point scaffold; chưa thực nghiệm."""
import argparse
from _bootstrap import ROOT


def main():
    parser = argparse.ArgumentParser(description="Prepare data, split and manifest (TODO)")
    parser.add_argument("--config", default=str(ROOT / "configs/config.yaml"))
    args = parser.parse_args()
    raise SystemExit(f"TODO R2: implement 00_prepare_data using {args.config}")


if __name__ == "__main__":
    main()
