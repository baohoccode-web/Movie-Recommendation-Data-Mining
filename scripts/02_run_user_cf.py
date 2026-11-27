"""R2 — Run collaborative filtering. Entry point scaffold; chưa thực nghiệm."""
import argparse
from _bootstrap import ROOT


def main():
    parser = argparse.ArgumentParser(description="Run collaborative filtering (TODO)")
    parser.add_argument("--config", default=str(ROOT / "configs/config.yaml"))
    args = parser.parse_args()
    raise SystemExit(f"TODO R2: implement 02_run_user_cf using {args.config}")


if __name__ == "__main__":
    main()
