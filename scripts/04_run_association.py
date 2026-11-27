"""R4 — Run association rules. Entry point scaffold; chưa thực nghiệm."""
import argparse
from _bootstrap import ROOT


def main():
    parser = argparse.ArgumentParser(description="Run association rules (TODO)")
    parser.add_argument("--config", default=str(ROOT / "configs/config.yaml"))
    args = parser.parse_args()
    raise SystemExit(f"TODO R4: implement 04_run_association using {args.config}")


if __name__ == "__main__":
    main()
