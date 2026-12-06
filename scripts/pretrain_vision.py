"""Delegate original DINOv3 continuation to Meta's official training code."""

import argparse
import subprocess
from pathlib import Path
from keratpartner.vision import official_pretraining_command


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dinov3-repo", type=Path, required=True)
    parser.add_argument("--official-config", type=Path, required=True)
    parser.add_argument("--dataset-spec", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if not args.dinov3_repo.is_dir() or not args.official_config.is_file():
        parser.error("Official repository and training config must exist")
    args.output.mkdir(parents=True, exist_ok=True)
    command = official_pretraining_command(args.dinov3_repo, args.official_config,
                                           args.output, args.dataset_spec, args.override)
    subprocess.run(command, cwd=args.dinov3_repo, check=True)
