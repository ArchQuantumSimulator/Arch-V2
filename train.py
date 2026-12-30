"""Run the existing SMQLLM trainer and publish the resulting Arch V2 weights."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--pipeline", type=Path, default=Path(__file__).resolve().parents[1],
                        help="directory containing the original smq_llm.py")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="training output directory for .pt and .arch.json files")
    parser.add_argument("--bundle", action="store_true",
                        help="also replace weights.js with the final checkpoint's neural weights")
    parser.epilog = "Additional options such as --resume and --epochs go to smq_llm.py train."
    args, training_options = parser.parse_known_args()
    entry = args.pipeline / "smq_llm.py"
    if not entry.is_file():
        parser.error("Pass --pipeline with the location of the existing training project.")
    subprocess.run([
        sys.executable, str(Path(__file__).with_name("branches.py")), str(entry.parent),
        "--out-dir", str(args.out_dir), *training_options,
    ], check=True)

    from export_weights import export_checkpoint
    latest = args.out_dir / "last.pt"
    export_checkpoint(latest, latest.with_suffix(".arch.json"))
    if args.bundle:
        export_checkpoint(latest, Path(__file__).with_name("weights.js"))


if __name__ == "__main__":
    main()
