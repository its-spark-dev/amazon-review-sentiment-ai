"""Precompute the "Try a sample" outcomes for the release models.

Run after a model release changes (or a sample's text does), from the repository root:

    python scripts/build_sample_outcomes.py            # downloads/verifies REPORT_MODEL_RELEASE
    python scripts/build_sample_outcomes.py --model-dir models

Writes ``models/sample_outcomes.json``. Commit it with the release.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference import MODELS_DIR, REPORT_MODEL_RELEASE, ensure_models_release, load_model  # noqa: E402
from samples import SAMPLE_OUTCOMES, build  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release", default=REPORT_MODEL_RELEASE, help="release tag to build for")
    parser.add_argument("--model-dir", type=Path, default=MODELS_DIR, help="where the release models live")
    parser.add_argument("--out", type=Path, default=SAMPLE_OUTCOMES)
    args = parser.parse_args(argv)

    paths = ensure_models_release(args.release, args.model_dir)
    table = {"release": args.release, **build(paths, load_model)}
    args.out.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {len(table['models'])} models x {len(next(iter(table['models'].values()))['outcomes'])} samples to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
