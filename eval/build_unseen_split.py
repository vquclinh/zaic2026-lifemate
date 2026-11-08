"""Unseen-app dev set: train_fit samples that use a held-out app, kept out of the training of the measuring run.

The private test may hold apps that no training sample uses. To measure how well the model handles an app it was
never trained on, a few apps found only in train (none of the public test apps) are held out: the train_fit samples
whose gold calls or history use one of them form train_dev_unseen.txt, the rest form train_fit_seen.txt, and
make_synth.py uninstalls the held-out apps from every synthetic sample. A run trained on train_fit_seen and scored on
train_dev_unseen measures generalisation to new apps; the final model can then be trained on all of train_fit.

    python eval/build_unseen_split.py --data /path/to/train
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.io.dataset import Split  # noqa: E402
from lifemate.synth.augment import used_apps  # noqa: E402

# Four apps of different groups, not in the public test catalog, not referenced by another app's parameters.
HOLDOUT = ["video_meeting", "robot_vacuum", "package_tracking", "bike_rental"]
SPLITS = Path(__file__).resolve().parent / "splits"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--apps", nargs="*", default=HOLDOUT)
    parser.add_argument("--out", default=str(SPLITS))
    args = parser.parse_args()
    split = Split.load(args.data)
    fit = set((SPLITS / "train_fit.txt").read_text().split())
    held = set(args.apps)
    unseen = [s["id"] for s in split.samples if s["id"] in fit and used_apps(s) & held]
    gone = set(unseen)
    seen = [s["id"] for s in split.samples if s["id"] in fit and s["id"] not in gone]
    out = Path(args.out)
    (out / "holdout_apps.txt").write_text("\n".join(args.apps) + "\n")
    (out / "train_dev_unseen.txt").write_text("\n".join(unseen) + "\n")
    (out / "train_fit_seen.txt").write_text("\n".join(seen) + "\n")
    print(f"held-out apps {args.apps}: unseen dev {len(unseen)}, fit_seen {len(seen)}")


if __name__ == "__main__":
    main()
