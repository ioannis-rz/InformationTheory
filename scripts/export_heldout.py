"""Copy full utterances from the held-out speakers into data/compare.

train.py writes checkpoints/split<suffix>.json (validation speakers and
files). This picks --count utterances round-robin across those speakers, so
evaluate.py and test_unquantized.py score full clips from unseen speakers.

Example:
    python scripts/export_heldout.py --split checkpoints/split.json --count 20
"""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="checkpoints/split.json")
    parser.add_argument("--out-dir", default="data/compare")
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()

    with open(args.split, "r", encoding="utf-8") as f:
        split = json.load(f)

    by_speaker = defaultdict(list)

    for p in sorted(split["val_paths"]):
        by_speaker[Path(p).parent.parent.name].append(Path(p))

    queues = [by_speaker[s] for s in sorted(by_speaker)]
    chosen = []

    while len(chosen) < args.count and any(queues):
        for q in queues:
            if q and len(chosen) < args.count:
                chosen.append(q.pop(0))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for src in chosen:
        dst = out_dir / src.name

        if dst.exists():
            print(f"skip (exists): {dst}")
            continue

        shutil.copy2(src, dst)
        print(f"copied: {src} -> {dst}")

    speakers = {p.parent.parent.name for p in chosen}
    print(f"\n{len(chosen)} utterances from {len(speakers)} held-out speakers.")


if __name__ == "__main__":
    main()
