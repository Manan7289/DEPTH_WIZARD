"""Point every Kaggle kernel in this folder at one account.

Private kernel outputs are only readable by their owner, so data prep, training and evaluation must all run under
the same Kaggle user. This rewrites the "id" and every kernel/dataset source in kaggle/*/kernel-metadata.json.

    python kaggle/set_owner.py <kaggle-username>          # rewrite in place
    python kaggle/set_owner.py <kaggle-username> --check  # only list what would change
"""
import json
import sys
from pathlib import Path


def retarget(ref: str, owner: str) -> str:
    return f"{owner}/{ref.split('/', 1)[1]}" if "/" in ref else ref


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    owner, check = sys.argv[1], "--check" in sys.argv
    for f in sorted(Path(__file__).parent.glob("*/kernel-metadata.json")):
        m = json.loads(f.read_text())
        new = dict(m, id=retarget(m["id"], owner),
                   kernel_sources=[retarget(s, owner) for s in m.get("kernel_sources", [])],
                   dataset_sources=[retarget(s, owner) for s in m.get("dataset_sources", [])])
        if new != m:
            print(f"{f.parent.name:14s} {m['id']} -> {new['id']}")
            if not check:
                f.write_text(json.dumps(new, indent=1) + "\n")


if __name__ == "__main__":
    main()
