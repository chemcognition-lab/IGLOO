"""Split generated YAMLs into N chunk directories, one per SLURM array task.

Example:
    python chunk_inputs.py <inputs_dir> <n_chunks> <out_dir>
"""
import csv
import shutil
import sys
from pathlib import Path


def main() -> None:
    src = Path(sys.argv[1])
    n = int(sys.argv[2])
    out = Path(sys.argv[3])

    yamls = sorted(src.glob("*.yaml"))
    if not yamls:
        sys.exit(f"no YAMLs in {src}")
    if n < 1 or n > len(yamls):
        sys.exit(f"n_chunks must be between 1 and {len(yamls)}")

    out.mkdir(parents=True, exist_ok=True)
    width = len(str(n - 1))
    rows = []
    for i, y in enumerate(yamls):
        chunk = f"chunk_{i % n:0{width}d}"
        (out / chunk).mkdir(exist_ok=True)
        shutil.copy2(y, out / chunk / y.name)
        rows.append({"job_id": y.stem, "chunk": chunk})

    with (out / "chunk_map.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["job_id", "chunk"])
        w.writeheader()
        w.writerows(rows)

    sizes = {}
    for r in rows:
        sizes[r["chunk"]] = sizes.get(r["chunk"], 0) + 1
    print(f"{len(yamls)} YAMLs -> {n} chunks in {out}")
    print(f"  chunk sizes: min {min(sizes.values())}, max {max(sizes.values())}")
    print(f"  array range: 0-{n - 1}")
    print(f"  map: {out / 'chunk_map.csv'}")


if __name__ == "__main__":
    main()
