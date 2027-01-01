import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

CORE_FAKE_METHODS = {
    "Deepfakes",
    "Face2Face",
    "FaceShifter",
    "FaceSwap",
    "NeuralTextures",
}
PAIR_RE = re.compile(r"^(\d+)_(\d+)$")


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_components_greedy(
    comp_to_rows: dict[str, list[dict]],
    ratios: tuple[float, float, float] = (0.80, 0.10, 0.10),
    seed: int = 42,
) -> dict[str, str]:
    rng = random.Random(seed)
    keys = list(comp_to_rows.keys())
    rng.shuffle(keys)
    keys.sort(key=lambda k: len(comp_to_rows[k]), reverse=True)

    total = sum(len(comp_to_rows[k]) for k in keys)
    targets = {
        "train": total * ratios[0],
        "val": total * ratios[1],
        "test": total * ratios[2],
    }
    counts = {"train": 0, "val": 0, "test": 0}
    assignment: dict[str, str] = {}

    for k in keys:
        sz = len(comp_to_rows[k])
        candidates = ("train",) if sz > targets["val"] * 0.5 else ("train", "val", "test")
        best = max(
            candidates,
            key=lambda s: (targets[s] - counts[s]) / max(1.0, targets[s]),
        )
        assignment[k] = best
        counts[best] += sz

    return assignment


def core_orig_ids(row: dict) -> list[str]:
    method = row["method"]
    vid = row["video_id"].strip()
    if method == "original":
        return [vid]
    if method in CORE_FAKE_METHODS:
        m = PAIR_RE.match(vid)
        if m:
            return [m.group(1), m.group(2)]
        return [vid]
    return []


def main():
    ap = argparse.ArgumentParser(description="Create identity-grouped FF++ C23 train/val/test manifest.")
    ap.add_argument("--in-csv", default="datasets/ffpp_c23_v2/metadata.csv")
    ap.add_argument("--out-csv", default="datasets/ffpp_c23_v2/metadata_grouped.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    in_path = Path(args.in_csv)
    with in_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    core_rows = [r for r in rows if r["method"] == "original" or r["method"] in CORE_FAKE_METHODS]
    dfd_rows = [r for r in rows if r["method"] == "DeepFakeDetection"]
    other_rows = [r for r in rows if r["method"] not in CORE_FAKE_METHODS and r["method"] not in ("original", "DeepFakeDetection")]

    uf = UnionFind()
    for r in core_rows:
        ids = core_orig_ids(r)
        if not ids:
            continue
        first = f"orig:{ids[0]}"
        uf.find(first)
        for other in ids[1:]:
            uf.union(first, f"orig:{other}")

    core_comps: dict[str, list[dict]] = defaultdict(list)
    for r in core_rows:
        ids = core_orig_ids(r)
        root = uf.find(f"orig:{ids[0]}") if ids else f"row:{r['filepath']}"
        core_comps[root].append(r)

    max_comp = max((len(v) for v in core_comps.values()), default=0)
    print(f"Core FF++ rows: {len(core_rows)} | connected components: {len(core_comps)} | largest component: {max_comp} rows")
    if max_comp > len(core_rows) * 0.25:
        print("WARNING: Largest connected component exceeds 25% of core FF++ rows; check video_id formatting.")

    core_assign = assign_components_greedy(core_comps, (0.80, 0.10, 0.10), seed=args.seed)

    dfd_comps: dict[str, list[dict]] = defaultdict(list)
    for r in dfd_rows:
        vid = r["video_id"].strip()
        pair_key = vid.split("__")[0] if "__" in vid else vid
        dfd_comps[f"dfd:{pair_key}"].append(r)
    dfd_assign = assign_components_greedy(dfd_comps, (0.80, 0.10, 0.10), seed=args.seed + 1)

    other_comps: dict[str, list[dict]] = defaultdict(list)
    for r in other_rows:
        other_comps[f"other:{r['method']}:{r['video_id']}"].append(r)
    other_assign = assign_components_greedy(other_comps, (0.80, 0.10, 0.10), seed=args.seed + 2)

    out_rows = []
    for comp_key, grp in core_comps.items():
        sp = core_assign[comp_key]
        for r in grp:
            out_rows.append({**r, "split": sp})
    for comp_key, grp in dfd_comps.items():
        sp = dfd_assign[comp_key]
        for r in grp:
            out_rows.append({**r, "split": sp})
    for comp_key, grp in other_comps.items():
        sp = other_assign[comp_key]
        for r in grp:
            out_rows.append({**r, "split": sp})

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["filepath", "label", "method", "video_id", "split"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r[k] for k in fieldnames})

    split_ids: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for r in out_rows:
        for oid in core_orig_ids(r):
            split_ids[r["split"]].add(oid)

    print("\n=== Core Original-ID Overlap Check (must be 0) ===")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ov = len(split_ids[a] & split_ids[b])
        print(f"  {a:5s} & {b:5s} overlap: {ov}")

    print("\n=== New Grouped Split Counts ===")
    for sp in ("train", "val", "test"):
        sub = [r for r in out_rows if r["split"] == sp]
        real_n = sum(1 for r in sub if int(r["label"]) == 0)
        fake_n = sum(1 for r in sub if int(r["label"]) == 1)
        by_m = dict(Counter(r["method"] for r in sub))
        print(f"  [{sp:5s}] Real={real_n:5d} | Fake={fake_n:5d} | Total={len(sub):5d} | methods={by_m}")

    if dfd_rows:
        print("\nNote: DeepFakeDetection reuses ~28 actors across pairs, so it is grouped by actor-pair clip rather than transitive actor union.")
    print(f"\nSaved grouped manifest -> {out_path}")


if __name__ == "__main__":
    main()