"""Recreate and verify the frozen gold200 roster, without scoring Astra."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

SEED = 20261222
EXPECTED = (721, 362, 163)
SIZES = (116, 58, 26)

def load_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    keyed = {row["idx"]: row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError("duplicate index")
    return keyed

def digest(ids):
    return hashlib.sha256((json.dumps(sorted(ids), separators=(",", ":")) + "\n").encode()).hexdigest()

def sample(manifest, predictions):
    if set(manifest) != set(predictions) or len(manifest) != 1246:
        raise ValueError("F roster mismatch")
    strata = [[], [], []]
    for i, row in manifest.items():
        p = predictions[i]
        if p["group"] != row["group"]:
            raise ValueError("group mismatch")
        k = 0 if p["status"] == "ok" and p["pred"] == row["gold"] else 1 if row["gold"] in p["cands"] else 2
        strata[k].append(row)
    if tuple(map(len, strata)) != EXPECTED or len({r["group"] for r in manifest.values()}) != 19:
        raise ValueError("F aggregate mismatch")
    rng = random.Random(SEED)
    ids = []
    for rows, n in zip(strata, SIZES):
        rows.sort(key=lambda r: (r["gold"].split(" > ")[0].casefold(), r["idx"]))
        u = rng.random()
        ids.extend(rows[math.floor((j+u)*len(rows)/n)]["idx"] for j in range(n))
    ids.sort()
    second = sorted(random.Random(SEED).sample(ids, 50))
    if len(set(ids)) != 200:
        raise ValueError("sample overlap")
    return ids, second

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--f-local", type=Path, required=True)
    p.add_argument("--protocol", type=Path, default=Path(__file__).parent/"preregistration/04_human_gold_200.json")
    p.add_argument("--private-roster", type=Path, required=True)
    a = p.parse_args()
    pr = json.loads(a.protocol.read_text(encoding="utf-8-sig"))
    agg = a.protocol.parent.parent/"f_aggregate_review.json"
    if hashlib.sha256(agg.read_bytes()).hexdigest() != pr["population"]["aggregate_sha256"]:
        raise ValueError("official aggregate changed")
    ids, second = sample(load_rows(a.f_local/"shopify_F_manifest_v1.jsonl"), load_rows(a.f_local/"f_predictions/shopify/C1v2.jsonl"))
    old = json.loads(a.private_roster.read_text(encoding="utf-8-sig"))
    if ids != sorted(old["idx"]) or second != sorted(old["second_idx"]):
        raise ValueError("existing roster differs")
    if digest(ids) != pr["sampling"]["roster_sha256"] or digest(second) != pr["sampling"]["second_roster_sha256"]:
        raise ValueError("preregistered digest mismatch")
    print(json.dumps({"population": EXPECTED, "sample": SIZES, "second": len(second), "roster_sha256": digest(ids), "second_roster_sha256": digest(second)}))

if __name__ == "__main__":
    main()
