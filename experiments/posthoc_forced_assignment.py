"""Offline, post-hoc forced leaf assignment on the frozen Shopify/WDC F runs.

Run from the repo: python experiments/posthoc_forced_assignment.py
Optionally supply --local-root PATH (an experiments/local directory containing
the original F artifacts). Output is aggregate-only JSON on stdout.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import NormalDist

ARMS = ("Top1", "Decision", "C3v2", "C1v2")
STATUSES = {"ok", "abstain", "error", "parse_error", "timeout", "truncated"}
CASES = {
    "shopify": ("shopify_F_manifest_v1.jsonl", 1246, 19,
                "22b382089bedbe5dfedaa247df01a268c36b9fcfb6de6764f56f1959b7b73ce6"),
    "wdc": ("wdc_F_manifest.jsonl", 2484, 2082,
            "2133a0cce825aef3d4f052b15b46ab2d6aa32fb31514df118232c5fa80418356"),
}
NP = 2000
SEED = 12345


def need(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "duplicate JSON field")
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_object)


def load_rows(path, digest):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == digest, "F input digest differs")
    rows = {}
    for line in raw.splitlines():
        obj = json.loads(line, object_pairs_hook=unique_object)
        idx = obj["idx"]
        need(type(idx) is int and idx not in rows, "bad or duplicate F item key")
        rows[idx] = obj
    return rows


def leaf(value):
    return isinstance(value, str) and bool(value.strip())


def valid_pred(row):
    return (
        STATUSES.issuperset({row.get("status")})
        and "pred" in row
        and (row["pred"] is None or leaf(row["pred"]))
        and (row["status"] != "ok" or leaf(row["pred"]))
        and isinstance(row.get("cands"), list)
        and all(leaf(x) for x in row["cands"])
    )


def rate(k, n):
    if not n:
        return {"correct": k, "n": n, "accuracy": None, "wilson_95": None}
    p = k / n
    z = NormalDist().inv_cdf(.975)
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** .5 / den
    ci = [0.0 if k == 0 else max(0., mid - half),
          1.0 if k == n else min(1., mid + half)]
    return {"correct": k, "n": n, "accuracy": p, "wilson_95": ci}


def r0(kind, truth, arms, threshold, reference):
    n, groups = len(truth), len({r["group"] for r in truth.values()})
    need(n == reference["n"] and groups == reference["groups"], f"{kind}: R0 roster")
    audit = {}
    for name in ARMS:
        rows = arms[name]
        ref = reference["core"][name]
        statuses = Counter(x["status"] for x in rows.values())
        counts = {s: statuses[s] for s in sorted(STATUSES)}
        k = sum(x["status"] == "ok" and x["pred"] == truth[i]["gold"]
                for i, x in rows.items())
        metric = rate(k, n)
        need(len(rows) == ref["n"] and counts == ref["status"]
             and round(metric["accuracy"], 4) == ref["leaf_acc"]
             and [round(x, 4) for x in metric["wilson_95"]] == ref["leaf_acc_ci"],
             f"{kind}/{name}: R0 accuracy, Wilson or status mismatch")
        audit[name] = {**metric, "status": counts}
    published = {
        i for i, x in arms["C3v2"].items()
        if x["status"] == "ok" and x.get("pred_source") == "decision"
        and x.get("publish_score") is not None and x["publish_score"] >= threshold
    }
    ref = reference["core"]["C3v2"]["publish"]
    k_pub = sum(arms["C3v2"][i]["pred"] == truth[i]["gold"] for i in published)
    m_pub = rate(k_pub, len(published))
    need(threshold == ref["threshold_from_K"] and len(published) == ref["published"]
         and round(len(published) / n, 4) == ref["coverage"]
         and round(m_pub["accuracy"], 4) == ref["precision"]
         and [round(x, 4) for x in m_pub["wilson_95"]] == ref["precision_ci"],
         f"{kind}: R0 publication mismatch")
    if kind == "shopify":
        need(audit["Decision"]["status"]["abstain"] == 197
             and audit["C3v2"]["status"]["abstain"] == 118
             and audit["C3v2"]["correct"] == 722 and len(published) == 288,
             "shopify: requested R0 invariants differ")
    return audit, published


def group_bootstrap(by_group):
    # Same item-weighted bootstrap as report_table.compare: sorted group labels,
    # Random.choice per group, with group multiplicity and empirical order statistics.
    rng = Random(SEED)
    group_stats = [by_group[g] for g in sorted(by_group)]
    draws = []
    for _ in range(NP):
        sample = [rng.choice(group_stats) for _ in group_stats]
        draws.append(sum(s[1] for s in sample) / sum(s[0] for s in sample))
    draws.sort()
    return [draws[int(.025 * NP)], draws[int(.975 * NP) - 1]]


def forced(truth, arms, published):
    n = len(truth)
    metrics = {r: [0, Counter(), Counter()] for r in ("R1", "R2", "R3")}
    paired = {r: defaultdict(lambda: [0, 0]) for r in ("R2", "R3")}
    three = Counter({"automatic_publish": 0, "model_answer_unpublished": 0,
                     "fallback_assignment": 0})
    for i in sorted(truth):
        g, gold = truth[i]["group"], truth[i]["gold"]
        c, d, t = (arms[k][i]["pred"] for k in ("C3v2", "Decision", "Top1"))
        loc = ("automatic_publish" if i in published else
               "model_answer_unpublished" if c else "fallback_assignment")
        three[loc] += 1
        routes = {
            "R1": (c, None) if c else (d, "decision_candidate") if d else (t, "retrieval_top1"),
            "R2": (d, None) if d else (t, "retrieval_top1"),
            "R3": (c, None) if c else (t, "retrieval_top1"),
        }
        correct = {}
        for rule, (pred, source) in routes.items():
            correct[rule] = int(pred == gold)
            m = metrics[rule]
            m[0] += correct[rule]
            if source:
                m[1][source] += 1
                m[2][source] += correct[rule]
        for rule, groups in paired.items():
            value = groups[g]
            value[0] += 1
            value[1] += correct["R1"] - correct[rule]
    return {
        "rules": {r: {**rate(m[0], n), "fallback": {
            src: rate(m[2][src], m[1][src]) for src in ("decision_candidate", "retrieval_top1")
        }} for r, m in metrics.items()},
        "paired_group_bootstrap": {"R1_minus_" + r: {
            "accuracy_delta": (metrics["R1"][0] - metrics[r][0]) / n,
            "percentile_95": group_bootstrap(gs)
        } for r, gs in paired.items()},
        "cascade_states": dict(three),
        "unprocessed": 0,
    }


def run(local_root, ref_path):
    pred_dir = local_root / "f_predictions"
    frozen = read_json(pred_dir / "F_final_report.json")
    need(frozen["F_gold_opened_once_per_dataset"] is True, "F scoring receipt missing")
    reference = read_json(ref_path)["results"]
    cases = {}
    for kind, (name, n, groups, pin) in CASES.items():
        truth = load_rows(local_root / name, pin)
        need(len(truth) == n, f"{kind}: wrong manifest count")
        need(all(leaf(x.get("gold")) and leaf(x.get("group")) for x in truth.values()),
             f"{kind}: malformed gold or group")
        need(len({x["group"] for x in truth.values()}) == groups, f"{kind}: group count")
        seals = frozen["pre_F_prediction_sha256"][kind]["prediction_sha256"]
        arms = {a: load_rows(pred_dir / kind / f"{a}.jsonl", seals[a]) for a in ARMS}
        bad = set()
        for name, rows in arms.items():
            bad.update(set(truth) ^ set(rows))
            for i in set(truth) & set(rows):
                row = rows[i]
                if (row.get("group") != truth[i]["group"] or not valid_pred(row)
                        or (name == "Top1" and (not row["pred"] or not row["cands"]
                                                or row["pred"] != row["cands"][0]))
                        or (name == "C3v2" and ("pred_source" not in row
                                                or "publish_score" not in row
                                                or (row["publish_score"] is not None
                                                    and type(row["publish_score"]) not in (int, float))))):
                    bad.add(i)
        need(not bad, f"{kind}: {len(bad)} missing or malformed records; no report written")
        threshold = read_json(local_root / f"{kind}_decision_K_threshold.json")["result"]["threshold"]
        baseline, published = r0(kind, truth, arms, threshold, reference[kind])
        cases[kind] = (truth, arms, baseline, published, groups)
    # Do not compute any forced metrics until R0 checks pass for both datasets.
    return {
        "scope": "post_hoc_frozen_F_not_preregistered",
        "api_calls": 0,
        "group_bootstrap": {"draws": NP, "seed": SEED, "groups": {
            "shopify": "frozen F page group", "wdc": "frozen F cluster_id group"
        }},
        "candidate_semantics": "Stored Decision pred, not a rejected option inferred from candidate list",
        "datasets": {
            k: {"groups": groups, "R0": baseline, **forced(truth, arms, published)}
            for k, (truth, arms, baseline, published, groups) in cases.items()
        },
    }


def main():
    exp = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local-root", type=Path, default=exp / "local")
    args = p.parse_args()
    if args.local_root.resolve().parts[-2:] != ("experiments", "local"):
        p.exit(2, "F inputs must remain under an experiments/local directory\n")
    try:
        result = run(args.local_root, exp / "f_aggregate_review.json")
    except ValueError as exc:
        # Bad JSON errors may quote field values; never emit row content.
        message = "malformed F JSON" if isinstance(exc, json.JSONDecodeError) else str(exc)
        p.exit(2, f"F guard stopped: {message}\n")
    except (OSError, KeyError, TypeError, AttributeError):
        p.exit(2, "F guard stopped: F files missing or schema not recognized\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
