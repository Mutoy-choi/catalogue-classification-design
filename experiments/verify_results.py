"""Recompute reported arithmetic from results.json; no inference, network or dependencies."""
import json
from pathlib import Path

def main():
    d = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8"))
    sh = d["shopify"]
    n = sh["matched_n"]
    assert sh["all_deduped"] - sh["internal_reference"] - sh["unmapped_reference"] == sh["exact_leaf"]
    assert sh["exact_leaf"] - sh["screened_mapped_out"] == n
    pct = lambda x: f"{100 * x / n:.2f}%"
    for model, counts in sh["hits"].items():
        ordered = sorted((int(k), v) for k, v in counts.items())
        assert all(0 <= v <= n for _, v in ordered)
        assert [v for _, v in ordered] == sorted(v for _, v in ordered)
        print(model, " / ".join(f"@{k} {pct(v)} ({v}/{n})" for k, v in ordered))
    baseline = sh["hits"]["gemini-embedding-2"]
    for row in sh["same_width"]:
        base = baseline[str(row["baseline"])]
        if "added" in row:
            assert base + row["added"] - row["lost"] == row["hits"]
        print(row["other"], pct(row["hits"]), f"(net {row['hits'] - base:+d})")
    assert baseline["54"] * 10 < n * 9 <= baseline["55"] * 10
    s = d["synthetic"]
    print(f"Synthetic correct delta: {s['routed_30_correct'] - s['random_30_correct']:,}")
    print(f"Synthetic CPU reduction: {100 * (1 - s['cpu_secs_routed_40_percent'] / s['cpu_secs_full']):.1f}%")
    v = sh["vertex"]
    print(f"Vertex published-rate estimate: USD {v['provider_input_tokens'] * v['usd_per_m_input_assumption'] / 1_000_000:.6f}")
    a = d["adjudication_estimate"]
    usd = a["decision_items"] * a["decision_input_tokens_per_item"] * a["decision_usd_per_m_input"] / 1_000_000 + a["llm_items"] * a["llm_usd_per_item"]
    krw = usd * a["krw_per_usd_assumption"]
    assert abs(krw - d["budget_plan_krw"]["adjudication"]) < 100_000
    print(f"Adjudication estimate: USD {usd:,.1f} ~ KRW {krw:,.0f} (plan rounds to {d['budget_plan_krw']['adjudication']:,})")
    b = d["budget_plan_krw"]
    total = sum(amount for item, amount in b.items() if item != "cap")
    print(f"Plan: KRW {total:,}; remaining {b['cap'] - total:,}")
    print("All consistency checks passed. Aggregate replay only.")

if __name__ == "__main__":
    main()
