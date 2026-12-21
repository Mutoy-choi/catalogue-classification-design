"""T3 online replay mechanics. CLI is credential-free and never dispatches Vertex.

A separately reviewed live transport must implement Transport; no automatic
retry or resume, and every HTTP request uses this module's BudgetJournal.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import random
import statistics
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


HASHES = {
    "shopify_K_inputs_v1.jsonl": "d9ee37af3299148295022352785bbdc1b1eb52f7e795725a892cb403962e3a8b",
    "shopify_K_examples_registered.json": "6975d4e465e2f05f149c04254f27fef43bd60a3a583cf94aae50e8abe4bd85b7",
    "registered_shopify_K_candidates.json": "2352213847d747187fa81e1260ed2bf0b7dbabf8589f46dcb7d7d601d281fd6e",
}
HELPER_HASHES = {
    "run_hosted_f_core.py": "1f8a44c53eb4c4560dd76d2420bf00720e5f98b5fa7aac9d0de5b862ac5f6c0f",
    "run_hosted_f_candidates.py": "ed0bced6d94c3fc16f9e21486061a8af622563c773c6a556feb9c6cb8814def1",
    "f_no_gold_contract.py": "46497b3c4654db5235107e04e03a000a6c918fd360d3c603114acd500f2afd79",
    "../prompts/helium_c1_v2.json": "64012573bb4bb23b7733449eac4e399a14095ed54bb2a083d9671e1a691f790f",
    "../prompts/helium_e3_v2.json": "46f2c55d64d6bd4cfc4bfb00b03439a5766b68a385b85c666ed76c733885f171",
    "../prompts/decision_v2.json": "7191ea0ccdd21a00ecc6d95dad5a47af63024c62826c0abd354d9a2faf4810ea",
    "../prompts/e4_infer.json": "e1002687c80cc5df363250c00deea2b5d5ca041d73b7d1b9b5c95ff34389252d",
}
STAGES = ("emb", "decision", "helium")
# Tenths of USD microdollars per token; integer arithmetic throughout.
RATES = {"emb": (2, 0), "decision": (1, 0), "helium": (15, 75)}
MICRO = 1_000_000
COHORTS = ("whole-487", "exact-500")


def enc(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(x):
    return hashlib.sha256(x).hexdigest()


def read_pinned(root, name):
    raw = (root / name).read_bytes()
    if digest(raw) != HASHES[name]:
        raise ValueError(f"wrong artifact hash: {name}")
    return raw


def roster(rows, mode, seed=12345):
    """Pick seeded whole groups nearest below 500; exact mode adds one partial group."""
    if mode not in COHORTS or len(rows) != 1000:
        raise ValueError("expected explicit mode and exactly 1,000 K rows")
    groups = {}
    seen = set()
    for row in rows:
        if set(row) != {"idx", "group", "title", "description"} or row["idx"] in seen:
            raise ValueError("invalid blind K schema or duplicate")
        seen.add(row["idx"])
        groups.setdefault(row["group"], []).append(row)
    keys = sorted(groups)
    prng = random.Random(seed)
    prng.shuffle(keys)
    paths = {0: ()}
    for g in keys:
        for n, path in list(paths.items()):
            step = n + len(groups[g])
            if step <= 500:
                paths.setdefault(step, (*path, g))
    if max(paths) != 487:
        raise ValueError("unexpected whole-group optimum")
    whole = paths[487]
    result = [r for g in whole for r in groups[g]]
    partial = 0
    if mode == "exact-500":
        extra = next(g for g in keys if g not in whole and len(groups[g]) >= 13)
        result.extend(prng.sample(groups[extra], 13))
        partial = 1
    return result, {"mode": mode, "seed": seed, "n": len(result), "whole_groups": len(whole),
                    "partial_groups": partial, "roster_sha256": digest(enc([r["idx"] for r in result]))}


def fetch_replay_inputs(root, mode):
    raw = read_pinned(root, "shopify_K_inputs_v1.jsonl")
    rows = [json.loads(x) for x in raw.splitlines()]
    examples = json.loads(read_pinned(root, "shopify_K_examples_registered.json"))
    expected = json.loads(read_pinned(root, "registered_shopify_K_candidates.json"))
    if set(examples) != set(expected) or set(examples) != {str(r["idx"]) for r in rows}:
        raise ValueError("K joins not one-to-one")
    chosen, info = roster(rows, mode)
    for r in rows:
        ex = examples[str(r["idx"])]
        c = expected[str(r["idx"])]
        if len(ex) != 5 or any(set(e) != {"title", "category_path"} for e in ex):
            raise ValueError("invalid fixed example pack")
        if len(c) != 20 or len(set(c)) != 20:
            raise ValueError("invalid reference candidate pack")
    return chosen, examples, expected, info


class Halt(RuntimeError):
    pass


@dataclass(frozen=True)
class Reply:
    http: int
    response: dict | None
    # Transport supplies explicit IDs/counts from known API usage (no guessing).
    tokens: tuple[int, int, int] | None = None  # input, visible output, reasoning output


Transport = Callable[[str, bytes], Reply]


def to_micro(tokens, rates):
    if len(tokens) != 3 or any(type(n) is not int or n < 0 for n in tokens):
        raise ValueError("invalid usage")
    return (tokens[0] * rates[0] + (tokens[1] + tokens[2]) * rates[1] + 9) // 10


class BudgetJournal:
    """Serialized intent/reservation and usage. A crash may leave intents held."""
    def __init__(self, path: Path, cap_micro: int, prior_micro: int, *, quota_window=20):
        if any(type(n) is not int for n in (cap_micro, prior_micro, quota_window)):
            raise ValueError("budget and quota window must be integers")
        if not 0 < cap_micro <= 2_080_000 or not 0 <= prior_micro < 95 * MICRO or quota_window < 1:
            raise ValueError("invalid or excessive T3 online cap/prior/quota window")
        self.cap = min(cap_micro, 95 * MICRO - prior_micro)
        self.file = path.open("x", encoding="utf-8", newline="\n")
        self.lock = threading.Lock()
        self.stats = Counter()
        self.metered = self.held = self.released = 0
        self.keys = set()
        self.reason = None
        self.phase = None
        self.quota_window = quota_window
        self._record({"event": "budget", "cap_micro": cap_micro, "prior_micro": prior_micro,
                      "effective_cap_micro": self.cap, "quota_window": quota_window})

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()

    def _record(self, event):
        self.file.write(enc(event).decode() + "\n")
        self.file.flush()
        os.fsync(self.file.fileno())

    def permitted(self):
        with self.lock:
            if self.reason:
                raise Halt(self.reason)

    def stop(self, reason):
        with self.lock:
            self.reason = self.reason or reason

    def start_phase(self, phase):
        with self.lock:
            if self.reason:
                raise Halt(self.reason)
            self.phase = phase
            self.stats = Counter()
            self._record({"event": "phase", "concurrency": phase})

    def phase_stats(self):
        with self.lock:
            return dict(self.stats)

    def state(self):
        with self.lock:
            return {"metered_usd": self.metered / MICRO, "held_usd": self.held / MICRO,
                    "stop": self.reason, "effective_cap_usd": self.cap / MICRO}

    def call(self, transport, stage, key, payload, out_max=0):
        raw = enc(payload)
        rates = RATES[stage]
        reserve = to_micro((len(raw) + 160, math.ceil(out_max * 1.1), 0), rates)
        with self.lock:
            if self.reason:
                raise Halt(self.reason)
            if key in self.keys:
                raise Halt("duplicate intent; no retry")
            if self.metered + self.held + reserve >= self.cap:
                self.reason = "reserved amount would reach online or cumulative cap"
                raise Halt(self.reason)
            self._record({"event": "intent", "phase": self.phase, "stage": stage, "key": key,
                          "sha256": digest(raw), "reserve_micro": reserve})
            self.keys.add(key)
            self.held += reserve
            self.stats["requests"] += 1
            self.stats[stage + "_requests"] += 1
        started = time.monotonic()
        try:
            reply = transport(stage, raw)
        except Exception as exc:
            # Never include exception text, which can contain request data or URLs.
            with self.lock:
                self.reason = self.reason or "unknown transport; held, never retried"
                self._record({"event": "unknown", "key": key, "error_type": type(exc).__name__})
            raise Halt(self.reason) from None
        with self.lock:
            result = {"event": "response", "key": key, "http": reply.http,
                      "seconds": time.monotonic() - started, "cost_micro": None, "tokens": None}
            if reply.http == 429:
                # Known explicit rejection; no usage charged or retry attempted.
                if reply.tokens is not None:
                    self.reason = self.reason or "unexpected usage on explicit rejection; held"
                else:
                    self.held -= reserve
                    self.released += reserve
                self.stats["http_429"] += 1
                self.stats[stage + "_http_429"] += 1
                result["held_micro"] = reserve if reply.tokens is not None else 0
            elif reply.http == 200 and isinstance(reply.response, dict) and reply.tokens is not None:
                try:
                    actual = to_micro(reply.tokens, rates)
                except (TypeError, ValueError):
                    self.reason = self.reason or "invalid usage; held"
                else:
                    self.metered += actual
                    self.held -= reserve
                    result.update(cost_micro=actual, tokens=reply.tokens, held_micro=0)
                    self.stats["http_200"] += 1
                    self.stats[stage + "_http_200"] += 1
                    self.stats[stage + "_micro"] += actual
                    # Check each block after metering, not after all work is submitted.
                    unit = {"emb": 20.8014, "decision": 88.552, "helium": 2260.32}[stage]
                    n = self.stats[stage + "_http_200"]
                    if actual > reserve:
                        self.reason = self.reason or "per-call reservation exceeded"
                    elif n >= 20 and self.stats[stage + "_micro"] > 1.30 * n * unit:
                        self.reason = self.reason or "block unit guard exceeded by 30%"
            else:
                self.reason = self.reason or "non-429 API failure or missing usage; held"
            self.stats["known_responses"] += 1
            k = self.stats["known_responses"]
            if k >= self.quota_window and self.stats["http_429"] > .10 * k:
                self.reason = self.reason or "429 exceeded 10%; do not raise concurrency"
            result.setdefault("held_micro", reserve)
            self._record(result)
        return reply


class C3:
    """Adapter around the frozen request builders. Imports don't instantiate Provider."""
    def __init__(self, root: Path, examples, expected):
        for name, expected_hash in HELPER_HASHES.items():
            if digest((root / name).read_bytes()) != expected_hash:
                raise ValueError("wrong frozen adapter artifact: " + name)
        sys.path.insert(0, str(root))
        try:
            core = importlib.import_module("run_hosted_f_core")
        finally:
            sys.path.remove(str(root))
        if Path(core.__file__).resolve().parent != root.resolve():
            raise ValueError("wrong pinned helper import location")
        core.validate_specs()
        self.core, self.examples, self.expected = core, examples, expected
        self.matrix, self.paths, self.vector_sha256, self.taxonomy_sha256 = core.load_taxonomy()

    def __call__(self, r, call):
        import numpy as np
        core = self.core
        ident = str(r["idx"])
        query = "title: " + r["title"] + "\ndescription: " + r["description"]
        ex = self.examples[ident]
        if not core.clean_text(query) or not all(core.clean_text(e["category_path"]) for e in ex):
            raise ValueError("blind K text did not pass existing screen")
        x = core.query(r, ex)
        if x is None:
            raise ValueError("blind example/title did not pass existing screen")
        times = {}
        t = time.monotonic()
        z = call("emb", {"requests": [{"content": {"parts": [{"text": query}]},
                                      "outputDimensionality": 768}]})
        if z.http != 200:
            times["emb"] = time.monotonic() - t
            return "emb_http_" + str(z.http), times, None
        items = z.response["embeddings"]
        if len(items) != 1 or len(items[0]["values"]) != 768:
            raise ValueError("bad embedding shape")
        scores = np.einsum("ij,j->i", self.matrix, core.normalized([items[0]["values"]])[0])
        ix = np.argsort(-scores, kind="stable")[:20]
        cands = [self.paths[int(j)] for j in ix]
        times["emb"] = time.monotonic() - t
        drift = cands != self.expected[ident]
        t = time.monotonic()
        p, codes = core.params(x, cands, "Decision")
        z = call("decision", p)
        times["decision"] = time.monotonic() - t
        # A capacity rejection is measured, not silently changed into Helium load.
        if z.http != 200:
            return "decision_http_" + str(z.http), times, drift
        slot = z.response.get("answers", {}).get("leaf", {})
        code = slot.get("choice")
        score = slot.get("probabilities", {}).get(code) if isinstance(code, str) else None
        if (isinstance(code, str) and code in codes and code not in core.D["additional_options"]
                and type(score) in (int, float) and math.isfinite(score) and .65 <= score <= 1):
            return "decision_ok", times, drift
        t = time.monotonic()
        p, codes = core.params(x, cands, "C1v2")
        z = call("helium", p, 768)
        times["helium"] = time.monotonic() - t
        if z.http != 200:
            return "helium_http_" + str(z.http), times, drift
        status, code = core.helium_text(z.response)
        if status != "ok" or code not in codes:
            return "helium_" + ("parse_error" if status == "ok" else status), times, drift
        return ("helium_abstain" if code in core.D["additional_options"] else "helium_ok"), times, drift


def summarize(samples):
    if not samples:
        return {"n": 0, "p50": None, "p95": None}
    sorted_ = sorted(samples)
    return {"n": len(samples), "p50": statistics.median(samples),
            "p95": sorted_[math.ceil(.95 * len(samples)) - 1]}


def run_replay(rows, pipeline, transport, journal, phases=(4, 16, 32)):
    if tuple(phases) != (4, 16, 32):
        raise ValueError("phases are fixed at 4/16/32")
    summaries = []
    for phase in phases:
        if journal.state()["stop"]:
            break
        journal.start_phase(phase)
        iterator = iter(rows)
        lock = threading.Lock()
        outcome = Counter()
        samples = {k: [] for k in (*STAGES, "end_to_end")}
        started = time.monotonic()

        def worker():
            while not journal.state()["stop"]:
                with lock:
                    row = next(iterator, None)
                if row is None:
                    return
                label = digest(enc(row["idx"]))
                tick = time.monotonic()
                attempted = {}
                try:
                    def call(stage, payload, out=0):
                        at = time.monotonic()
                        try:
                            return journal.call(transport, stage, f"{phase}:{label}:{stage}", payload, out)
                        finally:
                            attempted[stage] = time.monotonic() - at
                    result, latency, drift = pipeline(row, call)
                except Halt:
                    result, latency, drift = "stopped", attempted, None
                except Exception as exc:
                    journal.stop("pipeline contract failure: " + type(exc).__name__)
                    result, latency, drift = "stopped", attempted, None
                with lock:
                    outcome[result] += 1
                    outcome["candidate_drift"] += int(bool(drift))
                    for stage, value in latency.items():
                        samples[stage].append(value)
                    samples["end_to_end"].append(time.monotonic() - tick)

        with ThreadPoolExecutor(max_workers=phase) as pool:
            list(pool.map(lambda _: worker(), range(phase)))
        elapsed = time.monotonic() - started
        stats = journal.phase_stats()
        ratio = stats.get("http_429", 0) / max(1, stats.get("known_responses", 0))
        if ratio > .10:
            journal.stop("429 exceeded 10%; do not raise concurrency")
        completed = sum(outcome[k] for k in ("decision_ok", "helium_ok", "helium_abstain"))
        rate = completed / max(elapsed, 1e-9)
        summaries.append({"concurrency": phase, "scheduled": len(rows), "seconds": elapsed,
                          "completed_pipeline": completed, "products_per_second": rate,
                          "capacity_projection": {"days_for_5m": 5_000_000 / rate / 86400 if rate else None,
                              "linear_rate_only_not_sla": True},
                          "observed_http_429_fraction": ratio, "retry_count": 0,
                          "latency_seconds": {k: summarize(v) for k, v in samples.items()},
                          "outcomes": dict(outcome), **stats, "budget": journal.state()})
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=COHORTS)
    p.add_argument("--original-local", type=Path, default=(Path(__file__).resolve().parents[2]
                   / "paper_eval_20261220" / "experiments" / "local"))
    p.add_argument("--preflight-load-taxonomy", action="store_true")
    a = p.parse_args()
    rows, examples, expected, info = fetch_replay_inputs(a.original_local, a.mode)
    if a.preflight_load_taxonomy:
        adapter = C3(a.original_local, examples, expected)
        info["taxonomy_leaves"] = len(adapter.paths)
        info["taxonomy_vectors_sha256"] = adapter.vector_sha256
        info["taxonomy_source_sha256"] = adapter.taxonomy_sha256
        info["text_screen_pass"] = all(adapter.core.query(r, examples[str(r["idx"])]) is not None
            and adapter.core.clean_text("title: " + r["title"] + "\ndescription: " + r["description"])
            and all(adapter.core.clean_text(e["category_path"]) for e in examples[str(r["idx"])])
            for r in rows)
        if not info["text_screen_pass"]:
            raise ValueError("preflight text screen blocked")
    print(enc({"preflight_only": True, "calls": 0, **info}).decode())


if __name__ == "__main__":
    main()
