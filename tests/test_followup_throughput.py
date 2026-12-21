import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiments.followup_throughput import BudgetJournal, C3, Halt, Reply, roster, run_replay


SIZES = [62, 62, 63, 64, 64, 66, 66, 66, 68, 69, 69, 70, 70, 70, 71]


def fake_rows():
    return [{"idx": j * 100 + k, "group": f"P{j:02d}", "title": "item", "description": "description"}
            for j, n in enumerate(SIZES) for k in range(n)]


class ThroughputTest(unittest.TestCase):
    def test_roster_whole_or_explicit_partial(self):
        source = fake_rows()
        whole, wi = roster(source, "whole-487")
        exact, ei = roster(source, "exact-500")
        self.assertEqual((len(whole), wi["whole_groups"], wi["partial_groups"]), (487, 7, 0))
        self.assertEqual((len(exact), ei["whole_groups"], ei["partial_groups"]), (500, 7, 1))
        self.assertEqual(whole, exact[:487])
        self.assertEqual(roster(list(reversed(source)), "whole-487")[1]["mode"], "whole-487")
        with self.assertRaises(ValueError):
            roster([dict(source[0], gold="x"), *source[1:]], "whole-487")

    def test_frozen_chain_replay_and_fallback(self):
        import numpy as np
        c3 = C3.__new__(C3)
        c3.paths = [f"leaf{i}" for i in range(20)]
        c3.matrix = np.eye(768, dtype=np.float32)[:20]
        rows = fake_rows()[:12]
        c3.expected = {str(r["idx"]): c3.paths for r in rows}
        c3.examples = {str(r["idx"]): [{"title": "pure", "category_path": "leaf0"}] * 5 for r in rows}
        c3.core = SimpleNamespace(
            normalized=lambda matrix: np.asarray(matrix, dtype=np.float32),
            clean_text=lambda v: True,
            query=lambda r, ex: {"title": r["title"], "training_examples": ex, "id": r["idx"]},
            D={"additional_options": {"no_match": "", "unclear": ""}},
            params=lambda x, c, a: (x, {"c01": c[0], "no_match": "No match"}),
            helium_text=lambda r: ("ok", "c01"))
        lock = threading.Lock()
        observed = []
        def transport(stage, raw):
            payload = json.loads(raw)
            with lock:
                observed.append(stage)
            if stage == "emb":
                return Reply(200, {"embeddings": [{"values": [1.] + [0.] * 767}]}, (20, 0, 0))
            self.assertEqual(len(payload["training_examples"]), 5)
            if stage == "decision":
                value = .65 if payload["id"] % 2 == 0 else .64
                return Reply(200, {"answers": {"leaf": {"choice": "c01", "probabilities": {"c01": value}}}},
                             (20, 0, 0))
            return Reply(200, {}, (20, 2, 2))

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ledger.jsonl"
            with BudgetJournal(path, 2_000_000, 90_000_000) as j:
                phases = run_replay(rows, c3, transport, j)
            ledger = [json.loads(l) for l in path.read_text().splitlines()]
            self.assertEqual([p["concurrency"] for p in phases], [4, 16, 32])
            self.assertEqual([p["completed_pipeline"] for p in phases], [12, 12, 12])
            for p in phases:
                self.assertEqual(p["outcomes"], {"decision_ok": 6, "candidate_drift": 0, "helium_ok": 6})
                self.assertEqual((p["emb_requests"], p["decision_requests"], p["helium_requests"]), (12, 12, 6))
                self.assertEqual(p["latency_seconds"]["end_to_end"]["n"], 12)
                self.assertEqual(p["budget"]["held_usd"], 0)
            self.assertEqual(len(observed), 90)
            intents = {r["key"]: r for r in ledger if r["event"] == "intent"}
            self.assertEqual(len(intents), 90)
            for r in ledger:
                if r["event"] not in ("budget", "phase", "intent"):
                    self.assertIn(r["key"], intents)
            self.assertNotIn("training_examples", path.read_text())

    def test_cap_reserves_atomically_before_dispatch_duplicate_and_hold(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ledger.jsonl"
            def fail(*_):
                raise TimeoutError("never write my raw request")
            seen = []
            with BudgetJournal(path, 5_000, 94_997_000) as j:
                j.start_phase(4)
                def success(*args):
                    seen.append(1)
                    return Reply(200, {}, (20, 0, 0))
                j.call(success, "decision", "one", {"id": "not in journal"})
                with self.assertRaisesRegex(Halt, "duplicate intent"):
                    j.call(success, "decision", "one", {})
                with self.assertRaisesRegex(Halt, "unknown transport"):
                    j.call(fail, "helium", "two", {}, 50)
                with self.assertRaisesRegex(Halt, "unknown transport"):
                    j.call(success, "decision", "three", {})
                self.assertGreater(j.held, 0)
                self.assertEqual(j.cap, 3000)
                self.assertEqual(len(seen), 1)
            self.assertNotIn("raw request", path.read_text())
            self.assertNotIn("not in journal", path.read_text())
            with self.assertRaises(FileExistsError):
                BudgetJournal(path, 5000, 0)

    def test_quota_prevents_escalation_without_retry(self):
        rows = fake_rows()[:25]
        def pipeline(r, call):
            q = call("decision", {"idx": r["idx"]})
            return str(q.http), {"decision": .01}, None
        with tempfile.TemporaryDirectory() as d:
            with BudgetJournal(Path(d) / "ledger", 20_000, 0, quota_window=3) as j:
                phases = run_replay(rows, pipeline, lambda *_: Reply(429, None), j)
                self.assertIn("429 exceeded 10%", j.reason)
                self.assertEqual(len(phases), 1)
                self.assertEqual(phases[0]["observed_http_429_fraction"], 1)
                self.assertEqual(phases[0]["retry_count"], 0)
                self.assertEqual(j.metered, 0)
                self.assertEqual(j.held, 0)


if __name__ == "__main__":
    unittest.main()
