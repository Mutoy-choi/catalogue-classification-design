import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "report_table.py"


def write(d, name, rows):
    p = Path(d) / name
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return str(p)


def row(i, gold, group="g", status="ok", pred=None, cands=None, src="helium", score=None):
    return {"idx": i, "group": group, "gold": gold, "status": status, "pred": pred,
            "cands": cands, "pred_source": src if pred else None, "publish_score": score}


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


class ReportTableTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.man = write(self.d, "F.jsonl", [{"idx": 1, "group": "g1", "gold": "A > B"},
                                            {"idx": 2, "group": "g2", "gold": "C > D"}])

    def report(self, *arms, extra=()):
        out = str(Path(self.d) / "t.json")
        r = run("report", "--manifest", self.man, "--ref", arms[0].split("=")[0],
                *sum((["--arm", a] for a in arms), []), "--boot", "50", "--out", out, *extra)
        return r, (json.loads(Path(out).read_text()) if r.returncode == 0 else None)

    def test_missing_duplicate_and_mismatch_are_errors(self):
        bad = write(self.d, "bad.jsonl", [row(1, "Z", "gX", pred="Z", cands=["Z"]),
                                          row(1, "Z", "gX", pred="Z", cands=["Z"])])
        r, _ = self.report(f"A={bad}")
        self.assertEqual(r.returncode, 2)
        for msg in ("중복", "gold 불일치", "group 불일치", "누락 1건"):
            self.assertIn(msg, r.stderr)

    def test_failed_rows_stay_in_denominator(self):
        a = write(self.d, "a.jsonl", [row(1, "A > B", "g1", pred="A > B", cands=["A > B"]),
                                      row(2, "C > D", "g2", status="timeout", cands=["C > D"])])
        r, t = self.report(f"A={a}")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(t["A"]["n"], 2)
        self.assertEqual(t["A"]["leaf_acc"], 0.5)
        self.assertEqual(t["A"]["status"]["timeout"], 1)
        # MLPerf 계산식: 실패 행은 정답 깊이만큼 불일치 -> hP = hR = 2/4
        self.assertEqual(t["A"]["hier_f1_mlperf_formula"], 0.5)

    def test_prediction_outside_candidates_is_flagged_even_if_correct(self):
        a = write(self.d, "a.jsonl", [row(1, "A > B", "g1", pred="A > B", cands=["X"]),
                                      row(2, "C > D", "g2", pred="C > D", cands=["C > D"])])
        r, t = self.report(f"A={a}")
        self.assertEqual(t["A"]["pred_outside_cands"], 1)
        self.assertEqual(t["A"]["pred_outside_cands_correct"], 1)
        self.assertIn("후보 밖 예측", r.stderr)

    def test_decomposition_and_causes(self):
        ref = write(self.d, "r.jsonl", [row(1, "A > B", "g1", pred="Q", cands=["Q"]),
                                        row(2, "C > D", "g2", pred="Q", cands=["C > D", "Q"])])
        arm = write(self.d, "e.jsonl", [row(1, "A > B", "g1", pred="A > B", cands=["A > B", "Q"]),
                                        row(2, "C > D", "g2", pred="C > D", cands=["C > D", "Q"])])
        r, t = self.report(f"R={ref}", f"E={arm}")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertAlmostEqual(t["R"]["leaf_acc"], t["R"]["recall"] * t["R"]["cond_acc"], places=4)
        v = t["E"]["vs_R"]
        self.assertEqual(v["gained_by_cause"], {"후보": 1, "판정": 1, "기타": 0})

    def test_publish_uses_only_scores_of_the_model_that_answered(self):
        k_man = write(self.d, "K.jsonl", [{"idx": i, "group": f"k{i}", "gold": "A"} for i in range(60)])
        k = write(self.d, "k.jsonl", [row(i, "A", f"k{i}", pred="A", src="decision", score=0.9) for i in range(60)])
        thr = str(Path(self.d) / "thr.json")
        r = run("calibrate", "--manifest", k_man, "--pred", k, "--out", thr)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(Path(thr).read_text())["result"]["k_confirmed"], 60)
        # F: 1번은 Decision이 직접 답함, 2번은 Helium이 답했는데 Decision 점수가 붙어 있음 -> 공개 대상 아님
        a = write(self.d, "a.jsonl", [row(1, "A > B", "g1", pred="A > B", src="decision", score=0.95),
                                      row(2, "C > D", "g2", pred="C > D", src="helium", score=0.95)])
        r, t = self.report(f"A={a}:{thr}")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(t["A"]["publish"]["published"], 1)


if __name__ == "__main__":
    unittest.main()
