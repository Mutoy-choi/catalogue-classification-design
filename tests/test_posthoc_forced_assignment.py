import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "posthoc_forced_assignment",
    Path(__file__).resolve().parents[1] / "experiments/posthoc_forced_assignment.py",
)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def test_r0_reproduces_frozen_baseline_and_rejects_mismatch():
    # One approved correct leaf, one Decision failure with a stored choice,
    # and one C3 abstention without an answer. No real F rows needed in CI.
    truth = {i: {"group": "g", "gold": "leaf"} for i in (1, 2, 3)}
    rows = {
        1: {"status": "ok", "pred": "leaf", "pred_source": "decision", "publish_score": .95},
        2: {"status": "error", "pred": "leaf", "pred_source": None, "publish_score": None},
        3: {"status": "abstain", "pred": None, "pred_source": None, "publish_score": None},
    }
    arms = {a: rows for a in m.ARMS}
    ref = {
        "n": 3, "status": dict(ok=1, error=1, abstain=1, parse_error=0, timeout=0, truncated=0),
        "leaf_acc": .3333, "leaf_acc_ci": [.0615, .7923],
    }
    pub = {
        "threshold_from_K": .95, "published": 1, "coverage": .3333,
        "precision": 1., "precision_ci": [.2065, 1.],
    }
    reference = {"n": 3, "groups": 1, "core": {a: dict(ref) for a in m.ARMS}}
    reference["core"]["C3v2"]["publish"] = pub
    got, published = m.r0("wdc", truth, arms, .95, reference)
    assert all(v["correct"] == 1 for v in got.values())
    assert published == {1}
    reference["core"]["Decision"]["leaf_acc"] = .6667
    with pytest.raises(ValueError, match="Decision: R0"):
        m.r0("wdc", truth, arms, .95, reference)
