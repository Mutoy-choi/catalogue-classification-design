"""고정된 표본 목록(매니페스트)을 기준으로 비교군을 채점한다.

매니페스트 (K 또는 F, 상품당 한 줄)
  {"idx": int, "group": str, "gold": str}

비교군 결과 (매니페스트의 모든 idx에 정확히 한 줄)
  {"idx": int, "group": str, "gold": str,
   "status": "ok" | "abstain" | "parse_error" | "timeout" | "truncated" | "error",
   "cands": [str, ...] | null,     # 후보 목록이 없는 방식은 null
   "pred": str | null,             # status가 ok일 때만 값이 있다
   "pred_source": str | null,      # 답을 낸 단계: "decision", "helium", "student" 등
   "publish_score": float | null}  # 그 답을 낸 모델의 점수. 다른 단계의 점수를 붙이지 않는다

규칙
  - idx 누락, 중복, 매니페스트와 다른 gold/group은 오류로 멈춘다.
  - ok가 아닌 상태는 분모에 남기고 오답으로 센다. 상태별 건수를 따로 보고한다.
  - 후보 밖 예측(pred가 cands에 없음)은 맞았든 틀렸든 건수를 보고한다. 1건 이상이면 경고한다.
  - 공개 확정은 publish_score가 있고 pred_source가 --publish-source에 포함된 행만 대상으로 한다.
  - 계층 F1은 MLPerf evaluation.py와 같은 식이다. 답이 없는 행(보류·실패)은 MLPerf의
    파싱 실패 처리와 같이 정답 깊이만큼 불일치로 채운다. 'MLPerf 점수'가 아니라
    'MLPerf 계산식 계층 F1(보류=실패 처리)'로 부른다.

사용
  python report_table.py check --manifest F.jsonl --arm C1v2=C1v2_F.jsonl
  python report_table.py calibrate --manifest K.jsonl --pred C3v2_K.jsonl --publish-source decision \
      --target 0.90 --min-n 50 --out thr_C3v2.json
  python report_table.py report --manifest F.jsonl --ref C1v2 \
      --arm C1v2=C1v2_F.jsonl --arm E3=E3_F.jsonl --arm C3v2=C3v2_F.jsonl:thr_C3v2.json \
      --publish-source decision --out table.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from math import comb, sqrt
from pathlib import Path

SEP = " > "
STATUSES = {"ok", "abstain", "parse_error", "timeout", "truncated", "error"}


class DataError(Exception):
    pass


# ---------------------------------------------------------------- 읽기와 검증
def read_jsonl(path):
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise DataError(f"{path}:{n} JSON 오류: {e}") from e
    return out


def load_manifest(path):
    man = {}
    for r in read_jsonl(path):
        i = int(r["idx"])
        if i in man:
            raise DataError(f"매니페스트 {path}: idx {i} 중복")
        man[i] = {"group": str(r["group"]), "gold": r["gold"]}
    return man


def load_arm(path, man, name):
    rows = {}
    errs = []
    for r in read_jsonl(path):
        i = int(r["idx"])
        if i in rows:
            errs.append(f"idx {i} 중복")
            continue
        if i not in man:
            errs.append(f"idx {i}가 매니페스트에 없음")
            continue
        if r.get("gold") != man[i]["gold"]:
            errs.append(f"idx {i} gold 불일치")
        if str(r.get("group")) != man[i]["group"]:
            errs.append(f"idx {i} group 불일치")
        st = r.get("status")
        if st not in STATUSES:
            errs.append(f"idx {i} status '{st}' 알 수 없음")
        if st == "ok" and not r.get("pred"):
            errs.append(f"idx {i} status ok인데 pred 없음")
        if st != "ok" and r.get("pred"):
            errs.append(f"idx {i} status {st}인데 pred 있음")
        if r.get("publish_score") is not None and not r.get("pred_source"):
            errs.append(f"idx {i} publish_score가 있는데 pred_source 없음")
        rows[i] = r
    missing = sorted(set(man) - set(rows))
    if missing:
        errs.append(f"누락 {len(missing)}건 (예: {missing[:5]})")
    if errs:
        raise DataError(f"[{name}] {path}\n  " + "\n  ".join(errs[:20]) +
                        (f"\n  ... 외 {len(errs) - 20}건" if len(errs) > 20 else ""))
    return rows


# ---------------------------------------------------------------- 지표
def hier_components(pred, true):
    p = [c.strip() for c in pred.split(SEP)]
    t = [c.strip() for c in true.split(SEP)]
    k = 0
    for a, b in zip(p, t):
        if a != b:
            break
        k += 1
    return k, len(p), len(t)


def hier_f1_mlperf(rows, idx):
    i = pl = tl = 0
    for j in idx:
        r = rows[j]
        gold = r["gold"]
        pred = r["pred"] if r["status"] == "ok" else SEP.join(["<PAD>"] * len(gold.split(SEP)))
        a, b, c = hier_components(pred, gold)
        i, pl, tl = i + a, pl + b, tl + c
    hp, hr = (i / pl if pl else 0.0), (i / tl if tl else 0.0)
    return 0.0 if hp + hr == 0 else 2 * hp * hr / (hp + hr)


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 4), round(c + h, 4)]


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, j) for j in range(min(b, c) + 1)) / 2 ** n)


def correct(r):
    return r["status"] == "ok" and r["pred"] == r["gold"]


def in_cands(r):
    return None if r.get("cands") is None else r["gold"] in r["cands"]


def publishable(r, sources):
    return (r["status"] == "ok" and r.get("publish_score") is not None
            and r.get("pred_source") in sources)


# ---------------------------------------------------------------- calibrate (K)
def calibrate(args):
    man = load_manifest(args.manifest)
    rows = load_arm(args.pred, man, "K")
    sources = set(args.publish_source)
    cand = sorted((r for r in rows.values() if publishable(r, sources)), key=lambda r: -r["publish_score"])
    best = None
    k = 0
    for n, r in enumerate(cand, 1):
        k += correct(r)
        if n < len(cand) and cand[n]["publish_score"] == r["publish_score"]:
            continue  # 같은 점수 묶음 끝에서만 자른다
        if n >= args.min_n and k / n >= args.target:
            best = {"threshold": r["publish_score"], "k_confirmed": n, "k_correct": k,
                    "k_precision": round(k / n, 4), "k_precision_ci": wilson(k, n),
                    "k_coverage": round(n / len(man), 4)}
    out = {"target": args.target, "min_n": args.min_n, "publish_source": sorted(sources),
           "k_items": len(man), "k_publishable": len(cand), "result": best or "기준 없음"}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False))


# ---------------------------------------------------------------- report (F)
def summarize(rows, idx, thr, sources):
    n = len(idx)
    cor = sum(correct(rows[i]) for i in idx)
    status = {s: sum(rows[i]["status"] == s for i in idx) for s in sorted(STATUSES)}
    out = {"n": n, "status": status, "leaf_acc": round(cor / n, 4), "leaf_acc_ci": wilson(cor, n),
           "hier_f1_mlperf_formula": round(hier_f1_mlperf(rows, idx), 4)}
    if all(rows[i].get("cands") is not None for i in idx):
        inc = [i for i in idx if in_cands(rows[i])]
        cor_in = sum(correct(rows[i]) for i in inc)
        outside = [i for i in idx if rows[i]["status"] == "ok" and rows[i]["pred"] not in rows[i]["cands"]]
        out.update(cands_median=sorted(len(rows[i]["cands"]) for i in idx)[n // 2],
                   recall=round(len(inc) / n, 4), recall_ci=wilson(len(inc), n),
                   cond_acc=round(cor_in / len(inc), 4) if inc else None, cond_acc_ci=wilson(cor_in, len(inc)),
                   pred_outside_cands=len(outside),
                   pred_outside_cands_correct=sum(correct(rows[i]) for i in outside))
        if outside:
            print(f"경고: 후보 밖 예측 {len(outside)}건 (예: {outside[:5]}). 분해식이 성립하지 않는다.",
                  file=sys.stderr)
    else:
        out.update(recall="해당 없음", cond_acc="해당 없음")
    src = {}
    for i in idx:
        s = rows[i].get("pred_source") or "-"
        src[s] = src.get(s, 0) + 1
    out["pred_source_counts"] = src
    if thr is None:
        out["publish"] = "해당 없음"
    elif not isinstance(thr.get("result"), dict):
        out["publish"] = "K에서 기준 없음: 실패로 보고"
    else:
        if sorted(sources) != thr["publish_source"]:
            raise DataError(f"기준 파일의 publish_source {thr['publish_source']}와 현재 {sorted(sources)}가 다르다")
        t = thr["result"]["threshold"]
        pub = [i for i in idx if publishable(rows[i], sources) and rows[i]["publish_score"] >= t]
        kc = sum(correct(rows[i]) for i in pub)
        out["publish"] = {"threshold_from_K": t, "target": thr["target"], "published": len(pub),
                          "coverage": round(len(pub) / n, 4),
                          "precision": round(kc / len(pub), 4) if pub else None,
                          "precision_ci": wilson(kc, len(pub)),
                          "met_target_point": bool(pub) and kc / len(pub) >= thr["target"]}
    return out


def compare(ref, arm, idx, groups, n_boot, seed):
    gained = {"후보": 0, "판정": 0, "기타": 0}
    lost = {"후보": 0, "판정": 0, "기타": 0}
    b = c = 0
    for i in idx:
        y0, y1 = correct(ref[i]), correct(arm[i])
        if y0 == y1:
            continue
        g0, g1 = in_cands(ref[i]), in_cands(arm[i])
        cause = "기타" if g0 is None or g1 is None else ("후보" if g0 != g1 else "판정")
        if y1:
            gained[cause] += 1
            c += 1
        else:
            lost[cause] += 1
            b += 1
    by_g = {}
    for i in idx:
        by_g.setdefault(groups[i], []).append(correct(arm[i]) - correct(ref[i]))
    keys = sorted(by_g)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        s = [x for k in (rng.choice(keys) for _ in keys) for x in by_g[k]]
        diffs.append(sum(s) / len(s))
    diffs.sort()
    return {"acc_diff": round((sum(correct(arm[i]) for i in idx) - sum(correct(ref[i]) for i in idx)) / len(idx), 4),
            "acc_diff_ci_group_boot": [round(diffs[int(0.025 * n_boot)], 4), round(diffs[int(0.975 * n_boot) - 1], 4)],
            "gained_by_cause": gained, "lost_by_cause": lost,
            "mcnemar": {"ref_only_correct": b, "arm_only_correct": c, "p_exact": round(mcnemar_p(b, c), 4)}}


def parse_arms(specs, man):
    arms = {}
    for spec in specs:
        name, rest = spec.split("=", 1)
        # Do not treat the drive colon of an absolute Windows path as
        # the optional threshold-file separator.
        drive = rest[:2] if len(rest) >= 3 and rest[0].isascii() and rest[0].isalpha() and rest[1] == ":" and rest[2] in "\\/" else ""
        path, _, thr = rest[len(drive):].partition(":")
        path = drive + path
        arms[name] = (load_arm(path, man, name), json.loads(Path(thr).read_text()) if thr else None)
    return arms


def report(args):
    man = load_manifest(args.manifest)
    arms = parse_arms(args.arm, man)
    if args.ref not in arms:
        raise DataError(f"--ref {args.ref}가 --arm에 없다")
    idx = sorted(man)
    groups = {i: man[i]["group"] for i in idx}
    sources = set(args.publish_source)
    table = {}
    for name, (rows, thr) in arms.items():
        table[name] = summarize(rows, idx, thr, sources)
        if name != args.ref:
            table[name]["vs_" + args.ref] = compare(arms[args.ref][0], rows, idx, groups, args.boot, args.seed)
    Path(args.out).write_text(json.dumps(table, ensure_ascii=False, indent=2))
    for name, t in table.items():
        line = (f"{name:10s} n={t['n']} acc={t['leaf_acc']} hF1={t['hier_f1_mlperf_formula']} "
                f"recall={t['recall']} cond={t['cond_acc']} status={ {k: v for k, v in t['status'].items() if v} }")
        if "vs_" + args.ref in t:
            v = t["vs_" + args.ref]
            line += f" | Δacc={v['acc_diff']} {v['acc_diff_ci_group_boot']} +{v['gained_by_cause']} -{v['lost_by_cause']}"
        print(line)


def check(args):
    man = load_manifest(args.manifest)
    parse_arms(args.arm, man)
    print(f"OK: {len(args.arm)}개 비교군이 매니페스트 {len(man)}건과 일치")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ch = sub.add_parser("check")
    ch.add_argument("--manifest", required=True)
    ch.add_argument("--arm", action="append", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--manifest", required=True)
    c.add_argument("--pred", required=True)
    c.add_argument("--publish-source", nargs="+", default=["decision"])
    c.add_argument("--target", type=float, default=0.90)
    c.add_argument("--min-n", type=int, default=50)
    c.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--manifest", required=True)
    r.add_argument("--arm", action="append", required=True, help="이름=결과.jsonl[:기준.json]")
    r.add_argument("--ref", required=True)
    r.add_argument("--publish-source", nargs="+", default=["decision"])
    r.add_argument("--boot", type=int, default=2000)
    r.add_argument("--seed", type=int, default=12345)
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        {"check": check, "calibrate": calibrate, "report": report}[a.cmd](a)
    except DataError as e:
        print(f"오류: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
