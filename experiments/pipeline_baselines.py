"""공개된 분류 파이프라인을 같은 Gemini 모델로 재현해 내 파이프라인과 비교한다.

모델은 고정하고 파이프라인만 바꾼다. 비교군(arm):

  given    MLPerf Inference Qwen3-VL 기준 구현의 방식. 데이터셋이 주는 후보 목록
           (Shopify potential_product_categories, 정답이 항상 포함)과 이미지, 텍스트를
           한 번에 주고 하나를 고르게 한다. 프롬프트와 채점은 mlcommons/inference
           multimodal/qwen3-vl (commit a2d775d, Apache-2.0)에서 그대로 옮겼다.
           --cand-file을 주면 같은 프롬프트에 내 Top20을 넣는다.
  topdown  위에서 아래로 한 단계씩 자식 노드를 고르는 계층형 LLM 분류
           (Gholamian 2024의 hierarchical 설정, LLM-Traverse 계열).
           단계마다 '여기서 멈춤'을 고를 수 있다.
  infer    Infer-Retrieve (D'Oosterlinck 2024의 Infer·Retrieve 단계, ICXML 계열)의 후보만 만든다.
           LLM이 카테고리를 최대 5개 추측하고, 추측마다 임베딩 최대 유사도로 실제
           카테고리를 정렬한다. 최종 판정은 하지 않는다. 만든 후보는 export-cands로
           내보내 기존 C1-v2로 판정한다(판정기를 바꾸지 않기 위해).
           --cand-file(내 Top20)을 주면 '내 Top10 + 새 후보로 채운 20개'도 같이 만든다.
           두 목록 모두 정확히 --k개(기본 20)로 맞춘다.
  rerank   Vertex AI Ranking API(semantic ranker)로 --cand-file 후보를 재정렬해 1위를 쓴다.
           LLM 대신 교차 인코더 재정렬기를 쓰는 비교군.

infer에는 카테고리 임베딩이 필요하다. 한 번만 만든다:
  python pipeline_baselines.py embed-taxonomy --taxonomy paths.txt --project P \
      --embed-model <임베딩 모델 ID> --out leaves.npy

내 파이프라인(C1/C3)은 기존 코드로 돌리고, 결과를 {"idx", "pred"} JSONL로 저장하면
evaluate에서 같은 지표로 함께 채점된다.

인증은 Vertex ADC(gcloud auth application-default login)를 쓴다. 키를 받지 않는다.

  python pipeline_baselines.py run --arm given --indices eval_idx.txt \
      --project P --location global --model gemini-helium --out given.jsonl
  python pipeline_baselines.py run --arm topdown --taxonomy paths.txt --indices eval_idx.txt \
      --project P --location global --model gemini-helium --out topdown.jsonl
  python pipeline_baselines.py evaluate --indices eval_idx.txt \
      --pred given.jsonl topdown.jsonl mine_c3.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import defaultdict
from io import BytesIO
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

SEP = " > "
PAD = "<|__PRED_CATEGORY_PAD__|>"
DATASET = "Shopify/product-catalogue"


# ---------------------------------------------------------------- MLPerf 원문
class _Base(BaseModel):
    model_config = ConfigDict(use_attribute_docstrings=True, extra="forbid")


class ProductMetadata(_Base):
    """Json format for the expected responses from the VLM."""

    category: str
    """The complete category of the product, e.g.,
    "Clothing & Accessories > Clothing > Shirts > Polo Shirts".
    Each categorical level is separated by " > ".
    """

    brand: str
    """The brand of the product, e.g., "giorgio armani"."""

    is_secondhand: bool
    """True if the product is second-hand, False otherwise."""


SYSTEM_GIVEN = f"""Please analyze the product from the user prompt
and provide the following fields in a valid JSON object:
- category
- brand
- is_secondhand

You must choose only one, which is the most appropriate, correct, and specifc
category out of the list of possible product categories.

The description of the product sometimes contains various types of source code
(e.g., JavaScript, CSS, HTML, etc.), where useful product information is embedded
somewhere inside the source code. For this task, you should extract the useful
product information from the source code and leverage it, and discard the
programmatic parts of the source code.

Your response should only contain a valid JSON object and nothing more, e.g.,
you should not fence the JSON object inside a ```json code block.
The JSON object should match the followng JSON schema:
```json
{json.dumps(ProductMetadata.model_json_schema(), indent=2)}
```
"""


def product_block(title: str, description: str) -> str:
    return f"""The title of the product is the following:
```text
{title}
```

The description of the product is the following:
```text
{description}
```
"""


def given_text(title: str, description: str, candidates: list[str]) -> str:
    return product_block(title, description) + f"""
The following are the possible product categories:
```json
{candidates}
```
"""


def parse_given(text: str) -> str | None:
    try:
        return ProductMetadata.model_validate_json(text).category
    except ValidationError:
        return None


# ---------------------------------------------------------------- top-down
SYSTEM_TOPDOWN = """Please analyze the product from the user prompt and place it in a product taxonomy.
You are at one node of the taxonomy and must choose the next step.
Choose the child category that contains the actual sold product. If none of the
child categories fits better than the current category, choose "STOP".

The description of the product sometimes contains various types of source code
(e.g., JavaScript, CSS, HTML, etc.), where useful product information is embedded
somewhere inside the source code. For this task, you should extract the useful
product information from the source code and leverage it, and discard the
programmatic parts of the source code.

Your response should only contain a valid JSON object {"choice": "<one option copied exactly>"}
and nothing more."""


def topdown_text(title: str, description: str, current: str, options: list[str]) -> str:
    return product_block(title, description) + f"""
Current category: {current or "(root)"}

Options:
```json
{json.dumps(options, ensure_ascii=False)}
```
"""


def load_tree(path: str) -> dict[str, list[str]]:
    """경로 한 줄씩. 중간 노드가 빠져 있어도 접두사로 채운다."""
    children: dict[str, set[str]] = defaultdict(set)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split(SEP) if p.strip()]
        for d in range(len(parts)):
            children[SEP.join(parts[:d])].add(parts[d])
    return {k: sorted(v) for k, v in children.items()}


# ---------------------------------------------------------------- infer (Infer-Retrieve)
SYSTEM_INFER = """Please analyze the product from the user prompt.
Guess which product categories the actual sold product belongs to, from the most specific
to more general, written like taxonomy paths (levels separated by " > ").

The description of the product sometimes contains various types of source code
(e.g., JavaScript, CSS, HTML, etc.), where useful product information is embedded
somewhere inside the source code. For this task, you should extract the useful
product information from the source code and leverage it, and discard the
programmatic parts of the source code.

Your response should only contain a valid JSON object {"guesses": ["...", ...]} with at most
5 guesses and nothing more."""


def load_paths(path: str) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def topk_by_max_cos(qv, leaf_mat, k: int) -> list[int]:
    import numpy as np

    sims = (qv @ leaf_mat.T).max(axis=0)
    top = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
    return [int(i) for i in top[np.argsort(-sims[top])]]


# ---------------------------------------------------------------- 채점 (MLPerf evaluation.py)
def hier_components(pred: str, true: str) -> tuple[int, int, int]:
    p = [c.strip() for c in pred.split(SEP)]
    t = [c.strip() for c in true.split(SEP)]
    k = 0
    for a, b in zip(p, t):
        if a != b:
            break
        k += 1
    return k, len(p), len(t)


def hier_f1(pairs: list[tuple[str, str]]) -> float:
    i = pl = tl = 0
    for pred, true in pairs:
        a, b, c = hier_components(pred, true)
        i, pl, tl = i + a, pl + b, tl + c
    hp = i / pl if pl else 0.0
    hr = i / tl if tl else 0.0
    return 0.0 if hp + hr == 0 else 2 * hp * hr / (hp + hr)


# ---------------------------------------------------------------- Gemini 호출
class Gemini:
    def __init__(self, args):
        from google import genai
        from google.genai import types

        self.types = types
        self.client = genai.Client(vertexai=True, project=args.project, location=args.location)
        self.args = args
        self.sem = asyncio.Semaphore(args.concurrency)

    def image_part(self, img):
        buf = BytesIO()
        fmt = (img.format or "JPEG").upper()
        img.save(buf, format=fmt)
        mime = "image/jpeg" if fmt in ("JPEG", "JPG") else f"image/{fmt.lower()}"
        return self.types.Part.from_bytes(data=buf.getvalue(), mime_type=mime)

    async def call(self, system: str, text: str, image=None) -> tuple[str, dict]:
        t = self.types
        parts = [t.Part.from_text(text=text)]
        if image is not None:
            parts.append(self.image_part(image))
        cfg = dict(system_instruction=system, temperature=self.args.temperature,
                   max_output_tokens=self.args.max_tokens)
        if self.args.thinking:
            cfg["thinking_config"] = t.ThinkingConfig(thinking_level=self.args.thinking)
        last = None
        for attempt in range(self.args.retries):
            try:
                async with self.sem:
                    r = await self.client.aio.models.generate_content(
                        model=self.args.model,
                        contents=[t.Content(role="user", parts=parts)],
                        config=t.GenerateContentConfig(**cfg))
                u = r.usage_metadata
                usage = {"in": u.prompt_token_count or 0, "out": u.candidates_token_count or 0,
                         "think": u.thoughts_token_count or 0}
                return r.text or "", usage
            except Exception as e:  # 429, 5xx
                last = e
                await asyncio.sleep(min(60, 2 ** attempt + random.random()))
        raise last


    async def embed(self, texts: list[str], task: str):
        import numpy as np

        t = self.types
        for attempt in range(self.args.retries):
            try:
                async with self.sem:
                    r = await self.client.aio.models.embed_content(
                        model=self.args.embed_model, contents=texts,
                        config=t.EmbedContentConfig(task_type=task))
                m = np.array([e.values for e in r.embeddings], dtype=np.float32)
                return m / np.linalg.norm(m, axis=1, keepdims=True)
            except Exception as e:
                last = e
                await asyncio.sleep(min(60, 2 ** attempt + random.random()))
        raise last

    async def rank(self, query: str, paths: list[str]) -> list[tuple[int, float]]:
        from google.cloud import discoveryengine_v1 as de

        if not hasattr(self, "_ranker"):
            self._ranker = de.RankServiceAsyncClient()
        cfg = self._ranker.ranking_config_path(project=self.args.project, location="global",
                                               ranking_config="default_ranking_config")
        req = de.RankRequest(ranking_config=cfg, model=self.args.ranker_model, query=query,
                             records=[de.RankingRecord(id=str(j), title=p) for j, p in enumerate(paths)])
        for attempt in range(self.args.retries):
            try:
                async with self.sem:
                    r = await self._ranker.rank(request=req)
                return [(int(x.id), x.score) for x in r.records]
            except Exception as e:
                last = e
                await asyncio.sleep(min(60, 2 ** attempt + random.random()))
        raise last


def add_usage(total: dict, u: dict) -> None:
    for k, v in u.items():
        total[k] = total.get(k, 0) + v


async def run_given(g: Gemini, s: dict, cands: list[str], use_image: bool) -> dict:
    raw, u = await g.call(SYSTEM_GIVEN, given_text(s["product_title"], s["product_description"], cands),
                          s["product_image"] if use_image else None)
    return {"pred": parse_given(raw), "raw": raw, "usage": u, "calls": 1, "cands": cands,
            "n_cands": len(cands), "gold_in_cands": s["ground_truth_category"] in cands}


async def run_topdown(g: Gemini, s: dict, tree: dict, use_image: bool) -> dict:
    path: list[str] = []
    usage: dict = {}
    steps = []
    while True:
        cur = SEP.join(path)
        kids = tree.get(cur, [])
        if not kids:
            break
        options = kids + (["STOP"] if path else [])
        raw, u = await g.call(SYSTEM_TOPDOWN,
                              topdown_text(s["product_title"], s["product_description"], cur, options),
                              s["product_image"] if use_image else None)
        add_usage(usage, u)
        try:
            choice = json.loads(raw)["choice"]
        except (json.JSONDecodeError, KeyError, TypeError):
            choice = None
        steps.append(choice)
        if choice not in options or choice == "STOP":
            break
        path.append(choice)
    return {"pred": SEP.join(path) or None, "steps": steps, "usage": usage, "calls": len(steps)}


async def run_infer(g: Gemini, s: dict, labels: list[str], leaf_mat, k: int, use_image: bool,
                    mine: list[str] | None) -> dict:
    img = s["product_image"] if use_image else None
    raw, u = await g.call(SYSTEM_INFER, product_block(s["product_title"], s["product_description"]), img)
    try:
        guesses = [x for x in json.loads(raw)["guesses"] if isinstance(x, str) and x.strip()][:5]
    except (json.JSONDecodeError, KeyError, TypeError):
        guesses = []
    fallback = not guesses
    if fallback:  # 추측 실패: 상품 제목을 질의로 쓴다
        guesses = [s["product_title"]]
    qv = await g.embed(guesses, g.args.embed_task)
    ranked = [labels[j] for j in topk_by_max_cos(qv, leaf_mat, max(2 * k, 40))]
    new = ranked[:k]
    gold = s["ground_truth_category"]
    rec = {"guesses": guesses, "fallback": fallback, "cands_new": new,
           "gold_in_new": gold in new, "pred_generate": new[0], "pred": None,
           "usage": u, "calls": 1}
    if mine is not None:
        half = k // 2
        mix = list(mine[:half])
        for c in ranked:
            if len(mix) >= k:
                break
            if c not in mix:
                mix.append(c)
        rec.update(cands_mix=mix, gold_in_mix=gold in mix, gold_in_mine=gold in mine[:k])
    return rec


async def run_rerank(g: Gemini, s: dict, cands: list[str]) -> dict:
    query = (s["product_title"] + "\n" + (s["product_description"] or ""))[: g.args.query_chars]
    ranked = await g.rank(query, cands)
    return {"pred": cands[ranked[0][0]] if ranked else None, "scores": ranked[:5], "calls": 1,
            "publish_score": ranked[0][1] if ranked else None, "cands": cands,
            "gold_in_cands": s["ground_truth_category"] in cands}


async def embed_taxonomy(args) -> None:
    import numpy as np

    g = Gemini(args)
    paths = load_paths(args.taxonomy)
    mats = []
    for i in range(0, len(paths), args.batch):
        mats.append(await g.embed(paths[i:i + args.batch], args.embed_task))
        print(f"{min(i + args.batch, len(paths))}/{len(paths)}", flush=True)
    np.save(args.out, np.vstack(mats))


async def run(args) -> None:
    from datasets import load_dataset

    ds = load_dataset(DATASET, split=args.split, revision=args.revision)
    idx = [int(x) for x in Path(args.indices).read_text().split()] if args.indices else list(range(len(ds)))
    tree = load_tree(args.taxonomy) if args.arm == "topdown" else None
    labels = leaf_mat = None
    if args.arm == "infer":
        import numpy as np

        labels, leaf_mat = load_paths(args.taxonomy), np.load(args.leaf_emb)
        assert len(labels) == leaf_mat.shape[0], "taxonomy 줄 수와 임베딩 행 수가 다르다"
    cand_file = None
    if args.cand_file:
        cand_file = {}
        for line in Path(args.cand_file).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                cand_file[int(r["idx"])] = [c["path"] if isinstance(c, dict) else c for c in r["candidates"]]

    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if not r.get("error"):
                done.add(r["idx"])
    todo = [i for i in idx if i not in done]
    print(f"{len(done)} done, {len(todo)} to go")
    g = Gemini(args)
    lock = asyncio.Lock()
    arm = args.arm + ("-file" if cand_file and args.arm == "given" else "")
    if args.arm == "infer" and cand_file is None:
        print("note: --cand-file 없이 실행하면 혼합 목록(cands_mix)은 만들지 않는다")

    async def one(i: int) -> None:
        s = ds[i]
        cands = None  # 실패해도 보낸 후보는 기록한다 (포함률 분모 유지)
        try:
            if args.arm == "given":
                cands = cand_file.get(i) if cand_file else list(s["potential_product_categories"])
                rec = await run_given(g, s, cands, not args.no_image)
            elif args.arm == "topdown":
                rec = await run_topdown(g, s, tree, not args.no_image)
            elif args.arm == "infer":
                rec = await run_infer(g, s, labels, leaf_mat, args.k, not args.no_image,
                                      cand_file.get(i) if cand_file else None)
            else:
                cands = cand_file.get(i, [])
                rec = await run_rerank(g, s, cands)
            rec.update(idx=i, arm=arm, error=None)
        except Exception as e:
            rec = {"idx": i, "arm": arm, "cands": cands, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        async with lock:
            with out.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    await asyncio.gather(*(one(i) for i in todo))


def standardize(args) -> None:
    """이 스크립트의 출력을 report_table.py 형식으로 바꾼다. 매니페스트에서 gold·group을 가져온다."""
    man = {}
    for line in Path(args.manifest).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            man[int(r["idx"])] = r
    src = {"given": "helium", "given-file": "helium", "topdown": "helium", "rerank": "ranker", "infer": "nearest"}
    latest = {}  # 재시도로 같은 idx가 여러 줄이면 마지막 시도를 쓴다
    for line in Path(args.pred).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            latest[int(r["idx"])] = r
    n = 0
    with Path(args.out).open("w") as f:
        for i, r in sorted(latest.items()):
            if i not in man:
                continue
            arm = r.get("arm", "")
            cands = r.get("cands")
            pred = r.get("pred")
            if arm == "infer":
                cands = r.get(args.field)
                pred = r.get("pred_generate") if args.field == "cands_new" else None
            if r.get("error"):
                e = r["error"]
                status = "timeout" if any(x in e for x in ("Timeout", "Deadline", "timed out")) else "error"
                pred = None
            elif pred is not None:
                status = "ok"
            elif arm == "topdown" and r.get("steps") and r["steps"][-1] == "STOP":
                status = "abstain"
            elif arm == "infer":
                status = "abstain"
            else:
                status = "parse_error"
            f.write(json.dumps({"idx": i, "group": man[i]["group"], "gold": man[i]["gold"], "status": status,
                                "cands": cands, "pred": pred if status == "ok" else None,
                                "pred_source": src.get(arm) if status == "ok" else None,
                                "publish_score": r.get("publish_score") if status == "ok" else None},
                               ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} rows -> {args.out} (매니페스트 {len(man)}건; 누락은 report_table.py check에서 오류로 잡힌다)")


def export_cands(args) -> None:
    """infer 결과에서 C1-v2 입력용 {'idx','candidates'} JSONL을 만든다."""
    n = 0
    with Path(args.out).open("w") as f:
        for line in Path(args.pred).read_text().splitlines():
            r = json.loads(line)
            if r.get("error") or args.field not in r:
                continue
            f.write(json.dumps({"idx": r["idx"], "candidates": r[args.field]}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} rows -> {args.out}")


def evaluate(args) -> None:
    from datasets import load_dataset

    ds = load_dataset(DATASET, split=args.split, revision=args.revision)
    idx = [int(x) for x in Path(args.indices).read_text().split()] if args.indices else list(range(len(ds)))
    gold = {i: ds[i]["ground_truth_category"] for i in idx}
    for f in args.pred:
        recs = {}
        for line in Path(f).read_text().splitlines():
            r = json.loads(line)
            if not r.get("error"):
                recs[int(r["idx"])] = r
        pairs, exact, missing, nopred, usage, calls = [], 0, 0, 0, {}, 0
        for i in idx:
            r = recs.get(i)
            pred = r.get(args.field) if r else None
            missing += r is None
            nopred += r is not None and pred is None
            if r:
                add_usage(usage, r.get("usage", {}))
                calls += r.get("calls", 0)
            if pred is None:  # MLPerf: 정답 깊이만큼 불일치로 채움
                pred = SEP.join([PAD] * len(gold[i].split(SEP)))
            pairs.append((pred, gold[i]))
            exact += pred == gold[i]
        print(json.dumps({"file": f, "field": args.field, "n": len(idx), "missing": missing, "no_pred": nopred,
                          "leaf_acc": round(exact / len(idx), 4), "hier_f1": round(hier_f1(pairs), 4),
                          "calls": calls, "tokens": usage}, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "evaluate", "embed-taxonomy", "export-cands", "standardize"):
        p = sub.add_parser(name)
        p.add_argument("--split", default="test")
        p.add_argument("--revision", default=None, help="데이터셋 commit SHA 고정 권장")
        p.add_argument("--indices", help="평가할 split 행 번호 (공백 구분)")
    r = sub.choices["run"]
    r.add_argument("--arm", choices=["given", "topdown", "infer", "rerank"], required=True)
    r.add_argument("--cand-file", help="given/rerank: {'idx','candidates'} JSONL (내 Top20 등)")
    r.add_argument("--taxonomy", help="topdown/infer: 카테고리 경로 한 줄씩")
    r.add_argument("--leaf-emb", help="infer: embed-taxonomy로 만든 .npy (taxonomy와 같은 순서)")
    r.add_argument("--k", type=int, default=20, help="infer: 만들 후보 수 (새 목록과 혼합 목록 모두 정확히 k개)")
    r.add_argument("--ranker-model", default="semantic-ranker-default-004")
    r.add_argument("--query-chars", type=int, default=2000, help="rerank: 질의로 쓸 제목+설명 길이")
    r.add_argument("--project", required=True)
    r.add_argument("--location", default="global")
    r.add_argument("--model", default="gemini-helium")
    r.add_argument("--thinking", default="MINIMAL", help="MINIMAL/LOW/... 빈 문자열이면 미지정")
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--max-tokens", type=int, default=1024)
    r.add_argument("--concurrency", type=int, default=3)
    r.add_argument("--retries", type=int, default=6)
    r.add_argument("--no-image", action="store_true")
    r.add_argument("--out", required=True)
    for name in ("run", "embed-taxonomy"):
        sub.choices[name].add_argument("--embed-model", help="Gemini 임베딩 모델 ID")
        sub.choices[name].add_argument("--embed-task", default="SEMANTIC_SIMILARITY")
    et = sub.choices["embed-taxonomy"]
    et.add_argument("--taxonomy", required=True)
    et.add_argument("--project", required=True)
    et.add_argument("--location", default="global")
    et.add_argument("--concurrency", type=int, default=2)
    et.add_argument("--retries", type=int, default=6)
    et.add_argument("--batch", type=int, default=50)
    et.add_argument("--out", required=True)
    sub.choices["evaluate"].add_argument("--pred", nargs="+", required=True)
    sd = sub.choices["standardize"]
    sd.add_argument("--pred", required=True)
    sd.add_argument("--manifest", required=True)
    sd.add_argument("--field", choices=["cands_new", "cands_mix"], default="cands_new", help="infer 결과일 때만")
    sd.add_argument("--out", required=True)
    ex = sub.choices["export-cands"]
    ex.add_argument("--pred", required=True)
    ex.add_argument("--field", choices=["cands_new", "cands_mix"], required=True)
    ex.add_argument("--out", required=True)
    sub.choices["evaluate"].add_argument("--field", default="pred", help="infer의 pred_generate 등")
    args = ap.parse_args()
    if args.cmd == "embed-taxonomy":
        asyncio.run(embed_taxonomy(args))
    elif args.cmd == "export-cands":
        export_cands(args)
    elif args.cmd == "standardize":
        standardize(args)
    elif args.cmd == "run":
        if args.arm in ("topdown", "infer") and not args.taxonomy:
            ap.error(f"--arm {args.arm} needs --taxonomy")
        if args.arm == "infer" and not (args.leaf_emb and args.embed_model):
            ap.error("--arm infer needs --leaf-emb and --embed-model")
        if args.arm == "rerank" and not args.cand_file:
            ap.error("--arm rerank needs --cand-file")
        asyncio.run(run(args))
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
