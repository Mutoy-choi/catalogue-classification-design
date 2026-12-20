# 실험 지시서 v3 (압축본)

## 무엇을 하는가

논문과 기업 사례의 **접근 방식**을 Google 모델(Helium, Gemini Embedding, Decision 2)로 같은 조건에서 구현해 비교군을 만든다. 그리고 내 파이프라인과 **같은 미사용 평가셋 F**에서 맞붙인다. 원본 모델을 그대로 복제하는 것이 아니다.

보고서의 주장은 하나다. 오답을 **후보를 못 찾은 문제**와 **찾고도 틀린 문제**로 나눴고, 각 변경이 어느 쪽을 고쳤는지 같은 표본에서 확인했다.

```
말단 정확도 = 후보 포함률 × 조건부 판정 정확도(정답이 후보 안에 있을 때)
```

## 논문 → 비교군 대응

| 단계 | 비교군 | 출처 | 원본이 한 것 | 우리 구현에서 바꾸는 것 (하나만) |
|---|---|---|---|---|
| 핵심 | **C1-v2** | 내 방식 | — | 기준. Top20 + 유사 학습 상품 5개 + Helium |
| 핵심 | **C3-v2** | 내 방식 | — | 1차 판정 추가: Decision 2가 먼저, 점수 < t_route면 Helium |
| 핵심 | **Top1** | 일반 기준선 | 검색 1위를 그대로 답으로 | 판정 없음 (Top20 파일에서 바로 계산, 비용 0) |
| 핵심 | **E3** | Cheng 2024 (Amazon Dual-Expert) | 미세조정 인코더 Top10 → LLM이 선택 | C1-v2에서 유사 예시 블록만 삭제 |
| 핵심 | **E4-N** | D'Oosterlinck 2024 (Infer–Retrieve–Rank), Zhu & Zamani 2024 (ICXML) | LLM이 라벨을 추측하고, 추측으로 실제 라벨을 검색한 뒤 고름 | 검색 질의만: 상품 텍스트 → Helium의 카테고리 추측. 20개, 판정은 C1-v2 |
| 핵심 | **E4-X** | 같음 | 같음 | 내 Top10 + 추측 질의로 채운 10개 = 20개, 판정은 C1-v2 |
| 보조 | E1 | MLPerf Inference v6.0 (Shopify) | Qwen3-VL이 정답이 든 후보 8~9개에서 고름, 계층 F1 0.7903 | 후보를 데이터셋 제공 목록으로. "MLPerf 방식 참고, Helium" |
| 보조 | E6a | Mirakl 2026 | 소속 상품 평균 벡터로 Top20 → 작은 LLM이 고르거나 "없음" → 상위 모델은 새 카테고리 생성 | 카드 벡터 → 대표 벡터만. 판정은 C1-v2 |
| 보조 | E6b | (Mirakl 아님) | — | Helium이 보류한 상품만 Neon으로 재판정 |
| 보조 | E5 | 일반 실무 기준선 | 검색 후 교차 인코더 재정렬 | C3-v2의 1차 판정기만 Vertex Ranking API로 |
| 보조 | E2 | Gholamian 2024 hierarchical | 2단계 카테고리를 먼저 고르고 말단을 고름 | 검색 대신 트리를 위에서부터 내려감 |
| 별도 | E7 | DoorDash 2026, JD 2026 | LLM 라벨로 작은 판정기를 학습해 1차를 맡김 (쌍 판정, 속성 값 판정) | `protocol_student_router.md`. 핵심 표가 나온 뒤에 한다 |

## 실행 순서 (이 순서를 바꾸지 않는다)

0. **채점기 검사.** `python -m unittest tests.test_report_table`이 통과해야 한다.
1. **표본.**
   - 공식 test에서 아래를 빼고 남는 수를 먼저 센다.
     - 과거 채점 2,008건 전체
     - 분석·튜닝 중 열어 본 상품
     - 그 group
     - 제목 TF-IDF 코사인 0.90 이상 근접 중복
   - 남은 풀을 group 단위로 나눈다: P 50(점검) / K 1,000(보정) / F 나머지(목표 2,000).
   - P·K·F 매니페스트 `{"idx","group","gold"}`와 sha256을 커밋한다. F가 2,000에 못 미치면 실제 크기를 적고 진행한다.
2. **프롬프트 고정.** C1-v2, Decision v2, E3(= C1-v2에서 예시 블록만 삭제, diff 첨부), 추측 질의 프롬프트를 `experiments/prompts/`에 커밋한다. 과거 C1·C3 수치는 "과거 결과, 프롬프트 원문 없음"으로 따로 적는다.
3. **P (50건).** 모든 비교군의 파싱, 상태 기록, 토큰 수를 점검한다. 결과는 보고하지 않는다. 단가를 실측으로 고친다.
4. **K (1,000건). 여기서 정하는 것은 두 가지뿐이다.**
   - **t_publish:** C3-v2를 돌리고 `report_table.py calibrate --publish-source decision`. Decision이 직접 답한 행만 대상이다.
   - **E4 실행 범위:** 기본은 N과 X를 **둘 다 F에서 돌리는 것으로 지금 고정**한다(추가 비용 약 $3.4). 예산을 줄여야 하면 K에서 포함률이 더 높은 하나만 고르고, 둘 다 M(내 Top20)의 K 포함률 이하면 E4는 F에서 돌리지 않는다. 어느 쪽인지 커밋해 둔다.
5. **F (한 번만).** Top1, C1-v2, C3-v2, E3, E4-N, E4-X를 돌린다. 비교군마다 F의 모든 idx에 결과 한 줄씩 쓴다.
6. **채점.** `report_table.py check` → `report --ref C1v2`. C3-v2에는 K 기준 파일을 붙인다. **핵심 표는 여기서 확정한다.**
7. **보조.** E1 → E6a → E6b → E5 → E2를 같은 F에서 돌린다. 보조 결과는 핵심 표의 결론을 바꾸지 않는다. E7은 그다음이다.

## 결과 파일 규칙 (`report_table.py`가 강제한다)

```
{"idx","group","gold","status","cands","pred","pred_source","publish_score"}
```

- **status:** `ok | abstain | parse_error | timeout | truncated | error` 중 하나. ok가 아닌 행도 분모에 남고 오답으로 센다.
- **누락, 중복, 매니페스트와 다른 gold·group은 오류로 멈춘다.** 재시도한 경우 마지막 시도 하나만 남긴다(`pipeline_baselines.py standardize`가 처리한다).
- **cands:** 실제로 보낸 후보. 호출이 실패해도 기록한다. 후보가 없는 방식(E2)은 null이고, 포함률은 "해당 없음"이다.
- **pred_source와 publish_score:** 답을 낸 단계와 **그 단계 모델의 점수**만 적는다. Decision이 t_route 미만이라 Helium이 답했으면 `pred_source=helium`, `publish_score=null`이다. Helium 답에 Decision 점수를 붙이지 않는다.
- **후보 밖 예측:** 맞았든 틀렸든 건수를 보고하고 경고한다. 1건이라도 있으면 그 비교군의 분해식은 성립하지 않는다.

## 지표와 통계

- **모든 비교군:** 후보 포함률, 조건부 판정 정확도, 말단 정확도, 상태별 건수.
- **계층 F1:** MLPerf `evaluation.py`와 같은 식이다. 답이 없는 행은 MLPerf의 파싱 실패 처리처럼 정답 깊이만큼 불일치로 채운다. 이 처리는 빈 경로로 두는 방식보다 낮게 나온다. 그래서 이름은 "MLPerf 계산식 계층 F1(보류=실패 처리)"이고, "MLPerf 점수"라고 부르지 않는다.
- **C1-v2 대비:** 정확도 차이의 group 부트스트랩 95% 구간(2,000회), McNemar 정확 검정, 교정·회귀를 원인별로 나눈 건수(후보 / 판정).
- **공개 확정 (점수가 있는 비교군만):** K에서 정한 기준을 F에 그대로 적용해 확정률, 정밀도, Wilson 95% 구간을 낸다. 점수가 없는 비교군은 "해당 없음"이다. K에서 기준이 없으면 실패로 보고한다.
- **하한 기준 두 가지:** Wilson 하한 86% 이상은 파일럿 통과 기준이다. "정밀도 90%를 검증했다"는 하한이 90% 이상일 때만 쓴다.

## 해석 문장 (미리 고정. 결과를 보고 새로 만들지 않는다)

| 비교 | 결과 | 쓸 문장 |
|---|---|---|
| E3 vs C1-v2 | 구간이 0을 넘음 | "유사 예시가 찾고도 틀리는 문제를 줄였다 (+x%p, 판정 교정 a / 회귀 b)." |
| E3 vs C1-v2 | 구간이 0을 포함 | "새 표본에서 유사 예시의 효과를 확인하지 못했다. 과거 +3.53%p는 탐색 결과로 둔다." |
| E4-N/X vs C1-v2 | 후보 교정 > 판정 회귀, 구간이 0을 넘음 | "질의만 바꿔 후보 문제를 줄였고, 판정 손실보다 이득이 컸다." |
| E4-N/X vs C1-v2 | 후보 교정이 판정 회귀로 상쇄 | "후보는 찾았지만 새 오답 후보가 판정을 흔들었다. 다음 과제는 후보 정리다." |
| E4-N/X vs C1-v2 | 포함률 차이 없음 | "LLM 추측 질의는 후보 문제를 줄이지 못했다." |
| C3-v2 vs C1-v2 | 정확도 구간이 0을 포함하고 Helium 호출이 줄어듦 | "1차 판정으로 품질을 유지하며 LLM 호출을 y% 줄였다." |
| C3-v2 공개 | F 정밀도 점추정 < 90% | "K에서 정한 공개 기준이 새 상품에서 유지되지 않았다." |

## 비용

단가는 과거 실행에서 나온 값이다(Helium 약 $0.0017/회, Decision 약 $0.000085/회, Ranking API $1/1,000쿼리 정가). C3-v2는 절반이 Helium으로 넘어간다고 가정했다. P에서 실측으로 고친다.

| 단계 | 준비 비용 | 이번 실행 비용 | 운영 예상 (500만 건) |
|---|---|---|---|
| K | — | C3-v2 약 $0.9 + E4 추측 약 $1.7 | — |
| F: C1-v2 / E3 | — | 각 약 $3.4 | Helium 500만 회, 약 $8,500 |
| F: C3-v2 | — | 약 $1.9 | Decision 약 $425 + 넘김 비율 × 500만 회의 Helium |
| F: E4-N, E4-X | 카테고리 임베딩 1회 | 추측 약 $3.4 + 판정 각 약 $3.4 | C1 + 추측 500만 회 |
| **핵심 합계** | | **약 $21.5** (P 점검 약 $0.3 별도) | |
| 보조 E5 | — | Ranking 약 $2 + 넘긴 상품의 Helium | Ranking 약 $5,000 + 넘김 비율 × 500만 회의 Helium |
| 보조 E2 | — | 약 $15 (상품당 약 4.5회) | Helium 약 2,250만 회 |

## 쓰지 않을 문장

- "C1·C3를 재현했다" → "C1-v2·C3-v2를 새로 정의해 새 표본에서 돌렸다"
- "검색 손실 = E1 − (내 결과)" → 검색 손실은 포함률 분해로만 말한다
- "MLPerf 0.79 대비 x%p" → 모델과 지표가 달라 차이를 내지 않는다
- "텍스트만으로 충분하다" → 같은 F에서 짝지은 이미지 실험 없이는 쓰지 않는다
- "Mirakl·DoorDash·JD를 재현했다" → "그 접근의 한 요소를 같은 조건에서 적용했다"
- "정밀도 90%를 검증했다" → Wilson 하한이 90% 이상일 때만

## 도구

| 파일 | 하는 일 |
|---|---|
| `pipeline_baselines.py` | 보조 비교군 실행: `given`(E1), `topdown`(E2), `infer`(E4 후보), `rerank`(E5). `export-cands`로 C1-v2 입력용 후보 내보내기, `standardize`로 채점 형식 변환 |
| `report_table.py` | `check`, `calibrate`(K), `report`(F) |
| `tests/test_report_table.py` | 누락·중복·불일치 오류, 실패 행 분모 유지, 후보 밖 예측, 공개 점수 출처를 검사 |
| `protocol_student_router.md` | E7 |

## 참고

- MLCommons, MLPerf Inference v6.0 Qwen3-VL. https://mlcommons.org/2026/02/vlm-inference-shopify/
- Cheng 등 2024, Dual-Expert. https://doi.org/10.18653/v1/2024.customnlp4u-1.22
- D'Oosterlinck 등 2024, Infer–Retrieve–Rank. https://doi.org/10.48550/arXiv.2401.12178
- Zhu & Zamani 2024, ICXML. https://doi.org/10.18653/v1/2024.findings-naacl.134
- Gholamian 등 2024. https://doi.org/10.18653/v1/2024.customnlp4u-1.3
- Mirakl Tech 2026. https://mirakl.tech/let-products-build-their-own-taxonomy-4d1bdee450a7
- JD 2026, Oxygen AIIC. https://doi.org/10.48550/arXiv.2606.28070
- DoorDash 2026, Retrieve, Match, Escalate. https://doi.org/10.48550/arXiv.2608.25037
- Google Cloud, Vertex AI Search 가격(Ranking). https://cloud.google.com/generative-ai-app-builder/pricing
