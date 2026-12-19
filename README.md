**Product Engineer Intern (AI/Data) 직무과제 · 최준혁**

# 500만 상품·1만 카테고리 분류 파이프라인 설계

500만 개 상품을 약 1만 개 리프 카테고리 중 하나로 분류하는 파이프라인 설계 문서입니다. **1만 개 리프 전체에서 후보를 넓게 찾고(임베딩 Top-K) → 저비용 판정 모델이 확신하는 상품만 확정하고 → 불확실한 상품만 LLM·멀티모달과 사람이 다시 보고 → 기준에 못 미치면 노출하지 않는** 계단식 구조입니다. 1회 전수 처리 계획액은 약 8,540만 원입니다(예산 1억 원).

코드 구현은 과제 요구사항이 아니지만, 설계의 핵심 가정은 공개 Shopify 상품 2,008건으로 직접 측정했습니다. 아래 표는 **각 단계가 실제로 어디까지 검증됐는지**를 구분합니다.

### 한눈에 보기: 단계별 검증 상태

| 단계 | 역할 | 상태 | 근거 |
|---|---|---|---|
| ② 후보 검색 | Gemini Embedding 2로 1만 개 리프 전체에서 Top-K 추출 | **[실측]** 정답 포함 Top20 85.21% · Top55 90.04% | [실험 1](#exp1) |
| ③ 1차 판정 | Gemini Decision 2가 후보별 확률을 내고, 확신이 높은 상품만 확정 | **[모의]** 200건에서 Helium과 같은 정확도로 판정 비용 −51.6%. 2,008건 전수 검증 진행 중 | [실험 4](#exp4) |
| ④ 재판정 | 불확실한 상품만 LLM(Gemini Helium)이 상세·이미지 근거로 판정 | **[실측]** 2,008건 전량 판정 시 53.98% (검색 1위 대비 +6.92%p) | [실험 3](#evidence) |
| 결합기 | LightGBM이 판정 확률·검색·정확 일치 신호를 결합하고 보정 | **[파일럿]** 검색 순위에서 파생한 13개 특징만으로는 검색 1위와 동일(47.06%). 판정 확률을 넣어 재평가 예정 | [결합기](#combiner) |
| ① 입력 정리 · ⑤ 검수 · 500만 건 운영 | 필드 추출, 사람 검수, 대기열·멱등 처리 | **[설계]** 처리 시간·검수 시간·예산은 가정 | [예산](#cost) |

**어디서 틀리는가** (2,008건, 후보 20개를 Helium이 전량 판정)

| 정답 | 후보 안에서 다른 후보 선택 | 정답이 후보에 있는데 보류 | 후보 20개에 정답 없음 |
|---:|---:|---:|---:|
| 53.98% | 24.15% | 7.07% | 14.79% |

놓친 46%p 가운데 판정 단계 몫(31.2%p)이 검색 단계 몫(14.8%p)보다 큽니다. 그래서 로드맵은 판정 고도화를 먼저, 검색 고도화를 다음에 둡니다. 효과가 없었던 시도(정의 카드, 추론 예산 상향, 후보 순서 다수결)도 [실험 4](#exp4)에 남겼습니다.

> **표기 규칙** · **[실측]** 공개 데이터로 측정(근거 파일 병기) · **[모의]** 기존 응답을 조합해 계산한 값(실제 라우팅 실행 아님) · **[파일럿]** 제한된 조건의 소규모 학습·평가 · **[설계]** 구현·측정하지 않은 계획 · **[목표]** 파일럿에서 검증할 설계 목표치 · **[가정]** 외부 공표 자료를 근거로 정한 입력값 · **[추정]** 실측값에서 계산한 값 · `[n]` 참고 문헌 번호

**목차** · [개요 및 전제](#overview) · [1-1. 모델 아키텍처 설계](#architecture) · [설계를 뒷받침한 실험](#evidence-top) · [예산·비용 배분](#cost) · [1-2. 고도화 로드맵](#roadmap) · [AI 활용 내역](#ai) · [부록: 실행 방법](#run) · [참고 문헌](#references)

<a id="overview"></a>

## 개요 및 전제

### 과제 조건

| 항목 | 내용 |
|---|---|
| 규모 | 상품 약 500만 건, 리프 카테고리 약 10,000개 |
| 입력 | 상품명(텍스트), 대표 이미지, 상세페이지(텍스트·이미지) |
| 예산 | 1회성 전수 처리 약 1억 원 (유지보수·추가 고도화 제외) |
| 산출물 | 상품별 리프 카테고리 ID 1개, 또는 사유가 기록된 미확정 상태 |

### 핵심 수치

| 항목 | 값 | 구분·근거 |
|---|---|---|
| 후보 20개 / 55개 안에 정답이 들어온 비율 | 85.21% / 90.04% | [실측] Shopify 공개 상품 2,008건 · [`results.json`](experiments/results.json) |
| 검색 1위가 정답인 비율 | 47.06% | [실측] 같은 표본 |
| LLM 재판정 후 최종 정확도 | 53.98% (검색 1위 대비 +6.92%p) | [실측] [`helium_e2e_results.json`](experiments/helium_e2e_results.json) |
| 1회 전수 처리 비용 | 약 8,540만 원 (상품당 약 17.1원) | [가정·추정] 아래 예산 배분 계획 |
| 전수 처리 목표 시간 | 48시간 | [목표] 5만 건 부하 시험으로 검증 |

### 문제를 어렵게 만드는 요인

| 요인 | 내용 | 설계에서의 대응 |
|---|---|---|
| **클래스가 많고 분포가 치우쳐 있음** | 1만 개 카테고리 대부분은 상품 수가 적습니다. 라벨 공간이 큰 분류 문제에서는 후보를 먼저 줄이고 그 안에서 순위를 매기는 방식이 효율과 정확도 모두에 유리합니다 [[1]](#ref-1). | 넓게 찾고(후보 20~55개) 그 안에서 고르는 2단 구조 |
| **판매 대상이 헷갈림** | "공기청정기 호환 필터 2매, 본체 미포함"은 사진에 공기청정기가 나와도 **필터**입니다. 이를 틀리면 가격 비교에 다른 종류의 상품이 섞입니다. | 판매 구성 문구('호환'·'미포함'·수량)를 판정의 핵심 특징으로 사용 |
| **학습용 정답 라벨이 없음** | 크롤링 데이터에는 정답이 없습니다. LLM은 크라우드 작업자보다 높은 정확도로 텍스트를 주석할 수 있고 [[2]](#ref-2), LLM 라벨로 모델을 학습하면 사람 라벨 대비 비용을 50~96% 줄일 수 있다는 결과가 있습니다 [[3]](#ref-3). | 상용 LLM 판정으로 초기 라벨을 만들고, 사람은 라벨 감사와 평가에 집중 |
| **상품당 예산이 20원** | 1억 원 ÷ 500만 건 = 20원. 모든 상품을 LLM이나 사람이 보기에는 비용과 시간이 모두 부족합니다. | 단계마다 처리 대상을 줄이는 계단식(cascade) 구조 [[4]](#ref-4)[[5]](#ref-5) |

### 설계 원칙

1. **넓게 찾고, 근거로 고릅니다.** 검색 단계에서 놓친 정답은 뒤에서 되찾을 수 없으므로 후보는 넉넉히 뽑고, 판정은 상품의 판매 근거로 합니다. 후보 추천과 최종 판정을 나누는 구조는 Amazon의 상품 분류 연구에서도 쓰였습니다 [[6]](#ref-6).
2. **저비용 모델은 전부에, 고비용 모델은 일부에 씁니다.** 계단식 분류기는 앞 단계에서 쉬운 사례를 저렴하게 처리하고, 어려운 사례에 연산을 집중합니다 [[4]](#ref-4).
3. **확신이 낮은 결과는 공개하지 않습니다.** 신뢰도가 낮은 예측은 보류하고 나머지의 정확도를 보장하는 선택적 분류(selective classification) 원리를 따릅니다 [[7]](#ref-7).

<a id="architecture"></a>

## 1-1. 모델 아키텍처 설계

### 전체 흐름

```mermaid
flowchart TD
  A["수집 데이터<br/>상품명 · 대표 이미지 · 상세 텍스트/이미지"] --> B["① 입력 정리<br/>사이트별 원문 → 공통 상품 필드"]
  B --> C["② 후보 검색<br/>1만 개 카테고리 중 상위 20개"]
  K["카테고리 카드<br/>전체 경로 · 정의 · 동의어 · 포함/제외 기준"] --> C
  C --> D["③ 1차 판정<br/>Decision 2가 후보별 확률 산출"]
  J["결합기 · 라벨 축적 후<br/>LightGBM: 판정 확률 · 검색 · 정확 일치"] -.-> D
  D -->|신뢰도 높음| F["리프 카테고리 확정"]
  D -->|맞는 후보 없음| R["판매 구성 문구를 더해<br/>전체 카테고리 재검색"]
  D -->|신뢰도 낮음 · 경계 모호| L["④ LLM·멀티모달 재판정<br/>상세 · 이미지 근거 확인"]
  R --> L
  L -->|근거 확인| F
  L -->|판정 불가| H["⑤ 사람 검수<br/>전체 트리에서 직접 선택"]
  H -->|확정| F
  H -->|분류표에 맞는 카테고리 없음| P["미확정 보류<br/>분류표 개선 대상"]
  F --> G["검증을 통과한 결과만<br/>검색 · 가격 비교에 노출"]
```

### 단계별 담당

| 단계 | 담당 | 처리 대상 | 출력 |
|---|---|---|---|
| ② 후보 검색 | Gemini Embedding 2 [[8]](#ref-8) | 500만 건 전체 | 후보 20개와 유사도 |
| ③ 1차 판정 | Gemini Decision 2 (Decisions API) [[47]](#ref-47) | 500만 건 전체 | 후보별 확률, 확정 또는 다음 단계로 전달 |
| 결합기 | LightGBM LGBMRanker [[9]](#ref-9)[[10]](#ref-10) | 라벨 축적 후 500만 건 전체 | 판정 확률과 다른 신호를 결합·보정한 점수 |
| ④ 재판정 | 상용 LLM·VLM | 약 40% (약 200만 건) [모의 비율, 200건 탐색값] | 후보 ID 1개, `근거 부족`, `맞는 후보 없음` 중 하나 |
| ⑤ 검수 | 사람 검수자 | 약 1% (약 5만 건) [목표] | 전체 트리에서 고른 카테고리 또는 보류 |

단계별 비율은 예산 설계에 쓴 가정이며, 파일럿에서 측정한 신뢰도 분포에 맞춰 자동 확정 기준을 조정합니다.

용어:
- **임베딩:** 텍스트나 이미지를 의미가 비슷할수록 가까운 숫자 벡터로 바꾼 표현입니다.
- **Decision 모델:** 문장을 생성하지 않고, 정해진 선택지마다 확률만 돌려주는 판정 모델입니다. 출력 토큰 과금이 없어 상품당 비용이 낮습니다.
- **LightGBM:** 결정 트리를 여러 개 이어 붙여 학습하는 경량 모델입니다.
- **VLM·멀티모달:** 텍스트와 이미지를 함께 이해하는 모델입니다.
- **HITL(Human-in-the-loop):** 사람이 판단 과정의 일부를 맡는 운영 방식입니다.
- **라우팅:** 신뢰도에 따라 상품을 다음 처리 단계로 나눠 보내는 규칙입니다.

### 입력 데이터 활용 전략

| 입력 | 쓰는 단계 | 활용 방법 |
|---|---|---|
| **상품명** | ②·③ | 텍스트 임베딩의 주 입력입니다. 모델번호·수량·구성 문구를 추출해 판정 입력과 결합기 특징으로 씁니다. |
| **상세 텍스트** | ①·③·④ | 옵션·구성·스펙을 추출합니다. 상품명에 없는 근거('본체 미포함' 등)가 나오면 재검색합니다. |
| **대표 이미지** | ②·④ | 오픈소스 이미지-텍스트 임베딩(SigLIP 계열) [[11]](#ref-11)으로 후보를 보강합니다. 텍스트 점수와는 판정 단계에서 결합합니다(late fusion) [[12]](#ref-12). Decision 2는 이미지를 직접 입력받으므로, 같은 후보에서 텍스트만 쓴 경우와 대표 이미지를 더한 경우를 비교하고 있습니다. |
| **상세 이미지** | ④ | 오픈소스 OCR(이미지 속 글자 인식, PP-OCR) [[13]](#ref-13)로 스펙표·구성표를 읽습니다. 국내 상세페이지는 정보가 이미지에만 있는 경우가 많아, 텍스트가 부족하거나 충돌하는 상품에 선별 적용합니다. |

판매 구성 문구와 이미지가 충돌하면 문구를 우선합니다. 사진 속 본체와 실제 판매 대상(필터)이 다를 수 있기 때문입니다.

### ① 입력 정리

- 사이트별 **추출기**와 **공통 필드 변환**을 분리합니다. 특정 사이트의 필드가 누락되면 해당 추출기만 수정합니다.
- 광고·반복 문구는 제거하고, **모델번호 · 하이픈 · 용량/단위 · 세트 수량 · '호환' · '미포함'** 은 남깁니다. 한국어 상품명에서 모델 코드를 보존하는 처리는 네이버 쇼핑의 카테고리 분류 사례에서도 핵심이었습니다 [[14]](#ref-14).
- 옵션 표는 선택 옵션의 구성과 함께 묶습니다.
- 텍스트와 이미지가 서로 다른 정보를 주면 `충돌`, 값을 찾지 못하면 `확인 못 함` 상태를 원문 위치와 함께 기록합니다. 이 상태값은 라우팅에 쓰입니다.
- 원래 쇼핑몰의 카테고리 경로가 수집돼 있으면 보조 특징으로 씁니다. 쇼핑몰마다 분류 기준이 달라 자동 대응에 오류가 생길 수 있으므로 [[15]](#ref-15), 정답 라벨로는 쓰지 않습니다.

### ② 후보 검색

- 카테고리마다 **카드**(전체 경로 · 정의 · 동의어 · 포함/제외 기준)를 만들고, 버전을 붙여 미리 임베딩합니다. 상품과 카테고리를 각각 따로 인코딩하는 이중 인코더(bi-encoder) 방식이라 카테고리 벡터를 한 번 계산해 재사용합니다 [[16]](#ref-16)[[17]](#ref-17). 카드 초안은 분류표와 예시 상품으로 LLM이 작성하고, 자주 혼동되는 카테고리 쌍의 기준은 사람이 검수합니다.
- 카드가 1만 개라 근사 검색(ANN) 없이 GPU 행렬곱으로 전체 유사도를 계산해 상위 20개를 고릅니다 [[18]](#ref-18).
- 모델번호처럼 정확히 일치해야 하는 단서는 키워드 검색(BM25, 단어 일치 기반 검색 점수) [[19]](#ref-19)으로 확인하고, 결합기 특징으로 넣습니다.
- 임베딩 모델은 공개 데이터 비교에서 가장 높았던 **Gemini Embedding 2** [[8]](#ref-8)를 씁니다([실험 1](#exp1)). 로컬 대안으로 Qwen3-Embedding [[20]](#ref-20)과 Multilingual E5 [[21]](#ref-21)를 두고, 라벨이 쌓이면 파인튜닝한 로컬 모델로 교체합니다.

### ③ 1차 판정: Decision 2 확신도 게이트

- 상품 텍스트(필요하면 대표 이미지)와 후보 K개의 카테고리 경로를 Gemini Decision 2에 한 번 보내면 후보마다 확률이 나옵니다 [[47]](#ref-47)[[48]](#ref-48). 문장을 생성하지 않아 출력 토큰 과금이 없고, 한 질문에 선택지를 최대 255개까지 줄 수 있어 후보를 40·55개로 늘려도 같은 구조로 판정합니다.
- 최고 확률이 기준값 이상이면 확정하고, 아니면 ④ 재판정으로 보냅니다. 보류를 모델의 선택이 아니라 **기준값**으로 정하므로 자동 확정률과 정확도를 위험–커버리지 곡선 위에서 조절할 수 있습니다 [[7]](#ref-7).
- 같은 호출에 "판매품이 부속품·호환품인가", "서로 다른 품목의 번들인가", "후보 안에 정답이 있는가" 같은 보조 질문을 붙입니다. 공유 입력은 요청당 한 번만 과금되며, 마지막 질문은 검색 누락을 잡아 전체 재검색을 시작하는 신호로 씁니다.
- **200건 탐색 [모의]:** Decision 2 단독은 54.0%로 Helium(58.5%)보다 낮았습니다. 그러나 확률 0.65 이상만 확정하고 나머지를 Helium으로 보내면 정확도는 같고 판정 비용은 51.6% 줄었습니다. 기준값을 같은 표본에서 정했으므로, 2,008건 전수 검증에서는 보정용과 평가용 표본을 나눠 다시 정합니다.
- **비용과 처리량:** 200건 실측 입력이 상품당 약 850토큰이라 500만 건 전수가 약 $430입니다 [추정, $0.10/백만 토큰]. 배치 API가 없어 처리량은 프로젝트 쿼터에 달려 있으므로 파일럿에서 확인합니다 [설계].

<a id="combiner"></a>

### 결합기: LightGBM (파일럿 단계, 운영 모델 아님)

처음 설계에서는 LightGBM이 500만 건 전체를 1차 판정했습니다. 판정 모델의 단가가 충분히 낮아지면서, LightGBM의 역할을 **여러 신호를 결합하고 확률을 보정하는 결합기**로 바꿨습니다. 상품 하나와 후보 K개를 한 그룹으로 묶어 후보별 점수를 다시 매기는 그룹 단위 순위 학습(LambdaMART [[22]](#ref-22))이며, LightGBM은 이를 대규모 데이터에서 빠르게 학습하는 구현입니다 [[9]](#ref-9).

| 특징 그룹 | 예시 |
|---|---|
| 판정 신호 | Decision 2 후보별 확률, 보조 질문 확률, LLM 판정과의 일치 여부 |
| 검색 신호 | 임베딩 유사도, 순위, 1·2위 점수 차, 이미지 임베딩 유사도 |
| 정확 일치 | 모델번호 일치, 용량·수량·단위 일치, 키워드 검색 점수 |
| 판매 구성 | '호환'·'미포함'·'세트' 문구와 카드의 포함/제외 기준 일치 여부 |
| 계층 구조 | 후보 중 같은 상위 카테고리를 공유하는 비율, 상위 카테고리 단위 확률 합 |
| 입력 품질 | 필드 누락, `충돌`·`확인 못 함` 상태 |

- **파일럿 결과 [파일럿]:** 2,008건의 고정 Top20에서 수집 페이지 단위로 5겹 교차 평가했습니다. 검색 순위·경로 깊이·토큰/문자 유사도·같은 상위 카테고리 후보 수 등 13개 특징만 쓴 결과 945/2,008건(47.06%)으로 검색 1위와 같았습니다(10건 교정·10건 회귀). 임베딩 원점수·판정 확률·이미지는 넣지 않았습니다. **검색 순위에서 파생한 특징만으로는 검색 1위를 넘지 못한다**는 뜻이므로, 판정 확률을 특징으로 넣은 뒤 다시 평가합니다. [실험 부록 7-a](experiments/README.md)
- **도입 조건:** 같은 자동 확정률에서 Decision 2 단독보다 정답이 늘 때만 운영에 넣습니다 [[7]](#ref-7).
- 500만 건 × 후보 20개 = 1억 행이지만 숫자 특징만 쓰므로 CPU로 처리할 수 있습니다. 상품과 후보를 쌍마다 함께 인코딩하는 크로스인코더는 후보 수만큼 연산이 늘어 이 규모에서 비용이 큽니다 [[23]](#ref-23). 특징 중요도로 판정 이유를 설명할 수 있다는 점도 운영에 도움이 됩니다.

**학습 라벨 확보**

- 초기 라벨은 상용 LLM의 판정으로 만들고 [[2]](#ref-2)[[3]](#ref-3), 큰 모델의 판단을 작은 모델에 옮기는 지식 증류(knowledge distillation) 구조로 결합기를 학습합니다 [[24]](#ref-24). Walmart도 LLM 교사 모델을 운영용 소형 모델로 증류해 배포했습니다 [[25]](#ref-25).
- 표본은 무작위 · 드문 카테고리 · 혼동되는 카테고리 쌍을 섞어 뽑습니다. 모델이 불확실한 사례를 우선 라벨링하는 능동 학습(active learning) 원리입니다 [[26]](#ref-26).
- LLM의 답은 후보 ID나 정해진 보류 사유로 제한하고, 서버에서 ID와 근거를 다시 확인합니다. 후보 안에 정답이 없으면 라벨을 만들지 않고 재검색하거나 검수로 보냅니다.
- 사람은 LLM 라벨의 오류율을 감사합니다. 모델 예측 확률로 라벨 오류 후보를 골라내는 Confident Learning [[27]](#ref-27)으로 감사 대상을 좁힙니다.
- **학습용 · 자동 확정 기준 보정용 · 최종 평가용** 라벨은 서로 분리합니다. 같은 데이터로 기준을 정하고 평가하면 성능이 부풀려지기 때문입니다 [[28]](#ref-28). 자동 확정 기준은 캘리브레이션(모델 확률을 실제 정답 확률에 맞추는 보정)을 거친 확률로 정합니다 [[29]](#ref-29).

### ④ LLM·멀티모달 재판정

- 상세페이지에서 '본체 미포함'을 확인했는데 후보 20개에 '필터'가 없으면, 판매 구성 문구를 더해 **전체 카테고리에서 다시 검색**한 뒤 판정합니다.
- LLM·VLM에는 후보 카드 몇 개(경로 · 포함/제외 기준)와 근거 원문을 함께 보냅니다. 후보를 좁힌 뒤 LLM이 그 안에서 고르는 방식은 Amazon Dual-Expert 구조와 같습니다 [[6]](#ref-6). 출력은 후보 ID나 보류 사유로 제한해, 분류표에 없는 카테고리가 나오지 않게 합니다.
- 상용 LLM 호출은 비동기 배치 API로 보내, 전수 처리의 다른 단계와 병렬로 진행합니다.
- LLM 단독 결과로는 자동 확정하지 않습니다. 공개 데이터에서 LLM이 리프를 고른 상품의 정확도가 61.84%였기 때문에 [실측], 1차 판정(Decision 2)과 일치할 때 확정하고 엇갈리면 검수로 보냅니다. 200건에서는 두 모델이 같은 리프를 고른 143건(71.5%)의 참조 일치율이 74.1%였고, 검색 1위까지 셋이 모두 같아도 참조와 다른 사례가 21건 있었습니다 [모의]. 그래서 라벨 감사를 로드맵 0단계에 둡니다.

### ⑤ 검수·보류와 노출

- 검수자는 제시된 후보 밖에서도 **전체 카테고리 트리**를 검색해 고를 수 있습니다. Shopify도 검수자가 모델 후보를 거절하고 전체 분류표에서 고르는 방식으로 운영합니다 [[30]](#ref-30).
- 확정 시에는 현재 분류표에서 유효한 리프 ID 하나만 붙입니다.
- 모델 식별자 · 옵션 · 판매 구성이 모두 일치하는 **동일 상품**은 판정을 공유합니다. 묶음에서 일부만 사람이 확인하고 결과를 묶음 전체에 전파하는 방식으로 검수량을 줄입니다 [[31]](#ref-31). 본품·부속품·세트가 섞이면 묶지 않습니다.
- **확정된 상품만** 검색과 가격 비교에 노출합니다. 보류 상품은 사유와 함께 기록하고 다음 학습 주기에 다시 처리합니다.

### 계층 구조 활용

- **1만 개 리프 전체를 한 번에 검색합니다.** 상위 카테고리부터 차례로 맞혀 내려가는 하향식(top-down) 분류는 상위 단계의 오분류가 하위 단계에서 복구되지 않는 오류 전파 문제가 있습니다 [[32]](#ref-32)[[33]](#ref-33).
- 계층 정보는 **카드의 전체 경로**(임베딩에 포함)와 **결합기의 계층 특징**, 판정 확률의 상위 경로 합산으로 씁니다. 상위권 후보가 같은 상위 카테고리에 몰려 있으면, 리프가 애매해도 상위 경로는 신뢰할 수 있다는 신호가 됩니다.
- 리프가 끝까지 불확실한 상품은 상위 카테고리까지만 확정해 두는 계층적 선택 분류(hierarchical selective classification)를 보류 상품의 중간 상태로 씁니다 [[34]](#ref-34).
- 평가에는 리프 정확도와 함께 **상위 경로 일치율**을 씁니다 [[35]](#ref-35). 리프는 틀려도 상위가 맞으면 사용자 피해가 작기 때문입니다.

### 기술 스택 선택

| 역할 | 선택 | 선택 이유 | 대안 |
|---|---|---|---|
| 텍스트 임베딩 | **Gemini Embedding 2** (상용 API) [[8]](#ref-8) | 공개 비교에서 후보 포함률 최고(85.21%) [실측]. 500만 건 비용 $50~200 [추정] [[36]](#ref-36) | Qwen3-Embedding-0.6B [[20]](#ref-20) · E5 [[21]](#ref-21) (로컬, 파인튜닝 후 교체) |
| 후보 검색 | GPU 행렬곱 기반 전체 검색 [[18]](#ref-18) | 카드가 1만 개라 근사 검색이 필요 없음 | 벡터 색인 (카테고리가 크게 늘어날 때) |
| 1차 판정 | **Gemini Decision 2** (상용 API) [[47]](#ref-47) | 출력 토큰 과금 없이 후보별 확률 제공, 이미지 입력 가능. 500만 건 약 $430 [추정] | LightGBM 단독(파일럿에서 검색 1위와 동일) · 오픈 모델 자체 호스팅 |
| 결합기 | LightGBM LGBMRanker (오픈소스) [[9]](#ref-9) | 숫자 특징만 써서 CPU로 학습·추론. 판정 이유를 설명 가능 | 로지스틱 보정 |
| 재판정 | 상용 LLM·VLM (비동기 배치) | 라벨 없이 바로 쓸 수 있고 이미지도 이해. 공개 데이터에서 +6.92%p [실측] | 오픈 VLM 자체 호스팅 [[37]](#ref-37) |
| 이미지 | SigLIP 계열 임베딩 [[11]](#ref-11) + PP-OCR [[13]](#ref-13) (오픈소스) | GPU 배치로 처리, 호출당 비용 없음 | VLM 직접 판정 |
| 파이프라인 | 작업 대기열 + 배치 워커 + 처리 기록 DB | 실패 작업만 재처리, 버전 관리 [[38]](#ref-38) | — |

**조합 원칙:** 품질 차이가 큰 곳(텍스트 임베딩, 어려운 판정)에는 상용 API를, 호출량이 많고 반복적인 곳(결합기, 이미지 임베딩, OCR)에는 오픈소스를 씁니다. 1차 판정은 호출량이 많지만 Decision 모델의 단가가 낮아 상용 API를 씁니다. 라벨이 쌓이면 상용 API 의존을 단계적으로 줄입니다.

<a id="theory"></a>

### 설계 결정과 이론적 근거

| 설계 결정 | 이론·연구 근거 |
|---|---|
| 검색 → 랭킹 → LLM → 사람의 계단식 구조 | 계단식 분류기: 앞 단계가 쉬운 사례를 저렴하게 처리하고 뒤 단계에 연산 집중 [[4]](#ref-4). 계단식 랭킹: 단계마다 후보를 줄이며 효율과 정확도를 함께 최적화 [[5]](#ref-5) |
| 1만 클래스를 "후보 축소 + 순위화"로 분해 | 극단 다중 분류(XMC)의 후보 생성–순위화 분해 [[1]](#ref-1), 상품 분류의 후보 추천–LLM 판정 분리 [[6]](#ref-6) |
| 리프 전체를 한 번에 검색 | 하향식 계층 분류의 오류 전파 [[32]](#ref-32)[[33]](#ref-33) |
| 카테고리 카드 임베딩 검색 | 이중 인코더 밀집 검색: 라벨 표현을 미리 계산해 재사용 [[16]](#ref-16)[[17]](#ref-17) |
| 근사 검색 없는 전체 검색 | GPU 행렬곱 기반 정확 k-최근접 검색 [[18]](#ref-18) |
| 결합기에 LightGBM 사용 | 쌍별 인코딩은 후보 수만큼 비용 증가 [[23]](#ref-23). 트리 기반 순위 학습 [[22]](#ref-22)[[9]](#ref-9) |
| LLM 라벨로 학습 | LLM 주석의 품질과 비용 [[2]](#ref-2)[[3]](#ref-3), 지식 증류 [[24]](#ref-24)[[25]](#ref-25) |
| LLM 라벨 오류 감사 | Confident Learning [[27]](#ref-27) |
| 혼동 사례 우선 라벨링 | 능동 학습의 불확실성 표본 추출 [[26]](#ref-26) |
| 자동 확정 기준과 보류 | 선택적 분류의 위험–커버리지 균형 [[7]](#ref-7), 확률 보정 [[29]](#ref-29) |
| 정확도와 자동 확정률을 함께 보고 | 위험–커버리지 곡선 [[7]](#ref-7) |
| 불확실하면 상위 카테고리까지만 확정 | 계층적 선택 분류 [[34]](#ref-34) |
| 상위 경로 일치율 평가 | 계층 분류 평가 지표 [[35]](#ref-35) |
| 고비용 판정은 일부에만, 라벨이 쌓이면 기준 완화 | 비용 기반 LLM·사람 라우팅 [[39]](#ref-39) |
| 이미지 후보 보강과 결합 | 이미지–텍스트 대조 학습 임베딩 [[11]](#ref-11), 판정 단계 결합 [[12]](#ref-12) |
| 동일 상품 묶음 검수 | 묶음 단위 확인과 라벨 전파 [[31]](#ref-31) |
| 평가 데이터 분리 | 데이터 누수 방지 [[28]](#ref-28) |
| 멱등 재처리 | 멱등성과 정확히 한 번 처리 [[38]](#ref-38) |
| 단계적 공개와 복귀 | 카나리 배포 [[40]](#ref-40), 온라인 대조 실험 [[41]](#ref-41) |

### 처리 성능

| 단계 | 처리량 | 처리 방식 | 소요 시간 |
|---|---|---|---|
| ① 입력 정리 | 500만 건 | 1만 건 × 500개 작업으로 나눠 CPU 병렬 처리 | 5만 건 파일럿에서 측정 |
| 텍스트 임베딩 | 500만 건 | 상용 API 병렬 호출 | 약 11시간 [추정] 실험 처리 속도(초당 약 127건, `results.json`의 `http_wall_seconds`) 기준. 병렬도 확대·배치 API로 단축 |
| ② 후보 검색 | 500만 × 1만 카드 | GPU 행렬곱 [[18]](#ref-18) | 분 단위 [추정] 약 77조 회 연산 규모 |
| ③ 1차 판정 | 500만 호출 | Decision 2 동기 API 병렬 호출 (배치 API 없음) | 쿼터 확인 후 산정 [설계] |
| 결합기 | 1억 행 | CPU 배치 [[9]](#ref-9) | 파일럿에서 측정 |
| ④ 재판정 | 약 200만 건 [모의 비율] | 비동기 배치 API | 다른 단계와 병렬 진행 |
| 이미지 · OCR | 선별 상품 | GPU 배치 | 파일럿에서 측정 |

### 확장성과 운영 안정성

```mermaid
flowchart LR
  S["원본 스냅샷<br/>1만 건 단위 분할"] --> Q["입력 대기열"]
  Q --> C["CPU 워커<br/>필드 추출 · 판정 결합"]
  C --> E["후보 검색<br/>버전 고정 카테고리 색인"]
  E --> C
  C -->|선별 상품| M["별도 대기열<br/>이미지 · OCR · 상용 API"]
  M --> C
  C --> W["처리 기록<br/>판정 · 근거 · 상태 · 버전"]
  W --> V["검증<br/>ID · 버전 · 품질"]
  V --> X["새 검색 색인 전환<br/>이전 버전 유지"]
```

**확장성**

- **상품 증가:** 작업이 1만 건 단위로 독립적이어서 워커를 늘리면 처리량이 비례해 늘어납니다. 신규 상품은 같은 파이프라인의 증분 대기열로 처리합니다.
- **카테고리 변경:** 새 카테고리는 **카드만 추가하면 재학습 없이 검색**됩니다. 이중 인코더는 카테고리를 출력층의 고정 클래스로 두지 않고 입력처럼 다루기 때문입니다 [[17]](#ref-17). 바뀐 카테고리의 카드만 다시 임베딩하고, 이전 ID 매핑과 영향받는 상품을 재점검합니다. 결합기와 자동 확정 기준은 새 카테고리에서 검증한 뒤 필요하면 재학습합니다.
- **모델 교체:** 각 단계가 입력·출력 형식으로만 연결돼 있어 임베딩 모델이나 판정 모델을 독립적으로 교체할 수 있습니다.

**운영 안정성**

- **대기열 분리:** 텍스트, 이미지/OCR, 외부 API의 대기열을 나눠 한 단계가 느려져도 다른 단계는 계속 진행합니다. 고객 트래픽과 전수 처리 자원도 분리합니다. Shopify도 배치 파이프라인이 VLM 서비스를 호출하고, 재시도와 결과 검증을 거쳐 저장하는 구조로 하루 3천만 건 이상을 분류합니다 [[37]](#ref-37).
- **멱등 처리:** 작업은 상품 ID · 입력 · 분류표 · 모델 · 정책 버전으로 식별합니다. 같은 작업을 여러 번 실행해도 결과가 같도록(멱등성) 설계해 실패한 작업만 다시 실행합니다 [[38]](#ref-38). 접수·과금 여부가 불확실한 API 요청은 바로 중복 호출하지 않습니다.
- **호출 제한:** 외부 API는 요청 수와 토큰 수를 모두 제한하고, 장애 시 대기열에서 대기한 뒤 재개합니다.
- **완료 판정:** ① 원본 ID 집합과 결과 ID 집합이 같고 ② 중복이 없고 ③ 모든 결과가 유효한 리프·버전일 때 완료로 봅니다.
- **안전한 전환:** 분류 결과와 검색 색인을 함께 전환하고 이전 버전을 유지해, 문제가 생기면 즉시 되돌립니다 [[40]](#ref-40).

<a id="evidence-top"></a>

### 설계를 뒷받침한 실험

상세 조건은 [실험 부록](experiments/README.md)에 있습니다. 모든 실험은 Shopify 공개 데이터 [[42]](#ref-42)와 분류표 v2026-05 [[43]](#ref-43)로 수행했으며, 실제 국내 상품 수치는 로드맵 0단계에서 측정합니다.

<a id="exp1"></a>

**실험 1. 어떤 임베딩이 후보를 가장 잘 찾는가** [실측] [`results.json`](experiments/results.json)

공개 테스트 상품 2,798건 중 정답이 리프로 연결되는 2,058건에서, 전송 전 검사에 걸린 50건을 뺀 **2,008건**을 썼습니다. 카테고리는 **리프 11,942개**입니다. 데이터에 포함된 추천 후보는 쓰지 않았고, 정답은 채점에만 썼습니다.

| 검색 방식 | 정답 포함 건수 | 후보 포함률 |
|---|---:|---:|
| Multilingual E5-small Top20 [[21]](#ref-21) | 1,161 / 2,008 | 57.82% |
| Multilingual E5-base Top20 [[21]](#ref-21) | 1,261 / 2,008 | 62.80% |
| Qwen3-Embedding-0.6B Top20 [[20]](#ref-20) | 1,481 / 2,008 | 73.75% |
| **Gemini Embedding 2 Top20** [[8]](#ref-8) | **1,711 / 2,008** | **85.21%** |
| Gemini Top17 + 키워드 검색(BM25) Top3 [[19]](#ref-19), 중복 제거 | 1,699 / 2,008 | 84.61% |
| Gemini Top20 + Qwen Top20, 중복 제거(최대 40개) | 1,755 / 2,008 | 87.40% |
| **Gemini 단독 Top40** | **1,787 / 2,008** | **88.99%** |
| **Gemini 단독 Top55** | **1,808 / 2,008** | **90.04%** |

- **임베딩은 Gemini Embedding 2로 정했습니다.** 같은 조건에서 로컬 모델보다 후보 포함률이 11~27%p 높았습니다.
- **후보는 한 모델로 늘렸습니다.** Gemini 단독 40개가 Gemini+Qwen 합집합(최대 40개)보다 32건을 더 찾았습니다. 키워드 검색에 3자리를 고정 배정하면 5건을 새로 찾고 17건을 놓쳤습니다. 그래서 키워드 검색 결과는 결합기 특징으로만 씁니다.
- **판정 단계를 따로 두었습니다.** 후보 55개 안에는 90.04%가 들어왔지만, 임베딩 1위가 정답인 경우는 945건(47.06%)이었습니다 [[1]](#ref-1)[[6]](#ref-6).
- 정답이 중간 카테고리인 694건과 분류표 경로가 없는 46건은 모델 오답과 섞지 않고 따로 집계했습니다.

**실험 2. 상세페이지를 어떤 상품부터 읽을 것인가** [실측] [`results.json`](experiments/results.json)

- 합성 500만 건에서 같은 150만 건의 상세를 읽을 때, 1·2위 점수 차가 작은 상품부터 고르면 무작위보다 **302,713건**을 더 맞혔습니다. 상세를 40%만 읽으면 전부 읽을 때보다 **텍스트 처리 CPU 시간이 25.4% 줄었습니다** (이미지·OCR·API 통신 제외).
- 실제 Shopify 상품에서는 상세를 읽으면 후보 검색이 좋아졌지만, 점수 차만으로 고른 경우는 같은 예산의 무작위 선택과 뚜렷한 차이가 없었습니다. 합성 데이터에는 정답 품목명이 문장에 그대로 나오는 경우가 많았습니다. 보정하지 않은 점수는 실제 정답 확률을 잘 반영하지 못한다는 연구 결과와도 맞습니다 [[29]](#ref-29).
- **설계 반영:** 상세를 읽을 상품은 점수 차와 함께 **상품명·구성·모델번호의 충돌 여부, 상세에 새 정보가 있는지**를 보고 고릅니다. 효과는 같은 상품에서 **(고친 오답 − 새로 생긴 오답)** 과 추가 비용으로 판단합니다.

<a id="evidence"></a>

**실험 3. 후보 20개를 LLM이 판정하면 얼마나 나아지는가** [실측] [`helium_e2e_results.json`](experiments/helium_e2e_results.json)

실험 1과 같은 2,008건에서 Gemini Embedding 2 Top20과 상품 텍스트를 고정하고, 검색 1위를 그대로 쓰는 경우와 LLM(Gemini Helium)이 20개 후보 중 하나를 고르는 경우를 같은 상품끼리 비교했습니다. LLM에는 상품 텍스트와 후보 20개의 카테고리 경로만 주었고, 정답·이미지·도구는 주지 않았습니다. 답은 후보 20개 중 하나, `근거 부족`, `맞는 후보 없음` 중에서 고르게 했습니다(temperature 0). 보류와 오류도 모두 분모에 넣었습니다.

| 지표 | 결과 |
|---|---:|
| 검색 1위 정답 | 945 / 2,008 (47.06%) |
| Top20 후보에 정답 포함 (판정의 상한) | 1,711 / 2,008 (85.21%) |
| **LLM 판정 최종 정답** | **1,084 / 2,008 (53.98%)** |
| 검색 1위 대비 개선 (짝지은 부트스트랩 95% 구간) | **+6.92%p** (+5.08 ~ +8.72%p) |
| 교정 / 회귀 | 255건 교정 / 116건 회귀 (다른 오답 62건, 보류 54건) |
| 리프를 고른 비율 / 고른 상품의 정확도 | 87.30% / 61.84% |
| 보류 (`근거 부족` / `맞는 후보 없음`) | 59건 / 196건. 보류 255건 중 113건은 실제로 후보에 정답이 없던 상품 |
| API·출력 오류 | 0건 |
| 비용 · 판정 시간 | $3.49 (임베딩 재계산 포함, 표준가 환산) · 판정 466초 |

오답 구성은 다음과 같습니다.

| 구간 | 건수 | 비율 | 개선 방향 |
|---|---:|---:|---|
| 후보 안에 정답이 있는데 다른 후보를 고름 | 485 | 24.2% | 판정 근거 보강 |
| 후보 안에 정답이 있는데 보류함 | 142 | 7.1% | 보류 기준 조정 |
| 후보 20개 안에 정답이 없음 | 297 | 14.8% | 검색 개선 |

- **LLM 재판정은 효과가 있습니다.** 고친 오답(255건)이 새 오답(116건)의 두 배가 넘고, 개선 폭의 95% 구간이 0을 넘습니다 [[6]](#ref-6).
- **판정 품질이 두 번째 병목입니다.** 후보 안에 정답이 있는 1,711건 중 LLM이 맞힌 것은 1,084건(63.4%)입니다. 이번 실험은 카테고리 경로만 주었으므로, 카드의 정의·포함/제외 기준과 상세·이미지 근거를 넣는 것이 다음 개선 대상입니다.
- **`맞는 후보 없음` 보류는 재검색 신호로 씁니다.** 보류 중 113건은 실제로 후보에 정답이 없던 상품이었습니다.
- **채점 기준도 점검이 필요합니다.** 데이터셋 페이지는 정답 라벨의 생성 방식과 검수 여부를 밝히지 않으며 [[42]](#ref-42), 실험 중에도 라벨이 의심되는 사례(스티커북 → 학교용 풀)가 나왔습니다. 로드맵 0단계에서 오답 표본을 재검수해 라벨 오류율을 추정합니다.

<a id="exp4"></a>

**실험 4. 판정을 어떻게 개선하고 비용을 줄일 것인가** [실측·모의·파일럿] [실험 부록 6·7절](experiments/README.md#decision-followup)

실험 3의 2,008건에서 사례 검토에 쓴 12건을 빼고 200건을 고정해, 같은 상품 텍스트와 Top20으로 비교했습니다. 이 표본에서 기존 Helium 정확도는 58.5%이며, 부분 표본이라 2,008건의 53.98%와 직접 비교하지 않습니다.

| 시도 (200건, 같은 상품·같은 후보) | 결과 | 판단 |
|---|---|---|
| 판매품·호환품·번들 판정 순서 명시 | 58.5 → 60.0% (5건 교정 · 2건 회귀) | 95% 구간 −1.0~+4.0%p. 탐색 신호로만 유지 |
| 후보별 정의·제외 카드 | 56.0% | 기각 (입력 토큰 약 +74%) |
| 추론 예산 MINIMAL → LOW | 58.5% | 기각 (추론 토큰 2.1배) |
| 후보 순서 섞기 · 3회 다수결 | 58.0% | 기각. 정답이 앞 10개·뒤 10개에 있을 때 정확도가 69.4% / 70.1%로 순서 영향 없음 |
| Decision 2 단독 | 54.0% (판정 비용 $0.017) | 단독으로는 부족 |
| **Decision 2 확률 ≥0.65만 확정, 나머지 Helium** [모의] | **58.5% (판정 비용 $0.337 → $0.163)** | 같은 정확도에 비용 절반 → ③ 1차 판정으로 채택, 전수 검증 중 |

- **학습 상품 kNN 후보 보강 [파일럿]:** 공식 학습 상품 28,250개 중 제목이 가장 비슷한 상품의 카테고리를 Top20의 마지막 3자리에 넣으면, 후보 포함률이 85.21 → 86.16%로 올랐습니다(33건 회수 · 14건 손실). 근접 중복(코사인 ≥0.90)은 제외했습니다.
- **12건 블라인드 사례 검토:** 라벨과 모델 답을 가리고 먼저 읽은 결과, 판매품과 장착 대상의 혼동(반려견 목줄용 리본), 참조 라벨 의심(장작 거치대 세트 → 운반 카트 라벨), 번들 분류 정책 필요(머그+양말 선물 세트)를 각각 확인했습니다. 원인 확인용이며 라벨 오류율 추정에는 쓰지 않았습니다.
- **아직 검증하지 않은 것:** Top40·55에서의 판정 정확도와 분리 표본으로 정한 기준값(2,008건 진행 중) · 대표 이미지 추가 효과(소규모 진행 중) · 판정 확률을 넣은 결합기 · 국내 상품 성능 · 500만 건 처리량과 API 쿼터 · 실제 검수 시간.

<a id="cost"></a>

## 예산·비용 배분

| 항목 | 계획액 | 상품당 | 산정 근거 |
|---|---:|---:|---|
| 구축 | 3,000만 원 | 6.0원 | 설계·개발·초기 검증. 응용SW개발자(AI 개발자 포함) 일평균임금 378,250원 기준 약 79인일(약 3.9인월) [가정 [[49]](#ref-49)] |
| 사람 검수 | 2,500만 원 | 5.0원 | 5만 회 × 60초 × 시간당 3만 원 [가정 [[50]](#ref-50)[[51]](#ref-51)[[52]](#ref-52)] |
| GPU · CPU · 저장 · 전송 | 1,000만 원 | 2.0원 | 학습·추론, 이미지·OCR 배치, 임베딩 API 포함. L4 GPU 온디맨드 시간당 약 $0.71 기준 약 1만 GPU시간에 해당 [가정 [[53]](#ref-53)] |
| 상용 판정 | 약 540만 원 | 약 1.1원 | Decision 2 500만 건 약 $430 + LLM 재판정 200만 건 × $0.0017 [추정, 1,400원/$ 가정 [[54]](#ref-54)] |
| 예비비 | 1,500만 원 | 3.0원 | 파일럿·재시도·추가 검수·단가 변동. 나머지 항목 합계의 약 21% [설계 선택] |
| **합계** | **약 8,540만 원** | **약 17.1원** | **잔여 약 1,460만 원** |

**가정값의 근거.** 과제가 정밀한 비용 산정을 요구하지 않으므로, 예산을 좌우하는 입력값만 공표 자료에 맞췄고 나머지는 [목표]로 두어 파일럿에서 검증합니다.

| 입력값 | 사용한 값 | 근거 | 판단 |
|---|---|---|---|
| 검수 인건비 | 시간당 3만 원 | 2026년 IT 테스터 시간평균임금 약 2.47만 원(일 197,714원 ÷ 8, 4대보험·퇴직금 포함) [[50]](#ref-50) · 2026년 최저임금 10,320원 [[51]](#ref-51) | IT 테스터 평균보다 약 21% 높게 잡은 보수적 값 |
| 검수 시간 | 1건 60초 | 사람이 범주형 판정 1건에 평균 약 56초를 쓴 측정 사례 [[52]](#ref-52) | 과제가 달라 참고값. 1만 개 트리 검색은 더 걸릴 수 있어 첫 500회에서 실측 |
| 구축 인건비 | 3,000만 원 | 응용SW개발자 일평균임금 378,250원 [[49]](#ref-49) | 약 3.9인월. 개발자 2명이 약 2개월 |
| GPU 단가 | 1,000만 원 한도 | Google Cloud L4(g2-standard-4) 온디맨드 시간당 약 $0.71 [[53]](#ref-53) | 이미지 임베딩·OCR 처리량은 파일럿에서 측정 |
| 환율 | 1,400원/$ | 2026년 12월 중순 1,325~1,350원 [[54]](#ref-54) | 시세보다 4~6% 높게 잡아 달러 비용을 보수적으로 계산 |
| 처리 시간 · 검수 비율 · 재판정 비율 | 48시간 · 1% · 40% | 외부 기준 없음 | [목표]·[모의]. 아래 초과 시나리오로 민감도를 확인 |

- **텍스트 임베딩:** 상품당 입력 50·100·200토큰이면 500만 건에 $50·$100·$200입니다 [추정, $0.20/백만 토큰 [[36]](#ref-36)]. 인프라 항목 안에서 감당합니다.
- **판정 단가:** Decision 2는 200건 실측 입력(상품당 약 850토큰) 기준 건당 약 $0.000085, Helium은 실험 3에서 건당 약 $0.0017로 약 20배 차이입니다 [실측 토큰 × 표준가]. 재판정 비율 40%는 200건 탐색값이며, Helium을 500만 건 전부에 쓰면 약 $8,500(약 1,190만 원)입니다 [추정]. 판정 범위는 같은 표본에서 **고친 오답이 새 오답보다 많을 때만** 넓힙니다.
- **가장 큰 비용 변수는 검수 시간입니다.** 평균 검수가 120초로 늘면 같은 계획이 약 1억 1,040만 원이 되어 예산을 넘습니다 [추정]. 그래서 첫 500회 검수에서 검수 시간부터 측정합니다.

### 검수 물량이 계획을 넘을 때

LLM 재판정이 60%(300만 건)로 늘고 그중 7.5만 건이 검수로 오는 경우입니다 [시나리오].

| 항목 | 금액·횟수 |
|---|---:|
| 구축·인프라·예비비 (먼저 보존) | 5,500만 원 |
| 상용 판정 (Decision 2 500만 건 + LLM 300만 건) | 약 774만 원 |
| **사람 검수에 쓸 수 있는 예산** | **약 3,726만 원** |
| 그중 독립 감사·LLM 라벨 검증용으로 먼저 확보 | 1만 회 |

| 평균 검수 시간 | 가능한 총 검수 | 운영 검수 가능 횟수 | 7.5만 건 대비 |
|---|---:|---:|---|
| 60초 | 74,520회 | 64,520회 | 10,480회 대기 |
| 75초 | 59,616회 | 49,616회 | 25,384회 대기 |

넘치는 물량은 검수 품질을 유지하면서 **처리 순서**로 관리합니다.

1. 동일 상품을 묶어 대표 한 건만 검수하고 결과를 공유합니다 [[31]](#ref-31).
2. 노출 영향이 큰 상품(트래픽이 많거나 가격 비교 혼입이 치명적인 카테고리)부터 검수합니다.
3. 나머지는 보류해 두고, 1차 검수 라벨로 재학습한 모델로 다시 처리합니다. 초기에는 보수적인 기준으로 사람에게 넘기고, 검수 라벨이 쌓이면 기준을 완화해 검수 물량을 줄입니다 [[39]](#ref-39).

<a id="roadmap"></a>

## 1-2. 고도화 로드맵

### 목표

실제 국내 상품 표본에서 **최종 Top1 정확도 90% 이상**을 목표로 하고, 정확도는 항상 **자동 확정률과 함께** 보고합니다. 어려운 상품을 모두 보류하면 정확도는 얼마든지 높게 나오므로, 두 수치를 위험–커버리지 관계로 함께 봅니다 [[7]](#ref-7).

공개 데이터 실험에서 확인한 병목은 두 곳입니다.

1. **검색:** 후보 20개 포함률이 85.21%라, 판정이 완벽해도 최종 정확도가 이 값을 넘지 못합니다. 계단식 구조에서는 앞 단계가 놓친 정답을 뒤 단계가 되찾을 수 없습니다 [[5]](#ref-5).
2. **판정:** 후보 안에 정답이 있는 상품 중 LLM이 맞힌 비율은 63.4%였습니다 (실험 3, 카테고리 경로만 제공).

### 단계별 계획

| 단계 | 목표 | 핵심 지표 | 리스크와 대응 |
|---|---|---|---|
| **0. 베이스라인 검증** | 국내 상품 표본과 정답 기준 확정. 본품·부속품·세트 판정 규칙 작성. 공개 데이터 결과 재현과 오답 100건 원인 분류 | 검수 시간, 검수자 간 일치도, 오답 원인별 비율, 라벨 오류율 | 참조 라벨 오류로 성능이 낮게 측정됨 → 오답 표본을 재검수해 라벨 오류율을 따로 보고 |
| **1. 판정 고도화** | ① 확신도 기준값으로 보류 결정(Decision 2, 전수 검증 중) ② 검수된 유사 상품 예시 제공 [[44]](#ref-44) ③ 대표 이미지 입력 비교 ④ 판매품·번들 판정 규칙. 정의 카드·추론 예산 상향·순서 다수결은 200건에서 효과가 없어 제외([실험 4](#exp4)) | 후보 안 정답 판정률(현재 63.4%), 같은 자동 확정률에서 교정 − 회귀 | 예시 상품이 평가 상품과 거의 같아 성능이 부풀려짐 → 근접 중복 제거 후 평가 [[28]](#ref-28) |
| **2. 검색 고도화** | 하드 네거티브(정답과 혼동되기 쉬운 오답 예시)로 임베딩 파인튜닝 [[17]](#ref-17)[[20]](#ref-20). 비슷한 라벨 상품의 카테고리를 후보에 추가(파일럿 +0.95%p) | Top20 포함률(현재 85.21%) | 학습한 카테고리에 과적합 → 카드 기반 검색을 병행해 신규 카테고리 대응 |
| **3. 결합기·멀티모달·보류 기준** | 판정 확률을 넣은 LightGBM 결합기 학습. 이미지 임베딩과 OCR을 정식 편입 [[11]](#ref-11)[[12]](#ref-12). 보정된 확률로 자동 확정 기준 설정 [[29]](#ref-29). 불확실하면 상위 카테고리까지만 확정 [[34]](#ref-34) | 자동 확정률별 정확도 곡선, 상위 경로 일치율 [[35]](#ref-35) | 사진 속 본체에 이끌린 오분류 → 판매 구성 문구와 충돌하면 문구 우선 |
| **4. 파일럿·전수 처리** | 5만 건 부하 시험으로 단계별 처리량·실패율·비용 확인 후 500만 건 전수 처리, 독립 감사 | ID 누락·중복·잘못된 경로 0건, 처리 시간, 비용 | API 호출 한도로 지연 → 비동기 배치 API, 자체 호스팅 대안 준비 |
| **5. 단계적 공개·지속 개선** | 새 색인을 사용자 10% → 50% → 100%로 전환 [[40]](#ref-40)[[41]](#ref-41). 이후 아래 개선 루프 운영 | 다른 카테고리 상품 혼입률, 첫 비교 화면의 서로 다른 상품 2개 이상 제공 비율 | 지표 하락 → 이전 색인으로 즉시 복귀 |

### 지속 개선 루프

```mermaid
flowchart LR
  A["운영 판정"] --> B["보류 · 검수 결과 수집"]
  B --> C["라벨 검토<br/>학습 후보로 등록"]
  C --> D["재학습<br/>LightGBM · 검색 모델"]
  D --> E["새 독립 표본으로<br/>회귀 확인"]
  E -->|개선 확인| F["배포 · 자동 확정 기준 조정"]
  E -->|회귀| G["이전 버전 유지"]
  F --> H["보류 상품 재처리"]
  H --> A
```

- 사람이 수정한 라벨은 한 번 더 검토한 뒤 학습 후보로 씁니다 [[27]](#ref-27).
- 보류된 상품은 모델이 가장 불확실한 사례라 라벨 하나의 학습 효과가 큽니다 [[26]](#ref-26).
- 회귀 확인은 매번 새 독립 표본으로 합니다 [[28]](#ref-28).
- 라벨이 쌓일수록 자동 확정 기준을 완화해 검수 물량을 줄입니다 [[39]](#ref-39).
- 정책 변경은 **같은 자동 확정률에서 정답이 늘어날 때만** 적용합니다 [[7]](#ref-7).
- 장기 과제: 카테고리별 속성(용량·수량·규격) 추출로 가격 비교 품질을 높이고 [[37]](#ref-37), "맞는 후보 없음" 보류 상품을 묶어 분석해 분류표의 빈 곳을 찾습니다 [[46]](#ref-46).

### 평가 원칙

- 평가 라벨은 추천 순위를 보지 않은 검수자가 원문과 고정된 분류표만 보고 만듭니다.
- 지표는 단계별로 따로 봅니다: 필드 추출 성공률 → 후보 포함률 → 최종 리프 정확도 → 자동 확정률 → 상위 경로 일치율 [[35]](#ref-35).
- 가격 비교에서는 색상만 다른 같은 상품을 여러 선택지로 세지 않습니다.

<a id="ai"></a>

## AI 활용 내역

| 단계 | 사용 도구 | AI가 수행한 작업 | 사람이 직접 검증·결정한 항목 | 근거 자료 |
|---|---|---|---|---|
| **과제 해석** | ChatGPT | 과제 문항과 제약(규모·예산·입력 데이터)을 항목별로 정리 | 상품당 20원 예산을 설계의 출발점으로 설정 | 이 문서의 [개요 및 전제](#overview) |
| **문제 정의** | ChatGPT | 대규모 상품 분류의 실패 유형 정리 | "본품 vs 부속품" 혼동을 핵심 문제로 정의 | [문제를 어렵게 만드는 요인](#overview) |
| **리서치** | ChatGPT · Claude | 업계 사례(Amazon, Shopify, Walmart, NAVER)와 관련 연구(계단식 분류, 계층 분류, 선택적 분류, LLM 주석, 지식 증류) 조사 | 원문을 확인한 자료만 참고 문헌에 수록 | [참고 문헌](#references) |
| **실험** | Codex | 공개 데이터 분할, 임베딩 비교, 합성 500만 건 시험, Gemini Top20 → Helium 판정 평가 코드 작성·실행 | 상품별 결과를 대조해 교정·회귀를 따로 계산. 그 결과로 앙상블·점수 차 라우팅을 기각. 판정 평가의 비용 상한($10)과 보류·오류를 분모에 포함하는 집계 기준 지정 | [`experiments/`](experiments/README.md) |
| **오답 원인 가설** | Claude | 실험 3의 오답을 검색 누락·판정 오류·보류로 나누고 개선안 정리 | 로드맵 1·2단계의 우선순위 결정 | [실험 3](#evidence), [로드맵](#roadmap) |
| **판정 개선·신규 모델 검토** | ChatGPT · Claude · Codex | 200건 대조 실험의 설계·실행, Gemini Decision 2 문서 확인과 평가 스크립트 작성, 면접관 관점의 README 구조 검토 | 12건 블라인드 사례 검토, "같은 정확도에서 비용 절감"을 채택 기준으로 결정, 효과 없는 시도 기각, 각 단계의 검증 상태 표기 | [실험 4](#exp4) |
| **설계 검토** | Claude | 면접식 질의응답으로 설계의 빈틈 점검 | 최종 판정 주체, 검수 예산 초과 시나리오, 후보 포함률과 90% 목표의 관계를 문서에 반영 | [예산·비용 배분](#cost) |
| **문서 구조화** | Claude · Codex | README 구조와 문장 정리, 설계 결정별 근거 문헌 연결 | AI가 제안한 임베딩 비용 추정($36)은 카테고리 카드와 상품이 섞인 평균이라 채택하지 않고, 상품당 토큰 시나리오로 대체 | [예산·비용 배분](#cost) |

이 저장소에는 내부 상품 데이터, 판매자 원문, 인증 정보가 포함되어 있지 않습니다.

<a id="run"></a>

## 부록: 저장소 구성과 실행 방법

Python 3.10 이상만 있으면 됩니다. 추가 설치·API 키·데이터 다운로드 없이 저장소 루트에서 실행합니다.

```sh
python src/catalogue_demo.py --demo
python -m unittest discover -s tests -v
python experiments/verify_results.py
```

| 파일 | 내용 |
|---|---|
| [src/catalogue_demo.py](src/catalogue_demo.py) | 합성 예제로 보는 판정 흐름: 상품명으로 확정 → 상세로 재검색 → 확정 보류 → 검수자의 전체 트리 검색·수정 |
| [tests/test_catalogue.py](tests/test_catalogue.py) | 위 흐름의 동작 테스트 |
| [experiments/verify_results.py](experiments/verify_results.py) | 기록된 실험 집계와 비용 계산 검산 |
| [experiments/README.md](experiments/README.md) | 실험 조건과 상세 결과 |
| [experiments/results.json](experiments/results.json) | 실험 1·2 집계 |
| [experiments/helium_e2e_results.json](experiments/helium_e2e_results.json) | 실험 3 집계 |
| [experiments/decision_eval.py](experiments/decision_eval.py) | 실험 4 이후 Decision 2 요청 준비와 응답 집계(호출·인증 없음) |

<a id="references"></a>

## 참고 문헌

<a id="ref-1"></a>**[1]** H.-F. Yu et al. (2022). *PECOS: Prediction for Enormous and Correlated Output Spaces*. JMLR 23 (Amazon). [https://arxiv.org/abs/2010.05878](https://arxiv.org/abs/2010.05878)  
<a id="ref-2"></a>**[2]** F. Gilardi, M. Alizadeh, M. Kubli (2023). *ChatGPT Outperforms Crowd Workers for Text-Annotation Tasks*. PNAS 120(30). [https://doi.org/10.1073/pnas.2305016120](https://doi.org/10.1073/pnas.2305016120)  
<a id="ref-3"></a>**[3]** S. Wang et al. (2021). *Want To Reduce Labeling Cost? GPT-3 Can Help*. Findings of EMNLP 2021. [https://aclanthology.org/2021.findings-emnlp.354/](https://aclanthology.org/2021.findings-emnlp.354/)  
<a id="ref-4"></a>**[4]** P. Viola, M. Jones (2001). *Rapid Object Detection using a Boosted Cascade of Simple Features*. CVPR 2001. [https://www.cs.columbia.edu/~jebara/6772/papers/violaJones_CVPR2001.pdf](https://www.cs.columbia.edu/~jebara/6772/papers/violaJones_CVPR2001.pdf)  
<a id="ref-5"></a>**[5]** L. Wang, J. Lin, D. Metzler (2011). *A Cascade Ranking Model for Efficient Ranked Retrieval*. SIGIR 2011. [https://doi.org/10.1145/2009916.2009934](https://doi.org/10.1145/2009916.2009934)  
<a id="ref-6"></a>**[6]** Z. Cheng et al. (2024). *E-Commerce Product Categorization with LLM-based Dual-Expert Classification Paradigm*. CustomNLP4U Workshop, EMNLP 2024 (Amazon). [https://aclanthology.org/2024.customnlp4u-1.22/](https://aclanthology.org/2024.customnlp4u-1.22/)  
<a id="ref-7"></a>**[7]** Y. Geifman, R. El-Yaniv (2017). *Selective Classification for Deep Neural Networks*. NeurIPS 2017. [https://arxiv.org/abs/1705.08500](https://arxiv.org/abs/1705.08500)  
<a id="ref-8"></a>**[8]** J. Lee et al. (2025). *Gemini Embedding: Generalizable Embeddings from Gemini*. arXiv:2503.07891. [https://arxiv.org/abs/2503.07891](https://arxiv.org/abs/2503.07891)  
<a id="ref-9"></a>**[9]** G. Ke et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS 2017. [https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf](https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf)  
<a id="ref-10"></a>**[10]** LightGBM 공식 문서. *LGBMRanker*. [https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html)  
<a id="ref-11"></a>**[11]** X. Zhai, B. Mustafa, A. Kolesnikov, L. Beyer (2023). *Sigmoid Loss for Language Image Pre-Training (SigLIP)*. ICCV 2023. [https://arxiv.org/abs/2303.15343](https://arxiv.org/abs/2303.15343)  
<a id="ref-12"></a>**[12]** Y. Bi, S. Wang, Z. Fan (2020). *A Multimodal Late Fusion Model for E-Commerce Product Classification*. SIGIR eCom 2020 Data Challenge (1위). [https://arxiv.org/abs/2008.06179](https://arxiv.org/abs/2008.06179)  
<a id="ref-13"></a>**[13]** Y. Du et al. (2020). *PP-OCR: A Practical Ultra Lightweight OCR System*. arXiv:2009.09941. [https://arxiv.org/abs/2009.09941](https://arxiv.org/abs/2009.09941)  
<a id="ref-14"></a>**[14]** NAVER D2. *상품 카테고리 자동 분류*. [https://d2.naver.com/helloworld/1264836](https://d2.naver.com/helloworld/1264836)  
<a id="ref-15"></a>**[15]** S. S. Aanen, D. Vandic, F. Frasincar (2015). *Automated Product Taxonomy Mapping in an E-commerce Environment*. Expert Systems with Applications. [https://personal.eur.nl/frasincar/papers/ESWA2015a/eswa2015a.pdf](https://personal.eur.nl/frasincar/papers/ESWA2015a/eswa2015a.pdf)  
<a id="ref-16"></a>**[16]** N. Reimers, I. Gurevych (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP-IJCNLP 2019. [https://arxiv.org/abs/1908.10084](https://arxiv.org/abs/1908.10084)  
<a id="ref-17"></a>**[17]** V. Karpukhin et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering*. EMNLP 2020. [https://arxiv.org/abs/2004.04906](https://arxiv.org/abs/2004.04906)  
<a id="ref-18"></a>**[18]** J. Johnson, M. Douze, H. Jégou (2017). *Billion-scale Similarity Search with GPUs*. arXiv:1702.08734 (IEEE Transactions on Big Data). [https://arxiv.org/abs/1702.08734](https://arxiv.org/abs/1702.08734)  
<a id="ref-19"></a>**[19]** S. Robertson, H. Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval 3(4). [https://doi.org/10.1561/1500000019](https://doi.org/10.1561/1500000019)  
<a id="ref-20"></a>**[20]** Y. Zhang et al. (2025). *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models*. arXiv:2506.05176. [https://arxiv.org/abs/2506.05176](https://arxiv.org/abs/2506.05176)  
<a id="ref-21"></a>**[21]** L. Wang et al. (2024). *Multilingual E5 Text Embeddings: A Technical Report*. arXiv:2402.05672. [https://arxiv.org/abs/2402.05672](https://arxiv.org/abs/2402.05672)  
<a id="ref-22"></a>**[22]** C. J. C. Burges (2010). *From RankNet to LambdaRank to LambdaMART: An Overview*. Microsoft Research Technical Report MSR-TR-2010-82. [https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/)  
<a id="ref-23"></a>**[23]** S. Humeau, K. Shuster, M.-A. Lachaux, J. Weston (2020). *Poly-encoders: Architectures and Pre-training Strategies for Fast and Accurate Multi-sentence Scoring*. ICLR 2020. [https://arxiv.org/abs/1905.01969](https://arxiv.org/abs/1905.01969)  
<a id="ref-24"></a>**[24]** G. Hinton, O. Vinyals, J. Dean (2015). *Distilling the Knowledge in a Neural Network*. arXiv:1503.02531. [https://arxiv.org/abs/1503.02531](https://arxiv.org/abs/1503.02531)  
<a id="ref-25"></a>**[25]** H. Shang et al. (2025). *Knowledge Distillation for Enhancing Walmart E-commerce Search Relevance Using Large Language Models*. WWW 2025 Companion. [https://arxiv.org/abs/2505.07105](https://arxiv.org/abs/2505.07105)  
<a id="ref-26"></a>**[26]** B. Settles (2009). *Active Learning Literature Survey*. Computer Sciences Technical Report 1648, University of Wisconsin–Madison. [https://burrsettles.com/pub/settles.activelearning.pdf](https://burrsettles.com/pub/settles.activelearning.pdf)  
<a id="ref-27"></a>**[27]** C. Northcutt, L. Jiang, I. Chuang (2021). *Confident Learning: Estimating Uncertainty in Dataset Labels*. JAIR 70. [https://doi.org/10.1613/jair.1.12125](https://doi.org/10.1613/jair.1.12125)  
<a id="ref-28"></a>**[28]** S. Kaufman, S. Rosset, C. Perlich (2011). *Leakage in Data Mining: Formulation, Detection, and Avoidance*. KDD 2011. [https://doi.org/10.1145/2020408.2020496](https://doi.org/10.1145/2020408.2020496)  
<a id="ref-29"></a>**[29]** C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger (2017). *On Calibration of Modern Neural Networks*. ICML 2017. [https://arxiv.org/abs/1706.04599](https://arxiv.org/abs/1706.04599)  
<a id="ref-30"></a>**[30]** Shopify Engineering. *Leveraging Multimodal LLMs for Shopify's Global Catalogue*. [https://shopify.engineering/leveraging-multimodal-llms](https://shopify.engineering/leveraging-multimodal-llms)  
<a id="ref-31"></a>**[31]** D. P. Papadopoulos, E. Weber, A. Torralba (2021). *Scaling up Instance Annotation via Label Propagation*. ICCV 2021. [https://arxiv.org/abs/2110.02277](https://arxiv.org/abs/2110.02277)  
<a id="ref-32"></a>**[32]** C. N. Silla Jr., A. A. Freitas (2011). *A Survey of Hierarchical Classification across Different Application Domains*. Data Mining and Knowledge Discovery 22. [https://doi.org/10.1007/s10618-010-0175-9](https://doi.org/10.1007/s10618-010-0175-9)  
<a id="ref-33"></a>**[33]** A. Naik, H. Rangwala (2017). *Inconsistent Node Flattening for Improving Top-down Hierarchical Classification*. arXiv:1706.01214. [https://arxiv.org/abs/1706.01214](https://arxiv.org/abs/1706.01214)  
<a id="ref-34"></a>**[34]** S. Goren, I. Galil, R. El-Yaniv (2024). *Hierarchical Selective Classification*. NeurIPS 2024. [https://arxiv.org/abs/2405.11533](https://arxiv.org/abs/2405.11533)  
<a id="ref-35"></a>**[35]** A. Kosmopoulos et al. (2015). *Evaluation Measures for Hierarchical Classification: a Unified View and Novel Approaches*. Data Mining and Knowledge Discovery 29(3). [https://doi.org/10.1007/s10618-014-0382-x](https://doi.org/10.1007/s10618-014-0382-x)  
<a id="ref-36"></a>**[36]** Google Cloud. *Vertex AI 모델 요금*. [https://cloud.google.com/model-garden/pricing](https://cloud.google.com/model-garden/pricing)  
<a id="ref-37"></a>**[37]** Shopify Engineering (2025). *Evolution of Product Classification at Shopify*. [https://shopify.engineering/evolution-product-classification](https://shopify.engineering/evolution-product-classification)  
<a id="ref-38"></a>**[38]** M. Kleppmann (2017). *Designing Data-Intensive Applications*, Ch. 11 (멱등성과 정확히 한 번 처리). O'Reilly. [https://dataintensive.net/](https://dataintensive.net/)  
<a id="ref-39"></a>**[39]** C. Lyu et al. (2026). *The Differential Reasoning Router: Operationalizing Cost-Aware LLM Annotation in E-commerce*. arXiv:2608.30224. [https://arxiv.org/abs/2608.30224](https://arxiv.org/abs/2608.30224)  
<a id="ref-40"></a>**[40]** B. Beyer et al. (2018). *The Site Reliability Workbook*, Ch. 16 Canarying Releases. O'Reilly / Google. [https://sre.google/workbook/canarying-releases/](https://sre.google/workbook/canarying-releases/)  
<a id="ref-41"></a>**[41]** R. Kohavi, D. Tang, Y. Xu (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press. [https://experimentguide.com/](https://experimentguide.com/)  
<a id="ref-42"></a>**[42]** Shopify. *Product Catalogue* 공개 데이터셋 (Hugging Face). [https://huggingface.co/datasets/Shopify/product-catalogue](https://huggingface.co/datasets/Shopify/product-catalogue)  
<a id="ref-43"></a>**[43]** Shopify. *Product Taxonomy* v2026-05. [https://github.com/Shopify/product-taxonomy/tree/v2026-05](https://github.com/Shopify/product-taxonomy/tree/v2026-05)  
<a id="ref-44"></a>**[44]** J. Liu et al. (2022). *What Makes Good In-Context Examples for GPT-3?* DeeLIO Workshop, ACL 2022. [https://aclanthology.org/2022.deelio-1.10/](https://aclanthology.org/2022.deelio-1.10/)  
<a id="ref-45"></a>**[45]** R. Tang, X. Zhang, X. Ma, J. Lin, F. Ture (2024). *Found in the Middle: Permutation Self-Consistency Improves Listwise Ranking in Large Language Models*. NAACL 2024. [https://aclanthology.org/2024.naacl-long.129/](https://aclanthology.org/2024.naacl-long.129/)  
<a id="ref-46"></a>**[46]** Shopify Engineering. *Product Taxonomy at Scale* (AI 에이전트 기반 분류표 개선). [https://shopify.engineering/product-taxonomy-at-scale](https://shopify.engineering/product-taxonomy-at-scale)    
<a id="ref-47"></a>**[47]** Google Cloud. *Decisions API overview* (Gemini Decision 2, Preview). [https://docs.cloud.google.com/gemini/platform/models/capabilities/decisions](https://docs.cloud.google.com/gemini/platform/models/capabilities/decisions)  
<a id="ref-48"></a>**[48]** Google (2026). *Gemini Decision 2: A frontier decision model*. [https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/)  
<a id="ref-49"></a>**[49]** 한국인공지능·소프트웨어산업협회(KOSA). *2026년 적용 SW기술자 평균임금* (응용SW개발자 일평균 378,250원). 정리: [https://itmopick.com/labor-rate](https://itmopick.com/labor-rate)  
<a id="ref-50"></a>**[50]** 디지털데일리 (2026.08). *공공사업 SW 테스팅, 하도급에 깎이는 대가* (KOSA 2026년 적용 IT 테스터 일평균 197,714원 인용). [https://www.ddaily.co.kr/page/view/2026080616095698567](https://www.ddaily.co.kr/page/view/2026080616095698567)  
<a id="ref-51"></a>**[51]** 찾기쉬운 생활법령정보. *2026년 최저임금액* (시간급 10,320원). [https://www.easylaw.go.kr/CSA/template/hwp/csm/1694/1-2-3-7/parsed/content.view.html](https://www.easylaw.go.kr/CSA/template/hwp/csm/1694/1-2-3-7/parsed/content.view.html)  
<a id="ref-52"></a>**[52]** *PersonaJudge: Simulating Individual Human Preference Judgments with Evaluator-Specific Demonstration Data*, Appendix B Annotation Time. arXiv:2607.05742. [https://arxiv.org/abs/2607.05742](https://arxiv.org/abs/2607.05742)  
<a id="ref-53"></a>**[53]** Google Cloud. *Accelerator-optimized machine pricing* (G2 / NVIDIA L4). [https://cloud.google.com/products/compute/pricing/accelerator-optimized](https://cloud.google.com/products/compute/pricing/accelerator-optimized)  
<a id="ref-54"></a>**[54]** 연합뉴스 (2026.12.16). *원/달러 환율 1,350원대…한 달여 만에 최고*. [https://www.koreancenter.or.kr/news/articleView.html?idxno=1455095](https://www.koreancenter.or.kr/news/articleView.html?idxno=1455095)
