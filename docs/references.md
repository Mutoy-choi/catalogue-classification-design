# 참고 자료와 가져온 부분

이 설계는 새로운 알고리즘을 만든 것이 아닙니다. 공개 연구와 기업 사례에서 검증된 접근을 골라 이 과제의 조건(500만 건, 1만 카테고리, 상품당 20원)에 맞게 조합하고, 같은 조건에서 비교했습니다. 자료마다 **참고한 점**(어디서 아이디어를 얻었나)과 **우리가 검증한 것**(우리 실험에서 무엇을 확인했나)을 나눠 적었습니다.

**읽을 때 주의할 점**
- 다른 논문이나 기업의 수치는 모델, 데이터, 지표가 달라 우리 수치와 직접 빼서 비교하지 않습니다.
- 비교군으로 구현한 경우에도 원 시스템을 재현한 것이 아니라, 그 접근의 핵심 요소를 같은 모델(Gemini 계열)과 같은 상품에 적용한 것입니다.
- "검증하지 않음"은 설계에 원리만 참고했고 우리 실험으로 확인하지 않았다는 뜻입니다.

---

## 1. 설계 구조의 근거

### 후보 검색과 판정 분리, 캐스케이드

| 자료 | 핵심 내용 | 참고한 점 | 우리가 검증한 것 |
|---|---|---|---|
| H.-F. Yu et al. (2022). *PECOS: Prediction for Enormous and Correlated Output Spaces*. JMLR (Amazon). [arXiv:2010.05878](https://arxiv.org/abs/2010.05878) | 라벨이 매우 많은 분류에서는 후보를 먼저 줄이고 그 안에서 순위를 매김 | 1만 카테고리를 후보 20개로 좁힌 뒤 판정하는 2단 구조 | recall@20 86.92%. 판정을 붙이면 검색 1위 52.01%에서 57.87%로 |
| Z. Cheng et al. (2024). *E-Commerce Product Categorization with LLM-based Dual-Expert Classification Paradigm*. EMNLP 워크숍 (Amazon). [ACL Anthology](https://aclanthology.org/2024.customnlp4u-1.22/) | 검색 모델이 후보를 추리고 LLM이 그중에서 고르는 상품 분류 | 자동 후보 검색 + LLM 판정 구조의 실증 근거 | 같은 구조를 비교군 E3로 구현 (아래 2절) |
| P. Viola, M. Jones (2001). *Rapid Object Detection using a Boosted Cascade of Simple Features*. CVPR. [PDF](https://www.cs.columbia.edu/~jebara/6772/papers/violaJones_CVPR2001.pdf) | 싼 분류기가 쉬운 사례를 먼저 처리하고, 어려운 사례에만 비싼 연산을 씀 | 싼 판정 모델이 먼저 보고 점수가 낮을 때만 Helium으로 넘기는 캐스케이드 | 정확도 차이 +0.08%p (−0.25\~+0.41), Helium 호출 −61% (가설 H2) |
| L. Wang, J. Lin, D. Metzler (2011). *A Cascade Ranking Model for Efficient Ranked Retrieval*. SIGIR. [doi](https://doi.org/10.1145/2009916.2009934) | 단계별로 후보를 줄이며 비용과 품질을 함께 관리 | 검색 → 1차 판정 → 2차 판정의 단계 구성 | 위와 같음 |
| C. Lyu et al. (2026). *The Differential Reasoning Router: Operationalizing Cost-Aware LLM Annotation in E-commerce*. [arXiv:2608.30224](https://arxiv.org/abs/2608.30224) | 직접 판정 모델과 추론 모델의 성공 가능성을 각각 추정해, 추론이 실제로 도움 될 때만 추론을 쓰고 양쪽 다 어렵거나 규칙이 충돌하면 사람에게 보냄 | 난이도에 따라 연산과 검수를 배분하는 원리. 우리 방식은 Gemini Decision 2 점수 하나로 넘기는 더 단순한 구조 | 검증하지 않음. DRR 자체는 구현하지 않음 |

### 선택적 확정과 점수 보정

| 자료 | 핵심 내용 | 참고한 점 | 우리가 검증한 것 |
|---|---|---|---|
| Y. Geifman, R. El-Yaniv (2017). *Selective Classification for Deep Neural Networks*. NeurIPS. [arXiv:1705.08500](https://arxiv.org/abs/1705.08500) | 신뢰도가 낮은 예측을 보류하면 나머지의 정확도를 보장할 수 있음. 확정률(coverage)과 오답률(risk)의 균형 | 점수가 높은 상품만 자동 확정하고, 확정률과 정밀도를 함께 보고 | Shopify 확정률 23.11%, 정밀도 92.01% (하한 88.30%, 목표 90% 미달) |
| C. Guo et al. (2017). *On Calibration of Modern Neural Networks*. ICML. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599) | 모델의 신뢰도 점수는 실제 정답 확률과 어긋날 수 있음 (보정 오차, ECE) | 점수를 확률로 읽지 않고 정답을 아는 보정 표본에서 임계값을 정함 | Gemini Decision 2의 ECE: Shopify 12.91%, WDC 1.05% |
| S. Goren, I. Galil, R. El-Yaniv (2024). *Hierarchical Selective Classification*. NeurIPS. [arXiv:2405.11533](https://arxiv.org/abs/2405.11533) | 말단이 불확실하면 상위 카테고리까지만 확정 | 미확정 상품을 상위 카테고리로 공개하는 방안 | 미확정 상품의 1·2단계 정확도가 72\~76%라 근거가 부족해 채택하지 않음 |

### few-shot 예시와 순서 효과

| 자료 | 핵심 내용 | 참고한 점 | 우리가 검증한 것 |
|---|---|---|---|
| J. Liu et al. (2022). *What Makes Good In-Context Examples for GPT-3?* DeeLIO, ACL. [ACL Anthology](https://aclanthology.org/2022.deelio-1.10/) | 질의와 의미가 가까운 예시를 골라 주면 in-context 학습 성능이 오름 | 임베딩이 가까운 학습 상품 5개와 카테고리를 판정 프롬프트에 넣음 | **채택.** Shopify +3.53%p, WDC +0.76%p (가설 H1) |
| R. Tang et al. (2024). *Found in the Middle: Permutation Self-Consistency Improves Listwise Ranking in LLMs*. NAACL. [ACL Anthology](https://aclanthology.org/2024.naacl-long.129/) | 후보 순서를 바꿔 여러 번 물은 뒤 모으면 순서 편향이 줄어듦 | 후보 순서를 바꾼 다수결 판정. 순서를 바꾼 Gemini Decision 2 답의 합의를 확정 신호로 쓰는 규칙(P2) | 다수결은 탐색 200건에서 개선 미확인. P2는 사전등록 후 실행하지 못함 |

### 계층 분류

| 자료 | 핵심 내용 | 참고한 점 | 우리가 검증한 것 |
|---|---|---|---|
| C. N. Silla Jr., A. A. Freitas (2011). *A Survey of Hierarchical Classification across Different Application Domains*. DMKD. [doi](https://doi.org/10.1007/s10618-010-0175-9) | 상위부터 내려가는 하향식 분류는 상위 오류가 하위로 전파됨 | 계층을 위에서부터 고르지 않고 말단 1만 개 전체에서 바로 검색 | 트리 하향 탐색 비교는 출력 형식 문제로 공정한 비교가 되지 않음 |
| A. Naik, H. Rangwala (2017). *Inconsistent Node Flattening for Improving Top-down Hierarchical Classification*. [arXiv:1706.01214](https://arxiv.org/abs/1706.01214) | 하향식 계층의 일부를 평평하게 펴면 오류 전파가 줄어듦 | 평평한(flat) 말단 검색 | 위와 같음 |
| A. Kosmopoulos et al. (2015). *Evaluation Measures for Hierarchical Classification*. DMKD. [doi](https://doi.org/10.1007/s10618-014-0382-x) | 계층을 고려한 평가 지표 | 말단 정확도 외에 계층 F1을 보조 지표로 | 계층 F1 0.731 (Shopify, [RESULTS.md](../experiments/RESULTS.md)) |

### 라벨, 평가, 누수

| 자료 | 핵심 내용 | 참고한 점 | 우리가 검증한 것 |
|---|---|---|---|
| C. Northcutt, L. Jiang, I. Chuang (2021). *Confident Learning: Estimating Uncertainty in Dataset Labels*. JAIR. [doi](https://doi.org/10.1613/jair.1.12125) | 데이터셋 라벨에는 노이즈가 있고, 모델 예측으로 오류 후보를 찾을 수 있음 | 오답을 라벨 오류, 둘 다 맞음, 모델 오류 등으로 나누는 감사 | 오답 200건 사후 감사 ([FOLLOWUP_RESULTS.md](../experiments/FOLLOWUP_RESULTS.md) T5). 감사자 간 일치 57%로 판정자 의존이 큼 |
| S. Kaufman, S. Rosset, C. Perlich (2011). *Leakage in Data Mining*. KDD. [doi](https://doi.org/10.1145/2020408.2020496) | 같은 데이터로 기준을 정하고 평가하면 성능이 부풀려짐 | 보정 표본과 평가 표본 분리, few-shot 예시 풀에서 평가 상품과 근접 중복 제외 | 최종 평가에 적용 (사전 고정 후 1회 채점) |
| F. Gilardi, M. Alizadeh, M. Kubli (2023). *ChatGPT Outperforms Crowd Workers for Text-Annotation Tasks*. PNAS. [doi](https://doi.org/10.1073/pnas.2305016120) | LLM이 크라우드 작업자보다 높은 정확도로 텍스트를 주석 | 정답 라벨이 없을 때 LLM 판정으로 초기 라벨을 만들고, 사람은 감사와 평가에 집중 | 검증하지 않음 (로드맵) |
| S. Wang et al. (2021). *Want To Reduce Labeling Cost? GPT-3 Can Help*. Findings of EMNLP. [ACL Anthology](https://aclanthology.org/2021.findings-emnlp.354/) | LLM 라벨로 학습하면 사람 라벨 대비 비용을 크게 줄일 수 있음 | 위와 같음 | 검증하지 않음 (로드맵) |
| B. Settles (2009). *Active Learning Literature Survey*. [PDF](https://burrsettles.com/pub/settles.activelearning.pdf) | 모델이 불확실한 사례를 우선 라벨링하면 적은 라벨로 성능을 높일 수 있음 | 검수 대상 우선순위를 정하는 원리 (노출 영향과 함께) | 검증하지 않음 |

### 검색과 임베딩

| 자료 | 참고한 점 | 우리가 검증한 것 |
|---|---|---|
| Google (2026). *Gemini Embedding 2* 모델 발표. [블로그](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-embedding-2/) | 실험에 쓴 후보 검색 임베딩 모델 | **채택.** 탐색 2,008건 recall@20 85.21%, 최종 평가 86.92% |
| J. Lee et al. (2025). *Gemini Embedding*. [arXiv:2503.07891](https://arxiv.org/abs/2503.07891) | 같은 계열 임베딩의 배경 자료 | — |
| Y. Zhang et al. (2025). *Qwen3 Embedding: Advancing Text Embedding and Reranking*. [arXiv:2506.05176](https://arxiv.org/abs/2506.05176) | 오픈소스 임베딩 비교군, Qwen3-Reranker-4B 재정렬기 | 임베딩 recall@20 73.75%. 재정렬기 −8.27%p로 제외 |
| L. Wang et al. (2024). *Multilingual E5 Text Embeddings*. [arXiv:2402.05672](https://arxiv.org/abs/2402.05672) | 오픈소스 임베딩 비교군 | recall@20 57.82% (small), 62.80% (base) |
| N. Reimers, I. Gurevych (2019). *Sentence-BERT*. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084), V. Karpukhin et al. (2020). *Dense Passage Retrieval*. [arXiv:2004.04906](https://arxiv.org/abs/2004.04906) | 상품과 카테고리를 같은 공간에 임베딩해 내적으로 검색하는 구조 | 위 임베딩 비교 |
| S. Humeau et al. (2020). *Poly-encoders*. ICLR. [arXiv:1905.01969](https://arxiv.org/abs/1905.01969) | 상품과 후보를 쌍마다 함께 인코딩하는 크로스인코더는 후보 수만큼 비용이 늘어남 | 재정렬기 2종 처리량: RTX 3090 한 대로 500만 건 17\~50일 |
| G. Ke et al. (2017). *LightGBM*. NeurIPS. [PDF](https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf) | 초기 설계의 학습형 1차 랭커 | **제외.** 검색 순위 특징 13개로는 검색 1위(47.06%)와 같음 |

### 운영과 배포

| 자료 | 참고한 점 | 우리가 검증한 것 |
|---|---|---|
| M. Kleppmann (2017). *Designing Data-Intensive Applications*, 11장. [사이트](https://dataintensive.net/) | 성공 결과를 저장하고 같은 작업 키는 재호출하지 않는 멱등 처리 | 검증하지 않음 (설계) |
| B. Beyer et al. (2018). *The Site Reliability Workbook*, 16장 Canarying Releases. [sre.google](https://sre.google/workbook/canarying-releases/) | 일부 트래픽에 먼저 공개하고 지표가 나빠지면 되돌리는 단계적 공개 | 검증하지 않음 (배포 계획) |
| R. Kohavi, D. Tang, Y. Xu (2020). *Trustworthy Online Controlled Experiments*. [사이트](https://experimentguide.com/) | 병렬 비교와 공개 확대 때 볼 지표 설계 | 검증하지 않음 (배포 계획) |
| G. Hinton, O. Vinyals, J. Dean (2015). *Distilling the Knowledge in a Neural Network*. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) | 큰 모델의 판단을 작은 모델로 옮기는 증류 | 검증하지 않음 (출시 후 1차 판정 교체) |

---

## 2. 비교군으로 구현한 공개 연구

최종 평가에서 같은 모델(Gemini 계열), 같은 상품으로 구현해 비교했습니다. 상세는 [비교 계획](../experiments/comparison_plan.md)과 [평가 보고서](../experiments/RESULTS.md)에 있습니다.

| 자료 | 원 접근 | 우리 구현 (바꾼 한 가지) | 우리가 검증한 것 (Shopify 1,246건) |
|---|---|---|---|
| Z. Cheng et al. (2024). Dual-Expert (Amazon). [ACL Anthology](https://aclanthology.org/2024.customnlp4u-1.22/) | 미세조정 인코더가 Top10을 추리고 LLM이 그중에서 고름 | 비교군 E3: 우리 구조에서 few-shot 예시만 뺌 | 54.33%. 예시를 넣은 기준(57.87%)보다 −3.53%p |
| K. D'Oosterlinck et al. (2024). *Infer–Retrieve–Rank*. [arXiv:2401.12178](https://doi.org/10.48550/arXiv.2401.12178), Y. Zhu, H. Zamani (2024). *ICXML*. Findings of NAACL. [doi](https://doi.org/10.18653/v1/2024.findings-naacl.134) | LLM이 라벨을 먼저 추측하고, 그 추측으로 실제 라벨을 검색한 뒤 고름 | 비교군 E4: 검색 질의를 Helium의 카테고리 추측으로. 후보 전체 교체(E4-N), 절반 교체(E4-X) | recall 86.44%, 87.48%. 기본 검색과 차이를 확인하지 못함 (가설 H3) |
| Sina Gholamian et al. (2024). EMNLP 워크숍. [ACL Anthology](https://aclanthology.org/2024.customnlp4u-1.3/) | WDC-222에서 GPT-4로 카테고리 전체 목록 판정(가중 재현율 zero-shot 89.0, few-shot 94.0)과 계층 하향 판정 | WDC 전체 222개 목록 판정(Flat-0, Flat-5), 트리 하향 탐색(E2) | WDC 500건에서 전체 목록이 Top20보다 낫다는 근거 없음. 트리 탐색은 출력 형식 문제로 비교 불가. 논문 수치는 가중 재현율이고 모델도 달라 우리 정확도와 비교하지 않음 |
| MLCommons. *MLPerf Inference v6.0, Qwen3-VL on Shopify*. [mlcommons.org](https://mlcommons.org/2026/02/vlm-inference-shopify/) | 데이터셋이 제공한 후보 8\~9개(정답 포함)에서 VLM이 고름, 계층 F1로 평가 | 계층 F1 계산식을 같은 방식으로 사용 (보류는 실패로 처리) | 우리 계층 F1 0.731. 후보 구성과 모델이 달라 MLPerf 점수와 비교하지 않음 |

---

## 3. 기업 기술 블로그와 리포트

| 출처 | 내용 | 참고한 점 | 우리가 검증한 것 |
|---|---|---|---|
| Shopify Engineering. *Leveraging Multimodal LLMs for Shopify's Global Catalogue*. [블로그](https://shopify.engineering/leveraging-multimodal-llms) | 검수자가 모델 후보를 고르거나 거절하고, 분류 트리에서 직접 찾을 수 있는 검수 화면 | 사람 검수가 모델 후보에 갇히지 않게 하는 설계 | 검증하지 않음 (검수 설계) |
| Shopify Engineering (2025). *Evolution of Product Classification at Shopify*. [블로그](https://shopify.engineering/evolution-product-classification) | VLM 추론 요청을 실시간으로 묶어 처리하며 하루 3천만 건 이상의 예측을 수행 | 대규모 추론 운영의 참고 사례. 1만 건 작업 단위와 재처리 방식은 우리 설계값 | 487건 단기 처리량 측정만 함 |
| Shopify Engineering. *Product Taxonomy at Scale*. [블로그](https://shopify.engineering/product-taxonomy-at-scale) | AI 에이전트로 분류표의 빈 곳과 혼동을 찾아 개선 | 반복되는 혼동 쌍과 "맞는 후보 없음" 상품을 모아 분류표를 정리 | 라벨 감사에서 반복 혼동 쌍 2개 확인 (WDC) |
| Amazon: Cheng et al. (2024), Yu et al. (2022) | 후보 검색과 최종 판정 분리, 거대 라벨 공간 분류 | 위 1절, 2절 참고 | 위 1절, 2절 참고 |
| Walmart: H. Shang et al. (2025). *Knowledge Distillation for Enhancing Walmart E-commerce Search Relevance Using LLMs*. WWW Companion. [arXiv:2505.07105](https://arxiv.org/abs/2505.07105) | LLM 교사 모델을 운영용 소형 모델로 증류해 배포 | 출시 후 검수 라벨과 LLM 라벨로 작은 1차 판정기를 학습 | 검증하지 않음 (로드맵) |
| NAVER D2. *상품 카테고리 자동 분류*. [블로그](https://d2.naver.com/helloworld/1264836) | 한국어 상품명에서 모델 코드를 보존하는 처리가 핵심 | 입력 정리에서 모델번호, 규격, 수량을 지우지 않고 보존 | 상세 텍스트를 빼면 −3.60%p (모델 코드 보존 자체는 따로 재지 않음) |
| Mirakl Tech (2026). *Let Products Build Their Own Taxonomy*. [블로그](https://mirakl.tech/let-products-build-their-own-taxonomy-4d1bdee450a7) | 카테고리에 속한 상품의 평균 벡터로 후보를 찾고, 작은 LLM이 고르거나 "없음"을 답하면 상위 모델이 새 카테고리를 만듦 | 카테고리 대표 벡터로 검색하는 비교군(E6a) | 실행하지 않음 |
| DoorDash (2026). *Retrieve, Match, Escalate*. [arXiv:2608.25037](https://doi.org/10.48550/arXiv.2608.25037) | LLM 라벨로 작은 판정기를 학습해 상품 쌍 연결의 1차 판정을 맡김 | 작은 1차 판정기 학습 프로토콜([protocol_student_router.md](../experiments/protocol_student_router.md)) | 실행하지 않음 (로드맵) |
| JD (2026). *Oxygen AIIC*. [arXiv:2606.28070](https://doi.org/10.48550/arXiv.2606.28070) | LLM 라벨로 속성값 판정 모델을 학습 | 위와 같음 | 실행하지 않음 (로드맵) |

DoorDash와 JD는 상품 쌍 연결, 속성값 판정이라 과제(말단 카테고리 분류)와 문제가 달라 수치를 비교하지 않습니다.

---

## 4. 데이터, 분류표, 가격

| 자료 | 쓴 곳 |
|---|---|
| Shopify. *Product Catalogue* 공개 데이터셋. [Hugging Face](https://huggingface.co/datasets/Shopify/product-catalogue) | 탐색과 최종 평가의 주 데이터 |
| Shopify. *Product Taxonomy* v2026-05. [GitHub](https://github.com/Shopify/product-taxonomy/tree/v2026-05) | 말단 11,942개 분류표, 카테고리 전체 경로 |
| WDC-222 (Web Data Commons, Mannheim). [사이트](https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/categorization/) | 외부 재현용 데이터 (사람이 검토한 라벨) |
| Google Cloud. *Vertex AI 모델 요금*. [사이트](https://cloud.google.com/model-garden/pricing) | 판정비, 임베딩 비용 계산 |
| Google Cloud. *Vertex AI 배치 추론*. [문서](https://cloud.google.com/vertex-ai/generative-ai/docs/multimodal/batch-prediction-gemini) | 배치 할인과 처리 방식 검토 |
| 한국소프트웨어산업협회(KOSA) 2026 SW기술자 임금. [itmopick](https://itmopick.com/labor-rate) | 구축비(인월) 계산 |

목록은 [초기 설계안](initial-design.md)과 [비교 계획](../experiments/comparison_plan.md)의 참고 문헌을 옮기고, 검토에서 지적된 출처 표기를 고쳐 정리했습니다.
