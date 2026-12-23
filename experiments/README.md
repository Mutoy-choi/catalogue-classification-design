# 실험 안내

이 폴더는 [README](../README.md)의 근거 자료입니다. 과제 답변(설계, 로드맵)은 README에 있고, 여기에는 그 숫자가 어디서 나왔는지가 있습니다.

## 한눈에 보기

실험은 세 단계로 진행했습니다. 단계마다 표본이 다르므로 숫자를 서로 빼서 비교하지 않습니다.

| 단계 | 답하려는 질문 | 표본 | 보고서 | 상태 |
|---|---|---|---|---|
| 1. 탐색 | 어떤 임베딩, 후보 수, 판정 모델, 프롬프트를 쓸까 | Shopify 2,008건 등 | [EXPLORATION.md](EXPLORATION.md) | 완료 |
| 2. 최종 평가 | 고른 구조가 탐색에 쓰지 않은 상품에서도 통하나 | Shopify 1,246건, WDC-222 2,484건 | [RESULTS.md](RESULTS.md) ([PDF](KEYRING_F_REPORT.ko.pdf), [Word](KEYRING_F_REPORT.ko.docx)) | 완료 |
| 3. 사후 실험 | 결론이 흔들리지 않나, 처리량, 이미지, 라벨 노이즈 | 최종 평가 표본 일부와 새 표본 | [FOLLOWUP_RESULTS.md](FOLLOWUP_RESULTS.md) | 일부 중단 |

최종 평가는 비교군, 프롬프트, 기준값을 먼저 커밋한 뒤 평가 표본을 한 번만 열어 채점했습니다. 사후 실험은 그 결과를 바꾸지 않고 따로 보고합니다.

## 사후 실험 현황

| ID | 내용 | 결과 |
|---|---|---|
| T1 | Shopify group 하나씩 빼고 재계산 | 결론 유지 |
| T2 | 실패 원인 조사 | WDC 13건은 입력 검사 차단, 트리 탐색 173건은 출력 형식 문제 |
| T3 | 온라인 처리량 | 동시 요청 32개에서 초당 19.99건 |
| T4 | 새 표본에서 합의 확정 규칙 | 1,521건 예측 후 전송 오류로 중단, 평가 정답 미개봉 |
| T5 | 오답 200건 라벨 감사 | Shopify 오답 151건: 라벨 오류 58.94%, 둘 다 틀림 17.88%, 둘 다 맞음 10.60%, 모델 오류 9.93% (Claude 판정, 저자 확인 58건) |
| T6 | WDC 222개 전체 목록 판정 | Top20과 차이 없음 |
| T7 | 대표 이미지 추가 | +0.50%p, 유의하지 않음 |
| T8 | 트리 탐색 구조화 출력 | 171/500건에서 중단 |

## 이름 대응

| 코드 이름 | 뜻 |
|---|---|
| Top1 | 임베딩 검색 1위를 그대로 사용 |
| E3 | Helium 판정, 예시 없음 |
| C1v2 | Helium 판정 + 비슷한 학습 상품 5개 |
| C3v2 | Gemini Decision 2가 먼저 판정하고, 점수가 0.65 미만이면 C1v2로 넘김 (제안 구성) |
| Decision | Gemini Decision 2 단독 |
| E4-N, E4-X | Helium의 카테고리 추측으로 후보 20개 교체 / 기본 10개 + 추측 10개 |
| E5b-Q, E5b-M | 로컬 재정렬기 Qwen3-Reranker-4B, mxbai-rerank-large-v2 |
| K, F | 기준값을 정하는 보정 표본, 한 번만 여는 평가 표본 |

## 파일 지도

**보고서**

| 파일 | 내용 |
|---|---|
| [RESULTS.md](RESULTS.md) | 최종 평가 보고서 |
| [FOLLOWUP_RESULTS.md](FOLLOWUP_RESULTS.md) | 사후 실험 보고서 (T1\~T8) |
| [HUMAN_GOLD200_AUTHOR_RESULTS.md](HUMAN_GOLD200_AUTHOR_RESULTS.md) | 저자 검토 라벨 200건 평가 |
| [POSTHOC_DECISION_CONTEXT_IMAGE_1046.md](POSTHOC_DECISION_CONTEXT_IMAGE_1046.md) | 이미지·카테고리 예시 비교 (1,046건) |
| [EXPLORATION.md](EXPLORATION.md) | 탐색 실험 상세 |
| [figures/](figures/) | 그림 1\~6: 후보 누락, 확정률-오답률, 판정 비용, 점수 보정, group 민감도, 처리량 |

**계획과 사전 고정 기록**

| 파일 | 내용 |
|---|---|
| [paper_plan.md](paper_plan.md) | 최종 평가 계획: 가설, 표본, 비교군, 분석 방법 |
| [comparison_plan.md](comparison_plan.md) | 비교군별 실행 절차와 공개 연구·기업 사례와의 차이 |
| [GOAL.md](GOAL.md) | 최종 평가 실행 지시: 완료 기준, 권한, 정지 조건 |
| [FOLLOWUP_PLAN.md](FOLLOWUP_PLAN.md) | 사후 실험 실행 지시 |
| [protocol_student_router.md](protocol_student_router.md) | 작은 1차 판정기 학습 프로토콜 (실행하지 않음, 로드맵용) |
| [preregistration/](preregistration/) | 평가 전에 커밋한 표본 해시, 기준값, 범위 수정 기록 |
| [prompts/](prompts/) | 판정 프롬프트 원문 |

**검산용 데이터**

| 파일 | 내용 |
|---|---|
| [f_aggregate_review.json](f_aggregate_review.json) | 최종 평가 집계 (상품 단위 원자료 없이 표를 다시 계산할 수 있는 건수) |
| [followup_aggregate.json](followup_aggregate.json) | 사후 실험 집계 |
| [cost_ledger.csv](cost_ledger.csv) | 단계·블록별 호출 수, 토큰, 가격표 기준 비용 |
| [results.json](results.json), [helium_e2e_results.json](helium_e2e_results.json) | 탐색 단계 집계와 예산 계산 |

**코드**

| 파일 | 내용 |
|---|---|
| [pipeline_baselines.py](pipeline_baselines.py) | 비교군 실행 (Gemini API) |
| [report_table.py](report_table.py) | 채점기: 분해 지표, 부트스트랩, McNemar, Wilson |
| [decision_eval.py](decision_eval.py) | Gemini Decision 2 요청 생성과 응답 채점 |
| `followup_*.py` | 사후 실험 통계, 처리량 측정, 확정 규칙 채점 |
| [verify_results.py](verify_results.py) | 보고서 수치 검산 |
| [posthoc_forced_assignment.py](posthoc_forced_assignment.py), [.json](posthoc_forced_assignment.json) | 보류 상품까지 모든 상품에 말단을 배정한 사후 분석 (원래 수치를 먼저 재현한 뒤 계산, API 호출 없음) |
| [../src/catalogue_demo.py](../src/catalogue_demo.py) | 초기 라우팅 프로토타입 (외부 의존성 없음) |

## 검산하는 법

Python 3.10 이상에서 추가 설치나 API 키 없이 실행됩니다.

```sh
python -m unittest discover -s tests -v
python experiments/verify_results.py
```

실험을 다시 돌리려면 Vertex AI 접근 권한(ADC)과 Shopify, WDC 원본 데이터가 필요합니다.

## 넣지 않은 것

원본 상품 데이터, 모델의 상품별 응답, 정답 라벨, 이미지, 인증 정보는 저장소에 넣지 않았습니다. 상품 단위 파일은 실행 환경의 `experiments/local/`에만 있고, 이 경로는 `.gitignore`로 제외했습니다. 비용은 가격표 기준 추정이며 실제 청구서가 아닙니다.
