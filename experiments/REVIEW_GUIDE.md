# Keyring 최종 평가 검토 안내

- [평가 결과](RESULTS.md) · [PDF](KEYRING_F_REPORT.ko.pdf) · [Word](KEYRING_F_REPORT.ko.docx)
- [수치 검산용 집계 JSON](f_aggregate_review.json) · [사용량 및 비용 원장](cost_ledger.csv)
- [연구 계획](paper_plan.md) · [비교 절차](comparison_plan.md) · [사전 고정 기준](preregistration/02_K_freeze.json)

보고서 이름과 사전등록 코드 대응: Top1은 임베딩 검색 1위, E3는 예시 없는 Helium, C1v2는 유사 상품 예시를 붙인 Helium, C3v2는 Decision 2 우선 후 필요 시 유사 예시 Helium으로 넘기는 방식, Decision은 Decision 2 단독이다. E4-N은 Helium의 카테고리 추측으로 검색 후보 20개를 교체하고, E4-X는 기본 검색 10개에 추측 기반 10개를 추가한다. 두 방식의 최종 판정은 C1v2와 같다. E5b-Q와 E5b-M은 Qwen과 Mixedbread 로컬 재정렬이다.

후보 포함률과 말단 정확도, 0.65 라우팅 임계와 K 자동 확정 임계, 실제 300건 실행과 전수 재생 추정을 각각 구분한다. 비교는 Shopify 1,246건과 WDC 2,484건 내부의 대응 상품을 기준으로 한다. WDC의 검색 선택은 사전등록 전 탐색의 영향을 받았다. 이미지·배치 처리량·증류와 저자 판정 대기는 완료로 보지 않는다.

집계 JSON은 이미 채점한 결과에서 표 검산에 필요한 필드만 내보낸 것이다. 유료 실행이나 정답 파일 재개방 없이 표와 수치를 검토할 수 있으나, 원자료 단위 독립 재현을 보장하지 않는다. 원문, 행별 모델 출력, 정답, 블라인드 사례와 인증 정보는 이 검토 묶음에 없다. 저장소 테스트는 python -m pytest -q tests 로 실행한다.

- [최종 평가 이후의 후속 실험](FOLLOWUP_RESULTS.md) · [후속 집계 JSON](followup_aggregate.json)
