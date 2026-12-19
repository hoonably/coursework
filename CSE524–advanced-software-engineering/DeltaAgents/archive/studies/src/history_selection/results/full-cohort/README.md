# 전체 코호트 실험

## 결과 요약

- **coreutils-18** — 같은 168개를 고를 때 이력 없는 모델은 7개, 부모 이력을 직접 제시한 모델은 10개, 그룹과 순차 피드백을 함께 쓴 모델은 14개 적중. 전체 방법이 테스트를 제한한 뒤 실제 증거까지 재현한 mutant는 10개.
- **commons-csv-16** — 같은 100개를 고를 때 이력 없는 모델은 1개, 부모 이력을 직접 제시한 모델은 0개, 그룹과 순차 피드백을 함께 쓴 모델은 0개 적중. 전체 방법이 테스트를 제한한 뒤 실제 증거까지 재현한 mutant는 0개.

Coreutils는 회귀를 도입한 변경을, Commons CSV는 버그를 수정한 변경을 평가했다. C는 고정 CLI 입력, Java는 부모 버전에서 반복 통과한 JUnit 메서드를 사용했다.

| 프로젝트 | 커밋 | 후보 | 선택 예산 합 | 두 번 확인된 관련 mutant | 판정 보류 |
|---|---:|---:|---:|---:|---:|
| coreutils-18 | 18 | 2765 | 168 | 66 | 209 |
| commons-csv-16 | 16 | 699 | 100 | 2 | 194 |

coreutils-18에서 양성을 확인한 커밋은 13/18개다. 사례 12에 확인된 양성 66개 중 39개가 있다.

commons-csv-16에서 양성을 확인한 커밋은 2/16개다. 해당 사례는 Csv-10, Csv-16다.
Csv-13에서는 변경 후 원본 테스트 결과를 확정할 수 없어 후보 112개가 모두 보류됐다 (`org.apache.commons.csv.CSVPrinterTest#testRandom`).

## Mutant 선택

선택 수와 적중 수는 커밋 합계다. Precision은 확인된 적중 수를 전체 선택 수로 나눈 하한이다. Recall은 테스트에서 관련성이 확인된 mutant 중 선택한 비율이다. 무작위 값은 100개 고정 시드의 평균이다.

| 프로젝트 | 방법 | 적중 / 선택 | Precision 하한 | 확인된 양성 Recall |
|---|---|---:|---:|---:|
| coreutils-18 | distance | 10.00 / 168 | 6.0% | 15.2% |
| coreutils-18 | distance_kill_groups | 8.00 / 168 | 4.8% | 12.1% |
| coreutils-18 | distance_site_diversity | 6.00 / 168 | 3.6% | 9.1% |
| coreutils-18 | full_pipeline | 14.00 / 168 | 8.3% | 21.2% |
| coreutils-18 | grouped_history | 13.00 / 168 | 7.7% | 19.7% |
| coreutils-18 | no_history | 7.00 / 168 | 4.2% | 10.6% |
| coreutils-18 | parent_kill_count | 13.00 / 168 | 7.7% | 19.7% |
| coreutils-18 | plain_pipeline | 7.00 / 168 | 4.2% | 10.6% |
| coreutils-18 | random_100 | 6.80 / 168 | 4.0% | 10.3% |
| coreutils-18 | raw_history | 10.00 / 168 | 6.0% | 15.2% |
| coreutils-18 | raw_scores_kill_groups | 11.00 / 168 | 6.5% | 16.7% |
| coreutils-18 | shuffled_groups | 9.00 / 168 | 5.4% | 13.6% |
| coreutils-18 | static_xgboost | 6.00 / 168 | 3.6% | 9.1% |
| commons-csv-16 | distance | 1.00 / 100 | 1.0% | 50.0% |
| commons-csv-16 | distance_kill_groups | 1.00 / 100 | 1.0% | 50.0% |
| commons-csv-16 | distance_site_diversity | 0.00 / 100 | 0.0% | 0.0% |
| commons-csv-16 | full_pipeline | 0.00 / 100 | 0.0% | 0.0% |
| commons-csv-16 | grouped_history | 0.00 / 100 | 0.0% | 0.0% |
| commons-csv-16 | no_history | 1.00 / 100 | 1.0% | 50.0% |
| commons-csv-16 | parent_kill_count | 0.00 / 100 | 0.0% | 0.0% |
| commons-csv-16 | plain_pipeline | 1.00 / 100 | 1.0% | 50.0% |
| commons-csv-16 | random_100 | 0.34 / 100 | 0.3% | 17.0% |
| commons-csv-16 | raw_history | 0.00 / 100 | 0.0% | 0.0% |
| commons-csv-16 | raw_scores_kill_groups | 0.00 / 100 | 0.0% | 0.0% |
| commons-csv-16 | shuffled_groups | 0.00 / 100 | 0.0% | 0.0% |
| commons-csv-16 | static_xgboost | 1.00 / 100 | 1.0% | 50.0% |

전체 방법과 이력 없는 모델의 커밋별 적중 수를 같은 예산에서 비교했다. 신뢰구간은 커밋을 2,000번 복원 추출해 계산한 평균 precision 차이다.

| 프로젝트 | 전체 방법 승 / 무 / 패 | 평균 precision 차이 (95% 구간, %p) |
|---|---:|---:|
| coreutils-18 | 5 / 12 / 1 | +3.9 (+0.0, +8.3) |
| commons-csv-16 | 0 / 15 / 1 | -1.6 (-4.7, +0.0) |

### 입력 순서가 달랐던 첫 실행

처음에는 저장된 계획과 즉석에서 재구성한 계획의 JSON 키 순서가 달랐다. 후보 3,464개 모두 필드의 값은 같았다. 이전 실행도 동일한 두 차례의 정답 측정으로 채점했으며, 위 주평가와 구분해 보관했다. 주평가에서는 모든 에이전트의 키 순서를 정렬하고, 같은 이력 없는 모델이 양쪽 경로에서 받은 프롬프트와 상위 선택 목록이 정확히 일치하는지 확인했다.

| 이전 입력 순서 | 이력 없는 독립 선택 | 이력 없는 E2E 선택 | 전체 방법 E2E 선택 |
|---|---:|---:|---:|
| coreutils-18 | 9 | 11 | 8 |
| commons-csv-16 | 1 | 1 | 2 |

## 테스트 선택과 실제 시간

아래 다섯 정책은 각 커밋에서 전체 파이프라인이 선택한 동일 mutant를 사용했다. 재사용 오류율은 생략한 쌍 중 이전·현재 kill 여부를 모두 확인할 수 있는 쌍에서 계산했다.

| 프로젝트 | 정책 | 재실행 / 전체 쌍 | 재사용 오류 / 판정 가능 | 발견한 관련 mutant / 선택된 양성 |
|---|---|---:|---:|---:|
| coreutils-18 | run_all | 7554 / 7554 | 0 / 0 | 14 / 14 |
| coreutils-18 | parent_reach_reuse | 4399 / 7554 | 115 / 3155 | 7 / 14 |
| coreutils-18 | kill_reach_priority | 1926 / 7554 | 145 / 5597 | 9 / 14 |
| coreutils-18 | filter_no_history | 1926 / 7554 | 105 / 5578 | 12 / 14 |
| coreutils-18 | full_pipeline | 1926 / 7554 | 85 / 5581 | 10 / 14 |
| commons-csv-16 | run_all | 18503 / 18503 | 0 / 0 | 0 / 0 |
| commons-csv-16 | parent_reach_reuse | 2712 / 18503 | 0 / 15782 | 0 / 0 |
| commons-csv-16 | kill_reach_priority | 4665 / 18503 | 2 / 13411 | 0 / 0 |
| commons-csv-16 | filter_no_history | 4665 / 18503 | 7 / 13456 | 0 / 0 |
| commons-csv-16 | full_pipeline | 4665 / 18503 | 2 / 13452 | 0 / 0 |

같은 mutant를 선택한 뒤 전체 테스트 실행과 LLM 필터를 비교했다. 필터 시간에는 테스트를 고르는 추론과 현재 원본·mutant의 빌드 및 실제 재실행이 포함된다. 중앙값은 커밋 단위다.

| 프로젝트 | 전체 테스트 | 필터 판단 + 선택 테스트 | 생략한 실행 비율 |
|---|---:|---:|---:|
| coreutils-18 | 22.5 s | 13.3 s | 74.5% |
| commons-csv-16 | 17.9 s | 19.3 s | 74.8% |

실제 E2E는 소스에서 문맥을 다시 만드는 시점부터 선택한 mutant의 빌드·테스트가 끝나는 시점까지 측정했다. 전체 방법은 피드백 생성까지 포함한다. 부모 이력 수집과 모델 최초 로딩은 별도로 기록했다.

| 프로젝트 | 이력 없는 E2E 중앙값 | 전체 방법 E2E 중앙값 | 전체 방법 E2E 합계 |
|---|---:|---:|---:|
| coreutils-18 | 23.4 s | 30.9 s | 518.8 s |
| commons-csv-16 | 23.3 s | 22.4 s | 419.3 s |

부모 실행 이력을 처음 준비하는 비용도 측정했다. 아래 시간은 커밋별 부모 버전 준비·빌드·테스트 작업시간 합의 중앙값이다. 토큰은 전체 방법을 모든 커밋에 한 번 적용한 합계다. 선택 에이전트는 A/B 점수를 한 번의 추론으로 계산한다.

| 프로젝트 | 부모 이력 준비 | mutant 선택 입력 토큰 | 테스트 선택 입력 토큰 | 피드백 입력 / 생성 토큰 |
|---|---:|---:|---:|---:|
| coreutils-18 | 355.9 s | 3,739,269 | 1,550,013 | 11,858 / 1,245 |
| commons-csv-16 | 96.2 s | 891,509 | 2,591,550 | 7,947 / 983 |

처음 수집해 최종 평가에 사용한 관측부터 마지막 재검증까지 62.3분이 걸렸다. 전체 범위로 확장한 뒤의 경과 시간은 54.3분이다. 최종 에이전트와 대조군을 포함한 102개 작업의 경과 시간은 22.8분이다. 전체 경과 시간에는 CPU·GPU 병렬 실행과 기록된 검증·재시도 구간이 포함된다.

한 테스트에서 현재 mutant의 관측값이 부모 mutant 및 현재 원본 양쪽과 다르고, 같은 후보·테스트를 독립적으로 두 번 실행했을 때 같은 관측값으로 재현된 경우 관련성을 확인했다. Java 관측값은 테스트 통과·실패이므로 출력이 바뀌어도 테스트가 통과하면 차이를 검출할 수 없다. 타임아웃과 불안정한 관측은 보류로 남겼다.

커밋별 분모와 제외 내역은 [commits.csv](commits.csv), 단계별 시간과 토큰은 [timing.csv](timing.csv), 필터별 실제 실행과 재사용 오차는 [test_filtering.csv](test_filtering.csv)에 있다. 프롬프트·답변 점수·mutant별 테스트 결과와 실행 로그는 [observations.tar.gz](observations.tar.gz)에 있다. [선택 지표](mutant_selection.csv), [커밋 단위 비교](paired-comparisons.json), [실행 환경과 무결성 해시](provenance.json)도 함께 저장했다.
