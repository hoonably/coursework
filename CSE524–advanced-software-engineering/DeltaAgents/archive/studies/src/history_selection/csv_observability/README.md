# Commons CSV 관측값 비교

기존 16개 커밋과 699개 대응 mutant의 순위를 고정한 뒤 일반 CSV 호출 결과로 다시 평가한다. 기존 테스트 이름이나 결함별 트리거로 입력을 선택하지 않는다. 각 형식(DEFAULT, RFC4180, EXCEL, TDF)에 평문, 빈 필드, 따옴표, 줄바꿈, 공백, 유니코드 등을 포함한 읽기 10개, 쓰기 6개, 쓰고 다시 읽기 6개를 같은 순서로 실행한다. 총 88개 호출이다.

같은 호출에서 (1) 정상 반환·예외만 관측한 경우와 (2) 실제 레코드의 필드 경계·내용, 쓰기 문자열 또는 예외 종류까지 관측한 경우를 비교한다. 기존 JUnit 단위 테스트 결과는 별도 비교한다. 두 버전의 원본과 각 mutant에 대해 독립된 두 실행이 같은 관측값을 반환한 쌍만 정답 판정에 쓴다. 통제한 자원 한도를 넘은 호출, VM 오류, 빌드 실패는 보류한다. 현재 mutant가 같은 입력에서 부모 mutant 및 현재 원본 양쪽과 다르면 관련성이 확인된다. 더 세밀한 관측에서도 모든 가능한 입력이나 실제 결함을 다룬다는 보장은 없다.

해당 실험에서 모델을 다시 학습하거나 프롬프트를 갱신하지 않는다. 기존 JUnit 이력으로 결정해 둔 선택을 새로운 입력에서 그대로 채점한다. 무작위는 커밋별 균등 추출의 정확한 기대값이다.

전체 실험과 같은 Java 17 환경에서 저장소 루트에서 실행한다.

```bash
python src/history_selection/csv_observability/probes.py --jobs 20
python src/history_selection/csv_observability/report.py --output .local/datasets/mutation-selection/csv-observability-report
```
