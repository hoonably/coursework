# 이력 기반 회귀 변이 테스트

커밋 하나에서 같은 수의 mutant를 고를 때, **부모 버전의 실행 이력과 이전 커밋에서 얻은 피드백을 주면 실제 변경과 관련된 mutant를 더 찾는가?** 선택한 mutant에 대해서는 **일부 테스트만 다시 실행해도 놓치는 관련 mutant와 잘못 재사용한 결과가 얼마나 되는가?** 두 질문을 같은 소스 버전에서 측정한다.

## 실험 단위와 정답

| 프로젝트 | 한 실험의 변경 전 → 후 | 평가 입력 |
|---|---|---|
| Coreutils | CoREBench 22개 사례를 도입 SHA로 묶은 18개 커밋. 도입 커밋의 첫 부모 → 도입 커밋 | 변경된 명령에 미리 정한 CLI 인자·표준입력·파일. 종료 코드, stdout, stderr와 파일을 만드는 명령의 최종 파일 상태를 관측 |
| Commons CSV | Defects4J Csv-1부터 Csv-16까지 16개. buggy → fixed | 부모 버전의 JUnit 4 단위 테스트. 같은 테스트 바이트코드로 두 버전을 실행해 메서드별 통과·실패를 관측 |

1. 두 버전에 모두 있는 변경된 프로덕션 파일에서 같은 함수·소스 행·열의 이항 연산자를 대응시킨다. 대상은 C의 `src/*.c`와 Java의 `src/main/java` 아래 파일이다. `== ↔ !=`, `< ↔ <=`, `> ↔ >=`, `&& ↔ ||`를 적용한 **모든 대응쌍**을 평가한다. 새로 추가되어 이전 버전에 대응 위치가 없는 코드는 모집단 밖이다.
2. 부모 mutant의 각 테스트에 대해 해당 식까지 실행이 도달했는지, 원본과 관측값이 달라졌는지 기록한다. C는 전용 파일 디스크립터, Java는 메서드마다 초기화하는 마커를 쓴다. Java의 프로젝트·테스트 클래스는 메서드마다 새 클래스 로더를 사용한다.
3. 현재 mutant 관측값이 **같은 테스트에서** 부모 mutant 및 현재 원본 양쪽과 다르면 관련성이 확인된다. 한 번이라도 이런 테스트를 찾으면 양성이다. 전체 유효 테스트를 실행해도 증거가 없으면 해당 테스트 모음에서 음성이다. 시간 초과·빌드 실패·불안정 관측으로 결론을 내릴 수 없으면 보류한다. 부모 원본은 두 번 실행하며 Java는 두 번 통과한 메서드를 사용한다.
4. 모든 후보의 변경 전후 실행을 독립적으로 두 번 수행한다. 같은 테스트에서 두 차례 모두 같은 관측값이 나온 경우에만 그 값을 정답 판정에 쓴다. 선택과 피드백에는 실제 선택해 실행한 관측만 사용한다. 이력 계측을 넣을 수 없는 C 식은 선택 이후 마커 없이 다시 빌드해 정답을 확인한다. 이때 확보한 값은 이전에 내린 결정에 되먹이지 않는다.

Coreutils는 저자 이미지에 준비된 리비전별 빌드 환경에서 변경된 프로덕션 C 파일과 헤더를 각 Git 버전의 소스로 교체해 컴파일한다. 공통 라이브러리와 설정은 해당 이미지의 빌드를 사용한다. 사례 9·18·20은 같은 도입 커밋이며 빌드 환경은 저자가 지정한 대체 리비전을 사용한다. C 입력은 이 프로젝트의 기능 테스트, Java 테스트는 부모 저장소의 단위 테스트다. 벤치마크의 결함별 사후 트리거로 fault-detection 비율을 재는 실험은 별도다.

## 세 에이전트

- **Mutant 선택**은 Qwen3-8B가 각 후보를 독립적으로 평가한다. 다음 토큰 A/B의 로짓 차이로 순위를 정한다. 입력에는 변경 diff, 변이 주변 코드, 함수 헤더, 둘러싼 분기, 피연산자와 관련된 이전 대입, 앞선 호출, 다음 문장이 들어간다. 구조 정보는 Tree-sitter로 추출한 함수 내부 근사다. 포인터 별칭이나 함수 간 데이터 흐름은 추적하지 않는다. 예산은 커밋마다 `min(10, ceil(후보 수 × 0.20))`이다.
- **테스트 선택**은 선택한 mutant마다 부모의 유효 테스트 중 25%를 올림해 실제 재실행한다. JUnit 클래스 또는 CLI 명령·옵션별로 최대 8개씩 묶고, 대표 테스트 코드나 실제 인자와 이력을 보고 묶음을 평가한다. 생략한 쌍은 부모 버전의 kill 여부를 재사용한다.
- **피드백 생성**은 해당 실행에서 얻은 함수·연산자·실행 수·변화·witness를 요약한다. 날짜가 엄격히 앞선 같은 프로젝트의 최근 세 커밋만 다음 결정에 들어간다. 현재 커밋에서 고르지 않은 mutant의 정답은 피드백 입력에서 제외한다.

`no_history`는 소스만, `raw_history`는 부모의 reach·kill 정보를 추가하고, `grouped_history`는 같은 부모 실행 패턴의 후보가 한꺼번에 선택되지 않도록 그룹별로 순번을 나눈다. `raw_scores_kill_groups`는 동일한 raw 점수로 그룹 배분 효과를 확인한다. `shuffled_groups`는 한 커밋 안에서 이력 벡터를 고정 순열로 섞는 대조군이다. `full_pipeline`은 그룹과 이전 피드백을 함께 사용한다. `plain_pipeline`은 같은 모델과 예산으로 이력 없이 선택부터 실제 재실행까지 수행한다.

모델에는 후보·테스트 문맥의 JSON 키를 정렬해 전달한다. 결과를 집계할 때 별도 선택 실험과 실제 파이프라인에서 이력 없는 모델이 받은 입력 문자열과 선택 순위가 커밋마다 일치하는지 검사한다.

무작위 100시드, 변경 위치와의 거리, 위치 중복 제한, 부모 kill 수를 함께 비교한다. `static_xgboost`는 앞선 같은 프로젝트의 판정 가능한 라벨로만 학습하는 소규모 구조 특성 기준선이다. 과거에 양성·음성이 모두 없으면 거리 순위를 사용하며 학습 여부를 커밋마다 기록한다. MuDelta 저자 공개 보충자료에는 이 코호트에 바로 적용할 학습 모델이 없어 구현 범위를 별도로 표시한다. [MuDelta 논문](https://mpapad.github.io/publications/pdfs/ICSE2021.pdf) · [저자 보충자료](https://github.com/rml464/mutantlearning/tree/617c0c5af3426b0402415e79cd49dff3586e70c5)

테스트 필터는 동일한 최종 선택에서 전체 테스트, 부모 reach 기반 재사용, kill·reach 우선순위, 이력 없는 LLM, 전체 방법을 각각 실제 실행한다. ReMT는 변경 CFG 간선과 도달 가능성을 이용해 재사용을 판정한다. 여기서 구현한 부모 reach·kill 대조군에는 그 정적 증명이 없으므로, 생략한 테스트의 재사용 오류를 실측한다. [ReMT 논문](https://lingming.cs.illinois.edu/publications/issta2012.pdf)

## 이력의 비용

두 종류의 이력이 있다. 실험에서는 각 변경의 **직전 부모 버전 전체 후보**를 실제 실행해 reach·kill 표를 먼저 만든다. 실제 CI에 이 표가 없으면 그 구축 비용도 부담해야 한다. 이와 별도로, 이전 평가 커밋에서 다음 커밋으로 넘어가는 **피드백**은 해당 정책이 실제 선택해 실행한 쌍만 사용한다. 두 프로젝트의 이력은 섞지 않는다. 평가 커밋 사이의 모든 Git 커밋을 실행한다는 가정도 두지 않는다.

## 전체 실행

Linux x86-64, `git`, JDK 17, CUDA를 사용하는 PyTorch, Python 3.12 이상이 필요하다. C 빌드는 일반 사용자의 `unshare -Ur`와 `chroot`를 사용한다. 저장소 루트에서 처음 한 번 CoREBenchx 빌드 환경을 준비한다. 실제 측정에 사용한 버전은 Skopeo 1.4.1, umoci 0.4.7, Temurin 17.0.12+7, PyTorch 2.11.0+cu129다. 이미지 다운로드는 약 3.4 GiB이고 풀어 둔 빌드 환경은 약 6.2 GiB다. [CoREBenchx 저자 이미지 설명](https://github.com/mboehme/corebenchx/tree/647e2a621e7b5e044680fae6fafdb403e4ce0428)

```bash
base=.local/datasets/mutation-selection
mkdir -p "$base"
skopeo copy docker://docker.io/mboehme/corebenchx@sha256:8dc9098b99320ffdb7aa1ee55c354874c2ee71d35091256527bc35da348663f7 "oci:$base/corebench-oci:pinned"
umoci unpack --rootless --image "$base/corebench-oci:pinned" "$base/corebench-env"
python -m pip install -r src/history_selection/requirements-model.txt
python src/history_selection/launch.py --gpus 0,1,2,3 --jobs 8 --batch 8
```

다른 곳에 푼 이미지는 `COREBENCH_ROOTFS`로 `rootfs` 경로를 지정한다. `java`, `javac`가 PATH에 없으면 `JAVA_HOME`을 설정한다. 모델은 Hugging Face의 Qwen/Qwen3-8B, 고정 revision `b968826d9c46dd6066d109eabc6255188de91218`을 사용한다. 모델·이미지를 준비한 뒤에는 오프라인 실행이 가능하다. CPU 후보 생성과 native 실행에만 필요한 의존성은 [requirements.txt](requirements.txt)에 있다.

중간 데이터는 `.local/datasets/mutation-selection/history-selection/`에 저장한다. 같은 명령으로 재개하면 검증된 단계와 mutant별 체크포인트를 재사용한다. 새 실행 결과의 기본 출력은 그 아래 `exports/<UTC 시각>/`이며 `--output`으로 다른 빈 목적지를 지정할 수 있다. CPU만 따로 점검할 때는 `python src/history_selection/run.py prepare`, `history`, `oracle` 순으로 실행한다. `--case Csv-4`나 `--case 8`로 한 커밋을 지정할 수 있다.

## 결과 읽기

실제 E2E 시간은 준비된 부모 이력과 상주 모델에서 시작해 현재 소스 문맥 생성, 추론, 현재 원본과 선택 mutant의 빌드·실행, 전체 방법의 피드백 생성까지 연속 측정한다. 부모 이력 수집과 전체 정답표 구축, GPU별 모델 로딩, 입력·출력 토큰은 별도로 기록한다. 단계별 작업시간 합은 여러 CPU와 GPU가 동시에 일한 실제 경과 시간과 다를 수 있다. 평가는 두 언어별로 분리한다.

- [전체 실행 결과](results/full-cohort/README.md)
- [커밋별 모집단·빌드 상태](results/full-cohort/commits.csv)
- [단계별 실제 시간과 토큰](results/full-cohort/timing.csv)
- [원본 실행 기록과 모델 입력](results/full-cohort/observations.tar.gz)

## 후속 실험

- [입력 순서와 부모 kill 수 대조](results/selection-robustness/README.md)에서 같은 예산으로 단순 규칙과 모델의 고유 적중을 비교하고, 절반씩 섞은 선택을 전체 테스트로 재검증했다.
- [Commons CSV의 관측 방식](results/csv-observability/README.md)에서 기존 선택을 고정하고, 일반 CSV 호출의 정상·예외 여부와 실제 읽기·쓰기 결과로 적중 수를 각각 측정했다.
- [Coreutils의 별도 CLI 입력](results/coreutils-holdout/README.md)에서 고정된 순위를 선택에 사용하지 않은 명령 인자와 표준입력으로 다시 평가했다.
- [자연어 피드백의 기여](results/feedback-content/README.md)에서 과거 실행 수치를 고정한 뒤 설명 문장만 제거하거나 같은 길이로 가린 대조를 비교했다.
- [변경된 동작에 맞춘 회귀 테스트](results/functional-contracts/README.md)에서 기존 테스트가 놓친 mutant를 확인하고, 커밋을 보고 테스트를 하나 고르는 모델과 규칙을 비교했다.
- [모델별 mutant 선택과 블라인드 예비 실험](results/model-comparison/README.md)에서 Qwen3의 세 크기, 코드 특화 모델 두 개, 부모 이력 규칙을 같은 예산으로 비교했다.
