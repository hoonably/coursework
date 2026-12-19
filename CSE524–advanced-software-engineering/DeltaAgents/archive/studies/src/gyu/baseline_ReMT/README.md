# ReMT baseline

Zhang et al.의 *Regression Mutation Testing* (ISSTA 2012) §4를 재현한 Python 3.10+ 구현이다. 이전·현재 버전의 CFG를 비교해 변이체를 매핑하고 위험 간선을 찾는다. 현재 버전에서 변이 위치를 방문하지 않은 테스트는 실행 대상에서 제외한다. 이전 실행 결과는 이전 무변이 trace가 첫 변이 위치에 도달할 때까지 위험 간선을 지나지 않고, 테스트 진입점에서 해당 위치를 거쳐 위험 간선까지 갈 수 있는 호출·복귀 정합 경로가 없을 때 재사용한다. [저자 공개 논문](https://lingming.cs.illinois.edu/publications/issta2012.pdf)

CFG, 무변이 실행 trace, 변이체 목록은 입력으로 받는다. 변이체 생성, CFG 추출, 계측 및 테스트 실행은 대상 프로젝트의 도구와 runner가 담당한다. 결과 재사용의 정확도는 입력 CFG에 실제 가능한 제어 흐름과 코드 변경이 반영되었는지에 달려 있다. 예외, 동적 디스패치, 테스트 준비·정리 코드를 사용하는 프로젝트는 해당 흐름도 CFG에 포함해야 한다. 지원 범위는 CFG 노드에 대응하는 문장 단위 변이다.

## 실행

```powershell
cd baseline_ReMT
python remt.py input.json --runner python runner.py
python remt.py input.json --partial --mtp --runner python runner.py
python -B -m unittest discover -s . -p "test_remt.py"
```

기본 모드는 전체 행렬을 계산한다. `--partial`은 재사용된 결과나 실행 결과에서 첫 kill을 얻으면 그 변이체의 추가 실행을 생략한다. `--mtp`는 partial 모드에서 이전 버전의 kill 여부와 현재 무변이 trace의 변이 위치 방문 횟수를 차례대로 비교해 우선순위를 정한다. 동률이면 입력에 적힌 테스트 순서를 사용한다.

Runner는 실행이 필요한 각 쌍에 대해 표준 입력으로 `{"mutant": "m0", "test": "testA"}`를 받는다. 현재 버전에 지정된 변이를 적용하고 해당 테스트를 실행한 뒤 표준 출력에 `K`(kill) 또는 `N`(survive)를 출력하고 종료 코드 0을 반환한다. 로그는 표준 오류로 보낸다. Runner 실패나 `--timeout` 초과 시 CLI가 오류로 종료한다.

## 입력 형식

```json
{
  "current": {
    "nodes": {"entry": "testA:entry", "n1": "return x + 1"},
    "edges": [{"id": "e1", "source": "entry", "target": "n1", "label": "next"}],
    "tests": {"testA": {"root": "entry", "trace": ["e1"]}},
    "mutants": {
      "m0": {"node": "n1", "operator": "AOR", "location": "0", "replacement": "-"}
    }
  }
}
```

- `old`를 추가할 때는 `current`와 같은 형식을 사용한다. `history`에는 이전 출력의 `matrix`를 넣는다. 첫 실행에서는 둘 다 생략한다.
- `nodes` 값은 문장의 의미 있는 변경을 구분하는 비교 문자열이다. 버전 간 노드 및 간선 ID는 달라도 된다. `label`은 분기, 예외, 디스패치 대상 등 제어 흐름을 구분하는 비교 문자열이다.
- 프로시저 내부 간선은 기본값인 `kind: "normal"`을 사용한다. 호출과 복귀는 각각 `kind: "call"`, `kind: "return"`과 동일한 `site`를 사용한다. `site`는 호출 위치를 나타내며 버전 간 동일한 호출에서 유지한다. 한 출발 노드 안에서 `(label, kind, site)`가 중복되면 안 된다.
- `trace`는 진입점에서 시작하는 무변이 실행의 순서 있는 간선 ID 목록이다. 반복 방문은 그대로 기록한다. 현재 테스트에는 trace가 필수다. 이전 테스트의 trace가 없으면 해당 테스트의 결과는 재사용하지 않는다.
- `location`은 한 CFG 노드 안에서 변이 위치를 식별한다. `operator`, `location`, `replacement`는 문자열이며 같은 변이에 대해 버전 간 동일해야 한다.

출력에는 `matrix[mutant][test]`와 쌍 개수 `executed`, `reused`, `uncovered`, kill된 변이체 수 `killed`가 포함된다. 행렬 값 `E`는 위치 미방문, `U`는 미실행, `K`는 kill, `N`은 survive다.
