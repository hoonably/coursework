# DeltaAgents 시연

최종 보고서의 기본 방식은 첫 실행에서 발견한 witness만 Feedback Agent에 보냅니다. 스케줄러는 성공하지 못한 시도도 기억합니다. 화면은 한국어이며 코드와 모델 응답은 원문으로 보여 줍니다.

## 시작하기

저장된 실행은 이 폴더의 [index.html](index.html)을 브라우저에서 열면 됩니다. 파일 하나로 옮기려면 저장소 루트에서 다음 명령을 실행합니다. 결과는 로컬 전용 폴더의 `.local/DeltaAgents-preview.html`입니다.

```sh
python3 demo/hoon/export_preview.py
```

브라우저에서 로컬 서버로 열려면 `python3 demo/hoon/serve.py`를 실행하고 [로컬 데모](http://127.0.0.1:8769/hoon/)를 엽니다. 실제 API 탭에는 저장된 실행 결과가 표시됩니다.

## 10분 시연

| 시간 | 화면 | 설명할 내용 |
|---|---|---|
| 0–2분 | Overview | 두 Agent가 같은 commit을 읽고 별도 순위를 만듭니다. T75에서 M23과 M25는 둘 다 죽지만 M25만 부모 버전과 다른 결과를 냅니다. |
| 2–3분 | Replay · Commons CLI-37 | 옵션 이름 처리 코드를 확인합니다. M16은 9위에서 1위로 올랐지만 8개 witness가 모두 첫 라운드에서 나왔습니다. |
| 3–4분 | Replay · Commons CSV-16 | 부모에서 한 번도 죽지 않았던 M7이 이번에는 47개 테스트에서 드러납니다. |
| 4–6분 | Replay · Coreutils-21 | 첫 실행의 두 비교 버튼으로 ABAB와 ABAD를 대조합니다. 재정렬에서 M25가 상위 40개 밖으로 밀려나도 스케줄러가 2회 중 2회 성공을 반영해 102쌍을 더 배정합니다. |
| 6–8분 | 실제 API | 저장된 모델 응답과 빌드·테스트 기록에서 최종 witness 수와 경과 시간을 봅니다. |
| 8–10분 | 결과 요약 | Table 2에서 동일한 예산의 결과를 확인하고 Table 3에서 피드백에 보낸 기록의 크기와 발견 수를 비교합니다. |

좌우 방향키로 이동합니다. 표와 그림은 눌러서 확대하고 Esc로 닫습니다. 모델 호출 시간과 빌드·테스트 시간은 각 사례의 합계입니다. 논문의 Batch 열은 20개 commit을 병렬 처리한 단계별 경과 시간의 합입니다.

## 기록 갱신

[연구 데이터 복원](../../reproduction/README.md) 후 연구용 Python에서 실행합니다. 첫 명령은 저장된 요청 해시와 순위, 스케줄, 실제 관측을 대조하며 네트워크 호출을 차단합니다. 두 번째 명령에는 PyMuPDF가 필요합니다. 보고서의 배치가 바뀌면 잘라낼 영역을 확인합니다.

```sh
python3 demo/hoon/paper.py --build
python3 demo/hoon/extract_results.py
python3 demo/hoon/export_preview.py
```

[실행 코드](paper.py)는 연구 코드의 초기 순위, 관측 선택, 재배정, 네이티브 실행 함수를 사용합니다. Replay의 예시 기록은 paper-data.js에 있습니다. 결과 요약은 제출한 보고서의 표와 그림을 사용합니다. 기존 공개 발표용 서버는 별도의 experiment.py와 measurements.js를 계속 사용합니다.
