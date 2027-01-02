# Coursework LaTeX

프로젝트별 폴더가 편집 원본입니다. TeX, 클래스, 참고문헌, 그림을 같은 폴더 구조로 유지합니다.

From Denoising to Decisions는 [이 폴더](from-denoising-to-decisions/)에서 원본을 관리합니다. [그림과 표 생성 안내](../AI502-principles-of-deep-learning/from-denoising-to-decisions/src/report/final/figure/README.md)에 따라 결과를 갱신할 수 있습니다. 저장소 루트에서 `./AI502-principles-of-deep-learning/from-denoising-to-decisions/src/report/final/build.sh`를 실행하면 프로젝트의 `results/report-build/final.pdf`에 보고서가 생성됩니다.

## 로컬 빌드 설정

| 폴더 | Main document | Compiler | TeX Live version |
| --- | --- | --- | --- |
| `ai515-assignment1` | `main.tex` | pdfLaTeX | 제출 환경 버전 미기록 |
| `ai515-assignment2` | `main.tex` | pdfLaTeX | 제출 환경 버전 미기록 |
| `ai515-fled` | `final.tex` | Tectonic 0.17.0 | Tectonic 번들 사용 |
| `constraintrag` | `main.tex` | pdfLaTeX | 2025 |
| `delta-agents` | `main.tex` | pdfLaTeX | 2026 |
| `doyolongo` | `main.tex` | pdfLaTeX | 2025 |
| `from-denoising-to-decisions` | `final.tex` | pdfLaTeX | 2026 |
| [`global-local-synergy`](global-local-synergy/) | `0_paper.tex` | Tectonic 0.15.0 | Tectonic 번들 사용 |
| `gradient-optimizer` | `main.tex` | pdfLaTeX | 2025 |
| `harmony` | `main.tex` | pdfLaTeX | 2025 |
| `skip` | `main.tex` | pdfLaTeX | 2025 |
| `sorting-algorithm` | `main.tex` | pdfLaTeX | 2024 |
| `traveling-salesman` | `sample-sigconf.tex` | pdfLaTeX | 2024 |
| `ubiclaw` | `main.tex` | pdfLaTeX | 2025 |
| `vsco` | `main.tex` | pdfLaTeX | 2025 |

pdfLaTeX 프로젝트는 표에 적힌 TeX Live 버전을 사용합니다. 해당 버전의 `pdflatex`, `bibtex`, `latexmk`가 설치되어 있고 `PATH`에서 먼저 선택되는지 확인합니다. 이전 TeX Live 릴리스는 [TeX Live 보관소](https://www.tug.org/historic/)에서 설치할 수 있습니다.

## 로컬에서 PDF 빌드

저장소 최상위에서 실행합니다. 아래 예시는 UbiClaw이며, 다른 프로젝트는 표에 맞게 디렉터리와 메인 문서 이름을 바꿉니다.

```sh
pdflatex --version
build_dir="$(mktemp -d)"
(cd latex/ubiclaw && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$build_dir" main.tex)
printf '%s\n' "$build_dir/main.pdf"
```

`latexmk`가 참고문헌과 교차 참조에 필요한 횟수만큼 다시 빌드합니다. TeX Live에 없는 패키지가 나오면 같은 릴리스의 `tlmgr`로 설치합니다. UbiClaw가 사용하는 주요 추가 패키지는 `acmart`, `newtx`, `libertine`, `inconsolata`, `algorithms`, `algorithmicx`, `makecell`입니다.

UbiClaw 배포본과 맞추려면 ACM 클래스와 참고문헌 스타일도 [acmart 2.14 소스](https://github.com/borisveytsman/acmart/tree/e95a605018acb53aaf8d247874570511d9f4436c)에서 고정합니다. 해당 리비전의 `acmart.dtx`, `acmart.ins`, `ACM-Reference-Format.bst`를 로컬 디렉터리에 내려받고, 그 디렉터리에서 `latex -halt-on-error acmart.ins`를 실행합니다. 위 빌드 명령을 실행하기 전에 이 디렉터리의 절대 경로를 지정합니다.

```sh
acmart_dir=/absolute/path/to/acmart-2.14
export TEXINPUTS="$acmart_dir:"
export BSTINPUTS="$acmart_dir:"
```

배포 전에 이전 PDF와 페이지 수, 섹션 시작 위치, 그림·표 번호, 링크를 비교합니다. 빌드 중간 파일은 임시 디렉터리에 두고, 검증한 PDF만 프로젝트 문서와 사이트에 반영합니다. UbiClaw는 프로젝트의 `docs/report.pdf`와 사이트의 `docs/projects/ubiclaw/assets/report.pdf`에 같은 PDF를 사용합니다.

FLED 제출본은 Tectonic 0.17.0으로 컴파일했습니다. 위에서 만든 `build_dir`을 사용해 저장소 루트에서 `(cd latex/ai515-fled && tectonic --outdir "$build_dir" final.tex)`을 실행합니다.

## LaTeX 실습 자료

[SmartSole 예시 PDF](practice/smartsole/latex_practice_answer.pdf)는 UAI Lab의 ACM 양식 실습 자료입니다. [원래 실습 안내서](practice/smartsole/README.txt), 예제 표와 그림을 함께 보관합니다. 안내서에 나오는 전체 실습 템플릿은 포함되어 있지 않습니다.
