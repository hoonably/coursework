# Coursework LaTeX

프로젝트별 폴더가 편집 원본입니다. TeX, 클래스, 참고문헌, 그림을 같은 폴더 구조로 유지합니다.

## Overleaf 빌드 설정

| 폴더 | Main document | Compiler | TeX Live version |
| --- | --- | --- | --- |
| `constraintrag` | `main.tex` | pdfLaTeX | 2025 |
| `delta-agents` | `main.tex` | pdfLaTeX | 2026 |
| `doyolongo` | `main.tex` | pdfLaTeX | 2025 |
| `dynalite` | `final.tex` | pdfLaTeX | 2026 |
| `gradient-optimizer` | `main.tex` | pdfLaTeX | 2025 |
| `harmony` | `main.tex` | pdfLaTeX | 2025 |
| `skip` | `main.tex` | pdfLaTeX | 2025 |
| `sorting-algorithm` | `main.tex` | pdfLaTeX | 2024 |
| `traveling-salesman` | `sample-sigconf.tex` | pdfLaTeX | 2024 |
| `ubiclaw` | `main.tex` | pdfLaTeX | 2025 |
| `vsco` | `main.tex` | pdfLaTeX | 2025 |

Overleaf의 **Main bibliography file**은 **Automatic**, 컴파일 모드는 **Normal**로 설정합니다. ZIP에는 컴파일러 설정이 들어 있지 않으므로 새 빌드 프로젝트를 만들 때 위 표를 적용합니다.

## 다른 컴퓨터에서 같은 방식으로 빌드

1. 저장소의 `latex/<project>/`에서 소스를 편집합니다.
2. 해당 폴더의 내용 전체를 ZIP으로 압축합니다. `main.tex` 또는 해당 프로젝트의 Main document가 ZIP의 최상위에 있어야 합니다.
3. Overleaf에서 **New Project → Existing project (.zip)** 으로 ZIP을 올려 빌드 프로젝트를 만듭니다. **Settings → Compiler**에서 표에 적힌 메인 문서, 컴파일러, TeX Live 버전을 지정합니다.
4. **Recompile** 메뉴의 **Clear cache and recompile**을 실행하고 PDF를 받습니다. 페이지 수, 섹션 시작 위치, 표·그림 번호를 이전 PDF와 비교한 뒤 배포본을 교체합니다.

macOS 또는 Linux에서 TSP 빌드 ZIP을 만들려면 저장소 최상위에서 다음을 실행합니다.

```sh
build_dir="$(mktemp -d)"
(cd latex/traveling-salesman && zip -qr "$build_dir/traveling-salesman.zip" .)
printf '%s\n' "$build_dir/traveling-salesman.zip"
```

최종 페이지 배치 비교에는 위 설정으로 만든 Overleaf PDF를 사용합니다. 다른 TeX Live 릴리스나 XeLaTeX·Tectonic으로 빌드하면 글꼴, 패키지, 플로트 배치가 달라질 수 있습니다.
