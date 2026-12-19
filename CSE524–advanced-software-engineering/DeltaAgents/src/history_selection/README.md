# Native test environment

The final study uses the Coreutils and Java runners in this directory. For the published test schedules and worker commands, see the [reproduction guide](../../reproduction/README.md).

## 전체 실행

Linux x86-64, `git`, JDK 17, CUDA를 사용하는 PyTorch, Python 3.12 이상이 필요하다. C 빌드는 일반 사용자의 `unshare -Ur`와 `chroot`를 사용한다. 저장소 루트에서 처음 한 번 CoREBenchx 빌드 환경을 준비한다. 실제 측정에 사용한 버전은 Skopeo 1.4.1, umoci 0.4.7, Temurin 17.0.12+7, PyTorch 2.11.0+cu129다. 이미지 다운로드는 약 3.4 GiB이고 풀어 둔 빌드 환경은 약 6.2 GiB다. [CoREBenchx 저자 이미지 설명](https://github.com/mboehme/corebenchx/tree/647e2a621e7b5e044680fae6fafdb403e4ce0428)

```bash
base=.local/datasets/mutation-selection
mkdir -p "$base"
skopeo copy docker://docker.io/mboehme/corebenchx@sha256:8dc9098b99320ffdb7aa1ee55c354874c2ee71d35091256527bc35da348663f7 "oci:$base/corebench-oci:pinned"
umoci unpack --rootless --image "$base/corebench-oci:pinned" "$base/corebench-env"
python -m pip install -r src/history_selection/requirements-model.txt
```

다른 곳에 푼 이미지는 `COREBENCH_ROOTFS`로 `rootfs` 경로를 지정한다. `java`, `javac`가 PATH에 없으면 `JAVA_HOME`을 설정한다. 모델은 Hugging Face의 Qwen/Qwen3-8B, 고정 revision `b968826d9c46dd6066d109eabc6255188de91218`을 사용한다. 모델·이미지를 준비한 뒤에는 오프라인 실행이 가능하다. CPU 후보 생성과 native 실행에만 필요한 의존성은 [requirements.txt](requirements.txt)에 있다.
