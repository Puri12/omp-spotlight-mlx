# omp-spotlight-mlx

[omp](https://omp.sh)가 파일, 검색 결과, 테스트 로그를 줄일 때 질문에 필요한 줄을 찾는 로컬 랭커입니다. [Sunbeam 1 Tiny](https://huggingface.co/alexandernicholson/sunbeam-1-tiny)를 Apple Silicon에서는 MLX와 Metal로, [Intel Arc](#intel-arclinux에서-쓰기)에서는 PyTorch XPU로 실행합니다. 문장을 생성하지 않고 입력 순서대로 줄마다 점수를 돌려줍니다.

**Mac의 추천 모델은 `mlx-sunbeam-medium-4bit`입니다.** M5 Pro에서 새 문서 161건의 응답시간 중앙값은 232.68ms였습니다. 같은 문서에 다른 질문을 하면 저장해 둔 문맥을 재사용해 별도 측정에서 13.15ms가 걸렸습니다. 새 문서까지 24.29ms 안에 처리하려던 목표에는 도달하지 못했습니다.

> Sunbeam 원본과 이식한 부분에는 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)이 적용됩니다. 비상업적 용도로만 사용하세요. 원본 모델 가중치는 저장소에 포함하지 않습니다.

## Intel Arc(Linux)에서 쓰기

이 브랜치는 원본을 수정해 Intel Arc GPU에서도 같은 모델을 실행합니다. PyTorch XPU를 쓰며 MLX와 Metal은 필요 없습니다. ThinkPad E14 Gen 7(Core Ultra 7 258V, Arc 130V/140V, 메모리 30GB 공유), Omarchy에서만 확인했습니다.

```sh
uv sync --locked
uv run --frozen arc_runtime.py
uv run --frozen server.py
```

- Linux의 기본 모델은 `sunbeam-medium`입니다. 더 빠른 `sunbeam-low`, 품질 차이를 재지 않은 `sunbeam-high`와 기존 Qwen, Granite 모델도 고를 수 있습니다. 첫 실행에서 원본 가중치 5.3GB를 내려받습니다.
- `arc_runtime.py`는 시스템에 Intel compute 런타임이 없을 때만 Arch 패키지를 받아 pacman 서명을 확인하고 `~/.cache/omp-local-spotlight/intel-gpu`에 풉니다. sudo나 시스템 설치가 필요 없고, 이 폴더를 지우면 되돌아갑니다. 다른 배포판에서는 `intel-compute-runtime`과 Level Zero loader를 직접 설치하세요.
- 확장으로 쓰면 위 과정이 자동으로 실행됩니다.
- x86_64 Linux에서는 XPU용 PyTorch를 설치하므로 이 브랜치는 Linux의 NVIDIA GPU를 지원하지 않습니다.

### Arc 측정 결과

[표준 평가](calibrate.py) 161건을 매번 새 문서로 잰 값입니다. 토큰 수 중앙값은 2,940입니다.

| 모델 | Recall@25% | 함수 찾기 | 한 줄 찾기 | 로그 오류 찾기 | 중앙값 / 최대 | PyTorch 메모리 최대 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`sunbeam-medium`](bench/results/model-sunbeam-medium-arc.json) (기본) | 92.8% | 90.8% | 90.2% | 100.0% | 579 / 1,850ms | 1.85GB |
| [`sunbeam-low`](bench/results/model-sunbeam-low-arc.json) | 90.7% | 90.0% | 85.2% | 100.0% | 364 / 805ms | 1.40GB |

같은 PC의 omp 19.8.6과 omo 5.1.193에서 새 세션을 열어 잰 값입니다. 명령마다 한 번씩만 실행했으므로 평균 절감률이 아닙니다. 토큰은 omp가 기록한 값과, omo는 Qwen3 토크나이저로 센 값이라 두 도구끼리 비교할 수 없습니다.

| 도구 출력 | omp 원본 → 전달 | omp 절감률 | omo 원본 → 전달 | omo 절감률 |
| --- | ---: | ---: | ---: | ---: |
| 오류가 섞인 빌드 로그 264줄 | 4,570 → 908 | 80.1% | 5,216 → 1,581 | 69.7% |
| `server.py` 전체 | 2,990 → 633 | 78.8% | 3,060 → 926 | 69.7% |
| `grep` 결과 602줄 | 14,065 → 506 | 96.4% | 10,963 → 2,739 | 75.0% |
| 짧은 `git log` | 37 → 37 | 0% | 42 → 42 | 0% |

602줄 `grep`은 긴 입력 처리를 고치기 전에 단독으로 채점했을 때 3.4초가 걸렸습니다. 다른 세션 세 개와 동시에 채점했을 때는 5초 제한을 넘어 omp가 랭킹 없이 잘랐고, 모델이 답을 찾지 못했습니다.

여러 단계를 거치는 작업도 비교했습니다. 심어 둔 버그 고치기, 900줄 로그 세 개에서 원인 찾기, 코드 조사를 랭킹을 켜고 끈 새 세션에서 2번씩, 모두 24회 실행했습니다. 모델은 Claude Haiku 5.5이고 장기 기억은 껐습니다. 24회 모두 성공했고 채점 실패는 없었습니다.

| 합계(도구마다 켬 6회, 끔 6회) | omp 끔 → 켬 | omo 끔 → 켬 |
| --- | ---: | ---: |
| 새로 읽은 입력 토큰 | 47,073 → 27,281 (−42%) | 405,164 → 96,291 (−76%) |
| 캐시에서 다시 읽은 토큰 | 288,571 → 328,660 (+14%) | 939,797 → 664,228 (−29%) |
| 모델 호출 | 27 → 29 | 28 → 24 |
| 걸린 시간 | 187 → 216초 | 241 → 191초 |

omo의 감소는 거의 모두 로그 과제에서 나왔습니다. 소스 코드를 읽은 결과는 줄이지 않으므로 다른 두 과제의 차이는 실행마다 달라지는 폭으로 봐야 합니다. 횟수가 적어 통계적으로 확정할 수 있는 결과는 아닙니다.

### omo에서 쓰기

omo에는 Spotlight가 없어 [`omo.ts`](omo.ts)가 같은 서버로 긴 도구 출력을 직접 줄입니다. `uv sync --locked`와 `arc_runtime.py`를 먼저 실행하고 확장 폴더에 링크하세요. 링크를 지우면 해제됩니다.

```sh
ln -s "$PWD/omo.ts" ~/.omo/agent/extensions/local-spotlight.ts
```

- 6,000자와 40줄이 넘는 `eval`, `bash`, `grep` 등의 결과만 줄입니다. `read`는 로그류 파일(`.log`, `.txt`, `.jsonl` 등)을 통째로 읽을 때만 줄입니다. 다른 파일은 편집에 원문이 필요하기 때문입니다. eval 코드가 안에서 부른 도구의 결과도 줄이지 않습니다.
- 원문은 `~/.cache/omp-local-spotlight/omo`에 7일 동안 보관하고 줄인 출력 끝에 경로를 적습니다. 채점하지 못하면 원문을 그대로 전달합니다.
- 세션 안에서 `/local-spotlight on|off|status`로 끄거나 절감률을 볼 수 있습니다.

omp는 기본으로 출력의 5%를 원문으로 보내고 15%를 채점하지 않습니다. 모두 채점하려면 다음을 실행하세요.

```sh
omp config set spotlight.experiment.holdout 0
omp config set spotlight.experiment.scoreFree 0
```

### Arc에 맞춘 부분

- [`sunbeam_torch.py`](sunbeam_torch.py): 원본 PyTorch 추론을 고쳤습니다. oneDNN은 처음 보는 텐서 모양마다 커널을 컴파일하므로 입력을 몇 가지 길이로 맞추고 채운 자리는 가립니다. 문서 계산은 질문과 분리해 같은 문서에서 재사용합니다. 3.5GB의 토큰 표는 디스크에 두고 필요한 행만 읽습니다. 12,000토큰이 넘는 입력은 Low와 같은 앞쪽 10개 층만 쓰고, 질문에 시각이 없으면 날짜와 시각을 빼고 채점합니다. 900줄 로그가 7초에서 1.9초로 줄었습니다.
- [`arc_runtime.py`](arc_runtime.py): 컴파일한 커널을 디스크에 보관하고, 해제한 버퍼를 드라이버가 쥐고 있지 않게 합니다. 이 기기에서 문서 18건 뒤 GPU 메모리가 3.2GB에서 1.9GB로 줄었고 문서당 시간은 조금 늘었습니다.
- 원본 추론과 10개 문서를 비교했을 때 Medium의 Recall은 모두 같았습니다. 점수 차이는 최대 0.03이었고, 한 문서에서는 1위 줄이 달랐습니다.

## 로그 한 개로 실행하기 (Apple Silicon)

Apple Silicon Mac과 [uv](https://docs.astral.sh/uv/)가 필요합니다. 저장소의 `.python-version`은 실험에 사용한 Python 3.11을 선택합니다. 다음 명령은 저장소 루트에서 실행합니다. 처음에는 Hugging Face에서 원본 모델 약 5.3GB를 내려받고 4비트 파일을 만듭니다. 다운로드와 변환 시간은 아래 추론 수치에 포함하지 않았습니다.

```sh
uv run --python cpython-3.11-macos-aarch64-none --script inference_mlx.py --effort medium --4bit \
  --query 'What prevented login?' --file /dev/stdin <<'EOF'
connected
JWT expired: login failed
finished
EOF
```

실행 예시에서는 두 번째 줄만 남았습니다.

```text
Sunbeam 1 Tiny (medium) | max_ev=0.7346 | kept 1/3 lines
   2 [0.83] | JWT expired: login failed
```

`--file`에 실제 로그 경로를 넣어도 됩니다. `--effort`는 `low`, `medium`, `high` 중 하나입니다. CLI 기본값은 `high`와 BF16입니다. 위 명령은 Medium과 4비트를 명시합니다. 변환한 파일은 `$XDG_CACHE_HOME/omp-local-spotlight`에 저장하며 기본 경로는 `~/.cache/omp-local-spotlight`입니다.

## omp에서 사용하기

기존 `omp-local-spotlight-ranking`과 설정 키와 포트가 같습니다. 두 확장을 동시에 활성화하지 마세요. 기존 설정은 그대로 읽으며, 새 설치에서는 로컬 랭킹이 꺼져 있고 모델 기본값은 `qwen3-1.7b`, Linux에서는 `sunbeam-medium`입니다.

```sh
omp plugin link "$PWD"
omp plugin doctor
```

새 omp 세션에서 모델을 먼저 선택하고 랭킹을 켭니다. Linux에서는 첫 줄의 모델을 `sunbeam-medium`으로 바꾸거나 생략합니다.

```text
/local-spotlight-ranking mlx-sunbeam-medium-4bit
/local-spotlight-ranking on
/local-spotlight-ranking status
```

`/settings`의 **Tools → Local Spotlight Ranking: Model**에서도 선택할 수 있습니다. `from next session`이 보이면 새 세션을 시작합니다. `spotlight-ranking: local`을 확인하세요. omp의 Spotlight 연동에는 Stencil 인증이 필요할 수 있습니다. 독립 CLI는 Stencil을 사용하지 않습니다.

로컬 모델을 선택하고 선호 서버 주소를 비워 두면 이 Mac에서 채점합니다. 클라우드 모델이나 원격 선호 서버를 선택하면 도구 출력이 해당 서버로 전송됩니다. `/local-spotlight-ranking off`는 확장만 끕니다. omp 자체의 Spotlight Experiment가 켜져 있으면 Stencil을 사용할 수 있습니다.

### HTTP 서버를 따로 확인하기

확장이 같은 포트에서 서버를 실행 중이면 별도 서버를 시작하지 마세요. 첫 번째 터미널에서 실행합니다.

```sh
uv sync --locked --python cpython-3.11-macos-aarch64-none
uv run --frozen python -c 'import platform; print(platform.machine())'
uv run --frozen server.py --model mlx-sunbeam-medium-4bit
```

두 번째 명령은 `arm64`를 출력해야 합니다. `x86_64`라면 Rosetta가 아닌 네이티브 터미널에서 위의 `uv sync`부터 다시 실행하세요.

`ready on http://127.0.0.1:8791/v1/spotlight`가 나오면 다른 터미널에서 `uv run --frozen smoke.py`를 실행합니다. 이 검사는 긴 입력의 정답 순위와 시간 초과 뒤 복구를 확인합니다. CLI는 문서 전체를 한 번에 채점하지만 서버는 긴 입력을 토큰 창으로 나누고 요청 기한을 적용합니다.

## 무엇을 측정했나

측정 장치는 Apple M5 Pro, 런타임은 MLX 0.33.0입니다. [측정 요약과 소스 해시](bench/results/sunbeam-original-g32-queue-headroom-audit.json)에 사용한 모델은 Medium 4비트입니다. 별도 학생 모델로 요청을 보내거나 입력 일부를 생략하지 않았습니다.

| 측정 | 결과 | 근거 |
| --- | ---: | --- |
| 워밍업 후 새 문서 161건, 중앙값 / p95 | 232.68 / 463.00ms | [워커 응답별 기록](bench/results/sunbeam-original-g32-worker-queue-headroom.json) |
| 같은 문서에 다른 질문 25건, 중앙값 | 13.15ms | [동일 프로세스 측정](bench/results/sunbeam-original-g32-queue-headroom-coeval.json) |
| 같은 질문을 다시 보낸 25건, 중앙값 | 12.05ms | [동일 프로세스 측정](bench/results/sunbeam-original-g32-queue-headroom-coeval.json) |
| 정순·역순 384회 중 응답 직후 물리 메모리 최대 | 156.91MB | [반복 측정](bench/results/sunbeam-original-g32-queue-headroom-repeat.json) |
| 여러 검증 실행에서 관측한 응답 직후 최대 | 156.99MB | [종합 결과](bench/results/sunbeam-original-g32-queue-headroom-audit.json) |
| 계산 중 MLX 활성 메모리 피크 | 326.09MB | [요청별 피크](bench/results/sunbeam-original-g32-queue-headroom-coeval.json) |

시간은 부모 프로세스가 워커에 요청한 뒤 결과를 받을 때까지입니다. 워커 통신을 포함하며 HTTP 왕복 시간은 제외합니다. 후속 질문 측정은 별도 실행이므로 새 문서 성능과 섞지 않았습니다.

물리 메모리는 응답을 받은 직후 macOS가 보고한 **추론 워커 한 프로세스**의 `ri_phys_footprint`입니다. HTTP 리스너, 파일 캐시, 전체 시스템 사용량과 다릅니다. MLX 피크는 계산 중 활성 배열 기준입니다. 두 값은 합산하지 않습니다. 표의 MB는 10⁶바이트입니다. 150MiB는 워커가 Metal 큐를 회수하기 시작하는 기준이며 메모리 상한을 보장하지 않습니다.

### 모델과 양자화 비교

`Recall@25%`는 점수가 높은 상위 25%의 줄을 남겼을 때 정답 줄 중 얼마나 남는지 나타냅니다. 문서별 비율을 평균했습니다. 예를 들어 정답 줄 4개 중 3개가 남으면 그 문서의 값은 75%입니다. 토큰 절감률이나 에이전트의 작업 성공률과는 다릅니다.

| 실험 | Recall@25% | 중앙값 |
| --- | ---: | ---: |
| [MiniCPM5 1B BF16](bench/results/model-mlx-minicpm5-1b-bf16.json) | 68.32% | 198.35ms |
| [Qwen3 1.7B 8비트](bench/results/model-mlx-qwen3-1.7b-8bit.json) | 88.86% | 471.92ms |
| [Qwen3 1.7B 4비트](bench/results/model-mlx-qwen3-1.7b-4bit.json) | 85.29% | 447.19ms |
| [Sunbeam Low 4비트, 그룹 64](bench/results/model-mlx-sunbeam-low-4bit.json) | 90.28% | 176.90ms |
| [Sunbeam Medium 4비트, 그룹 64](bench/results/model-mlx-sunbeam-medium-4bit.json) | 91.61% | 242.91ms |
| [Sunbeam High 4비트, 그룹 64](bench/results/model-mlx-sunbeam-high-4bit.json) | 91.38% | 359.33ms |
| [Sunbeam Medium 4비트, 그룹 32, 현재 워커](bench/results/sunbeam-original-g32-queue-headroom-quality.json) | 92.20% | 237.61ms |

위 표는 같은 161개 평가 입력을 사용한 과거 실험과 최종 품질 검증을 모은 것입니다. 모델별 질문 형식과 실행 경로가 달라 시간 차이를 양자화만의 효과로 해석할 수 없습니다. 마지막 행은 품질 검증 실행의 시간이며 위의 워커 속도 전용 실행과 구분했습니다.

[최종 품질 검증](bench/results/sunbeam-original-g32-queue-headroom-quality.json)에서 표준 161건은 92.20%, JS·TS·검색·JSON·오류 로그 160건은 80.44%였습니다. 최적화 전의 **같은 그룹 32 모델**과 비교하면 321건 모두 1위와 Recall이 같았습니다. 최대 점수 차이는 `2.98e-7`이었습니다. BF16 원본과 모든 점수가 같다는 뜻은 아닙니다.

### 메모리를 더 쓰면 얼마나 빨라지나

별도 실험에서 문서 30개를 골라 같은 순서와 질문으로 비교했습니다. 추가 메모리는 앞쪽 4개 층의 가중치 매핑을 유지하고 GPU 임시 버퍼를 요청 사이에 96MiB 더 보관하는 데 썼습니다. 아래 수치는 해당 비교의 중앙값이며 제품 설정으로 제공하지 않습니다.

| 입력 | 기본 | 추가 메모리 사용 |
| --- | ---: | ---: |
| 일반 문서 첫 질문 | 246.50ms | 239.67ms |
| 일반 문서 후속 질문 | 11.51ms | 9.16ms |
| JS 계열 출력 첫 질문 | 245.97ms | 254.51ms |
| JS 계열 출력 후속 질문 | 19.23ms | 17.24ms |

응답 직후 관측한 최대 물리 메모리는 일반 문서에서 156MB에서 254MB로, JS 계열에서 155MB에서 258MB로 늘었습니다. 새 문서의 속도 차이는 반복 측정의 변동 범위 안이었습니다. 매번 다른 출력을 채점하는 용도에서는 기본 설정을 유지했습니다. 이 비교는 임시 워커에서 실행했으며 개별 요청 기록은 배포본에 포함하지 않았습니다.

## 어떤 최적화를 남겼나

- [양자화와 가중치 로딩](sunbeam_pack.py): 선형층 가중치 32개마다 배율과 오프셋을 네 번 반복해 맞춥니다. 임베딩은 해당 문서가 쓰는 행만 읽습니다. 원본 체크포인트를 덮어쓰지 않습니다.
- [MLX 실행](sunbeam_mlx.py)과 [Metal 커널](sunbeam_gates.py): 지원하는 M5 Pro 경로에서 두 FFN 투영이 입력을 공유합니다. BF16 반올림을 유지하고 마지막 줄별 점수는 FP32로 계산합니다.
- [문서 캐시](sunbeam_kv.py)와 [워커](sunbeam_worker.py): 같은 문서의 질문이 바뀌면 문서 계산을 재사용합니다. 긴 문서의 전역 키와 값을 무손실로 압축합니다. 워커가 메모리 회수 기준을 넘으면 문서는 남기고 명령 큐를 교체합니다.
- [별도 MPSGraph 비교](bench/results/sunbeam-original-g32-queue-headroom-mpsgraph-dual.json): 두 투영의 가중치를 미리 합쳐도 중앙값은 8.04ms였습니다. 활성화까지 포함한 기존 융합 커널은 6.49ms여서 유지했습니다.

새 문서의 병목은 전체 토큰에 대한 행렬곱입니다. [입력별 연산량](bench/results/sunbeam-original-g32-coeval-matrix-work.json)을 기준으로 24.29ms 안에 끝내려면 중앙값 기준 약 145TFLOPS가 필요합니다. [실제 장치에서 측정한 BF16 처리량](bench/results/sunbeam-original-g32-tileaff-device-audit.json)은 약 31TFLOPS였습니다. 이는 실측 비교이며 하드웨어의 이론적 한계는 아닙니다.

## 결과 확인과 재실행

기록된 시간과 메모리, 워커와 추론 모듈의 SHA-256을 확인하려면 아래 명령을 실행합니다. 가중치를 다운로드하지 않습니다.

```sh
python3 - <<'PY'
import hashlib, json, statistics
from pathlib import Path
p = Path('bench/results')
a = json.loads((p / 'sunbeam-original-g32-queue-headroom-audit.json').read_text())
w = json.loads((p / 'sunbeam-original-g32-worker-queue-headroom.json').read_text())
for path, digest in a['module_sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
print('fresh p50 (ms):', statistics.median(x['ms'] for x in w['measurements']))
print('max observed (MB):', round(a['max_observed_mb'], 2))
for name, run in a['quality'].items():
    print(name, run['n'], f"{run['quality']['all']['recall']:.2%}")
PY
```

표준 평가를 직접 실행하려면 `uv run --frozen calibrate.py mlx-sunbeam-medium-4bit`를 사용합니다. 이 명령은 `bench/results/model-mlx-sunbeam-medium-4bit-optimized.json`을 덮어씁니다. 별도 워커의 응답 메모리나 JS 평가 자료를 다시 생성하는 명령은 아닙니다. 원래의 JS 입력 모음은 이 저장소에 포함하지 않았습니다.

## 출처와 라이선스

- [Snazzie/omp-local-spotlight-ranking](https://github.com/Snazzie/omp-local-spotlight-ranking/tree/b4ca1c184d9fe8797e60cfa8ed6656d58b0b305a)의 확장과 로컬 서버를 기반으로 만들었습니다. 원본의 [MIT 저작권 고지](LICENSE)를 보존했습니다.
- [Alexander Nicholson의 Sunbeam 1 Tiny](https://huggingface.co/alexandernicholson/sunbeam-1-tiny/tree/a6d6fd088b6dd351fcf74deec42318e86d4e2c72)와 [원본 추론 코드](https://huggingface.co/alexandernicholson/sunbeam-1-tiny/blob/a6d6fd088b6dd351fcf74deec42318e86d4e2c72/inference.py)를 MLX와 PyTorch XPU(`sunbeam_torch.py`)로 이식하고 수정했습니다. 모델, 이식 코드와 파생물에는 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 조건을 따릅니다. 원본의 MIT 고지가 이 조건을 대체하지 않습니다.
- 모델 구조는 [MLX LM의 Gemma 4 구현](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/gemma4_text.py)을, 융합 커널의 열 배치는 [ippon의 qgemm](https://github.com/sqwishai/ippon/blob/2d6e588d3ec4677a62c30a3bff6d24ccea5debf5/src/ippon/kernels/qgemm.py)을 참고했습니다.
- `sunbeam_student.npz`와 `sunbeam_evaljs.npz`는 별도 Adaptive 실험용 소형 파일입니다. 위의 Medium 4비트 경로에서는 사용하지 않습니다.
