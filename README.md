# Reality2Craft

[M-22.1 recovery snapshot](docs/M22_1_FAILED_CONDITION_RECOVERY.md) records the final 45/45 validation after the original 43/45 first pass.

M-22 compares nine R64 conditions across five buildings. [Study and metrics](docs/M22_GENERALIZATION_EXPERIMENT.md) · [Image gallery](docs/results/galleries/m22-generalization/README.md)

[공개 실험 이미지 아카이브](docs/results/README.md)에서 Baseline, Agent 비교, 진단·실패 사례, 실제 Minecraft 스크린샷을 볼 수 있습니다. [실험 결과 공개 기준](AGENTS.md)

Method 02는 참조 이미지와 초기 블록을 관찰하고, 검증된 영역에서 재질·기능 블록·내부 공간을 편집합니다. [Semantic and Functional Agent](docs/LLM_AGENT_METHOD.md) · [Seem Kirke 및 합성 건물 검증](docs/LLM_AGENT_TEST_REPORT.md)

실험 실행기는 같은 초기 BlockData를 공유하는 Baseline과 기존 Agent의 오프라인 Adapter를 제공합니다. WSL의 `reality2craft` 환경에서 `python -m scripts.run_experiment --scene demo-building --method baseline --resolution 64 --backend cpu`로 실행합니다. [실험 프레임워크](docs/EXPERIMENT_FRAMEWORK.md) · [비교 프로토콜](docs/EXPERIMENT_PROTOCOL.md)

GPU 서버의 복원 결과를 로컬 Minecraft 블록으로 변환하려면 [Gaussian PLY 연동](docs/GAUSSIAN_INTEGRATION.md)과 [GPU 결과 전송](docs/GPU_LOCAL_TRANSFER.md)을 참고하세요.

메타버스컴퓨팅 기말 프로젝트입니다. 공개 멀티뷰 사진을 입력으로 받아 3D Gaussian Splatting(3DGS)으로 건축물을 복원하고, 추출한 기하·시각 정보를 바탕으로 외관과 내부를 Minecraft에 재현하는 것을 목표로 합니다. 3DGS 복원은 별도 GPU 환경에서 수행하고, 로컬 WSL에서는 CPU 기반 데이터 처리와 OpenAI API 연동을 개발합니다.

현재는 Python 개발 환경과 오프라인 검증을 제공합니다.

## WSL 환경 설치 및 검증

Ubuntu 터미널을 열고 프로젝트 루트에서 실행합니다.

```bash
cd /mnt/c/Users/user/Desktop/metaverse
bash setup.sh
bash check_env.sh
```

`setup.sh`는 기존 Linux Conda를 찾아 재사용합니다. 없으면 공식 Miniforge 설치 파일과 SHA-256을 내려받아 검증한 뒤 `~/miniforge3`에 설치합니다. `environment.yml`을 사용해 Python 3.11 환경 `reality2craft`를 생성하거나 갱신합니다. 갱신 시 기존 환경을 삭제하거나 추가 패키지를 정리하지 않습니다. `CONDA_EXE`에 사용자 지정 Linux Conda 실행 파일을 지정할 수 있습니다. 패키지는 conda-forge를 우선 사용합니다. GDPC, MCSchematic 및 conda-forge에 아직 없는 OpenAI SDK 릴리스는 Conda 환경 안에서 pip로 설치합니다.

`check_env.sh`는 Python 버전, 의존성 충돌, 필수 패키지 import, PLY 입출력, 좌표 변환, 메모리상의 블록 배치와 `.schem` 입출력을 검사합니다. 샘플 파일을 `outputs/schematics/smoke_test.schem`에 저장합니다. 검사에는 게임, GPU, API 호출이 필요 없습니다.

직접 Python 명령을 실행하려면 다음과 같이 활성화합니다. 기존 Conda를 재사용한 경우에는 해당 설치 경로의 `conda.sh`를 사용합니다.

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate reality2craft
python -m pytest -q
ruff check src tests
```

## OpenAI API 연동

`.env.example`을 프로젝트 루트의 `.env`로 복사한 뒤 편집기에서 `OPENAI_API_KEY` 값을 입력하거나 WSL 환경변수로 설정합니다. 실제 `.env`는 Git에서 제외됩니다. `bash check_env.sh --require-key`는 키의 설정 여부만 검사합니다.

[OpenAI 설정](configs/openai.yml)의 기본 모델은 `gpt-6.2-sol`, 기본 reasoning effort는 `medium`입니다. `fallback`은 `gpt-6.2-astra`, `light`는 `gpt-6-luna`입니다. 환경변수와 `.env`에서 프로필별 모델과 기본 effort를 바꿀 수 있습니다. 값은 비어 있지 않은 WSL 환경변수, `.env`, YAML 기본값 순으로 적용됩니다. Agent의 `model`과 `reasoning_effort`는 각각 선택적으로 재정의할 수 있습니다. `model`에는 프로필 이름(`default`, `fallback`, `light`) 또는 정확한 모델 ID를 지정합니다. 어떤 모델을 호출할지는 설정에서 명시적으로 선택하며, 접근 실패 시 해당 모델의 오류를 반환합니다.

```yaml
# configs/openai.yml의 agents 아래 예시
validation:
  model: light
  reasoning_effort: low
```

계정의 API 키를 설정한 뒤 Conda 환경에서 아래 명령으로 모델 접근을 확인합니다. 구성된 각 모델 ID에 Models API의 메타데이터 조회를 한 번씩 요청합니다. 실제 Responses 생성 권한과 할당량 검증에는 별도 승인 후 생성 호출이 필요합니다. [Models API](https://developers.openai.com/api/reference/resources/models/methods/retrieve)

```bash
python -m src.agents.openai_client check-models
```

Agent 코드는 `src.agents.openai_client`의 `OpenAIClient(load_settings())`를 사용합니다. `generate(agent, prompt)`는 텍스트, `image_urls=(...)`는 이미지 URL 또는 Base64 데이터 URL, `schema=SomePydanticModel`은 Structured Outputs를 지정합니다. `generate`를 실제 클라이언트로 실행하면 과금될 수 있습니다. SDK 재시도는 비활성화되어 있으며, `check_env.sh`의 연동 테스트는 모의 HTTP 응답을 사용합니다. [Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create) · [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses)

`logs/openai_usage.jsonl`에는 호출별 모델, 상태, 경과 시간, 입력·출력 토큰, Standard 요금 기준 예상 USD 비용을 기록합니다. 요금표는 `configs/openai.yml`에서 관리합니다. 사용량이 반환되지 않았거나 적용할 요금을 알 수 없는 경우 비용은 `null`입니다. 로그 필드는 API 키, 프롬프트, 이미지, 응답 본문을 포함하지 않습니다. [OpenAI API 요금](https://developers.openai.com/api/docs/pricing)

### Phase 02 — Semantic Perception

후보 영역, Mock World 재질 편집과 전후 비교의 전체 실행은 [Semantic Editing](docs/SEMANTIC_EDITING.md)을 참고하세요.

사진 한 장에서 건축 요소별 형상, 겉보기 재질, 관찰 근거를 구조화하고 배경과 불확실성을 별도 필드에 저장합니다. Detroit Observatory 테스트에는 FUNES `pinhole_1600` ZIP에서 추출한 원본 JPEG 바이트를 사용했습니다. 저장 결과의 `sha256`으로 입력을 대조할 수 있습니다.

```bash
photo=data/images/funes/detroit-observatory/images/DJI_0679_48.jpg
result=outputs/semantic_perception/detroit-observatory.json
python -m src.agents.semantic_perception "$photo" --output "$result"
python -m src.agents.semantic_perception "$photo" --output "$result" --verify
```

기본 명령은 비용 계획만 출력합니다. `--verify`는 저장된 관찰 결과를 원본 사진과 오프라인으로 대조합니다. 승인된 실제 요청에는 `--live`를 지정합니다. 이 모드는 입력 토큰을 먼저 확인하고, 입력 8,192토큰·출력 1,600토큰·예산 $1 이내일 때 생성 요청을 한 번 보냅니다. 저장 결과와 사용량 로그는 로컬에 보관됩니다.

## 작업 경로

| 경로 | 용도 |
| --- | --- |
| `configs/` | 파이프라인 구성 |
| `data/images/`, `data/gaussian/`, `data/minecraft/` | 멀티뷰 사진, 별도 GPU 환경의 복원 결과, Minecraft 개발 데이터 |
| `src/reconstruction/`, `src/geometry/` | 복원 산출물 처리와 기하 정보 추출 |
| `src/agents/`, `src/codegen/`, `src/validation/` | 구조 분석, 건축 계획 생성, 결과 검증 |
| `src/minecraft/` | 오프라인 Mock World와 향후 GDPC 어댑터 |
| `scripts/`, `tests/` | 환경 설정 보조 코드와 오프라인 테스트 |
| `outputs/`, `logs/` | 렌더, schematic, 생성 코드, 로컬 실행 로그 |

## Minecraft 연동과 생성 결과 검증

Windows 설치와 WSL 연결 절차는 [Minecraft 설정 문서](docs/MINECRAFT_SETUP.md)를 참고하세요.

향후 모델 출력은 블록 ID와 정수 좌표를 담은 구조화된 건축 계획으로 받습니다. 실행 전에 블록 허용 목록, 좌표 범위, 배치 수 한도를 검증하고 같은 계획을 Mock World에서 먼저 적용합니다. 실제 월드 쓰기는 제한된 건축 API를 통해 수행합니다. 임의 Python 실행은 현재 흐름에 포함하지 않으며, 향후 실행 기능이 필요하면 파일과 네트워크 접근을 제한하고 시간·메모리 한도를 적용하는 격리 환경에서 별도로 다룹니다.

## Seem Kirke Agent 실험

Seem Kirke 64블록 Baseline을 기준으로 Luna, Terra, Sol과 Luna + MobileSAM을 실제 API로 실행했습니다. MobileSAM은 CPU에서 등록된 복셀 뷰를 분할했습니다. 네 유료 실행 모두 검증과 schematic 생성을 완료했고, 최종 블록은 초기 7,972개와 일치했습니다.

```bash
python -m scripts.run_experiment_matrix --config configs/experiments/agent_pilot_matrix.yml --dry-run --live
```

위 명령은 실행 설정과 예상 비용을 출력합니다. 실제 실행은 `--live`를 사용하며 결과와 사용량은 로컬 `outputs/experiments/`, `outputs/grounding/`, `outputs/budget/`에 저장합니다. 비교 이미지는 `outputs/reports/agent-pilot/`에 있습니다.

[실제 실행](docs/LLM_LIVE_EXPERIMENT.md) · [GPT 모델 비교](docs/GPT_MODEL_COMPARISON.md) · [SAM 선정](docs/SAM_GROUNDING_SELECTION.md) · [SAM 재현 안내](docs/SAM_GROUNDING_METHOD.md) · [결과 파일과 Method 비교](docs/AGENT_COMPARATIVE_EXPERIMENT.md) · [API 비용](docs/API_BUDGET_REPORT.md)

## M-11 Agent V2

Seem Kirke 파일럿에서 Luna, Terra, Sol이 블록 좌표를 유지하며 타워 외벽 일부를 벽돌로 수정했습니다. Terra를 이 장면의 잠정 모델로 선정했습니다. 자동 MobileSAM 후보를 추가한 Terra 실행의 최종 블록은 기존 Terra 실행과 일치했습니다. 결과 이미지는 로컬 `outputs/reports/agent-v2/`에 있습니다.

```bash
python -m scripts.run_experiment_matrix --config configs/experiments/agent_v2_matrix.yml --dry-run --live
```

V2 유료 실행은 기존 `kirke-live-pilot-v1` 장부의 누적 한도를 사용합니다. [실험 결과와 schematic 경로](docs/AGENT_V2_EXPERIMENT.md) · [V2 구조](docs/AGENT_V2_ARCHITECTURE.md) · [GPT 비교](docs/GPT_V2_COMPARISON.md) · [SAM 자동화](docs/SAM_PROMPT_AUTOMATION.md) · [누적 비용](docs/API_BUDGET_REPORT.md)

## M-12 Agent V3

Seem Kirke에서 벽·지붕·타워 영역을 구성 요소 단위로 조립해 실제 유료 API로 편집했습니다. Luna와 Terra는 3,210개, Terra + MobileSAM은 3,249개의 재질을 바꿨으며 모든 초기 블록 좌표를 보존했습니다. 로컬 결과는 `outputs/reports/agent-v3/`에 있습니다.

```bash
python -m scripts.run_experiment --scene demo-building --method llm --agent-version v3 --model gpt_a --live --dry-run
```

[실험 결과와 schematic 경로](docs/AGENT_V3_EXPERIMENT.md) · [V3 구조](docs/AGENT_V3_ARCHITECTURE.md) · [SAM 활용](docs/SAM_V3_UTILIZATION.md) · [누적 비용](docs/API_BUDGET_REPORT.md)

## M-13 건축물 3DGS 일반화 실험

기존 Seem Kirke 결과를 기준으로 공개 SuperSplat 건축물 4개를 추가했습니다. 64·128블록 CPU Baseline을 변환하고, 신규 건축물마다 64블록에서 Luna V3와 Luna V3 + MobileSAM을 실제 API로 비교했습니다. 전체 비교 이미지는 로컬 `outputs/reports/m13-generalization/generalization_comparison.png`에 있고, 같은 폴더의 `deployment_index.json`에서 검증한 schematic과 NPZ 경로를 찾을 수 있습니다.

```bash
python -m scripts.run_experiment_matrix --config configs/experiments/m13_architecture_matrix.yml --dry-run --live
```

위 명령은 API 호출 없이 조건과 비용 한도를 확인합니다. [데이터 출처와 라이선스](docs/ARCHITECTURAL_3DGS_DATASET.md) · [실험 결과와 재현 명령](docs/M13_EXPERIMENT_REPORT.md) · [Agent V3 일반화 결과](docs/AGENT_V3_GENERALIZATION.md) · [누적 비용](docs/API_BUDGET_REPORT.md)

## Minecraft 실험 전시

Prism Launcher의 Minecraft 1.19.2 Creative Superflat 월드에서 Seem Kirke 64블록 Baseline과 Agent V1·V2·V3 결과를 두 줄로 배치했습니다. 여덟 건축물의 블록 63,776개를 실제 월드에서 전수 재조회했습니다. [환경, 실행 명령, 검증 및 관찰 좌표](docs/MINECRAFT_EXHIBITION.md)

```bash
python -m scripts.deploy_exhibition --dry-run
python -m scripts.deploy_exhibition --verify
```

## M-14 Semantic-first Agent V4

Seem Kirke에서 Luna의 의미 검색, 등록 복셀 뷰 리프팅, CPU MobileSAM을 실제로 검증했습니다. 정면만 사용한 첫 비교에 이어 후면·사시도 위치 제안을 한 번 추가했습니다. 결과 이미지는 로컬 `outputs/reports/agent-v4/`에 있습니다. [실험 및 schematic 경로](docs/AGENT_V4_EXPERIMENT.md) · [아키텍처와 재현 방법](docs/AGENT_V4_ARCHITECTURE.md) · [실패 분석](docs/AGENT_V4_FAILURE_ANALYSIS.md) · [API 비용](docs/API_BUDGET_REPORT.md)

## M-15 Persistent Iterative Agent V5

Seem Kirke에서 이전 편집 상태를 이어받는 Luna V5 두 조건을 실제로 실행했습니다. 각 조건은 세 번째 관측에서 멈췄고, 첫 편집 체크포인트를 최종 schematic으로 선택했습니다. [실험 결과와 로컬 경로](docs/AGENT_V5_EXPERIMENT.md) · [실행 및 재개](docs/AGENT_V5_ARCHITECTURE.md) · [API 비용](docs/API_BUDGET_REPORT.md)

## M-17 Agent V6 컴포넌트 재질 통일

Seem Kirke 64에서 Luna가 선택한 재질을 고정하고 Seed-only, Boxes, CPU MobileSAM을 비교했습니다. 검증된 컴포넌트에는 각각 단일 재질을 적용했고 기존 블록 7,972개의 점유 좌표를 유지했습니다. 미리보기와 schematic은 로컬 `outputs/reports/agent-v6/`에 있습니다. [실험 결과와 경로](docs/AGENT_V6_EXPERIMENT.md) · [재현 명령](docs/AGENT_V6_ARCHITECTURE.md) · [마스크 완성](docs/SEMANTIC_MASK_COMPLETION.md) · [실패 분석](docs/AGENT_V6_FAILURE_ANALYSIS.md)

## M-18 Agent V6.1 급경사 지붕 분류

Seem Kirke 64에서 탑 단면과 등록 뷰를 이용해 첨탑 마스크를 보완했습니다. 기하 개선, 재질 통일, 전체 방법을 각각 실행했고 점유 좌표 7,972개를 보존했습니다. [실험 결과와 schematic 경로](docs/AGENT_V6_1_EXPERIMENT.md) · [실행과 재개](docs/AGENT_V6_1_ARCHITECTURE.md) · [벽·지붕 경계](docs/TOWER_ROOF_BOUNDARY_REFINEMENT.md)

## M-19 Agent V6.2 바닐라 재질 검색

Minecraft Java 1.19.2의 레지스트리와 텍스처에서 건축용 후보를 추출했습니다. Seem Kirke V6.1의 좌표와 마스크를 고정한 채 CIEDE2000 색상 비교, 재질 적합성 검색, Luna 선택을 대조했습니다. [실험 결과와 schematic 경로](docs/AGENT_V6_2_EXPERIMENT.md) · [팔레트 재현](docs/MINECRAFT_1_19_2_MATERIAL_PALETTE.md) · [실행 방법](docs/AGENT_V6_2_ARCHITECTURE.md)
