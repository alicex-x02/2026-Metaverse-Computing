# Reality2Craft 실험 프레임워크

장면 registry에서 Gaussian PLY와 좌표계를 해석합니다. 기존 변환기가 만든 초기 BlockData를 입력 fingerprint별로 보존하고, Method가 각자의 작업 복사본을 읽습니다. 공통 검증과 평가는 별도 run 폴더에 기록합니다.

```text
Scene registry → Gaussian PLY → Existing converter → Initial BlockData cache
  → Private working copy → baseline / llm / llm_sam
  → Common validation → Common evaluation → Run artifacts → Comparison report
```

| Method | 지원 상태 |
| --- | --- |
| `baseline` | 동일한 초기 NPZ를 결과로 보존하고 schematic을 내보내 재로드합니다. |
| `llm` | 새 semantic·functional Agent를 실행합니다. `live`에 검증된 모델과 `--live`가 필요합니다. `semantic_agent` 설정을 생략하면 기존 `mock`·`observation` 실행기를 사용합니다. |
| `llm_sam` | 검증된 MobileSAM 복셀 영역을 기존 Agent에 추가합니다. 실제 실행 전 선택 모델, `--live`, 초기 NPZ와 일치하는 grounding manifest가 필요합니다. |

## 로컬 실행

WSL의 프로젝트 루트에서 `reality2craft` Conda 환경을 사용합니다. `--backend cpu`와 `auto`는 이 실행기에서 같은 CPU 변환을 사용합니다. `gpu`는 차단합니다. 별도 GPU export의 기존 변환 CLI 동작은 [Gaussian 통합 안내](GAUSSIAN_INTEGRATION.md)에 있습니다.

```bash
conda activate reality2craft
python -m scripts.run_experiment --scene demo-building --method baseline --resolution 64 --backend cpu
python -m scripts.run_experiment --scene demo-building --method llm --model gpt_a --resolution 64 --backend cpu --dry-run
python -m scripts.run_experiment --scene demo-building --method llm_sam --model best --resolution 64 --backend cpu --dry-run
python -m scripts.run_experiment_matrix --config configs/experiments/example_matrix.yml --dry-run
python -m scripts.compare_experiments --scene demo-building --resolution 64 --backend cpu
```

`--config`로 Method 설정 파일을, `--output`으로 별도의 실험 저장소 루트를, `--run-name`으로 run ID 접두어를 정합니다. `--repeat`는 실행 가능한 조건의 반복 수를 지정합니다. 한 명령 또는 matrix 내에서 동일한 Baseline은 한 번 실행하며, 별도 명령을 다시 실행하면 동일 캐시로 새 run을 추가합니다. 현재 `--seed`는 요청값을 기록하고 `seed_applied: false`로 표시합니다. `--dry-run`은 장면·모델·설정·경로와 누락 요구사항을 JSON으로 보여 줍니다.

실제 matrix 실행은 `--dry-run`을 빼고 실행합니다. 조합은 순차 처리되고 차단·실패가 다른 실행의 결과를 지우지 않습니다. matrix 인덱스는 `<output>/_matrices/`에 생성됩니다. 실행 가능한 실험은 개별 산출물을 기록하고, 차단된 실행은 이유와 미측정 값을 기록합니다.

## 장면 등록과 교체

[`data/scenes/registry.yml`](../data/scenes/registry.yml)에 장면을 등록합니다. 현재 Seem Kirke와 Train의 PLY를 사용할 수 있습니다. Detroit Observatory, Haines Shoe House, Gyeongju Tower는 Gaussian PLY가 준비되기 전까지 `pending_input`입니다. `metadata.evaluation_split`으로 모델 선정과 최종 평가에 사용할 장면을 구분할 수 있습니다.

```yaml
scenes:
  new-building:
    display_name: New building
    input_ply: data/reconstruction/incoming/new-building/point_cloud.ply
    source_type: graphdeco_ply
    source_url: https://example.org/dataset
    license: CC BY 4.0
    coordinate_system: data/reconstruction/incoming/new-building/coordinate_system.json
    roi: [[-8, 0, -4], [8, 12, 4]]
    up_axis: "+Y"
    supported_resolutions: [32, 64, 128]
    metadata: {evaluation_split: selection}
```

기존 PLY를 유지하면서 다른 복원본을 시험할 때는 `--input-dir /path/to/bundle`을 사용합니다. 미등록 ID도 이 방식으로 실행할 수 있습니다. 지정한 폴더의 `point_cloud.ply`, `coordinate_system.json`과 선택 `manifest.json`을 읽습니다. 등록된 장면의 입력 폴더가 바뀌면 이전 입력의 ROI나 출처·카메라 메타데이터를 새 PLY에 자동 적용하지 않습니다. 새 PLY에도 명시적 ROI가 필요하면 별도의 registry 항목 또는 Method 설정이 가리키는 Gaussian 설정을 사용합니다.

같은 경로에서 PLY를 교체해도 바이트 SHA-256이 fingerprint에 반영됩니다. fingerprint에는 raw ROI, 축·단위, 해상도, 실제 backend, voxel 파라미터, 변환기 소스의 다이제스트, 해석된 팔레트와 해시가 포함됩니다. 초기 artifact manifest에는 좌표 변환 행렬, 초기 NPZ SHA-256, schematic 등 각 파일의 체크섬이 남습니다.

E-03/E-04 결과는 기록된 fingerprint 및 개별 파일 해시가 일치할 때만 초기 캐시로 가져옵니다. 새 변환은 같은 fingerprint의 파일 잠금을 획득한 뒤 완료된 묶음만 캐시에 게시합니다. WSL 파일 잠금은 프로세스 종료 시 해제됩니다. 기존 캐시의 파일이 해시와 다르면 실행을 중단하며, 원본 변환 결과는 그대로 보존합니다.

## 모델 profile과 오프라인 Adapter

[`configs/models/registry.yml`](../configs/models/registry.yml)의 `profiles`는 공급자, 확인된 모델 ID, reasoning effort, 출력 토큰·도구 호출·반복 한도, 예산, 지원 기능과 가용성 상태를 저장합니다. `gpt_a`, `gpt_b`, `gpt_c`는 계정에서 메타데이터 조회로 확인한 Luna, Terra, Sol입니다. 모델 생성과 기능은 이 단계에서 실제 API로 검증하지 않았습니다.

새 Agent의 오프라인 기능은 `--method llm --config configs/experiments/llm_mock.yml`로 확인할 수 있습니다. Functional Agent의 관찰·mock 모드는 참조 이미지가 한 장인 장면도 사용할 수 있고 API에 연결하지 않습니다. 기존 Adapter를 확인하려면 아래처럼 `semantic_agent`를 생략한 설정을 저장한 뒤 `--method llm --model gpt_b --config <파일>`을 사용합니다.

```yaml
method: llm
mode: observation
model: gpt_b
```

향후 모델 비교가 끝나면 [`best_model.yml`](../configs/models/best_model.yml)에 검증된 `selected_profile`, `status: selected`, 선정 실험 ID와 지표를 기록합니다. 해석한 profile과 선정 기록은 각 run에 복사됩니다. 오프라인 실행의 `actual_model_id`는 `null`입니다. [Method 02](LLM_AGENT_METHOD.md)에 유료 실행 opt-in, 비용 상한, 단계별 아티팩트가 설명되어 있습니다.

## 산출물 및 비교

```text
outputs/experiments/<scene_id>/<input_fingerprint>/resolution_<N>/<method>/<model-or-no_model>/<run_id>/
```

실행 폴더에는 설정, 입력 manifest, 상태와 측정 결과가 있습니다. 완료된 run은 BlockData·schematic·미리보기와 검증 보고서를 남깁니다. 차단된 run의 품질 및 비용은 `null`입니다. Baseline API 비용만 0으로 확정합니다. 모든 결과에 게임 검증은 `not_tested`로 표기합니다.

`compare_experiments`는 `--scene`, `--input-fingerprint`, `--method`, `--model`, `--resolution`, `--backend`, `--status`로 필터링합니다. 기본 저장소인 `outputs/reports/`의 새 폴더에 CSV, JSON, Markdown과 가능한 경우 미리보기 합본을 작성합니다. 장면·fingerprint·해상도·실제 backend·초기 NPZ 해시가 모두 일치할 때만 같은 비교 묶음으로 표시합니다. 같은 Method와 모델 및 실행 설정의 완료된 반복에는 평균과 표본분산을 계산합니다. 표본이 한 개면 분산은 `null`입니다. IoU는 초기 BlockData 기준입니다.

## 검증 결과

Seem Kirke 64블록의 첫 실행은 E-04 결과를 가져왔고, 두 번째 실행은 실험 캐시를 재사용했습니다. 초기와 두 Baseline 결과의 NPZ SHA-256은 `88a8c2d0fdb11c84ce46e0b9dab29a600d490945e2b98be58ba5732253c22373`로 일치했습니다. 각 결과에서 블록 7,972개, 초기 상태 대비 IoU 1.0, 연결 성분 247개를 확인했습니다. 기존 Agent의 관찰과 mock 편집에도 같은 artifact를 사용했습니다. 기본 matrix dry-run은 10개 조합 중 Baseline 2개를 실행 가능으로 표시했습니다. 실제 matrix에서는 Baseline 2개가 완료됐고 나머지 8개의 차단 이유가 기록됐습니다. 전체 pytest 57개와 Ruff가 통과했습니다.

향후 확장 경로는 [실험 프로토콜](EXPERIMENT_PROTOCOL.md)에 있습니다. 코드에서 각 경계는 `src/experiments`, `src/agents/methods`, `src/agents/grounding`에 정의합니다.

## Versioned component editing

Use `--agent-version v3` to select the appearance-focused component planner for either LLM method. Both live variants require the original cumulative ledger. The SAM variant uses the full validated MobileSAM bundle while preserving the same initial blocks and editing policy.

```bash
python -m scripts.run_experiment --scene demo-building --method llm --model gpt_a --resolution 64 --backend cpu --agent-version v3 --live --dry-run
python -m scripts.run_experiment --scene demo-building --method llm_sam --model gpt_a --resolution 64 --backend cpu --agent-version v3 --live --dry-run
python -m scripts.compare_experiments --scene demo-building --agent-version v3
```

See [M-12 results](AGENT_V3_EXPERIMENT.md) and [V3 architecture](AGENT_V3_ARCHITECTURE.md).
