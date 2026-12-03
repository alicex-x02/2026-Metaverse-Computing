# Local Gaussian PLY Integration

## WSL에서 실행

1. 프로젝트 루트의 [입력 폴더](../data/reconstruction/incoming/README.md)에 선택한 iteration의 `point_cloud.ply`를 복사합니다.
2. 아래 첫 명령으로 형식, 점 개수, XYZ 범위를 확인합니다. 미리보기와 서버 렌더·카메라 메타데이터를 함께 보면서 위쪽 축을 확인합니다. 축은 `coordinate_system.json` 또는 `--up-axis=+Z` 같은 CLI 옵션으로 명시합니다. 기존 FUNES OBJ의 좌표계는 사용하지 않습니다.
3. 주변 배경이 보이면 raw PLY 좌표로 `--roi min_x min_y min_z max_x max_y max_z`를 지정합니다. [설정 파일](../configs/gaussian_conversion.yml)의 `scenes.<scene>`에서도 `roi: [[xmin, ymin, zmin], [xmax, ymax, zmax]]`, `min_alpha`, `max_scale`을 지정할 수 있습니다. ROI가 비어 있으면 전체 장면을 사용합니다. 카메라 보조 자동 분할과 사진-복셀 정합은 현재 지원하지 않습니다.

```bash
cd /mnt/c/Users/user/Desktop/metaverse
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate reality2craft
python -m scripts.inspect_gaussian_input --scene detroit-observatory \
  --preview outputs/gaussian_conversion/detroit-raw-centers.png
python -m scripts.convert_gaussian_to_minecraft --scene detroit-observatory \
  --resolution 64 --backend auto --correspondence
```

해상도는 `32`, `64`, `128`입니다. 같은 해상도에서 입력이나 ROI를 바꿀 때 `--output`으로 새 결과 디렉터리를 지정합니다. 기본 결과 위치는 `outputs/gaussian_conversion/<scene>/resolution_<N>/`입니다.

## 저장 형식과 방식

- **PLY 로더**는 vertex 속성 목록으로 비압축 Graphdeco 호환 Gaussian PLY를 판별합니다. manifest가 있으면 선언된 인코딩도 확인합니다. NumPy·SciPy·plyfile을 이용해 log scale과 opacity logit을 수치화하고 WXYZ quaternion을 정규화합니다. DC와 고차 SH는 원본 속성 순서를 유지하며 covariance는 요청한 배치에서 계산합니다. 표준 0~3차 SH를 지원합니다. 일반 점군·메시·압축 PLY는 별도 유형으로 감지해 중단합니다. [FastGS 소스 및 MIT 라이선스](https://github.com/fastgs/FastGS) · [Graphdeco 저장 코드](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/scene/gaussian_model.py) · [Graphdeco 라이선스](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md)
- **CPU 개발용**은 필터링한 중심점을 균일한 격자에 배치하고 같은 셀의 SH DC 색을 opacity로 가중 평균합니다. 최장축 중심점 범위를 요청한 해상도에 맞추고 비율을 유지합니다. Gaussian의 퍼짐, 시점별 SH 색, 물체 내부 점유는 이 방식에 반영되지 않습니다. **GPU 가져오기**는 PlayCanvas v1.1 Laine–Karras octree에 담긴 점유를 읽습니다. PLY→PlayCanvas의 Z축 180도 회전은 공개 소스의 규약으로 역추적하고, 로컬 raw up-axis로 정렬합니다. ROI는 점유 셀 중심에 적용하고 `min_alpha`·`max_scale`은 색 대응 후보에 적용합니다. 점유의 opacity threshold는 서버에서 정합니다. [PlayCanvas 복셀 사양](https://developer.playcanvas.com/user-manual/splat-transform/voxel-format/) · [고정 좌표 변환 소스](https://github.com/playcanvas/splat-transform/blob/6a750f9a468ec3560a86a37d137d4132f6167938/src/lib/utils/math.ts) · [PlayCanvas MIT 라이선스](https://github.com/playcanvas/splat-transform/blob/6a750f9a468ec3560a86a37d137d4132f6167938/LICENSE)
- **Backend 선택**은 `auto`가 무결성 검사에 통과한 로컬 서버 export를 우선합니다. 파일이 없거나 거부되면 CPU와 이유를 기록합니다. `gpu`는 유효한 export가 필요하고 `cpu`는 중심점 방식을 지정합니다. 서버 준비는 [전송 가이드](GPU_LOCAL_TRANSFER.md)를 참고합니다.
- **색과 재질**은 ObjToSchematic 레거시 `vanilla.atlas`의 평균 RGB를 기존 Agent 호환 블록 ID에서 재사용합니다. 로컬 atlas가 없거나 해당 ID가 없으면 프로젝트 팔레트의 값을 사용합니다. SciPy 최근접 검색은 RGB 유클리드 거리를 쓰고 동점은 정렬된 블록 ID 순서로 정합니다. 실험 실행 환경 사이에서 팔레트를 고정하려면 `palette_source: project` 또는 `objtoschematic`을 명시합니다. GPU의 색은 같은 셀에 중심점이 있는 경우에만 평균색을 입히고, 대응 셀이 비어 있으면 `minecraft:smooth_stone`을 사용합니다. 실제 선택과 atlas SHA-256은 보고서에 기록합니다. [ObjToSchematic 고정 atlas](https://github.com/LucasDower/ObjToSchematic/blob/b611b52c7a87cad99127908598bab019fe9e7c3f/res/atlases/vanilla.atlas) · [BSD-3-Clause 라이선스](https://github.com/LucasDower/ObjToSchematic/blob/b611b52c7a87cad99127908598bab019fe9e7c3f/LICENSE)

## 결과 및 기존 Agent 연결

| 파일 | 내용 |
| --- | --- |
| `block_data.npz`, `building.schem` | 같은 좌표, 블록 ID·상태, 크기, offset의 BlockData와 Sponge schematic |
| `voxel_data.npz` | 희소 점유 좌표, RGB, 색 대응 유효 여부, 기여 수, 원점과 pitch. `--correspondence`의 인덱스는 원본 PLY row와 복셀 row를 연결합니다. |
| `coordinate_transform.json` | raw XYZ와 Minecraft 로컬 연속 격자 좌표의 정·역행렬. 복셀 중심은 정수 인덱스 + 0.5이고 Minecraft 배치 좌표에는 offset을 더합니다. |
| `gaussian_summary.json`, `provenance.json`, `conversion_report.json` | 입력/누락 정보, 출처와 SHA-256, 선택된 backend, 재질 분포, roundtrip·Mock World 검증 결과 |
| `gaussian_crop_preview.png`, `voxel_rgb_preview.png` | 동일 raw 축 범위의 crop 전후 중심점, RGB 복셀 투영 |
| `preview_{front,side,top,isometric}.png`, `multiview_preview.png` | 기존 Minecraft 블록 투영기로 생성한 오프라인 미리보기 |

기존 Agent는 `source_dir` 또는 CLI `--source-dir`로 이 결과를 읽습니다. `observation.json`에는 원본 PLY와 좌표 변환 위치가 남고, 건축물 관찰 도구에는 Gaussian/합성 여부와 백엔드가 표시됩니다. `provenance.json`이 없는 기존 OBJ 입력은 기존 출처 식별을 사용합니다. 원본 PLY 조회 도구는 향후 추가할 수 있습니다.

```bash
python -m scripts.run_semantic_editing --stage observation \
  --source-dir outputs/gaussian_conversion/detroit-observatory/resolution_64 \
  --output outputs/agent_editing/detroit-gaussian-observation
```

위 Agent 예시는 기존 Detroit 원본 사진 설정을 함께 사용합니다. 다른 장면이나 합성 데이터에는 `--config`로 사진 경로를 맞춘 설정을 제공하거나 `features.original_image_input: false`로 바꿉니다. 실제 보정으로 정합한 경우에만 사진과 복셀의 위치 대응을 확인했다고 기록합니다.

## 동일 초기 건축물을 이용한 실험

아래 실험에는 동일한 `block_data.npz`와 `building.schem`을 복사 없이 읽기 전용으로 사용하고, 출력 폴더와 정량 리포트는 실험별로 지정합니다. 초기 NPZ의 SHA-256, ROI, 해상도, 좌표 변환 및 팔레트를 기록합니다.

| 실험 | 비교 대상 |
| --- | --- |
| No Agent | 변환 직후 점유와 색 기반 재질을 기준선으로 사용 |
| Agent 01 Vanilla LLM Editing | 동일 초기 상태에서 기본 LLM 편집 |
| Agent 02 Semantic Region Editing | 의미 영역으로 위치 지정 및 편집 |
| Agent 03 Geometry-aware Refinement | 기하 제약과 형상 검증을 적용한 편집 |
| Agent 04 SAM-assisted Editing | 향후 SAM 결과의 사진-복셀 정합을 검증한 뒤 영역 가이드로 사용 |

이번 WSL 검증에는 합성 가우시안 15,315개를 사용했습니다. ROI에서 배경점 3개를 제외했고 32·64·128 해상도의 CPU 변환 및 NPZ·schematic 재로드를 확인했습니다. 공개 사양에 맞춘 합성 PlayCanvas octree로 GPU 결과 가져오기 로직을 확인했습니다. 실제 FastGS 장면과 WebGPU 복셀 실행은 아직 검증 대상입니다.
