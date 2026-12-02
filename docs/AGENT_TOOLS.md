# 편집 Agent 도구

각 실행의 `tool_schemas.json`에 Pydantic 인자 스키마와 `{ok, data}` 반환 형식을 저장합니다. 위치와 경계는 BlockData의 로컬 XYZ이며, 경계의 양 끝은 포함합니다. `world_offset`은 Mock World와 내보낸 schematic에서 보존됩니다.

| 도구 | 반환 데이터 |
| --- | --- |
| `get_building_summary` | 크기, 경계, 블록 수, 외부 표면, 닫힌 내부 공기, 연결 성분, 재질 |
| `list_regions`, `inspect_region` | 후보 ID, 의미 상태, 경계, 마스크 키. 개별 조회는 크기와 재질 분포도 반환 |
| `inspect_blocks`, `get_region_materials` | 경계 조회 최대 4,096칸, 반환 좌표 표본 최대 32개, 재질 분포 |
| `get_preview` | 재생성한 PNG 이름과 투영, 픽셀 맵 |
| `get_cross_section`, `get_floorplan` | 축, 인덱스, 점유 수, 최대 32개 2차원 표본 |
| `get_available_block_palette` | RGB 표시값과 허용 블록 상태 |
| `replace_region_material`, `replace_blocks`, `set_block`, `fill_region`, `carve_region` | 실제 수정 개수. 영역 재질은 마스크의 기존 점유 블록만 수정 |
| `create_window`, `create_entrance`, `refine_roof` | 수정 개수. 창 및 출입구에는 명시적으로 허용한 마스크가 필요 |
| `create_room`, `create_stairs`, `place_furniture` | 수정 개수 및 `observation_status=generated`. 닫힌 내부 공기에만 적용 |
| `validate_geometry_preservation`, `validate_block_states`, `validate_openings` | 좌표 변화, 보호 침범과 보존율, 비허용 상태, 2블록 높이 개구부 검사 |
| `validate_reachability` | 바닥과 2블록 여유 공간을 검사한 점유 격자 경로의 연결 여부 |
| `get_edit_diff`, `rollback_last_edit` | 추가·제거·재질 변경 수 또는 취소한 블록 수 |

도구 호출은 허용 이름, 인자 스키마로 먼저 검증합니다. 변경은 범위, 팔레트와 상태, 보호 영역, 수정 개수 상한을 모두 통과한 뒤 반영됩니다. 롤백은 기존 상태를 역순으로 되돌립니다. 실모델 편집 모드는 승인된 계획의 영역·블록 쌍과 관찰 도구를 호출할 수 있습니다. Python 생성물은 검증된 변경 목록에서 템플릿으로 작성합니다.

`*.projection.json`의 `basis_xyz`는 로컬 XYZ를 투영합니다. 처음 두 성분에 `scale`, `screen_signs`를 곱하고 `pixel_origin`을 더합니다. `.pixels.npz`의 `block_index[v,u]` 값에서 1을 뺀 뒤 `np.unravel_index(code - 1, dimensions_xyz)`를 적용하면 표시된 블록의 위치를 얻습니다. 0은 배경입니다.
