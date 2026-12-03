# Detroit Observatory 편집 재현

6장 실모델 인식과 함수 호출을 실행한 결과는 [실모델 편집 검증](SEMANTIC_EDITING_LIVE.md)에 기록했습니다.

프로젝트 루트에서 `reality2craft` Conda 환경을 활성화한 뒤 실행합니다.

```bash
python -m scripts.run_semantic_editing --stage observation
python -m scripts.run_semantic_editing --cached-perception
python -m scripts.run_semantic_editing --output outputs/agent_editing/detroit-observatory-mock
```

`--stage observation`은 독립적으로 실행되며, 사진 6장과 여섯 방향 미리보기, 수평·수직 단면, 영역 마스크를 준비합니다. 기존 출력 경로는 보존하므로 재실행 시 `--output`으로 새 폴더를 지정합니다. `--cached-perception`은 사진 해시가 일치하는 이전 실호출의 단일 사진 분석을 사용하고 편집 계획은 Mock Planner가 생성합니다. 기본값은 완전 오프라인 Mock이며 이미지 근거가 없는 필드는 `unknown`입니다. 멀티뷰 실제 인식은 별도 승인 후 `--live-perception`, 실제 OpenAI 계획 및 함수 선택은 `--live-editing`으로 켤 수 있습니다.

`outputs/agent_editing/detroit-observatory/`에서 `semantic_summary.json`, `semantic_regions.json`, `region_masks.npz`, `edit_plan.json`, `executed_actions.json`, before/after `.schem` 및 NPZ, `generated_edit.py`, 검증·평가 보고서와 추적 로그를 확인할 수 있습니다. `reference_images.png`, `semantic_regions_preview.png`, `before_after_comparison.png`, `edit_diff_preview.png`는 오프라인 블록 미리보기입니다. `interior_preview.png`는 현재 건축의 수평 단면을 보여줍니다.

| 재질 | 편집 전 | 편집 후 |
| --- | ---: | ---: |
| `minecraft:smooth_stone` | 5,434 | 611 |
| `minecraft:light_gray_concrete` | 0 | 2,563 |
| `minecraft:white_concrete` | 0 | 1,846 |
| `minecraft:iron_block` | 0 | 414 |
| 합계 | 5,434 | 5,434 |

재질은 4,823개가 바뀌었고 추가·제거는 0개입니다. 직교 전면 및 사선 뷰 실루엣 IoU는 각각 1.0입니다. 색 배치는 후보 마스크에 대한 Mock 결과이므로 창이나 개별 재질의 사진 정합을 확정할 수 없습니다. Detroit 실행에서는 별도 이동 경로 목표를 설정하지 않았습니다. 경로 도구는 합성 공간에서 검증했습니다.

`generated_edit.py`는 검증된 로컬 좌표 변경과 `apply(editor, origin)`을 제공합니다. 현재 `.schem`과 Mock World에서 결과를 검증했습니다. Minecraft 연결은 사용자가 Editor를 준비한 이후에만 별도로 수행합니다.
