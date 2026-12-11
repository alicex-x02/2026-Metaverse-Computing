# Detroit Observatory 실모델 편집 검증

2026년 12월 3일에 기존 `reality2craft` Conda 환경에서 `gpt-6.2-sol`과 `medium` 추론 강도로 실행했습니다. 입력은 FUNES 원본 JPEG 6장과 `64 × 33 × 47` 크기의 BlockData입니다. 최종 결과는 `outputs/agent_editing/detroit-observatory-live/`에 보관했습니다.

```bash
python -m scripts.run_semantic_editing \
  --live-perception --live-editing --max-iterations 2 \
  --output outputs/agent_editing/detroit-observatory-live
```

기존 출력 폴더는 보존하므로 재실행 시 새 경로를 사용합니다. 실험 한도는 `$1`입니다. 모델 접근은 메타데이터 조회로 확인했고, 키는 Git에서 제외된 `.env`에서 로드했습니다. [공식 모델 문서](https://developers.openai.com/api/docs/models/gpt-6.2-sol) · [토큰 사전 조회](https://developers.openai.com/api/docs/guides/token-counting)

## 판단과 실행

1. 멀티뷰 Perception은 은회색 돔과 밝은 벽, 기둥이 있는 현관, 창, 현대식 유리 별관을 구분했습니다. 천문 관측 용도와 고전주의 영향을 받은 양식은 추론으로, 가려진 내부 구조는 미확인으로 기록했습니다.
2. 첫 실제 계획은 후보 마스크에 여러 부위가 섞여 있어 편집을 보류했습니다. 이 결과와 사용량은 `detroit-observatory-live-initial/`에 남겼습니다. 점유 기하로부터 상부 연결 성분과 일정 높이의 지붕 조각을 별도 마스크로 분리한 뒤, 해시가 일치하는 6장 Perception 결과를 재사용해 계획을 다시 요청했습니다.
3. 첫 함수 호출에서 `R002`의 263개 블록을 `minecraft:iron_block`으로 바꿨습니다. 모델은 상부 마스크가 돔 쉘을 분리하며 철 블록이 은회색 대비를 표현한다고 판단했습니다.
4. 모델에 중간 결과의 다방향 미리보기와 원본 사진을 제공했습니다. 둘째 함수 호출에서 `I04`와 `I06`의 돔 주변 지붕 대비를 근거로 `R004`에 `minecraft:light_gray_concrete` 228개를 적용했습니다. 별관 지붕 변경 두 건은 계획에 남았고 실행되지 않았습니다.
5. 최종 실모델 검토는 돔과 본관 지붕의 톤 대비가 개선됐다고 평가했습니다. 검토 응답이 별관의 예정된 변경을 언급한 부분은 실제 블록 diff와 일치하지 않습니다. 실행 보고의 기준은 `executed_actions.json`과 전후 블록입니다. 이후 검토 프롬프트에는 검증된 변경 영역과 개수를 추가했습니다.

정합은 미검증입니다. 모델은 원본 사진에서 창문·출입구·외벽을 식별했지만 해당 블록 경계를 신뢰성 있게 좁히지 못해 영역을 미확인으로 남겼습니다. 두 지붕 마스크도 형상과 상대 위치에 근거한 추정입니다. 앞·뒤·좌·우·상단·사선 그림은 오프라인 블록 투영이며, 비교 그림의 원본 사진과 블록 카메라 사이에는 등록 관계가 없습니다.

## 검증 및 비용

전후 블록은 각각 5,434개입니다. Smooth Stone 4,943개, Iron Block 263개, Light Gray Concrete 228개가 최종 팔레트입니다. 491개의 재질이 바뀌었고 추가·제거·보호 영역 침범은 각각 0건입니다. 내보낸 `.schem`을 다시 읽어 NPZ 및 기존 점유 좌표와 대조했습니다. 전면과 사선 실루엣 IoU는 모두 `1.0`입니다.

| 실행 | 생성 | 토큰 사전 조회 | 생성 입력 / 출력 | 생성 요금 추정 USD |
| --- | ---: | ---: | ---: | ---: |
| 최초 마스크 | 3 | 3 | 24,937 / 3,880 | 0.101138 |
| 최종 마스크 | 4 | 4 | 17,933 / 2,547 | 0.0702965 |
| 합계 | 7 | 7 | 42,870 / 6,427 | **0.1714345** |

별도로 모델 메타데이터 조회 3회를 수행했습니다. 두 실행의 입력 토큰 사전 조회를 포함해 예약한 비용 상한의 합은 `$0.464585`입니다. 각 요청과 토큰 수는 해당 실행의 `api_usage.jsonl`에 기록했습니다. 실제 청구 금액은 계정의 Usage에서 확인할 수 있습니다.

`before_after_comparison.png`는 왼쪽에 원본 사진, 중앙에 편집 전, 오른쪽에 편집 후를 배치합니다. 각 뷰의 `after_*.png`와 `after_multiview.png`를 생성했습니다. `semantic_summary.json`, `semantic_regions.json`, `edit_plan.json`, `agent_trace.jsonl`에서 관찰 근거와 도구 선택 이유를, `validation_report.json`에서 형상 및 시각 검토를 확인할 수 있습니다. 사진, 배치 산출물, API 로그와 `.env`는 Git 제외 대상입니다.

## GitHub image archive

![before after comparison](results/media/agent-editing/detroit-observatory/unrecorded/unrecorded/multiple-or-unrecorded/comparison/f7efd08559fd/before_after_comparison.png)

[All archived images for this experiment](results/galleries/agent-editing/README.md) · [Source credits](results/CREDITS.md)
