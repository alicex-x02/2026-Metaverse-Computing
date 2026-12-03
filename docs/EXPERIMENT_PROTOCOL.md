# Reality2Craft 실험 프로토콜

## A · 모델 선정

모델 선정용 장면은 최종 평가용 장면과 분리합니다. Scene Registry의 `metadata.evaluation_split`은 메타데이터이며 실제 장면 선정은 matrix 설정에서 결정합니다. 선정 실행에서는 하나의 Agent 구현과 같은 초기 NPZ SHA-256, 사진·카메라 입력, 편집 도구, 작업 목표 및 사전에 정한 반복·예산으로 모델 profile만 바꿉니다. 사용할 수 있다고 검증한 모델만 등록합니다.

사전에 모델 선정 지표와 동점 처리 방식을 정합니다. 정답 또는 정합 자료가 준비되면 의미 요소 정확도, 재질 정확도, geometry similarity를 평가하고, 실행 시간과 토큰 사용량 및 비용을 별도 보고합니다. 선정 근거는 `configs/models/best_model.yml`에 profile, 실험 ID, 평가 지표와 함께 기록합니다.

## B · Grounding 효과 검증

최종 평가 장면에서 `baseline`, `llm`, `llm_sam`을 각각 실행합니다. 두 LLM Method는 A에서 선정한 모델, reasoning effort, 예산, 편집 도구, 프롬프트와 피드백 절차를 공유합니다. SAM 지원 영역만 독립변수로 추가합니다. 실행 전에 입력 fingerprint와 초기 NPZ 해시가 같은지 확인합니다.

| 항목 | 지금 기록하는 값 | 향후 검증 |
| --- | --- | --- |
| 형상 | 초기 대비 점유 IoU, 변경 블록 수, 6방향 연결 성분, 고립 비율 | 정합한 실제 건물 표면과의 거리, 외관 보존 |
| 재질 | 변경 수, 최종 블록 분포 | 정답 주석과의 일치 |
| 의미 영역 | 미측정 | 의미 요소 및 영역 IoU |
| 내부 | 미측정 | 출입구와 경로가 지정된 조건에서 도달성 |
| Minecraft | schematic 재로드, 게임 검증 `not_tested` | 검증된 schematic의 실제 월드 배치 및 게임 내 평가 |

SAM provider의 입력 계약에는 참조 이미지, Gaussian PLY, 카메라, 좌표 변환, 의미 레이블과 동일 초기 BlockData가 있습니다. 영역을 편집에 쓰려면 초기 해시·Gaussian 인덱스 범위·Minecraft 로컬 좌표 및 독립적으로 저장한 대응표를 검증해야 합니다. 실제 SAM 구현체와 정합을 선정한 다음, 기존 Agent 도구의 입력으로 연결합니다.

Minecraft 연동은 검증된 Method 결과의 `BlockData`와 `building.schem`을 입력으로 받는 별도 단계입니다. 월드 연결과 좌표 배치 결과는 공통 검증의 게임 필드로 기록할 수 있습니다. 이 단계에서는 기존 mock 편집 및 오프라인 schematic 검증만 수행합니다.
