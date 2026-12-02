# Reality2Craft 편집 Agent 구조

```mermaid
flowchart LR
    A[FUNES 원본 JPEG] --> P[Semantic Perception]
    B[기존 NPZ 및 Sponge schematic] --> G[좌표·표면·후보 마스크]
    P --> L[Geometry-grounded Planning]
    G --> L
    L --> E[검증된 도구 및 Mock World 편집]
    E --> C[Critic 및 검증]
    C -->|통과| O[편집 schematic과 미리보기]
    C -->|실패 시 롤백| E
```

`scripts.run_semantic_editing`은 입력, 산출물 및 단계 실행을 연결합니다. `block_observation.py`는 점유 블록, 외부와 연결된 공기, 외부 표면의 방향, 연결 성분, 단면과 후보를 계산합니다. `editing_preview.py`는 파일로 시각화하고 각 픽셀이 가리키는 로컬 XYZ를 저장합니다. `semantic_editing.py`는 인식 결과, 계획, 실행과 Critic의 입출력을 정의합니다. `editing_tools.py`는 Pydantic 도구 인자를 검증하고 Mock World 상태를 변경합니다.

FUNES COLMAP 카메라, CDN OBJ, Minecraft 블록 좌표 간 정합은 미검증입니다. 앞/뒤/좌/우는 Minecraft 로컬 축을 기준으로 명명합니다. 후보 마스크는 블록 점유와 면 방향으로 만들며, 사진은 후보의 의미를 판단하는 보조 증거입니다. 창 후보에는 직교 실루엣의 구멍을 기록하되 위치 깊이와 용도는 미확인으로 표시합니다.

현재 `GeometrySource` 구현은 기존 BlockData를 로드합니다. 3DGS를 연결할 때는 동일 인터페이스에 변환된 BlockData와 출처를 제공하고, 별도 조회 도구로 Gaussian 통계, 카메라 가시성, 관심 영역의 렌더·색상 및 좌표 변환을 전달합니다. Gaussian PLY는 로컬에 남겨두고 필요한 공간 질의 결과만 모델 입력으로 만듭니다. 보호 영역을 바꾸기 전에 카메라·Gaussian·Minecraft 좌표의 변환을 검증합니다.

실행 단계는 관찰과 재질 편집을 우선 지원합니다. 창·출입구의 제한 도구, 닫힌 내부 공기에서의 생성 도구, 경로 탐색과 롤백을 사용할 수 있습니다. Detroit의 구조 보정, 내부 생성과 실게임 물리 검증은 아직 수행되지 않았습니다.
