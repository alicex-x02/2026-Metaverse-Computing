# 편집 실험 설정

기본 설정은 `configs/semantic_editing.yml`입니다. 동일한 사진 해시, BlockData 및 모델 프로필을 유지하고 실험마다 파일을 복사해 `--config`와 `--output`을 지정합니다.

| `features` 키 | 제어 범위 |
| --- | --- |
| `semantic_perception`, `original_image_input` | 의미 인식 사용 및 원본 사진 로드 |
| `geometry_input`, `semantic_region_grounding` | 기하 입력과 후보 마스크에 기반한 계획 |
| `geometry_preservation_constraint` | 점유 좌표 보존. 끈 경우에도 명시적 허용 영역 검사를 적용 |
| `interior_generation` | 닫힌 내부 공기의 생성 도구 |
| `visual_feedback`, `functional_validation` | 정렬된 before/after 실루엣 평가 및 지정된 이동 목표 검사 |
| `iterative_refinement` | 추가 시도 허용. 전체 실행의 상한은 최대 3회 |

`api_budget_usd`, `max_tool_calls`, `max_changes_per_action`, `max_total_changes`로 실행을 제한합니다. 실호출은 토큰 수를 먼저 세어 예산을 검사합니다. 사진 해시, 모델 프로필, 프롬프트, 스키마가 같으면 멀티뷰 의미 분석 결과를 로컬 캐시에서 읽습니다. 사용료 추정치와 요청 횟수는 실행별 로그에서 확인합니다. 이번 Detroit 편집 검증에서는 새 유료 호출이 0회였습니다.

기존 계정 조회에서 Sol, Astra, Luna가 모두 사용 가능했습니다. 공식 문서에서 세 모델이 이미지 입력, 함수 호출, Structured Outputs를 지원함을 확인했습니다. 이번에는 Mock으로 네이티브 함수 호출 응답과 제한된 실행을 검증했습니다. [Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol) · [Astra](https://developers.openai.com/api/docs/models/gpt-6.2-astra) · [Luna](https://developers.openai.com/api/docs/models/gpt-6-luna)

실험 설정과 지표 수집을 준비했습니다. 전체 ablation이나 양적 원본 색상 비교는 실행하지 않았습니다.
