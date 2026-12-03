# Scene Registry

`registry.yml`에 scene ID와 PLY 위치를 등록합니다. 상대 경로는 프로젝트 루트를 기준으로 읽습니다. `roi`는 원본 PLY 좌표의 XYZ 최소·최대 두 줄이며, `up_axis`는 확인한 부호와 축입니다. 생략하면 장면별 변환 설정과 입력 폴더의 `coordinate_system.json`을 사용합니다. 사진과 카메라 파일은 선택 항목입니다.

PLY 파일이 없으면 실행기의 상태는 `pending_input`입니다. 같은 경로의 PLY를 교체하면 SHA-256이 바뀌어 새 실험 입력으로 취급됩니다. 새로 정합한 ROI·방향·사진·카메라를 registry 또는 해당 입력 폴더에 함께 기록합니다. 기존 복원본도 보존하려면 새 폴더를 만들어 `--input-dir`로 지정할 수 있습니다. 등록 없이 쓸 때 파일명을 `point_cloud.ply`로 두고 해당 폴더에 `coordinate_system.json`을 둡니다.

예시 및 라이선스 기록 방법은 [실험 프레임워크](../../docs/EXPERIMENT_FRAMEWORK.md)에 있습니다.
