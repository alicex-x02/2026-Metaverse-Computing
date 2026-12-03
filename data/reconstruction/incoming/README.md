# Gaussian 복원 결과 입력

FastGS 결과를 장면별 폴더에 복사하고, 사용할 iteration의 PLY 파일 이름을 `point_cloud.ply`로 맞춥니다.

| 장면 | Windows 절대 경로 |
| --- | --- |
| Detroit Observatory | `C:\Users\user\Desktop\metaverse\data\reconstruction\incoming\detroit-observatory\point_cloud.ply` |
| Haines Shoe House | `C:\Users\user\Desktop\metaverse\data\reconstruction\incoming\haines-shoe-house\point_cloud.ply` |
| Gyeongju Tower | `C:\Users\user\Desktop\metaverse\data\reconstruction\incoming\gyeongju-tower\point_cloud.ply` |

WSL에서 같은 파일은 `/mnt/c/Users/user/Desktop/metaverse/data/reconstruction/incoming/<scene>/point_cloud.ply`입니다.

`point_cloud.ply`가 필수입니다. 다음 파일은 같은 장면 폴더에 선택적으로 넣습니다.

| 선택 입력 | 누락 시 제한 |
| --- | --- |
| `manifest.json` | 파일 속성으로 저장 규약을 판별합니다. 학습 실행 ID나 iteration 등 원본 기록은 확인할 수 없습니다. |
| `coordinate_system.json` | 변환할 때 사용자가 up-axis를 직접 지정해야 합니다. 기본 단위는 상대 장면 단위입니다. |
| `cameras.json`, `colmap/sparse/0/{cameras,images,points3D}.bin` | 카메라 포즈로 방향이나 ROI를 교차 확인할 근거가 줄어듭니다. |
| `training_config.json`, `reconstruction_metrics.json` | 학습 설정과 복원 품질 지표를 번들에서 확인할 수 없습니다. |
| `splits/`, `renders/{train,test}/`, `source_render_comparison.png` | 제공된 분할과 렌더를 검토할 수 없습니다. 로컬 중심점 미리보기는 생성할 수 있습니다. |
| `voxel_export/resolution_N/` | 서버 GPU 점유 결과를 쓸 수 없습니다. `auto`는 CPU 개발용 방식과 선택 이유를 기록합니다. |

프로젝트 루트에서 Conda 환경 `reality2craft`를 활성화하고 실행합니다.

```bash
python -m scripts.inspect_gaussian_input --scene detroit-observatory \
  --preview outputs/gaussian_conversion/detroit-raw-centers.png
python -m scripts.convert_gaussian_to_minecraft --scene detroit-observatory \
  --resolution 64 --backend auto
```

두 번째 명령에는 `coordinate_system.json`, 장면 설정, 또는 `--up-axis`를 통한 방향 지정이 필요합니다. [전송 및 검증 절차](../../../docs/GPU_LOCAL_TRANSFER.md)와 [변환 가이드](../../../docs/GAUSSIAN_INTEGRATION.md)를 참고합니다.
