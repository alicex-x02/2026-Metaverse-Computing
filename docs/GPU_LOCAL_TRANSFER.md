# GPU 서버에서 WSL 프로젝트로 Gaussian 결과 전송

## 파일 준비와 무결성 확인

서버 학습 결과에서 사용할 iteration의 `point_cloud/iteration_<n>/point_cloud.ply`를 선택해 전송 폴더에 복사합니다. `manifest.json`에는 아래 필드와 함께 exporter의 커밋, iteration, 장면 이름을 기록할 수 있습니다. 선택 입력 전체 목록은 [입력 폴더 README](../data/reconstruction/incoming/README.md)에 있습니다.

```json
{
  "ply_format": "fastgs",
  "scale_encoding": "log",
  "opacity_encoding": "logit",
  "quaternion_order": "wxyz",
  "color_encoding": "sh_dc",
  "synthetic": false
}
```

카메라 포즈, 복원 설정, 식별 가능한 렌더를 근거로 raw PLY의 수직 방향을 확인합니다. 확인한 후 `coordinate_system.json`에 `up_axis`를 `+X`, `-X`, `+Y`, `-Y`, `+Z`, `-Z` 중 하나로 기록합니다. `units`는 실제 보정 근거가 있을 때만 물리 단위로 기입합니다. 예를 들어 raw PLY에서 위쪽이 실제로 +Z이고 거리를 보정하지 않았다면 `{"up_axis":"+Z","units":"relative scene units"}`입니다.

서버 파일을 내려받은 뒤 Windows 탐색기에서 [입력 폴더 README](../data/reconstruction/incoming/README.md)의 장면 폴더에 복사합니다. Windows 폴더와 WSL의 `/mnt/c`는 같은 파일을 가리킵니다. 서버와 WSL에서 `sha256sum point_cloud.ply`를 각각 실행해 전송 전후 값이 같은지 비교합니다. PowerShell에서는 `Get-FileHash -Algorithm SHA256 .\point_cloud.ply`를 쓸 수 있습니다. 이미 입력 파일이 있는 경우 새 iteration을 별도 디렉터리에 복사하고 `--input-dir`로 지정합니다.

## 서버에서 선택적으로 GPU 복셀 내보내기

GPU 서버에서만 실행합니다. 검토한 버전은 Node.js 22 이상을 요구하는 `@playcanvas/splat-transform@3.13.1`입니다. 설치 후 `splat-transform --list-gpus`로 WebGPU 어댑터를 확인합니다. 이 방식은 바이너리 Gaussian PLY를 입력으로 사용합니다. 아래 명령에서 `/server/export/detroit-observatory`를 원본 `point_cloud.ply`가 있는 실제 경로로 바꾸고, `--gpu-pitch`는 복원 좌표 단위에 맞춰 조정합니다. 예시의 `0.05`는 데이터에 따라 달라지는 값입니다. [PlayCanvas CLI 문서](https://developer.playcanvas.com/user-manual/splat-transform/cli-reference/) · [고정 package.json](https://github.com/playcanvas/splat-transform/blob/6a750f9a468ec3560a86a37d137d4132f6167938/package.json)

```bash
npm install -g @playcanvas/splat-transform@3.13.1
splat-transform --list-gpus
python -m scripts.convert_gaussian_to_minecraft --scene detroit-observatory \
  --input-dir /server/export/detroit-observatory --resolution 64 \
  --export-on-gpu splat-transform --gpu-index 0 --gpu-pitch 0.05 --gpu-opacity 0.1
```

래퍼가 실행하는 명령의 형식은 `splat-transform --gpu 0 --voxel-size <pitch> --voxel-opacity <threshold> <input.ply> <output.voxel.json>`입니다. 위치/회전/스케일을 변경하는 CLI 옵션 없이 같은 PLY를 사용해야 로컬 변환 행렬과 일치합니다. ROI가 있다면 로컬에서 동일한 raw 좌표로 점유를 자릅니다. 초깃값으로 ROI의 최장축 길이를 64로 나누어 pitch를 잡을 수 있습니다. Gaussian의 공간 지지와 격자 정렬로 점유 범위가 넓어질 수 있으므로, 로컬 검사에서 64블록을 초과하면 서버에서 pitch를 키운 새 export를 별도 디렉터리에 생성합니다. 해상도는 기존 GPU 격자의 상한으로 검증되며 가져올 때 재샘플링하지 않습니다.

`voxel_export/resolution_64/` 아래의 `scene.voxel.json`, `scene.voxel.bin`, `export.json`을 함께 복사합니다. 래퍼의 `export.json`은 원본 PLY SHA-256, 두 복셀 파일의 SHA-256, 도구 버전, 좌표 프레임, 대상 해상도를 기록합니다. 로컬에서 셋을 대조한 뒤에만 GPU 결과로 가져옵니다. [PlayCanvas v1.1 복셀 형식](https://developer.playcanvas.com/user-manual/splat-transform/voxel-format/) · [고정 writer 소스](https://github.com/playcanvas/splat-transform/blob/6a750f9a468ec3560a86a37d137d4132f6167938/src/lib/writers/write-voxel.ts)

실제 서버의 FastGS 결과와 WebGPU 실행은 이 작업에서 검증하지 못했습니다. 합성 PLY, 사양에 맞춰 작성한 octree fixture 및 모의 CLI를 사용해 로컬 가져오기와 래퍼 호출 인자를 검증했습니다.
