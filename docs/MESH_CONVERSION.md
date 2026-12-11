# Reality2Craft Phase 01 — OBJ → Minecraft

FUNES.WORLD의 공개 사진측량 OBJ 세 개를 다운로드했습니다. Detroit Observatory는 CPU에서 ObjToSchematic으로 변환했습니다. 원본과 변환 산출물은 각각 `data/meshes/funes/`와 `outputs/mesh_conversion/`에 보관합니다. [데이터셋과 원본 링크](DATASET.md)

## 원본 메시와 재질

| 건축물 | 바이트 | 정점 / 삼각형 | UV 좌표 / UV가 있는 면 | 사용 재질 | MTL |
| --- | ---: | ---: | ---: | ---: | --- |
| Detroit Observatory | 46,381,066 | 238,108 / 394,478 | 237,893 / 394,109 | 320 | `DetroitObservatory-glb.mtl`, HTTP `403` |
| Haines Shoe House | 24,948,417 | 152,031 / 251,375 | 151,935 / 251,375 | 1 | `TheShoeHouse-glb.mtl`, HTTP `403` |
| Gyeongju Tower | 11,341,522 | 48,730 / 62,484 | 48,730 / 62,484 | 1 | `mtllib` 선언 없음 |

| 건축물 | OBJ 최소 `(x, y, z)` | OBJ 최대 `(x, y, z)` |
| --- | --- | --- |
| Detroit Observatory | `(-9.907576, -3.512524, -8.784969)` | `(9.504223, 3.522873, 9.446465)` |
| Haines Shoe House | `(-14.707212, -5.104216, -11.678223)` | `(11.888762, 2.996644, 14.904656)` |
| Gyeongju Tower | `(-9.010876, -4.513128, -9.836028)` | `(10.129819, 5.725815, 9.895474)` |

세 OBJ에서 정점 RGB는 확인되지 않았습니다. FUNES 공개 건축물 페이지의 OBJ 링크와 파일명은 확인했으며, 접근 가능한 별도 MTL 또는 텍스처는 확보하지 못했습니다. Detroit 변환에는 원본 색상을 알 수 없는 형상 확인용 단일 팔레트 `minecraft:smooth_stone`을 적용했습니다. 메시와 그 파생물에는 FUNES.WORLD 출처와 CC BY-NC 4.0 조건을 적용합니다. [Detroit Observatory](https://funes.world/entities/detroit-observatory) · [Haines Shoe House](https://funes.world/entities/haines-shoe-house) · [Gyeongju Tower](https://funes.world/entities/gyeongju-tower) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

## 사용한 변환기

- Lucas Dower의 ObjToSchematic 1.0 레거시, Git 커밋 `b611b52c7a87cad99127908598bab019fe9e7c3f`, BSD-3-Clause. `third_party/objtoschematic/`에서 원본 체크아웃과 `package-lock.json`을 유지하고, 프로젝트 스크립트가 고정 커밋을 확인합니다. [고정 소스](https://github.com/LucasDower/ObjToSchematic/tree/b611b52c7a87cad99127908598bab019fe9e7c3f) · [원본 라이선스](https://github.com/LucasDower/ObjToSchematic/blob/b611b52c7a87cad99127908598bab019fe9e7c3f/LICENSE)
- Upstream `package.json`은 Node `>=16.8.0`을 선언하지만 고정 소스의 headless 예제가 전역 `File`을 사용합니다. Windows Node `24.15.0`을 확인했고, WSL에서는 Linux용 Node 명령이 없어 기존 `reality2craft` 환경에 Node `22.23.5`를 설치했습니다. npm `10.9.9`로 `npm ci`를 실행했습니다. 메시 자르기에는 trimesh가 사용하는 Shapely `2.2.0`을 설치했습니다. [고정 package.json](https://github.com/LucasDower/ObjToSchematic/blob/b611b52c7a87cad99127908598bab019fe9e7c3f/package.json)
- Upstream headless 예제는 비동기 가져오기를 기다리지 않고 출력 버퍼를 디스크에 저장하지 않습니다. 프로젝트의 Node 어댑터가 가져오기를 기다리고 반환된 버퍼를 저장합니다. Webpack 에셋을 읽는 모듈과 호환되도록 Node 로더를 설정합니다. 이외의 가져오기, `bvh-ray` 복셀화, 블록 배정, Sponge v2 출력에는 upstream `WorkerClient`를 사용합니다. 미리보기는 Matplotlib Agg로 그렸습니다. [고정 headless 소스](https://github.com/LucasDower/ObjToSchematic/blob/b611b52c7a87cad99127908598bab019fe9e7c3f/tools/headless.ts) · [Sponge Schematic v2](https://github.com/SpongePowered/Schematic-Specification/blob/master/versions/schematic-2.md)

고정 커밋의 exporter 목록에는 `.schematic`, `.litematic`, `.schem`, `.nbt`, uncompressed JSON, indexed JSON이 있습니다. 이번 실행과 Python 검증에는 `.schem`을 사용했습니다. [Exporter 목록](https://github.com/LucasDower/ObjToSchematic/blob/b611b52c7a87cad99127908598bab019fe9e7c3f/src/exporters/exporters.ts)

## Detroit 전처리

원본의 돔과 지붕 위치를 사영해 `+Y`가 위쪽임을 확인했습니다. 원본 축을 유지했으며 지리적 방위는 검증하지 않았습니다. `configs/conversion.yml`의 두 영역을 trimesh로 잘라 돔, 본관, 연결부와 별관을 남겼습니다. 주변 수목과 넓은 도로·지면은 대부분 제거됐으며 건물에 붙은 일부 지면은 남아 있습니다. 복셀 크기는 자른 메시의 최장축을 기준으로 정했고 세 축에 같은 비율을 적용했습니다.

## Detroit 실행 결과

자른 메시의 최장축은 `X`이고 크기는 약 `11.20 × 5.62 × 8.15` OBJ 단위입니다. 변환기에 64,060개 정점과 102,921개 삼각형을 넘겼습니다.

| 최장축 목표 | 결과 크기 `X × Y × Z` | 점유 블록 | 복셀화 | 전체 Node 실행 | 최대 RSS | 형상 관찰 |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 32 | `31 × 17 × 23` | 1,249 | 0.257초 | 59.35초 | 293.6 MiB | 돔과 별관은 구별되며 돔의 계단이 굵습니다. |
| **64** | **`64 × 33 × 47`** | **5,434** | 0.266초 | 53.97초 | 300.8 MiB | 돔 곡률과 지붕 단차가 잘 구별되어 기본값으로 유지했습니다. |
| 128 | `128 × 65 × 93` | 23,174 | 0.363초 | 56.38초 | 334.4 MiB | 외벽과 지붕 세부 형상이 늘고 원본 메시의 작은 요철도 드러납니다. |

32블록은 변환기에 넘긴 목표입니다. Upstream 복셀화가 만든 실제 점유 X 범위는 31블록입니다. 전체 실행시간은 Node 모듈 로드, OBJ 가져오기, 복셀화, 블록 배정, `.schem` 쓰기를 포함합니다. 최대 RSS는 `/usr/bin/time`으로 측정했으며, 메시 전처리와 미리보기는 별도입니다.

`outputs/mesh_conversion/detroit-observatory/`에는 `original_mesh_preview.png`, `voxel_preview_{32,64,128}.png`, 해상도별 `.schem`, `building.schem`, `block_data.npz`, `conversion_report.json`을 저장했습니다. 모든 그림은 오프라인 CPU 미리보기입니다. `building.schem`이 64블록 목표 파일과 바이트 단위로 같음을 확인했습니다. Sponge v2, `DataVersion=3105`이며, 배치된 5,434개 블록은 모두 `minecraft:smooth_stone`입니다.

기본 `.schem`과 NPZ를 각각 Python으로 읽어 블록 전체가 일치함을 확인했습니다. Mock World에서 `(61, 0, 4)`의 블록을 `minecraft:oak_log[axis=y]`로 변경하고 공통 형식으로 내보낸 뒤 상태를 다시 확인했습니다. Minecraft 게임 내부 가져오기와 렌더링은 향후 설치 후 확인할 항목입니다.

## 재실행

```bash
bash setup.sh
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate reality2craft
python scripts/download_meshes.py
python scripts/convert_mesh_to_minecraft.py
```

다운로드 스크립트에 `--inspect-only`를 주면 로컬 OBJ를 네트워크 없이 조사합니다. 변환 스크립트는 처음 실행할 때만 고정 checkout과 npm 의존성을 준비합니다. 이미 결과 폴더가 있으면 `--output-dir`에 새 경로를 지정해 재실행합니다. 설정은 [conversion.yml](../configs/conversion.yml)에 있습니다.

## Python 공통 블록 데이터

`block_data.npz`에는 `coordinates` (`N×3` 정수 x/y/z), `palette_indices`, `palette`, `dimensions`, `offset`을 저장합니다. 팔레트 항목은 `minecraft:oak_log[axis=y]` 같은 이름공간 포함 상태 문자열입니다. 블록 수와 재질 분포는 점유 블록에 대해 계산합니다. 같은 형식으로 향후 다른 복셀 소스에서 좌표와 블록 상태를 넣을 수 있습니다.

```python
from pathlib import Path
from src.minecraft.block_data import BlockData, read_schematic

scene = Path("outputs/mesh_conversion/detroit-observatory")
blocks = read_schematic(scene / "building.schem")
world = blocks.to_mock_world()
position = next(iter(world.blocks))
world.set_block(position, "minecraft:oak_log[axis=y]")
edited = BlockData.from_mock_world(world, blocks.dimensions, blocks.offset)
edited.save_npz(scene / "block_data_edited.npz")
```

## GitHub image archive

![voxel preview 32](results/media/mesh-conversion/detroit-observatory/none/none/multiple-or-unrecorded/views/de4e01a59fc0/voxel_preview_32.png)

[All archived images for this experiment](results/galleries/mesh-conversion/README.md) · [Source credits](results/CREDITS.md)
