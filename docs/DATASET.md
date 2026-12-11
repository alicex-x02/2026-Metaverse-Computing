# Reality2Craft 멀티뷰 건축물 데이터셋

2026년 12월 2일에 FUNES.WORLD의 `pinhole_1600`에서 Detroit Observatory, Haines Shoe House, Gyeongju Tower를 받았습니다. Hugging Face 커밋 `e5c6cbfc2a4e53daf52433e13db0043ccde3bf09`를 고정했습니다. 데이터셋은 **CC BY-NC 4.0**입니다. 비상업적 이용 범위에서 FUNES.WORLD를 출처로 표기하고 라이선스 링크와 변경 여부를 함께 표시합니다. [공식 데이터셋](https://huggingface.co/datasets/FUNESWORLD/open-3d-architecture-dataset/tree/e5c6cbfc2a4e53daf52433e13db0043ccde3bf09) · [공식 기술 문서](https://github.com/Funes-World/open-3d-architecture-dataset) · [라이선스](https://creativecommons.org/licenses/by-nc/4.0/)

## 로컬 데이터 검증 결과

| 건축물 | JPEG | Train / Test | 실제 해상도별 수량 | PINHOLE 카메라 | Sparse 점 | ZIP 바이트 | 추출 바이트 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Detroit Observatory | 217 | 189 / 28 | `1600×1200` 217장 | 1 | 152,761 | 356,494,697 | 356,458,211 |
| Haines Shoe House | 171 | 149 / 22 | `1600×1201` 170장, `1600×1113` 1장 | 2 | 144,492 | 220,990,127 | 220,957,151 |
| Gyeongju Tower | 706 | 617 / 89 | `1600×1068` 400장, `1600×1203` 148장, `1600×1196` 127장, `1600×1026` 31장 | 4 | 717,628 | 650,836,339 | 650,723,873 |
| 합계 | **1,094** | **955 / 139** | | | | **1,228,321,163** | **1,228,139,235** |

미리보기 18장 `24,016,350`바이트와 공식 메타데이터 두 파일 `39,590`바이트를 합치면 파일 크기는 **2,480,516,338바이트(2.31 GiB)**입니다. WSL에서 `du -s -B1`로 측정한 세 저장 폴더의 디스크 사용량은 Hugging Face 로컬 캐시를 포함해 **2,482,831,360바이트**입니다.

세 ZIP의 크기와 SHA-256은 공식 `scenes.json`과 `SHA256SUMS.txt`의 값과 일치했습니다. `pinhole_1600` ZIP 세 개와 메타데이터 두 개를 받았습니다. 원본 고해상도 아카이브는 다운로드 범위에서 제외했습니다. [공식 SHA-256 목록](https://huggingface.co/datasets/FUNESWORLD/open-3d-architecture-dataset/blob/e5c6cbfc2a4e53daf52433e13db0043ccde3bf09/metadata/SHA256SUMS.txt) · [공식 씬 메타데이터](https://huggingface.co/datasets/FUNESWORLD/open-3d-architecture-dataset/blob/e5c6cbfc2a4e53daf52433e13db0043ccde3bf09/metadata/scenes.json)

| ZIP | 검증한 SHA-256 |
| --- | --- |
| `detroit-observatory.zip` | `8efa5dab84e2db0b027e395dec7d37867ccc2bedb05a9269110930a5d57922a4` |
| `haines-shoe-house.zip` | `50f2db3828f9016bc8229ff358b392bca4f2860bcda1b5fe584285300535438b` |
| `gyeongju-tower.zip` | `bcb692b97d5905197b9f63f46a6fe9065870995251af787648c3521f168b87f0` |

## 디렉터리와 포즈 형식

```text
data/raw/funes/
├── metadata/{SHA256SUMS.txt,scenes.json}
└── pinhole_1600/{detroit-observatory,haines-shoe-house,gyeongju-tower}.zip
data/images/funes/<scene>/
├── images/                           # 왜곡 보정된 JPEG
├── sparse/0/
│   ├── cameras.bin                   # PINHOLE의 fx, fy, cx, cy 및 해상도
│   ├── images.bin                    # 등록 이미지 및 COLMAP world-to-camera 포즈
│   ├── points3D.bin                  # SfM 희소 점군
│   └── {frames,rigs}.bin
├── sparse_pc.ply                     # 점군 초기화용 PLY
├── transforms.json                   # 4×4 OpenGL camera-to-world, 카메라 정보, split
└── splits/{train.txt,test.txt,llffhold8_manifest.json}
outputs/dataset_preview/<scene>/      # 원본 JPEG 사본 6장씩
```

JPEG, COLMAP 등록 이미지, `transforms.json`의 파일명이 세 씬에서 모두 일치했습니다. JPEG 해상도와 COLMAP 및 JSON의 내부 파라미터를 대조했고, COLMAP의 Hamilton quaternion 및 translation을 역변환하고 카메라 Y·Z축을 뒤집어 JSON의 OpenGL 포즈와 비교했습니다. `sparse_pc.ply`의 정점 수는 `points3D.bin`의 점 수와 일치했습니다. [COLMAP 포맷](https://colmap.github.io/format.html) · [Nerfstudio 좌표 규약](https://docs.nerf.studio/quickstart/data_conventions.html) · [FUNES 변환 코드](https://github.com/Funes-World/open-3d-architecture-dataset/blob/main/scripts/build_benchmark_pack.py)

세 씬의 공식 split은 파일명 사전순으로 정렬하고 0부터 세어 `index % 8 == 0`인 이미지를 test로 사용하는 `llffhold=8`입니다. 텍스트 목록, JSON 목록, split manifest가 일치하며, JSON의 validation 목록은 test와 같습니다. 독립적인 validation이 필요한 실험에서는 train 안에서 따로 분리합니다. [FUNES split 프로토콜](https://github.com/Funes-World/open-3d-architecture-dataset#technical-scope--evaluation-notes)

미리보기는 카메라 위치가 다른 사진을 골라 JPEG를 그대로 복사했습니다. Haines Shoe House의 첫 장은 건물이 잘 보이는 근접 사진을 직접 골랐습니다. [Detroit Observatory 6장](../outputs/dataset_preview/detroit-observatory/) · [Haines Shoe House 6장](../outputs/dataset_preview/haines-shoe-house/) · [Gyeongju Tower 6장](../outputs/dataset_preview/gyeongju-tower/)

## 참조 Mesh

공식 데이터셋의 참조 삼각형 메시는 `archives/<scene>.zip` 내부 `models/OBJ/`와 `models/PLY/`에 있습니다. `pinhole_1600`의 `sparse_pc.ply`는 SfM 초기화 점군입니다. Hugging Face와 Zenodo의 공개 파일 목록에서 참조 PLY 단독 파일은 확인되지 않았습니다. [공식 아카이브 구조](https://github.com/Funes-World/open-3d-architecture-dataset#directory-layouts) · [Hugging Face 아카이브 목록](https://huggingface.co/datasets/FUNESWORLD/open-3d-architecture-dataset/tree/e5c6cbfc2a4e53daf52433e13db0043ccde3bf09/archives) · [Zenodo 파일 목록](https://zenodo.org/api/records/24588582)

별도로 FUNES.WORLD의 건축물 페이지에서 공개 OBJ 링크를 확인했습니다. 세 링크 모두 HTTP `200`과 파일 크기를 반환했고, 시작 바이트에서 OBJ 정점 레코드를 확인했습니다. 아래 링크는 전체 파일을 내려받지 않고 검증했습니다. 아카이브 내부 메시와 동일한지와 텍스처 파일 접근 가능 여부는 미확인입니다.

| 건축물 | 개별 OBJ | HTTP Content-Length | 출처 |
| --- | --- | ---: | --- |
| Detroit Observatory | [OBJ](https://cdn.funes.world/Detroit_Observatory_glb_b6f47bc796.obj) | 46,381,066 B | [FUNES 건축물 페이지](https://funes.world/entities/detroit-observatory) |
| Haines Shoe House | [OBJ](https://cdn.funes.world/The_Shoe_House_glb_49d86ef45c.obj) | 24,948,417 B | [FUNES 건축물 페이지](https://funes.world/entities/haines-shoe-house) |
| Gyeongju Tower | [OBJ](https://cdn.funes.world/Gyeongju_Tower_from_vertex_b03bae5c6f.obj) | 11,341,522 B | [FUNES 건축물 페이지](https://funes.world/entities/gyeongju-tower) |

Detroit와 Haines의 OBJ 헤더에는 각각 `DetroitObservatory-glb.mtl`과 `TheShoeHouse-glb.mtl` 참조가 있습니다. 텍스처 재현이 필요하면 OBJ 외에 MTL 및 텍스처 경로도 확인해야 합니다.

## 재실행 및 3DGS 학습 전 확인 사항

기존 `reality2craft` Conda 환경에 conda-forge의 `huggingface_hub 2.5.0`을 설치했습니다. `setup.sh`에서도 같은 의존성을 설치할 수 있습니다. [다운로드 스크립트](../scripts/download_dataset.py)

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate reality2craft
python scripts/download_dataset.py
python scripts/download_dataset.py --offline
```

기본 실행은 고정된 공식 커밋의 파일 목록을 조회하고 필요한 파일만 내려받습니다. `--offline`은 로컬 ZIP과 메타데이터로 검증과 준비 작업을 실행합니다. `--scene <slug>`를 지정하면 특정 씬만 처리합니다. ZIP의 SHA-256이 다르거나 기존 추출·미리보기 파일이 검사를 통과하지 못하면 해당 파일을 보존하고 오류를 반환합니다.

- 학습에 필요한 이미지, 카메라, 포즈, 초기화 점군, split은 세 씬 모두 갖췄습니다. Graphdeco 계열에는 씬 폴더의 `images/`와 `sparse/0/`를 그대로 전달할 수 있으며, Nerfstudio 계열에는 `transforms.json`과 `sparse_pc.ply`를 포함해 전달합니다. 이미 보정된 이미지라 COLMAP 재실행이나 재왜곡 보정은 필요하지 않습니다. [Graphdeco 입력 구조](https://github.com/graphdeco-inria/gaussian-splatting#processing-your-own-scenes) · [FUNES 학습 예시](https://github.com/Funes-World/open-3d-architecture-dataset#quickstart-with-3d-gaussian-splatting--nerfstudio--gsplat--brush)
- 별도 GPU 환경에서 첫 로드 시 사용 중인 데이터 로더가 씬별 `fx`, `fy`, `cx`, `cy`와 공식 split을 유지하는지 확인합니다. Haines와 Gyeongju는 해상도와 카메라 내부 파라미터가 여러 종류입니다. 메모리 때문에 크기를 줄일 경우 이미지와 내부 파라미터를 함께 조정합니다.
- 건축물 치수나 Minecraft 블록 스케일 산출 전에는 SfM의 임의 스케일과 건축물의 위쪽 축을 실측 치수 또는 신뢰할 수 있는 기준에 맞춰 정렬합니다. 메시 비교가 필요하면 별도로 메시를 확보한 뒤 좌표계를 정합합니다. [FUNES 메시 및 스케일 참고](https://github.com/Funes-World/open-3d-architecture-dataset#technical-scope--evaluation-notes)

## GitHub image archive

![01  DSC8691](results/media/funes-capture-photos/gyeongju-tower/none/none/multiple-or-unrecorded/reference/fc38e414938e/_DSC8691.webp)

[All archived images for this experiment](results/galleries/dataset-preview/README.md) · [Source credits](results/CREDITS.md)
