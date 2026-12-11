# 실제 공개 Gaussian PLY의 CPU 변환 실험

## 입력과 무결성

Voxel51의 공개 3DGS 데이터에서 Paula Ramos가 Graphdeco 방식으로 복원한 Train 장면의 30,000 iteration을 사용했습니다. Hugging Face의 고정 revision은 `6aaba1b1dd0439c0db464842f8a6600a37e0eae9`이며, 데이터셋 카드가 표시하는 라이선스는 Apache-2.0입니다. 해당 revision의 API 파일 목록에서 정확한 경로, 바이트 수와 LFS SHA-256을 확인했습니다. [데이터셋 카드](https://huggingface.co/datasets/Voxel51/gaussian_splatting) · [고정 파일 목록 API](https://huggingface.co/api/datasets/Voxel51/gaussian_splatting/tree/6aaba1b1dd0439c0db464842f8a6600a37e0eae9/FO_dataset/train?recursive=true&expand=true)

| 항목 | 확인값 |
| --- | --- |
| 원격 PLY | `FO_dataset/train/point_cloud/iteration_30000/point_cloud.ply` |
| 로컬 PLY | `data/reconstruction/incoming/demo-train/point_cloud.ply` |
| 바이트 수 | 266,542,260 B (254.19 MiB) |
| SHA-256 | `a4c1906ce0256f5cb2255aa078d18b468dc01d8604f6eda1aaf22b235147a7a1` (LFS 값과 일치) |
| 참조 이미지 | 같은 폴더의 `00001.jpg`와 `00002.jpg`를 SHA-256 검증 후 다운로드. `00001.jpg`는 980×545 PNG로 복사해 `reference_image.png`와 결과 폴더의 `original_reference.png`로 저장. |
| 카메라 | 고정 revision의 재귀 파일 목록에서 Train 장면의 카메라 포즈, COLMAP 파일 또는 보정값을 찾지 못함. 사진은 시각 비교에 사용. |

다운로드한 데이터셋 파일은 [30,000 iteration PLY](https://huggingface.co/datasets/Voxel51/gaussian_splatting/resolve/6aaba1b1dd0439c0db464842f8a6600a37e0eae9/FO_dataset/train/point_cloud/iteration_30000/point_cloud.ply)와 [참조 JPEG 1](https://huggingface.co/datasets/Voxel51/gaussian_splatting/resolve/6aaba1b1dd0439c0db464842f8a6600a37e0eae9/FO_dataset/train/00001.jpg) 및 [참조 JPEG 2](https://huggingface.co/datasets/Voxel51/gaussian_splatting/resolve/6aaba1b1dd0439c0db464842f8a6600a37e0eae9/FO_dataset/train/00002.jpg)입니다. PLY와 생성물은 로컬에 보존합니다.

## 데이터와 좌표 확인

- Binary little-endian PLY에서 실제 Gaussian **1,074,761개**를 읽었습니다. vertex는 248 B이며 속성 62개가 모두 float32입니다. 속성은 `x/y/z`, `nx/ny/nz`, `f_dc_0..2`, `f_rest_0..44`, `opacity`, `scale_0..2`, `rot_0..3`입니다. SH 차수는 3이고 전체 원시 필드에서 NaN/Inf는 0개였습니다.
- Raw XYZ 최소값은 `[-62.352726, -67.223579, -109.320313]`, 최대값은 `[172.302643, 21.540974, 26.040634]`입니다. 변환된 scale은 약 `1.7223e-8…40.7917` 상대 단위, alpha는 `0.001877…0.99999997`입니다. WXYZ 쿼터니언의 정규화 후 노름은 부동소수점 오차 이내에서 1이었습니다.
- 참조 사진과 raw X–Y 및 Z–Y 중심점 투영을 대조했습니다. 지붕과 운전실이 선로보다 낮은 raw Y 값에 있어 **raw −Y를 위쪽**으로 해석했습니다. 이 방향은 시각적 추정입니다. 카메라 정합과 물리적 크기 보정은 하지 않았고, 차량이 격자에 대해 대각선인 방향도 그대로 두었습니다.
- 장면 전체에는 기관차에서 멀리 떨어진 배경점이 있었습니다. 3개 해상도 모두 raw XYZ ROI `[-3.6, -1.2, -2.35] … [2.2, 1.08, 2.45]`, 최소 alpha `0.05`, 기본 scale 상한 미설정을 사용했습니다. alpha 필터 후 815,561개, ROI 후 **495,441개**가 남았습니다. ROI에는 기관차와 함께 선로 및 인접 물체 일부가 남아 있습니다.

## 변환 및 측정

Windows의 WSL에서 기존 `reality2craft` 환경을 사용했습니다. Python 3.11.18, NumPy 2.4.6, SciPy 1.17.1에서 64 → 32 → 128 순으로 실행했습니다. 아래 명령의 `coordinate_system.json`은 입력 폴더에 `{"up_axis":"-Y","units":"relative scene units"}`로 준비합니다. `python`은 기존 Conda 환경의 Python이어야 합니다.

```bash
conda activate reality2craft
base=outputs/gaussian_conversion/demo-train
mkdir -p "$base"
python -m scripts.inspect_gaussian_input --scene demo-train --preview "$base/raw_centers.png"
for n in 64 32 128; do
  /usr/bin/time -v -o "$base/time_$n.txt" python -m scripts.convert_gaussian_to_minecraft \
    --scene demo-train --resolution "$n" --backend cpu --roi -3.6 -1.2 -2.35 2.2 1.08 2.45
done
```

NumPy의 기존 CPU 방식으로 Gaussian 중심을 균일한 격자에 넣었습니다. 셀마다 SH DC 기반 RGB의 opacity 가중 평균을 구하고, SciPy 최근접 검색으로 같은 ObjToSchematic 평균 RGB 팔레트의 블록에 매핑했습니다. 사용한 9개 블록은 모두 레거시 atlas에 있었고 색 대응이 비어 fallback을 적용한 복셀은 0개였습니다. [ObjToSchematic 고정 atlas](https://github.com/LucasDower/ObjToSchematic/blob/b611b52c7a87cad99127908598bab019fe9e7c3f/res/atlases/vanilla.atlas)

| 최장축 | 크기 X×Y×Z | 블록 수 | Pitch (상대 단위) | 변환 s | CLI wall s | 최대 RSS KiB | 해상도 폴더 전체 B |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 32×13×27 | 4,301 | 0.181249 | 7.921 | 9.26 | 949,604 | 695,192 |
| 64 | 64×26×53 | 18,104 | 0.090625 | 8.774 | 10.20 | 949,340 | 1,342,929 |
| 128 | 128×51×106 | 64,338 | 0.045312 | 10.242 | 11.09 | 950,288 | 2,727,099 |

변환 시간은 로더부터 미리보기까지의 내부 계측입니다. CLI wall time과 최대 RSS는 WSL의 GNU `time -v`로 측정했습니다. 해상도 폴더 용량에는 PNG와 툴이 생성한 픽셀-블록 대응 파일이 포함됩니다.

| 최장축 | `building.schem` B | `block_data.npz` B | `voxel_data.npz` B |
| ---: | ---: | ---: | ---: |
| 32 | 2,998 | 11,091 | 60,814 |
| 64 | 13,203 | 43,519 | 239,363 |
| 128 | 55,994 | 159,227 | 813,284 |

| 블록 ID (`minecraft:` 네임스페이스) | 32 | 64 | 128 |
| --- | ---: | ---: | ---: |
| `bricks` | 1,167 | 5,095 | 17,793 |
| `glass` | 129 | 493 | 2,221 |
| `iron_block` | 462 | 2,154 | 9,359 |
| `light_gray_concrete` | 338 | 1,201 | 3,830 |
| `oak_planks` | 44 | 184 | 821 |
| `polished_andesite` | 375 | 1,560 | 5,179 |
| `smooth_stone` | 644 | 2,767 | 9,501 |
| `stone_bricks` | 842 | 3,447 | 11,493 |
| `white_concrete` | 300 | 1,203 | 4,141 |

## 결과 위치와 검증

- `outputs/gaussian_conversion/demo-train/`에 `original_reference.png`, `raw_centers.png`, `gaussian_crop_preview.png`, `resolution_comparison.png`, 추가 방향 검토 이미지와 계측·검증 로그가 있습니다. 비교 이미지는 행마다 정면, 오른쪽, 위, 등각 방향을 고정하고 열마다 해상도를 배치했습니다. 중심점 이미지는 점 투영이며, 블록 이미지는 오프라인 투영입니다.
- `resolution_32/`, `resolution_64/`, `resolution_128/` 각각에서 `block_data.npz`, `building.schem`, `voxel_data.npz`, `gaussian_summary.json`, `coordinate_transform.json`, `conversion_report.json`, `provenance.json`, `preview_{front,side,top,isometric}.png`, `multiview_preview.png`, `voxel_rgb_preview.png`, 동일 범위 crop 전후 이미지를 생성했습니다.
- 세 결과를 독립적으로 다시 열어 NPZ·schematic의 좌표, 상태 문자열, dimensions, offset 일치와 NBT DataVersion 3105를 확인했습니다. 9개 ID를 Java 1.19 블록 레지스트리 데이터와 대조했습니다. 모든 복셀의 RGB가 유한하고 선택된 블록이 팔레트 최근접값인지 검사했습니다. 모든 PNG를 디코딩하고 비교 그림을 열어 확인했습니다. [PrismarineJS 고정 1.19 블록 데이터](https://github.com/PrismarineJS/minecraft-data/blob/9aba670f998f4d7b6f9ddccaff7832376a21ada5/data/pc/1.19/blocks.json)
- 관련 pytest 10개와 Ruff가 통과했습니다. Agent를 실행하는 통합 테스트 1개는 이번 실행에서 제외했습니다. GPU, OpenAI API, 실제 Minecraft 게임은 실행하지 않았습니다.

## 해석과 한계

32에서는 형태가 굵게 뭉치고, 128에서는 더 세밀한 윤곽과 함께 표면의 빈 셀과 부유 블록도 더 뚜렷합니다. 중심점 점유는 Gaussian의 공간적 퍼짐과 광선 방향에 따른 합성을 계산하지 않아 연속 표면이나 내부를 보장하지 않습니다. 또 기존 팔레트의 초록 계열이 제한되어 참조 사진의 기관차 녹색은 대부분 회색·갈색 계열로 양자화됐습니다. 블록 ID는 RGB 유사도로 선택된 결과이므로 `bricks`의 비율이 원본 차량의 벽돌 재질을 뜻하지 않습니다. 실제 사진과 정합된 3DGS 렌더링, Minecraft 월드에서의 배치는 별도 검증이 필요합니다.

## GitHub image archive

![resolution comparison](results/media/gaussian-conversion/demo-train/baseline/none/multiple-or-unrecorded/comparison/3c64bdd7e449/resolution_comparison.png)

[All archived images for this experiment](results/galleries/gaussian-conversion/README.md) · [Source credits](results/CREDITS.md)
