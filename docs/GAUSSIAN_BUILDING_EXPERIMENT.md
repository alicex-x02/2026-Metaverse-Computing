# E-04 · 실제 건축물의 Gaussian PLY CPU 변환

## 실험 입력

덴마크 리베 인근의 **Seem Kirke**를 사용했습니다. Peter Rødsgaard Rasmussen(`roedsgaard`)이 DJI 드론으로 촬영하고 RealityScan과 LichtFeld Studio로 복원한 교회 외관입니다. 게시자가 장면에 표시한 라이선스는 CC BY 4.0입니다. 게시자의 렌더에서 붉은 벽돌 외벽, 청회색 지붕, 종탑과 첨탑, 둥근 후진, 아치형 창과 입구를 확인했습니다. [SuperSplat 원본 장면](https://superspl.at/scene/e832997f) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

- kishimisu의 `building.ply`는 지정 revision에 있었고, 파일 페이지에 표시된 SHA-256은 요청에 적힌 값과 일치했습니다. 모델 저장소와 코드 저장소에서 Gaussian 데이터의 출처와 라이선스를 확인할 수 없어 다운로드하지 않았습니다. [파일 페이지](https://huggingface.co/kishimisu/3d-gaussian-splatting-webgl/blob/d9bd1af40261b318a95d0f5882228f332a4c1afd/building.ply) · [렌더러 저장소](https://github.com/kishimisu/Gaussian-Splatting-WebGL)
- FUNES Ani Ruins의 SOG와 포스터는 공개 체크섬을 검증했고 CPU에서 PLY로 변환했습니다. 공개 포스터는 유적지 전체를 내려다본 장면으로, 단독 교회의 외관과 ROI를 이 장면에서 확인하지 못했습니다. Ani 자료는 로컬 `demo-ani-source-review` 경로로 옮겼습니다. [FUNES 컬렉션과 이용 조건](https://funes.world/datasets/3dgs-cultural-heritage)

| 항목 | Seem Kirke 확인값 |
| --- | --- |
| 원본 파일 | SuperSplat `e832997f/v1`의 unbundled SOG v2. 공개 뷰어의 `meta.json`과 거기서 참조하는 WebP 7개, 총 11,862,740 B |
| 로컬 입력 | `data/reconstruction/incoming/demo-building/point_cloud.ply` |
| 로컬 PLY | 226,795,353 B (216.29 MiB), binary little-endian, vertex당 float32 59개(236 B) |
| PLY SHA-256 | `050caca30819e84ecb7ffb3eaf61a96ce514512ace34c25dff1e703080ae1132` |
| 원본 참조 | 게시자의 SuperSplat 렌더 포스터. 원본 촬영 사진과 보정된 카메라 포즈는 확보하지 못함. |
| 전체 Gaussian | 960,991개. SOG manifest와 PLY count 일치 |

[SOG 다운로드 manifest](https://d28zzqy0iyovbz.cloudfront.net/e832997f/v1/meta.json) · [공개 렌더 포스터](https://s3-eu-west-1.amazonaws.com/images.playcanvas.com/splat/e832997f/v1/xl.webp)

## 파일 변환 및 좌표 검증

PlayCanvas SplatTransform 3.13.1(커밋 `6a750f9`)으로 CPU에서 SOG를 비압축 Graphdeco 호환 PLY로 디코딩했습니다. 디코더의 원본 출력 `point_cloud.decoder.ply`는 로컬에 보존했습니다. v2의 8비트 opacity가 정확히 1인 23,909개는 디코더에서 logit `+Inf`로 출력되어 기존 로더 검사에 걸렸습니다. 실험 입력 복사본에서 이 값들만 float32 `1000.0`으로 바꿨습니다. 기존 로더와 같은 float64 sigmoid로 디코딩하면 alpha 배열이 완전히 일치함을 검사했고, 다른 모든 필드와 나머지 logit도 동일했습니다. Gaussian의 추가 또는 삭제는 없었습니다. 디코더 PLY의 SHA-256은 `e565bad4891dd12617fa758cdae52869b40f9c642b549046850b1d604f2aef33`입니다. [공식 CLI 문서](https://developer.playcanvas.com/user-manual/splat-transform/cli-reference/) · [opacity 변환 구현](https://github.com/playcanvas/splat-transform/blob/6a750f9a468ec3560a86a37d137d4132f6167938/src/lib/utils/opacity.ts)

- PLY에 XYZ, log scale 3개, WXYZ quaternion 4개, opacity logit, SH DC 3개, `f_rest_0..44`가 있습니다. 저장 헤더는 SH 3차를 담지만, 원본 SOG의 고차 계수 코드북이 0으로 채워져 PLY에서도 고차 계수는 모두 0입니다. SOG의 양자화된 위치·회전·scale·SH 값을 디코딩했으므로 압축 전 학습 체크포인트와의 동일성은 확인할 수 없습니다.
- Raw XYZ 범위는 `[-27.076384,-27.971455,-22.021227] … [27.189543,2.713632,26.677128]`입니다. 입력 전체 속성의 NaN·Inf는 0개입니다. 디코딩한 scale 범위는 `2.480e-7…3.65445`, alpha 범위는 `0.003922…1`이며, 정규화 WXYZ 노름은 오차 `4e-16` 이내에서 1입니다.
- XYZ 투영에서 지붕·첨탑은 지면보다 raw Y가 작았고, 건물의 긴 축은 raw X와 대체로 나란했습니다. 참조 렌더와 대조해 **raw −Y**를 위쪽으로 정했습니다. 상대 장면 단위를 쓰며 별도 회전이나 물리적 크기 보정은 하지 않았습니다.
- raw XYZ ROI는 `[-13.2,-28.1,-6.2] … [18.5,0.4,6.2]`입니다. 지붕·첨탑을 포함하고 바깥 묘역과 수목을 줄이도록 정했습니다. 건물 가까이의 지면과 일부 배경점은 남아 있습니다. 동일한 최소 alpha `0.05`를 적용한 뒤 940,466개, ROI 적용 후 **837,345개**를 사용했습니다.

## 변환 재현과 계측

기존 WSL Conda `reality2craft`에서 64 → 32 → 128 순으로 실행했습니다. 모든 결과에 Train E-03과 같은 중심점 점유, opacity 가중 SH DC 색, RGB 최근접 팔레트, 최소 alpha, 기본 scale 상한을 적용했습니다. 새 CLI 장면 이름만 추가했습니다. SOG에서 디코더 PLY를 만드는 명령은 다음과 같습니다.

```bash
conda activate reality2craft
src=data/reconstruction/incoming/demo-building
npm exec --yes --package @playcanvas/splat-transform@3.13.1 -- \
  splat-transform --gpu cpu "$src/source_sog/meta.json" "$src/point_cloud.decoder.ply"
```

디코더 PLY에서 호환 PLY를 재현하려면 디코더 파일을 `point_cloud.ply`로 복사한 뒤 `r+b`로 연 복사본을 `PlyData.read(stream, mmap="r+")`로 읽습니다. vertex의 `np.isposinf(opacity)`가 정확히 23,909개인 것을 확인하고 그 위치만 `1000.0`으로 바꿔 flush합니다. 원본과 복사본에서 `expit(opacity.astype(float))`와 opacity 이외의 필드가 일치하는지 확인합니다. `coordinate_system.json`에 `{"up_axis":"-Y","units":"relative scene units"}`를 설정한 뒤 다음 명령을 실행합니다.

```bash
out=outputs/gaussian_conversion/demo-building
mkdir -p "$out"
python -m scripts.inspect_gaussian_input --scene demo-building --preview "$out/raw_centers.png"
for n in 64 32 128; do
  /usr/bin/time -v -o "$out/time_$n.txt" python -m scripts.convert_gaussian_to_minecraft \
    --scene demo-building --backend cpu --resolution "$n" --roi -13.2 -28.1 -6.2 18.5 0.4 6.2
done
```

| 해상도 | 교회 격자 X×Y×Z | 교회 블록 | 복셀+RGB s | 내부 변환 s | CLI wall s | 최대 RSS KiB | schematic B |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 32×29×13 | 2,093 | 0.676 | 7.579 | 8.90 | 847,876 | 1,772 |
| 64 | 64×58×26 | 7,972 | 0.692 | 6.177 | 7.35 | 848,180 | 6,532 |
| 128 | 128×115×51 | 29,979 | 0.673 | 7.561 | 8.49 | 848,616 | 26,866 |

복셀+RGB는 PLY 읽기와 crop을 완료한 상태에서 기존 `cpu_voxelize`의 중심점 점유 및 RGB 집계만 3회 측정한 중앙값입니다. 내부 변환은 로더부터 블록 매핑, 검증 및 미리보기까지 포함합니다. CLI wall time과 RSS는 GNU `time -v`의 1회 측정치입니다. SOG 디코딩은 별도 3.60 s, 최대 RSS 595,520 KiB였습니다.

| 크기 | Train 블록 | Train 복셀+RGB s | Train 내부 변환 s | 교회 / Train 점유율 | 교회 / Train 연결 성분 | 교회 / Train 고립 블록 % | 교회 / Train 최대 성분 % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 4,301 | 0.508 | 7.921 | 17.35% / 38.29% | 54 / 127 | 2.05% / 2.44% | 96.94% / 94.63% |
| 64 | 18,104 | 0.473 | 8.774 | 8.26% / 20.53% | 247 / 719 | 2.97% / 3.32% | 96.79% / 94.45% |
| 128 | 64,338 | 0.511 | 10.242 | 3.99% / 9.30% | 755 / 4,808 | 2.34% / 6.49% | 97.18% / 90.61% |

점유율은 배치된 블록 수를 전체 직육면체 격자 크기로 나눈 값입니다. 연결 성분은 면을 공유하는 6방향 이웃 기준입니다. 고립 블록은 이웃이 없는 크기 1 성분이며, 공중에 있는 모든 블록을 뜻하지 않습니다. Train은 기존 저장 결과를 읽기 전용으로 평가했습니다. 두 장면 모두 평가 후 블록을 제거하거나 구멍을 채우지 않았습니다. [E-03 계측 및 재질 분포](GAUSSIAN_DEMO_EXPERIMENT.md)

| 교회 블록 ID (`minecraft:` 생략) | 32 | 64 | 128 |
| --- | ---: | ---: | ---: |
| `bricks` | 252 | 860 | 3,022 |
| `glass` | 315 | 1,182 | 4,041 |
| `iron_block` | 265 | 1,335 | 7,124 |
| `light_gray_concrete` | 17 | 111 | 403 |
| `oak_planks` | 17 | 91 | 487 |
| `polished_andesite` | 96 | 422 | 1,458 |
| `smooth_stone` | 546 | 1,786 | 5,908 |
| `stone_bricks` | 137 | 511 | 1,923 |
| `white_concrete` | 448 | 1,674 | 5,613 |

## 시각 비교와 검증

1. 이 표본에서 교회의 종탑, 박공지붕, 후진이 Train의 기관차보다 작은 해상도에서도 구분됩니다. 교회는 격자에 더 잘 정렬되어 있고 ROI에 남은 Gaussian 수도 더 많습니다. 블록 수와 직육면체 점유율은 이 차이를 설명하는 품질 지표로 단독 해석할 수 없습니다.
2. 64·128에서 넓은 벽과 지붕의 윤곽이 유지되고, 최대 연결 성분이 교회 블록의 약 97%를 포함합니다. 지붕에는 줄무늬 빈 셀이 있고, 표면 전체의 연속성은 보장되지 않습니다.
3. 128 정면 확대에서 창열과 측면 입구 윤곽이 보입니다. 일부는 어두운 재질이나 몇 블록의 색 변화로 나타나며, 실제 개구부의 정확한 형상과 통과 가능 여부는 확인하지 않았습니다.
4. 128에서도 703개가 고립 블록이고, 첨탑 꼭대기 일부와 지면 가장자리에서 단절이 보입니다. 다만 같은 해상도의 Train보다 고립 비율이 낮고 최대 성분 비율이 높습니다.
5. 청회색 지붕과 외벽의 색 차이는 보이지만, 참조 이미지의 붉은 벽돌 벽은 상당 부분 회색·흰색 계열로 바뀌었습니다. 지붕의 일부에 `glass`가 선택됐습니다. 이 ID는 색 유사도의 결과이며, 납 지붕이 유리라는 뜻이 아닙니다.
6. 중심점 방식은 동일 조건의 No Agent 기준선으로 사용할 수 있습니다. 일반화와 정확도 평가는 독립 건축물 여러 개, 원본 표면 또는 정합 이미지가 있어야 합니다. 후속 비교에서는 위치·방향·ROI의 영향과 표면 연결성, 시각적 색 오차를 따로 측정할 수 있습니다.

로컬 `outputs/gaussian_conversion/demo-building/`에 `original_reference.png`, `raw_centers.png`, `gaussian_six_views.png`, `gaussian_crop_preview.png`, `building_resolution_comparison.png`, `resolution_comparison.png`, `train_vs_building.png`, `building_facade_roof_details.png` 및 검증 JSON이 있습니다. 원본 참조 파일은 게시자의 3DGS 렌더입니다. 나머지 실험 이미지는 Gaussian 중심점 또는 Minecraft 블록의 오프라인 투영입니다.

세 해상도 폴더에 `building.schem`, `block_data.npz`, `voxel_data.npz`, 변환 JSON 및 미리보기가 있습니다. 재로드한 schematic과 NPZ의 좌표·재질·offset을 대조했고, DataVersion 3105, Java 1.19의 블록 ID 9종, 유한 RGB, 최근접 블록 선택 및 PNG 디코딩이 모두 확인됐습니다. 관련 pytest 10개와 Ruff를 통과했습니다. Agent를 실행하는 통합 테스트 1개는 제외했습니다. Minecraft 게임에서 불러오는 검증은 하지 않았습니다. [Java 1.19 블록 데이터](https://github.com/PrismarineJS/minecraft-data/blob/9aba670f998f4d7b6f9ddccaff7832376a21ada5/data/pc/1.19/blocks.json)

## GitHub image archive

![building resolution comparison](results/media/gaussian-conversion/demo-building/baseline/none/multiple-or-unrecorded/comparison/a306f7a58a89/resolution_comparison.png)

[All archived images for this experiment](results/galleries/gaussian-conversion/README.md) · [Source credits](results/CREDITS.md)
