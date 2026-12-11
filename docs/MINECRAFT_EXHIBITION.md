# Seem Kirke Minecraft 전시

Prism Launcher의 `Reality2Craft-Lab-1.19.2` 인스턴스에서 `Reality2Craft Lab` Creative Superflat 월드를 사용했습니다. Minecraft 1.19.2, Java 17.0.15, Fabric Loader 0.16.14, Fabric API 0.77.0+1.19.2, GDMC-HTTP 1.6.0-1.19.2, Python GDPC 8.1.0 조합입니다. 이 조합에서 블록 읽기·쓰기·상태 재조회가 작동하므로 기존 인스턴스를 유지했습니다. [GDMC-HTTP 1.6.0 엔드포인트](https://github.com/Niels-NTG/gdmc_http_interface/blob/v1.6.0/docs/Endpoints.md)

## 연결 및 실행

Prism에서 인스턴스를 실행하고 **Singleplayer → Reality2Craft Lab**을 엽니다. Windows PowerShell에서 `curl.exe -fsS http://127.0.0.1:9000/version`을 실행하면 `1.19.2`가 반환됩니다. WSL NAT 환경에서는 기본 경로의 Windows 게이트웨이를 자동으로 탐색합니다. 실험 당시 게이트웨이는 `172.28.80.1`이었습니다. Mirrored 환경과 Windows에서는 루프백을 먼저 시도합니다. 로컬 호스트를 직접 지정하려면 `GDMC_HOST` 또는 `--host`를 사용하세요. 포트 포워딩이나 방화벽 변경 없이 검증했습니다.

```bash
conda activate reality2craft
python -m scripts.deploy_minecraft --check-connection
python -m scripts.deploy_minecraft --smoke --live
python -m scripts.deploy_exhibition --dry-run
python -m scripts.deploy_minecraft --method baseline --live
python -m scripts.deploy_exhibition --live --visit
python -m scripts.deploy_exhibition --verify
```

`--condition v3-terra-sam --live`는 지정한 조건만, `--agent-version v3 --live`는 해당 버전의 전시 슬롯만 배치합니다. `--status`는 로컬 manifest를 읽습니다. `--resume --live`는 동일 월드의 위치와 원본 해시를 확인한 뒤 기존 일치 블록을 건너뜁니다. 전시처 밖에 별도로 배치하려면 `--source saved.schem --origin 650 128 --output outputs/minecraft_deployment/custom --live`처럼 파일, X·Z, 독립 저장 폴더를 지정합니다. 추후 다른 조건의 실험 결과도 `--condition`과 함께 별도 위치에 배치할 수 있습니다.

기본 위치는 `configs/minecraft_exhibition.yml`에서 관리합니다. 배치 전 월드 높이맵과 각 부피를 읽습니다. 평탄하지 않거나 기존 블록이 있는 위치에서는 중단합니다. 실패 기록에는 충돌 또는 서버가 거부한 블록 상태가 남습니다. `GDMC_HOST` 연결이 안 되면 월드가 열려 있는지 확인한 뒤 `--check-connection`을 다시 실행하세요. 연결이 끊겼다면 같은 월드를 연 뒤 재개할 수 있습니다. 표지판과 manifest가 다른 월드를 가리키면 새 폴더와 빈 위치를 지정해야 합니다.

## 실제 배치

지면은 Y=-60입니다. 각 건축물은 64×58×26이고 회전이나 재질 치환 없이 로컬 좌표를 평행 이동했습니다. 전체 전시 범위는 `(187,-60,124)`부터 `(513,-3,207)`입니다. 열 사이 22블록, 두 줄 사이 28블록의 잔디 통로를 확보했습니다. 건축물별 표지판 8개와 위치 확인 표지판 1개를 배치해 텍스트를 재조회했습니다. 표지판은 건축물 블록 수에서 제외했습니다.

| 위치 | 결과 | 모델 | SAM | 원본 / 배치 | 실패 | 일치율 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 1행 1열 | Baseline | — | 없음 | 7,972 / 7,972 | 0 | 100% |
| 1행 2열 | Agent V1 | Luna | 없음 | 7,972 / 7,972 | 0 | 100% |
| 1행 3열 | Agent V2 | Terra | 없음 | 7,972 / 7,972 | 0 | 100% |
| 1행 4열 | Agent V3 | Luna | 없음 | 7,972 / 7,972 | 0 | 100% |
| 2행 1열 | Agent V3 | Luna | 없음 | 7,972 / 7,972 | 0 | 100% |
| 2행 2열 | Agent V3 | Luna | 사용 | 7,972 / 7,972 | 0 | 100% |
| 2행 3열 | Agent V3 | Terra | 없음 | 7,972 / 7,972 | 0 | 100% |
| 2행 4열 | Agent V3 | Terra | 사용 | 7,972 / 7,972 | 0 | 100% |

2행 1열의 Luna V3는 두 비교 줄에서 같은 조건을 볼 수 있도록 반복했습니다. Luna V3, Luna V3 + SAM, Terra V3의 최종 BlockData 해시가 같아도 각자의 실험 조건과 표지판을 유지했습니다. 다른 장면의 M-13 결과와 기존 보조 모델 실험은 이 전시의 배치 대상에 섞지 않았습니다.

첫 저장 후 다시 열었을 때 Baseline에서 11개가 비어 있었습니다. 같은 월드의 공기 칸을 다시 확인해 재개 시점에 비어 있던 Baseline 블록 15개만 복구했습니다. 그 뒤 GDMC에서 63,776개 전체를 다시 검증했으며, 마지막 저장이 끝난 뒤 Anvil 지역 파일에서도 전체 건축물과 월드 확인 표지판을 직접 읽었습니다. 저장본의 누락·추가·ID·상태 불일치는 모두 0입니다.

검증은 GDMC의 구조 NBT로 각 경계 상자 안의 빈칸까지 전수 검사합니다. 좌표, 블록 ID 및 원본의 명시적 상태를 비교하며, 생략된 속성은 Minecraft 기본값을 따릅니다. 단일 금 블록과 일괄 4개 블록으로 방향, 색상 및 `oak_log[axis=x]`를 읽은 뒤 시험 블록만 제거해 지면을 다시 확인했습니다. 시각 품질은 스크린샷으로 비교할 수 있으며, 전송 일치율은 실제 건물 복원 정확도나 내부 보행 가능성을 재는 수치가 아닙니다. BlockData의 범위는 블록과 상태이며 임의 엔티티나 인벤토리를 복제하지 않습니다.

## 관찰 및 산출물

Creative에서 비행을 켠 뒤 전체 조감도는 `/tp @s 350 118 103 0 70`으로 이동할 수 있습니다. 1행 각 동 앞은 `X=224,310,396,482`, `Z=115`이고, 2행은 같은 X에 `Z=169`입니다. 지상에서는 `/tp @s 224 -60 115 0 -10`을 사용할 수 있습니다. 개별 건축물의 상세 권장 방향과 좌표는 manifest의 `view`에서 확인할 수 있습니다.

로컬 `outputs/minecraft_deployment/seem-kirke/`의 `screenshots/`에 Minecraft F2 화면이 있습니다. `deployment_manifest.json`은 배치 좌표, 원본과 SHA-256, 중복 결과를 기록합니다. `comparison_report.json`과 슬롯별 `*_validation.json`에는 전체 재조회 결과가 있고, `saved_world_validation.json`에는 최종 저장본 검사 결과가 있습니다. `deployment_comparison.csv`에서 슬롯별 수치를 한 표로 확인할 수 있습니다. `baseline.log`, `exhibition.log`, `verify_after_repair.log`에는 실행 기록이 있습니다. 스크린샷과 월드 파일은 로컬에 보존합니다. 추가 OpenAI 호출과 추론 비용은 $0입니다.

## GitHub image archive

![overview](results/media/minecraft-deployment/demo-building/unrecorded/unrecorded/64/minecraft/00afffc406d3/overview.png)

[All archived images for this experiment](results/galleries/minecraft-deployment/README.md) · [Source credits](results/CREDITS.md)
