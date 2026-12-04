# Windows Minecraft와 WSL GDPC 설정

Prism Launcher의 Minecraft 1.19.2 환경에서 GDMC-HTTP 1.6.0과 GDPC 8.1.0의 실제 읽기·배치·재조회가 검증됐습니다. 현재 인스턴스에서 실험을 재현하려면 [Minecraft 전시 월드](MINECRAFT_EXHIBITION.md)를 참고하세요. 아래 1.21.4 구성은 별도 인스턴스에 사용할 수 있습니다.

2026년 12월 2일에 배포 문서와 버전 정보를 확인했습니다. 아래 조합은 GDPC 8.1.0이 명시한 Minecraft 버전과 GDMC-HTTP 범위에 맞춥니다. 실제 게임에서의 확인은 설치 후 진행합니다. [GDPC 8.1.0 릴리스](https://github.com/avdstaaij/gdpc/releases/tag/v8.1.0) · [GDMC-HTTP 호환표](https://github.com/Niels-NTG/gdmc_http_interface#gdmc-http-interface-mod)

| 구성 요소 | 권장 버전 | 배포처 |
| --- | --- | --- |
| Minecraft Java Edition | `1.21.4` | [Minecraft Launcher](https://www.minecraft.net/en-us/download) |
| Fabric Loader | `0.20.1` | [Fabric Installer](https://fabricmc.net/use/installer/) · [1.21.4 Loader 메타데이터](https://meta.fabricmc.net/v2/versions/loader/1.21.4) |
| Fabric API | `0.118.0+1.21.4` | [Fabric API 배포 파일](https://modrinth.com/mod/fabric-api/version/ZNwYCTsk) · [GDMC-HTTP 의존성 메타데이터](https://api.modrinth.com/v2/version/ZNwYCTsk) |
| GDMC HTTP Interface | `1.6.0-1.21.4` | [GDMC-HTTP 1.6.0 릴리스](https://github.com/Niels-NTG/gdmc_http_interface/releases/tag/v1.6.0) |
| GDPC | `8.1.0` | [GDPC 릴리스](https://github.com/avdstaaij/gdpc/releases/tag/v8.1.0), 프로젝트 Conda 환경에 포함 |

## Windows 설치와 테스트 월드 생성

1. 공식 Minecraft Launcher를 설치하고 Java Edition의 `1.21.4` 프로필을 한 번 실행합니다. Launcher에 포함된 Java 런타임과 Fabric Windows `.exe` 설치기를 사용할 수 있습니다. 외부 런타임이 필요한 구성이라면 Java 21을 사용합니다. [Windows Fabric 설치](https://docs.fabricmc.net/players/installing-fabric/windows) · [Java 버전 안내](https://wiki.fabricmc.net/player:tutorials:java:windows)
2. Fabric Installer에서 Client, Minecraft `1.21.4`, Loader `0.20.1`을 선택합니다. Launcher의 Fabric 프로필에 테스트 전용 게임 디렉터리를 지정하고 한 번 실행합니다. [Fabric Installer](https://fabricmc.net/use/installer/)
3. 테스트 프로필의 게임 디렉터리 아래 `mods`에 Fabric API와 `gdmc_http_interface-1.6.0-1.21.4.jar`를 넣습니다. 별도 게임 디렉터리를 지정하지 않았다면 `%APPDATA%\.minecraft\mods`를 사용합니다. [GDMC-HTTP 수동 설치](https://github.com/Niels-NTG/gdmc_http_interface#manual-installation)
4. Fabric 프로필에서 `Singleplayer → Create New World`로 `Reality2Craft Sandbox`를 만듭니다. Creative 모드와 Superflat 월드 유형으로 생성하고, 월드를 연 상태에서 연결을 확인합니다. 쓰기 검증에는 이 테스트 월드의 복사본을 사용하세요.

## Windows와 WSL 연결 확인

게임에서 테스트 월드를 연 상태로 Windows PowerShell에서 포트 `9000`과 게임 버전을 확인합니다. [GDMC-HTTP 1.6.0 엔드포인트](https://github.com/Niels-NTG/gdmc_http_interface/blob/v1.6.0/docs/Endpoints.md)

```powershell
curl.exe --fail --max-time 5 http://127.0.0.1:9000/version
```

현재 WSL2는 NAT 모드입니다. Ubuntu에서 기본 경로의 Windows 호스트 IP를 사용합니다. WSL이 mirrored 모드인 경우에는 `http://127.0.0.1:9000`을 사용합니다. Windows에서는 응답하는데 WSL에서만 요청이 실패하면 Windows 방화벽을 확인하고, 필요할 경우 TCP `9000` 허용 범위를 WSL 연결로 제한합니다. GDMC-HTTP 1.6.0은 포트를 모든 인터페이스에 바인딩하므로 외부 네트워크에 포트 포워딩을 설정하지 마세요. [Microsoft WSL 네트워크 문서](https://learn.microsoft.com/en-us/windows/wsl/networking) · [GDMC-HTTP 1.6.0 서버 코드](https://github.com/Niels-NTG/gdmc_http_interface/blob/v1.6.0/common/src/main/java/nl/nielspoldervaart/gdmc/common/GdmcHttpServer.java)

```bash
# NAT 모드
windows_host=$(ip route show default | awk 'NR == 1 { print $3 }')
export GDMC_HOST="http://${windows_host}:9000"
# Mirrored 모드라면 위 두 줄 대신 export GDMC_HOST=http://127.0.0.1:9000

curl --fail --max-time 5 "$GDMC_HOST/version"
curl --fail --max-time 5 -X OPTIONS "$GDMC_HOST/"
```

`/version`에서 `1.21.4`가 반환되면 `reality2craft` 환경에서 GDPC의 읽기 요청을 테스트합니다. 기존 Conda를 재사용했다면 그 설치 경로의 `conda.sh`를 불러옵니다. 게임의 F3 화면에서 가까운 블록 좌표를 확인하고 예시 좌표를 바꾸세요. [GDPC Editor API](https://gdpc.readthedocs.io/en/stable/api/gdpc.editor.html)

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate reality2craft
python - <<'PY'
import os
from gdpc import Editor

editor = Editor(host=os.environ["GDMC_HOST"], timeout=5, retries=0)
print(editor.getBlock((0, 0, 0)))
PY
```

읽기가 성공하면 테스트 월드 복사본에 허용된 블록 하나를 배치하고 다시 읽어 좌표와 블록 ID를 검증합니다. 이후 Mock World와 같은 건축 계획을 GDPC 어댑터에서 처리하도록 연결하고, 배치 후 읽기 결과를 검증합니다.
