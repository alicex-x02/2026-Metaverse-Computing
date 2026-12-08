# Minecraft Java 1.19.2 material palette

The existing Prism Launcher vanilla client JAR matched Mojang's release SHA-1 `055b30d860ead928cba3849ba920c88b6950b654`. The game data generator ran with Prism's Java 17 against the official server release SHA-1 `f69c284232d7c7580bd89a5a4931c3581eae1378` in an isolated report directory. The extracted `version.json` identified 1.19.2. The server-generated block and registry reports agreed on 933 identifiers and their states. No client or server was started for gameplay. [Official version metadata](https://piston-meta.mojang.com/v1/packages/9ffd2bd611f007a11d9f1429f74b3d01bb8e84eb/1.19.2.json)

The client resolver follows default-state variants, parent inheritance, texture variables and face assignments. All block states remain in the registry. The resolved preview uses the first default-state model where several models match and uses first-frame color for animated diagnostics. Complex and tinted models are diagnostic only. Of the 933 registered IDs, 930 yielded some texture evidence and 102 qualified for production. The three unresolved IDs were air, cave air and void air. The 831 entries outside the production list include these unresolved entries. A resolved complex model can have a partial representative texture description.

An additional pinned behavior table matched all 933 official IDs and every default, minimum and maximum state number. It supplies collision categories, transparency and light emission. Production requires an approved static architecture family, one state, one opaque untinted nonanimated cube model, normal block collision, no light emission and no gravity or fluid behavior. The approved families are ordinary architectural blocks and exclude interactive block entities. The experiment did not measure the full in-game collision or render behavior of every state. [Pinned Prismarine block metadata](https://github.com/PrismarineJS/minecraft-data/blob/9aba670f998f4d7b6f9ddccaff7832376a21ada5/data/pc/1.19/blocks.json)

To rebuild the source reports in an isolated local directory, use Java 17 and the version-pinned Mojang server package. The following example expects the repository's report paths. On Windows, Prism's bundled Java 17 can run the same generator from PowerShell.

```bash
mkdir -p outputs/reports/agent-v6-2/source
cd outputs/reports/agent-v6-2/source
curl --fail --location --output server.jar https://piston-data.mojang.com/v1/objects/f69c284232d7c7580bd89a5a4931c3581eae1378/server.jar
echo 'f69c284232d7c7580bd89a5a4931c3581eae1378  server.jar' | sha1sum --check
java -DbundlerMainClass=net.minecraft.data.Main -jar server.jar --reports --output generated
curl --fail --location --output prismarine-1.19-blocks.json https://raw.githubusercontent.com/PrismarineJS/minecraft-data/9aba670f998f4d7b6f9ddccaff7832376a21ada5/data/pc/1.19/blocks.json
```

The palette cache binds the client digest, official data reports, supplementary behaviors, implementation and eligibility policy. The builder reads assets in place and stores metadata, generating only the swatches requested by the experiment. JARs and generated textures stay local.
