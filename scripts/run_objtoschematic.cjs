// Drive the pinned legacy WorkerClient directly in Node, without the web UI.
const fs = require('node:fs');
const path = require('node:path');
const { performance } = require('node:perf_hooks');

const [root, input, output, metricsPath, size, settingsPath] = process.argv.slice(2);
const settings = JSON.parse(fs.readFileSync(settingsPath, 'utf8'));
require(path.join(root, 'node_modules/ts-node')).register({
    project: path.join(root, 'tsconfig.json'),
    transpileOnly: true,
});
// Match the webpack asset loaders used by modules shared with the browser.
for (const extension of ['.atlas', '.fs', '.vs']) {
    require.extensions[extension] = (module, filename) => {
        module.exports = fs.readFileSync(filename, 'utf8');
    };
}
require.extensions['.png'] = (module, filename) => { module.exports = filename; };

const load = (file) => require(path.join(root, 'src', file));
const { WorkerClient } = load('worker_client');
const { AppPaths } = load('util/path_util');
const { Localiser } = load('localiser');
const { Vector3 } = load('vector');
const { MaterialType } = load('mesh');
const { ColourSpace } = load('util');
AppPaths.Get.setBaseDir(root);

async function main() {
    await Localiser.Get.init();
    const worker = WorkerClient.Get;
    const seconds = {};
    let started = performance.now();
    const imported = await worker.import({
        file: new File([fs.readFileSync(input)], 'model.obj'),
        rotation: new Vector3(...settings.rotation_degrees),
    });
    if (!imported.triangleCount) throw new Error('OBJ import produced no triangles');
    // The upstream parser supplies random placeholders for missing MTLs.
    // A single neutral block palette makes the geometry-only output deterministic.
    worker.setMaterials({
        materials: new Map([...imported.materials].map(([name, material]) => [name, {
            type: MaterialType.solid,
            colour: { r: 0.5, g: 0.5, b: 0.5, a: 1.0 },
            canBeTextured: material.canBeTextured,
            needsAttention: false,
        }])),
    });
    seconds.import = (performance.now() - started) / 1000;

    const axes = ['x', 'y', 'z'];
    const axis = axes.reduce((a, b) => imported.dimensions[b] > imported.dimensions[a] ? b : a);
    started = performance.now();
    worker.voxelise({
        constraintAxis: axis,
        size: Number(size),
        voxeliser: settings.voxeliser,
        useMultisampleColouring: false,
        voxelOverlapRule: 'average',
        enableAmbientOcclusion: false,
    });
    seconds.voxelise = (performance.now() - started) / 1000;

    started = performance.now();
    worker.assign({
        textureAtlas: 'vanilla',
        blockPalette: settings.block_palette,
        dithering: 'off',
        ditheringMagnitude: 0,
        colourSpace: ColourSpace.RGB,
        fallable: 'replace-falling',
        resolution: 32,
        calculateLighting: false,
        lightThreshold: 0,
        contextualAveraging: false,
        errorWeight: 0,
    });
    seconds.assign = (performance.now() - started) / 1000;

    started = performance.now();
    const { files } = worker.export({ exporter: 'schem' });
    if (files.type !== 'single' || files.extension !== '.schem') throw new Error('Expected the Sponge exporter');
    fs.writeFileSync(output, files.content);
    seconds.export = (performance.now() - started) / 1000;
    fs.writeFileSync(metricsPath, JSON.stringify({
        axis,
        triangle_count: imported.triangleCount,
        stage_seconds: seconds,
        node_version: process.version,
    }));
}

main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
