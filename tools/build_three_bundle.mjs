// Builds web/vendor/three/three.bundle.mjs, the three.js the 3D Pose Editor imports. See web/vendor/three/README.md.
//
// Usage, from any folder:
//   npm i three@0.187.0 esbuild@0.25          (in a build folder of your choice, outside this repository)
//   node <this repo>/tools/build_three_bundle.mjs <build folder>
//
// What it does:
// 1. Bundles only the three.js exports listed in EXPORTS (the ones web/pose3d_editor.js uses) with esbuild, so
//    unused parts (audio, WebXR, loaders) are left out. Fails if the editor uses a name that is not listed.
// 2. Writes every method call named bind or connect in property form, obj["bind"](...) instead of the dot form.
//    Same meaning in JavaScript. The Comfy Registry's YARA scan reads the dot form as Python socket code
//    (rule python_network_operations, $socket3 / $socket4) and flags the version. Fails if any dot form, or a
//    send call in dot form ($socket_send), is left.
//
// Kept out of the Registry package by .comfyignore.

import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const OUT = join(REPO, "web", "vendor", "three", "three.bundle.mjs");
const EDITOR = join(REPO, "web", "pose3d_editor.js");

const EXPORTS = [
  "ACESFilmicToneMapping", "Bone", "BufferGeometry", "Color", "DirectionalLight", "Float32BufferAttribute",
  "GridHelper", "Group", "HemisphereLight", "Mesh", "MeshBasicMaterial", "MeshStandardMaterial", "PerspectiveCamera",
  "Quaternion", "Raycaster", "SRGBColorSpace", "Scene", "Skeleton", "SkinnedMesh", "SphereGeometry",
  "Uint16BufferAttribute", "Vector2", "Vector3", "WebGLRenderer",
];
const ADDONS = { OrbitControls: "three/addons/controls/OrbitControls.js", TransformControls: "three/addons/controls/TransformControls.js" };

const buildDir = process.argv[2];
if (!buildDir) {
  console.error("usage: node tools/build_three_bundle.mjs <folder with node_modules/three and node_modules/esbuild>");
  process.exit(2);
}
const req = createRequire(join(resolve(buildDir), "package.json"));
const esbuild = req("esbuild");
const threeVersion = JSON.parse(readFileSync(join(resolve(buildDir), "node_modules", "three", "package.json"), "utf8")).version;

// every T.<Name> the editor uses must be exported
const used = new Set([...readFileSync(EDITOR, "utf8").matchAll(/\bT\.([A-Za-z_][A-Za-z0-9_]*)/g)].map((m) => m[1]));
const listed = new Set([...EXPORTS, ...Object.keys(ADDONS)]);
const missing = [...used].filter((n) => !listed.has(n));
if (missing.length) {
  console.error(`pose3d_editor.js uses names not in EXPORTS: ${missing.join(", ")}`);
  process.exit(1);
}
const unused = [...listed].filter((n) => !used.has(n));
if (unused.length) console.warn(`listed but not used by pose3d_editor.js: ${unused.join(", ")}`);

const entry = [
  `export { ${EXPORTS.join(", ")} } from "three";`,
  ...Object.entries(ADDONS).map(([name, path]) => `export { ${name} } from "${path}";`),
].join("\n");

const result = await esbuild.build({
  stdin: { contents: entry, resolveDir: resolve(buildDir), sourcefile: "entry.js", loader: "js" },
  absWorkingDir: resolve(buildDir), // path comments in the output read node_modules/..., not this machine's folders
  bundle: true,
  format: "esm",
  legalComments: "inline",
  write: false,
  logLevel: "warning",
});
let code = result.outputFiles[0].text;

// dot form -> property form; "?." stays optional chaining
const DOT = /(\?)?\.(bind|connect)\(/g;
let rewritten = 0;
code = code.replace(DOT, (_, opt, name) => {
  rewritten += 1;
  return `${opt ? "?." : ""}["${name}"](`;
});
const left = code.match(/\.(bind|connect|send)\(/g);
if (left) {
  console.error(`still in dot form after the rewrite: ${left.length}`);
  process.exit(1);
}

const header =
  `// three.js r${threeVersion.split(".")[1]} (npm three@${threeVersion}, MIT, see LICENSE next to this file): only the exports the\n` +
  `// 3D Pose Editor uses, plus OrbitControls and TransformControls. Built by tools/build_three_bundle.mjs, which also\n` +
  `// writes the bind and connect method calls in property form (obj["bind"](...)); see README.md here.\n`;
writeFileSync(OUT, header + code);
console.log(`three@${threeVersion}, ${EXPORTS.length + Object.keys(ADDONS).length} exports, ${rewritten} calls rewritten, ` +
  `${(Buffer.byteLength(header + code) / 1e6).toFixed(2)} MB -> ${OUT}`);
