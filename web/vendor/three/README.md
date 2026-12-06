# three.js bundle for 3D Pose Editor

`three.bundle.mjs` is three.js r187 (npm `three@0.187.0`, MIT, see `LICENSE` here) with two of its addons,
`OrbitControls` and `TransformControls`, bundled into one ES module so the editor can import it without an import
map. Nothing in three.js was changed. `web/pose3d_editor.js` imports it the first time a 3D Pose Editor node is made.

It is `.mjs` on purpose: ComfyUI loads every `.js` file under a pack's web folder as an extension at startup, and
this file is not one.

It is not minified, so it can be read and reviewed (the minified build was 0.79 MB, this one 1.79 MB).

Built with esbuild 0.25 from this entry file:

```js
export * from "three";
export { OrbitControls } from "three/addons/controls/OrbitControls.js";
export { TransformControls } from "three/addons/controls/TransformControls.js";
```

```
npm i three@0.187.0 esbuild@0.25
npx esbuild entry.js --bundle --format=esm --legal-comments=inline --outfile=three.bundle.mjs
```
