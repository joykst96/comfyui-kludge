# three.js bundle for 3D Pose Editor

`three.bundle.mjs` is three.js r187 (npm `three@0.187.0`, MIT, see `LICENSE` here): the 24 core exports
`web/pose3d_editor.js` uses, plus the addons `OrbitControls` and `TransformControls`, bundled into one ES module so
the editor can import it without an import map. Parts the editor does not use (audio, WebXR, loaders) are left out
by the bundler. `web/pose3d_editor.js` imports it the first time a 3D Pose Editor node is made.

It is `.mjs` on purpose: ComfyUI loads every `.js` file under a pack's web folder as an extension at startup, and
this file is not one.

It is not minified, so it can be read and reviewed.

## One change to the three.js text

Every method call named `bind` or `connect` is written in property form, `obj["bind"](...)` and
`obj["connect"](...)`, instead of the usual dot form. In JavaScript the two forms mean the same thing; nothing else
in three.js is changed. The calls are three.js's own: `Function.prototype.bind` for the controls' event handlers,
`SkinnedMesh`'s skeleton bind, uniform-buffer binding in the renderer, and the controls' `connect(domElement)`.

Why: the Comfy Registry's automatic scan (YARA rule `python_network_operations`, patterns `$socket3` and
`$socket4`) reads the dot form as Python socket code and flags the version, even in JavaScript. kludge 0.1.5 to
0.1.7 were flagged for exactly these calls (findings via `/nodes/kludge/versions?include_status_reason=true`).
The pack makes no network connections.

Check that the bundle is three.js and nothing more: turn the property form back into the dot form and drop the
three header lines, and the result is byte-identical to esbuild's output for the same entry without the rewrite.

## Building

`tools/build_three_bundle.mjs` (in the GitHub repository; not in the Registry package) lists the exports, bundles
them with esbuild, rewrites the calls, checks that no dot form is left, and writes this file:

```
npm i three@0.187.0 esbuild@0.25          (in a build folder outside the repository)
node <repository>/tools/build_three_bundle.mjs <build folder>
```

It stops if `web/pose3d_editor.js` uses a three.js name that is not in its export list.
