# WASM reference backend

Activate the [Python environment](../reference/README.md), install Clang with
the wasm32 target and LLD, then run `npm ci`, `npm run models` and
`npm run build`. Set WASM_CC to a compatible clang executable if needed.
The freestanding C build generates tensor offsets from the verified manifest.
Both int8 models and binaries go under `public/models/<model-id>/`. The
build copies them to the same relative paths in `dist/`. No model weights
are committed. Run `npm run preview` and visit `/benchmark/` to check the chosen model and run the fixed samples.

Run `npm run ci` for the clean build, reference suite, Node tests and a real
browser round trip. Set CHROME_BIN to the Chrome executable if it is not
named google-chrome. On a machine without permission to launch headless
Chrome, `node scripts/browser-check.mjs --fixture` builds an offline
`.models/browser/index.html` check. Open it in a browser and save the
report. Set SQUISH_BROWSER_REPORTS to the report directory for CI to
validate the result against the freshly built JS, WASM, weights and
tokenizers. Any change to those bytes requires a fresh browser report.
The offline fixture embeds the assets via script files for file URL
compatibility. It consumes more memory than the static site's binary loader.

The WASM instance owns one KV cache. Positions start at zero for every
chunk. Views returned by step and trace are overwritten by later steps.
The full precision interval coder is in coder.h. SIMD, batching and worker
experiments belong to the speed benchmarks.
