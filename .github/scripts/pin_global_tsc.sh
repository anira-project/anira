#!/usr/bin/env bash
# Install the TypeScript of web/package.json as the global tsc. emcc's --emit-tsd runs the
# global tsc while it links AniraWeb.js, and the runner image's own is a newer TypeScript
# than the package's, which refuses the --outFile emcc passes ("TS5102: Option 'outFile'
# has been removed"). One version for the package and the link: build_web.yml, on_tag.yml
# and the wasm row of warm_caches.yml run this before the wasm build.
set -euo pipefail

RANGE=$(node -p "require('./web/package.json').devDependencies.typescript")
sudo npm i -g "typescript@${RANGE}"
which tsc
tsc --version
