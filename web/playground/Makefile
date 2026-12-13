# Assemble the site in dist/: the playground, the DuckDB-WASM bridge and the extension.
# WASM is the rp extension's wasm_eh build for DuckDB v2.0.0 (the DuckDB-WASM release pinned in ../duckdb.js),
# from the distribution pipeline, e.g.
#   gh run download <run-id> -n rp-v2.0.0-extension-wasm_eh -D ..
# Without it (a local build: no emscripten) dist/ has no extension and the page says so when it loads.
.PHONY: dist test serve clean

WASM ?= ../rp.duckdb_extension.wasm

dist:
	./mill --ticker false app.fullLinkJS
	rm -rf dist && mkdir -p dist
	cp ../playground.html dist/index.html
	cp ../playground.html ../duckdb.js ../playground-bridge.js dist/
	cp out/app/fullLinkJS.dest/main.js dist/playground.js
	if [ -f "$(WASM)" ]; then cp "$(WASM)" dist/rp.duckdb_extension.wasm; \
	else echo "note: no extension at $(WASM); dist/ has none (the page reports it)"; fi

test:
	./mill --ticker false app.test

serve: dist
	python3 -m http.server -d dist 8099

clean:
	rm -rf dist out
