// DuckDB-WASM with the rp extension loaded. Structure after duck-emeans' web/duckdb.js (MIT).
//
// The version is pinned: an extension only loads in the DuckDB release it was built for. This release is the
// DuckDB-WASM build of DuckDB v2.0.0 (as in duck-emeans), so the extension loaded here must be the v2.0.0
// wasm_eh build. It is not signed by DuckDB, so the database allows unsigned extensions.
const VERSION = '1.33.1-dev114.0';

async function instantiate(duckdb) {
  const bundle = await duckdb.selectBundle(duckdb.getJsDelivrBundles());
  const workerUrl = URL.createObjectURL(
    new Blob([`importScripts("${bundle.mainWorker}");`], { type: 'text/javascript' }),
  );
  const db = new duckdb.AsyncDuckDB(new duckdb.VoidLogger(), new Worker(workerUrl));
  await db.instantiate(bundle.mainModule, bundle.pthreadWorker);
  URL.revokeObjectURL(workerUrl);
  await db.open({ allowUnsignedExtensions: true });
  return db;
}

// A DuckDB connection with rp loaded. A failure to load the extension is reported as such, apart from a
// failure to start DuckDB itself.
export async function startDuckDB(extensionUrl) {
  const duckdb = await import(`https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@${VERSION}/+esm`);
  const db = await instantiate(duckdb);
  const conn = await db.connect();
  const url = new URL(extensionUrl, location.href).href;
  try {
    await conn.query(`LOAD '${url}'`);
  } catch (e) {
    throw new Error(`DuckDB-WASM started, but the rp extension could not be loaded from ${url} ` +
      `(this page needs the extension's wasm_eh build for DuckDB v2.0.0): ${e.message}`);
  }
  return conn;
}
