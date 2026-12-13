// The playground's link to DuckDB: the Scala.js app (playground/) calls window.RpDuck through the facade in
// playground/app/src/Duck.scala. The SQL is built in Scala (Sql.scala); this only runs it and turns Arrow rows
// into plain objects (BIGINT arrives as a JavaScript BigInt and becomes a Number; labels are cast to VARCHAR in
// SQL, since UHUGEINT does not fit a Number).
import { startDuckDB } from './duckdb.js';

function plain(row) {
  const out = {};
  for (const [k, v] of Object.entries(row)) {
    out[k] = typeof v === 'bigint' ? Number(v) : v;
  }
  return out;
}

window.RpDuck = {
  async start(extensionUrl) {
    const conn = await startDuckDB(extensionUrl);
    const version = (await conn.query('SELECT version() AS v')).toArray()[0].v;
    return {
      version,
      async exec(sql) {
        await conn.query(sql);
      },
      async rows(sql) {
        return (await conn.query(sql)).toArray().map(r => plain(r.toJSON()));
      },
    };
  },
};
