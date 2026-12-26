-- Every rp function, its error paths and an interrupted stream: the workload of test/leaks/run.sh (make test_leaks).
SET threads = 4;
CREATE TABLE pts AS
SELECT [((hash(i * 256) % 1000003) / 1000003.0), ((hash(i * 256 + 1) % 1000003) / 1000003.0)] AS x, i % 4 AS g
FROM range(200000) r(i);

-- aggregate, grouped (several states, combine, finalize), both priorities
CREATE TABLE hs AS SELECT g, rp_histogram(x, [0.0, 0.0], [1.0, 1.0], 20, threshold := 50) AS h FROM pts GROUP BY g;
CREATE TABLE hp AS SELECT rp_histogram(x, [0.0, 0.0], [1.0, 1.0], 20, priority := 'spc', threshold := 0.001) AS h FROM pts;
SELECT count(*), sum(h.n) FROM hs;

-- cell, density (per-thread cache), leaves, coarsening path, select
SELECT count(DISTINCT rp_cell(x, [0.0, 0.0], [1.0, 1.0], 30)) FROM pts;
SELECT sum(rp_density(h, x)) FROM pts, hp;
SELECT count(*) FROM rp_leaves((SELECT h FROM hp));
SELECT count(*) FROM rp_coarsening_path((SELECT h FROM hs WHERE g = 0));
SELECT rp_select(h).n, rp_select(h, method := 'penalised').n FROM hs WHERE g = 1;

-- the L1 distance between histograms, both modes, its parts (a list per row), and NULL histograms
SELECT rp_l1_distance(a.h, b.h), rp_l1_distance(a.h, b.h, at := 'coarser'), rp_l1_distance(NULL, b.h, at := NULL)
FROM hs a, hs b WHERE a.g < b.g;
SELECT count(*), sum(contribution) FROM rp_l1_parts((SELECT h FROM hs WHERE g = 0), (SELECT h FROM hs WHERE g = 3));

-- root boxes: per row (list output), both kinds
SELECT sum(rp_root_box(x, [x[1] + 1, x[2] + 2]).unit_depth), count(rp_root_box(x, x, 'centred')) FROM pts;

-- blobs: round trip and merge, then a corrupt blob
SELECT rp_from_blob(rp_merge_states(rp_to_blob(a.h), rp_to_blob(b.h))).n
FROM hs a, hs b WHERE a.g = 0 AND b.g = 1;
SELECT TRY(rp_from_blob('\x00\x01\x02'::BLOB));
SELECT TRY(rp_from_blob(from_hex(left(hex(rp_to_blob(h)), 80)))) FROM hs WHERE g = 2;

-- the GROUP BY path, then the same query interrupted by its deadline
SELECT h.n FROM rp_histogram_stream('SELECT x FROM pts', [0.0, 0.0], [1.0, 1.0], 40, threshold := 50);
-- from here on statements fail on purpose (run.sh checks each message)
.bail off
SET max_execution_time = 200;
SELECT h.n FROM rp_histogram_stream('SELECT [(hash(i, 0) % 1000003) / 1000003.0, (hash(i, 1) % 1000003) / 1000003.0] AS x FROM range(150000000) r(i)', [0.0, 0.0], [1.0, 1.0], 4);
RESET max_execution_time;

-- error paths: the rp_max_cells limit, bad arguments
SET rp_max_cells = 1000;
SELECT rp_histogram(x, [0.0, 0.0], [1.0, 1.0], 30) FROM pts;
RESET rp_max_cells;
SELECT rp_histogram(x, [0.0, 0.0], [1.0, 1.0], 200) FROM pts;
SELECT rp_select(h, method := 'nope') FROM hs;
SELECT h.n FROM rp_histogram_stream('SELECT 1, 2', [0.0], [1.0], 4);
SELECT rp_root_box([1.0, 0.0], [0.0, 1.0]);
SELECT * FROM rp_l1_parts((SELECT h FROM hp), (SELECT rp_histogram([0.5], [0.0], [1.0], 2)));
