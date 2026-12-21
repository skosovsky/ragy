-- Disposable host experiment. No extension or persistent schema changes.
BEGIN ISOLATION LEVEL REPEATABLE READ;
SET LOCAL statement_timeout = '45s';
SET LOCAL client_min_messages = warning;
SET LOCAL max_parallel_maintenance_workers = 0;
CREATE TEMP TABLE docs (id int, tenant int, bucket int, v vector(3));
INSERT INTO docs
SELECT i, i % 2, i % 101, ARRAY[cos(i), sin(i), 0.1 + i / 5000.0]::vector
FROM generate_series(1, 2000) i;
CREATE INDEX docs_hnsw ON docs USING hnsw (v vector_cosine_ops);
ANALYZE docs;
-- Intentionally bounded ANN, including its scan policy, for reproducible short pages.
SET LOCAL hnsw.iterative_scan = off;
SET LOCAL hnsw.ef_search = 16;
CREATE TEMP TABLE plans (mode text, bucket_limit int, plan text);
CREATE TEMP TABLE samples (
    bucket_limit int, eligible int, returned int, hits int,
    exact_ms float8, ann_ms float8, retry_ms float8, retried boolean
);
DO $experiment$
DECLARE
    cap int;
    q vector;
    predicate text;
    search_sql text;
    truth int[];
    approx int[];
    second int[];
    n int;
    matched int;
    started timestamptz;
    exact_ms float8;
    ann_ms float8;
    retry_ms float8;
    should_retry boolean;
    line text;
    plan text;
    mode text;
BEGIN
    FOREACH cap IN ARRAY ARRAY[101, 10, 1] LOOP
        FOR trial IN 1..20 LOOP
            q := ARRAY[cos(trial), sin(trial), 0.25]::vector;
            predicate := format('tenant = 1 AND bucket < %s AND (1 - (v <=> %L::vector)) >= 0.5', cap, q);
            search_sql := format('SELECT id FROM docs WHERE %s ORDER BY v <=> %L::vector LIMIT 10', predicate, q);
            -- Offline ground truth. The application may retry only with independent
            -- evidence of more eligible rows, never by assuming a short page is incomplete.
            EXECUTE 'SELECT count(*) FROM docs WHERE ' || predicate INTO n;
            FOREACH mode IN ARRAY ARRAY['exact','ann'] LOOP
                PERFORM set_config('enable_indexscan', (mode='ann')::text, true);
                PERFORM set_config('enable_seqscan', (mode='exact')::text, true);
                IF trial=1 THEN
                    plan := '';
                    FOR line IN EXECUTE 'EXPLAIN (COSTS OFF) ' || search_sql LOOP
                        plan := plan || ' ' || line;
                    END LOOP;
                    INSERT INTO plans VALUES (mode,cap,plan);
                END IF;
                started := clock_timestamp();
                IF mode='exact' THEN
                    EXECUTE 'SELECT ARRAY(' || search_sql || ')' INTO truth;
                    exact_ms := 1000 * extract(epoch FROM clock_timestamp()-started);
                ELSE
                    EXECUTE 'SELECT ARRAY(' || search_sql || ')' INTO approx;
                    ann_ms := 1000 * extract(epoch FROM clock_timestamp()-started);
                END IF;
            END LOOP;
            SELECT count(*) INTO matched FROM unnest(approx) id WHERE id=ANY(truth);
            IF cardinality(truth)<>least(10,n) OR cardinality(approx)>least(10,n) THEN
                RAISE EXCEPTION 'invalid result size';
            END IF;
            retry_ms := 0;
            -- One explicit application retry under a 100 ms experimental budget.
            should_retry := n>=10 AND cardinality(approx)<10 AND ann_ms+exact_ms<100;
            IF should_retry THEN
                PERFORM set_config('enable_indexscan','off',true);
                PERFORM set_config('enable_seqscan','on',true);
                started := clock_timestamp();
                EXECUTE 'SELECT ARRAY(' || search_sql || ')' INTO second;
                retry_ms := 1000 * extract(epoch FROM clock_timestamp()-started);
                IF second IS DISTINCT FROM truth THEN RAISE EXCEPTION 'retry mismatch'; END IF;
            END IF;
            INSERT INTO samples VALUES (cap,n,cardinality(approx),matched,exact_ms,ann_ms,retry_ms,should_retry);
        END LOOP;
    END LOOP;
    IF NOT EXISTS(SELECT FROM samples WHERE retried)
       OR NOT EXISTS(SELECT FROM samples WHERE eligible BETWEEN 1 AND 9)
       OR EXISTS(SELECT FROM samples WHERE eligible<10 AND retried) THEN
        RAISE EXCEPTION 'missing retry or invalid short population behavior';
    END IF;
END
$experiment$;
-- Half precision experiment, comparing the expression index to full-precision cosine.
SET LOCAL enable_seqscan=on;
SET LOCAL enable_indexscan=on;
CREATE TEMP TABLE wide (id int,v vector(3072));
INSERT INTO wide
SELECT i, ARRAY(SELECT sin(i*0.07+j*0.003)+cos(i+j*0.1) FROM generate_series(1,3072) j)::vector
FROM generate_series(1,80) i;
CREATE INDEX half_hnsw ON wide USING hnsw ((v::halfvec(3072)) halfvec_cosine_ops);
ANALYZE wide;
SET LOCAL hnsw.ef_search=80;
DO $half$
DECLARE
    q vector;
    truth int[];
    approx int[];
    line text;
    plan text := '';
    query_sql text;
    matched int := 0;
BEGIN
    FOR trial IN 1..20 LOOP
        SELECT ARRAY(SELECT sin(trial*0.19+j*0.003)+cos(trial+j*0.1) FROM generate_series(1,3072) j)::vector INTO q;
        SELECT ARRAY(SELECT id FROM wide ORDER BY v <=> q LIMIT 10) INTO truth;
        query_sql := format('SELECT id FROM wide ORDER BY v::halfvec(3072) <=> %L::halfvec(3072) LIMIT 10',q);
        PERFORM set_config('enable_seqscan','off',true);
        IF trial=1 THEN
            FOR line IN EXECUTE 'EXPLAIN (COSTS OFF) ' || query_sql LOOP
                plan := plan || ' ' || left(line,90);
            END LOOP;
        END IF;
        EXECUTE 'SELECT ARRAY(' || query_sql || ')' INTO approx;
        PERFORM set_config('enable_seqscan','on',true);
        matched := matched + (SELECT count(*) FROM unnest(approx) id WHERE id=ANY(truth));
    END LOOP;
    INSERT INTO plans VALUES ('halfvec',3072,plan || ' recall@10=' || (matched/200.0));
END
$half$;
SELECT mode,bucket_limit,plan,NULL FROM plans ORDER BY mode,bucket_limit;
SELECT 'metrics',bucket_limit,count(*),
       format('eligible=%s..%s returned=%s..%s recall=%s recall_after=%s retries=%s exact_p95_ms=%s ann_p95_ms=%s combined_p95_ms=%s',
          min(eligible),max(eligible),min(returned),max(returned),
          round(avg(hits::numeric/nullif(least(10,eligible),0)),4),
          round(avg(CASE WHEN retried THEN 1 ELSE hits::numeric/nullif(least(10,eligible),0) END),4),
          count(*) FILTER (WHERE retried),
          percentile_disc(0.95) WITHIN GROUP (ORDER BY exact_ms),
          percentile_disc(0.95) WITHIN GROUP (ORDER BY ann_ms),
          percentile_disc(0.95) WITHIN GROUP (ORDER BY ann_ms+retry_ms))
FROM samples GROUP BY bucket_limit ORDER BY bucket_limit;
ROLLBACK;
