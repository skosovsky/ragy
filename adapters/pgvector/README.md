# pgvector store profile

`Config.Space` is mandatory and names the host-owned model revision, preprocessing configuration, vector space, dimension and metric. Both query vectors and records must match it exactly, including when dimensions happen to agree. Validation runs before database I/O. `Space()` returns the configured declaration; it does not inspect or certify existing rows.

This adapter implements cosine only. It queries `vector <=> $1` in ascending distance order and returns `1 - distance` with `dense.cosine` semantics. Negative cosine scores remain negative; vectors are not normalized by the library. Other metrics return `ErrUnsupported` at construction. This follows the [pgvector operator contract](https://github.com/pgvector/pgvector#distances), verified 2026-10-06.

Before adopting the breaking contract, inventory the old table's embedding model, revision, preprocessing and vector dimension. Re-embed into a separate table if any identity component changed or cannot be established; provision its column dimension and cosine operator class explicitly. Configure the new profile only after those host checks. A new declaration cannot make unknown old vectors compatible. No migration, data deletion or service configuration is performed by the adapter. Metadata and SQL transport remain host-provided.

## Portable filter semantics

Optional absent fields follow the core two-valued truth table: Eq/In/numeric orders
are false, Neq is true, and NOT/AND/OR compose those booleans. SQL normalizes each
positive leaf with `COALESCE(..., FALSE)`; Neq negates normalized Eq. Query and
`DeleteByFilter` share the renderer. Empty read conditions match all rows, while
empty deletion conditions are rejected. Strings/bools support Eq/Neq/In; order
supports int/float only. Integers retain exact bigint comparison, including adjacent
values above 2^53. Values are bound parameters; table/field identifiers are validated.

A host codec/store must admit normalized metadata: valid UTF-8 string, bool, int64,
finite float64 or omitted fields. Present null, malformed/wrong-kind values are
rejected rather than interpreted as missing. A whole nil/empty attribute map is
lawful. Remote rows must satisfy this schema; no predicate authorizes malformed
storage records by treating a failed cast as omission.

`contracttest.PortableFilterParity` supplies an exhaustive 81-row absent/equal/unequal
corpus and 56 predicates across all four kinds, numeric orders and nested NOT/AND/OR.
Default tests retain exact integer and injection checks. The `integration` profile
executes actual Upsert/Retrieve/DeleteByFilter on a process-unique table via a host
psql bridge. PostgreSQL native PREPARE/EXECUTE binds the unchanged adapter predicates;
RETURNING instrumentation observes actual deleted IDs. It compares queries/deletions
with core matcher IDs and verifies remaining rows and metadata roundtrips. This
certifies that SQL/profile, not every host driver or malformed external corpus.

Each test starts its own Docker PostgreSQL container from a pinned pgvector image,
waits for TCP readiness, installs the extension and registers cleanup with t.Cleanup.
No external container, label or environment variable is required.

```sh
cd adapters/pgvector
GOWORK=off go test -race -tags=integration -run '^TestIntegration' -count=1 -timeout=10m ./...
```

A missing Docker executable, unavailable daemon or failed startup fails the profile;
it never skips. Cleanup removes only the test's uniquely named container and volume.
Production transport remains the host's responsibility; no SQL
driver dependency or automatic server startup was added to this module.

## Host bridge outcomes and identifiers

The existing single ASCII identifier grammar is retained; table names are always
quoted, preserving case and keywords. Schema-qualified names are unsupported.
Values remain parameters. Hosts provision tables and bound Upsert batch sizes for
server/driver parameter and statement capacity. Upsert is one SQL statement; no
implicit chunking or partial batch commits are introduced.

Distance-only ordering leaves equal-distance ties unspecified. Ranks reflect actual
backend order; callers must not assume reproducible ID tie order or ANN recall.
This retains the query shape usable by a host's chosen ANN planner/index profile.

Custom Decode receives schema-canonical scalars (including exact int64) and is
called even on empty wire attributes. Omitted whole attributes normalize to nil;
codecs accept nil/empty equivalently. Present null/wrong-kind values fail admission.
JSONCodec may also accept raw wire attributes and normalize them defensively.

Rows.Err reports query/iteration outcome before delivery. Rows.Close belongs to
cleanup only in this bridge profile; its returned diagnostic is not interpreted
as a late query outcome. Host drivers must surface actual query failures through
Err and observe cleanup diagnostics themselves. Raw FindByIDs/Delete are explicit
administration without bound retrieval scope/publication guarantees.

RowsAffected must be exact, nonnegative and representable as a Go int. Invalid
counts fail protocol. Unknown/asynchronous outcomes require host observation or an
explicit unsupported/error result; never infer affected count from submitted IDs.
No transport, retry, migration or remote profile inspection is supplied here.

The additional `TestIntegrationPostgresCanonicalCodecAndQuotedTable` profile creates a
process-unique mixed-case table and asserts actual Upsert/Retrieve/FindByIDs/delete,
custom-codec canonical int64 >2^53, empty attributes and exact deleted count.
Use the `integration` tag; select these profiles with
`-run '^TestIntegrationPostgres(Portable|Canonical|Scoped)'`. Each profile owns an isolated
container, including when run directly through Go.

`TestIntegrationPostgresScopedTenantPairsAndPinnedAdmission` uses actual host-scoped
Bindings and mandatory tenant predicates on adjacent int64 identities above2^53.
It checks both tenants, omitted metadata, a conflicting optional predicate, and
unsupported pinned publication rejection before DB invocation. This certifies the
explicit local bridge/server test profile, not arbitrary host authority policies.

## Storage profiles and index admission

| Target | Verification boundary | Host duties |
|---|---|---|
| PostgreSQL 18.7 with pgvector 1.0.0 | Disposable Docker servers without network access, synthetic cosine search and filter parity | Transport, DDL, extension upgrade, backups, plan and recall checks |
| Qdrant 1.20 and Go Query 1.20.5 | Local Client fixtures only | Collection, payload indexes, filters and points/query |
| Elasticsearch 9.5.8 | Local Client fixtures only | Mappings, index, query transport and required predicates |
| Neo4j 2026.11 | Local Runner fixtures only | Cypher, constraints, transaction and traversal limits |

Do not target PostgreSQL 13 or 14 with pgvector 1.0. Before replacing the
server or extension, restore a backup into an isolated target, rebuild indexes,
compare row counts, values and plans, and prove the original backup restores
on a separate old-version server. Retain a write fence or reconcile later writes
before any rollback. A backup alone cannot recover writes made after it.

Cosine HNSW on vector supports up to 2000 dimensions. Check before DDL.
A vector(3072) column still supports exact search. Never truncate vectors.
A halfvec expression index needs a matching cast in the query and separate
precision and recall measurements. Changing dimension requires a new space.

Use EXPLAIN with identical tenant predicates and score threshold on the same
snapshot. Measure eligible rows, returned K, recall against exact top-K and p95.
The adapter never retries. Only consider one host-side exact retry if more rows
are known to qualify and the request has budget. An exhausted population below
K is a complete answer. Never drop a required predicate to fill a page.

The disposable upgrade rehearsal used PostgreSQL 17.11 with pgvector 0.8.7
as the source and rollback target. On 18.7 with 1.0.0 we observed
`hnsw.iterative_scan=strict_order` (previously off). Iteration can visit more
candidates after filtering, subject to scan and memory limits. It does not
guarantee K results. The default `ivfflat.probes` changed from 1 to -1
(automatic). Record the active setting and plan before comparing runs.
Re-evaluate explicitly tuned values with the production distribution.
Call `pgvector.ValidateHNSW(space)` before provisioning a cosine vector index.
It validates the declared space only. Exact search does not use this check.

## Filtered search experiment

Run `TestIntegrationFilteredPlans` to execute [the SQL fixture](testdata/filtered_plans.sql)
in one repeatable-read transaction. The host [retry example](retry_test.go) needs
an independently known eligible count for that snapshot and a measured benefit.
It uses the same context and refuses a retry without a deadline or sufficient
time for the estimated p95. Neither the adapter nor the core changes the plan.

On a local 18.7/1.0.0 server, 20 queries per group searched 2000 synthetic
3-D vectors with cosine ≥ 0.5, tenant 1, K=10. We forced exact sequential
scans or HNSW scans (ef_search 16, iteration explicitly off to produce
underfill). Timings in ms are server-side p95, excluding fixture setup,
transport and offline ground-truth counts. The combined column measures
ANN plus the single exact retry where admitted.

| Bucket bound | Eligible | ANN returned | Recall@10 before → after | Retries | Exact | ANN | Combined |
|---|---:|---:|---:|---:|---:|---:|---:|
| < 1 | 2–5 | 0 | 0 → 0 | 0 | 0.215 | 0.124 | 0.124 |
| < 10 | 31–39 | 0–1 | 0.08 → 1 | 20 | 0.742 | 0.241 | 0.458 |
| < 101 | 344–348 | 7–9 | 0.805 → 1 | 20 | 0.398 | 0.181 | 0.504 |

**Exact retry decision.** Yes for the two larger experimental populations
under the preselected 100 ms combined p95 budget. No for fewer than K eligible
rows. The smallest group missed eligible rows. Use exact search from the
start when completeness matters there. Recall divides overlap by min(K,
eligible). Runtime and recall depend on data, index construction and hardware.

**Halfvec decision.** Experimental only. A matching cosine expression index
on `(v::halfvec(3072)) halfvec_cosine_ops` produced an index scan with
`ORDER BY v::halfvec(3072) <=> $1::halfvec(3072)`. Recall@10 was 1 on
20 queries over 80 synthetic full-width vectors. No workload-specific recall
target has been agreed. The regular adapter still queries full precision.
