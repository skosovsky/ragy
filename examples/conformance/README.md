# External adapter conformance

The module `github.com/skosovsky/ragy/examples/conformance` imports the
public `contracttest` package and supplies its own intent, request metadata,
source metadata and schema fields. It uses local module replacements.
The separate tooling test `TestIntegrationReleaseArtifacts` builds
`example.invalid/releaseconsumer` with blank imports of the public packages
from the candidate archives, without local replacements.

```sh
cd examples/conformance
GOWORK=off go test -race -v ./...
```

The reference adapter uses the shipped BM25 engine for scoped candidate selection
and an instrumented host payload port for materialization. Nine direct-backend
scenarios cover allowed/contradictory/unsupported queries, missing binding, policy
revocation/expiry, cancellation, mid-I/O revocation and deadline propagation.

Negative fixtures reject an undeclared adapter before its Retrieve method runs,
detect forbidden payload materialization hidden by final post-filtering, and detect
payload I/O before a leaf gate even when final denied output is empty. A separate
composition fixture retains explicit partial coverage without weakening scope.
Persistent dense/tensor fixtures stage and publish actual payload files through the
durable lifecycle store, reopen adapters and run the same nine direct-backend scenarios.
Their optional PayloadReader wraps bounded physical-file reads and observes admitted
references before delivery. No additional scope gate in the host request projection
can hide a leaf failure. Separate planner tests cover empty, contradictory and unsupported
conditions; unsupported plans must fail before materialization. These fixtures certify
the declared local-filesystem scope profile; custom external service semantics remain
host responsibilities.

Integer metadata fixtures persist adjacent IDs above the exact float64 integer range
and int64 bounds, reopen dense/tensor adapters and check Eq/In/NotEq plus mandatory
Eq/conflict against observed physical payload reads. Invalid host codec outputs must
fail before index files are written. Mandatory NotEq is explicitly rejected by the
reference Eq/In/And authorization profile. These are local-filesystem and transport
boundary tests; they do not claim live validation of an external database service.

Managed graph fixtures use BYOT node/edge metadata and actual durable
prepare/stage/publish/capture before running the public nine-case scoped read suite.
A public node reaches a private bridge leading to another public node; a foreign
seed is also requested. Payload cloning observations must include neither the
private/foreign facts nor the public node behind that bridge. A forwarding wrapper
records context deadlines without adding admission/delivery gates or filtering.
Three direct planner cases additionally cover empty, contradictory and unsupported
filters. Scope is enforced before clone/projection, and revocation during cloning
suppresses output. Graph records remain in process memory; this does not certify
external engine persistence or every custom graph adapter.

Eight direct FindByIDs cases exercise allowed/conflicting/unsupported lookup,
missing binding, revoked/expired/canceled reads and revocation during metadata
cloning. Private/foreign and nonexistent IDs return no payload; duplicate IDs
remain deduplicated. A public node behind the private bridge is accessible by
explicit ID, while traversal still cannot reach it through that bridge. Returned
facts preserve exact original support references. This is scope-aware lookup,
without retrieval Backend projection wrappers.

`recipe_comparison` supplies the fixed text corpus/qrels and explicit actual BM25/model capture and offline scoring commands
for baseline/three-strategy executions. Complete orchestration passes protocol
fixtures; live model capture/tokenizer qualification remain outstanding. Its tests verify
metrics, rejection of incomplete captures and conservative recommendation gates.

## Retrieval strategy evaluation

Four commands share `internal/task19`: `recipe_comparison`, `tensor_comparison`,
`graph_comparison` and `strategy_comparison`. They use synthetic data, local
BM25, scripted host rules and hash vectors. They call no provider and do not
measure model answers. Repeats detect nondeterminism and are not extra questions.

A candidate is promoted only when all three criteria hold:

| Criterion | Rule |
|---|---|
| Quality | Ranking: Recall@3 gain of at least 0.05, no decline in MRR or nDCG, no added false deliveries or failures. Local assessment: fewer false deliveries with the same searches and no lost complete case. Second search: more complete cases with no added false deliveries or failures |
| Required parts | Every annotated part has state `confirmed` in every final request |
| Cost and access | Every row stays within limits and access scope, p95 of `elapsed_nanos` minus `index_preparation_nanos` is at most 100 ms |

`numeric_qualification` reports the ranking rule alone and never permits
promotion. For example, Recall can rise from 0.5 to 1 while packing removes
both required parts. `promotions` rejects that case and names the lost parts.
No result here changes a library default.

### Datasets

| Directory | Splits | Status |
|---|---|---|
| `datasets/task19` | `dev`, `holdout` | English operations facts. The holdout was opened on 2026-10-06, so it is diagnostic |
| `datasets/task19-v2` | `calibration`, `holdout` | Russian clinic facts. Parameters use calibration only. The holdout became diagnostic after its first run on 2026-12-22 |

[`context_comparison`](context_comparison/README.md) uses its own dataset
`datasets/context-v1` with `dev` and `holdout` splits and its own report format.

Relevance labels do not make a document mandatory. `required-<split>.json`
lists mandatory parts as exact UTF-8 byte intervals and follows
`datasets/required.schema.json`. It pins the corpus and split hashes, and
`tooling/dataset_test.go` checks it together with the manifests.

Run a development split from this directory:

```sh
go run ./recipe_comparison \
  -task19-corpus datasets/task19/corpus.json \
  -task19-split datasets/task19/dev.json \
  -task19-required datasets/task19/required-dev.json \
  -task19-output /tmp/recipe-dev.json
```

A holdout run needs a freeze manifest. It pins the code of all four commands
and `internal/task19` without test files, the policy, the corpus, the splits
and the annotations.
Any later change is rejected before a search.

```sh
go run ./strategy_comparison -mode freeze -dataset datasets/task19-v2 \
  -splits calibration,holdout -revision "$(git rev-parse HEAD)" -output /tmp/freeze.json
RAGY_TASK19_FREEZE=/tmp/freeze.json go run ./strategy_comparison \
  -dataset datasets/task19-v2 -splits holdout -output /tmp/holdout.json
```

### Report format

Reports use schema `task19-evaluation/v2`. Version 1 files stay valid as
historical records but have no required-part states, so do not compare their
`delivered` lists with version 2. An importer can treat each element of `rows`
as one attempt:

| Field | Meaning |
|---|---|
| `query`, `strategy`, `repeat` | Attempt identity. Repeats of one query are not independent |
| `outcome`, `failure_kind`, `error` | `complete` or `failed`. A failed attempt keeps its identity, `scope` and accounting (times, branches, call counts, local usage, billing state). It has no evidence, candidates or assessment. Kinds are `canceled`, `deadline`, `protection`, `limit`, `partial` and `error` |
| `search_state` | `empty`, `insufficient` or `sufficient` when a local assessment ran. Absent on failure and in profiles without an assessment |
| `elapsed_nanos`, `index_preparation_nanos` | Time of the whole attempt and the part spent building its in-memory BM25 indexes |
| `required_parts` | `confirmed`, `unknown` or `missing` for each part. An absent part counts as lost |
| `retrieval_calls`, `model_calls`, `local_usage_known` | Observed dispatches. Unknown usage is not zero usage |
| `final_body_sha256` | Digest of the serialized request that was checked |

This table is the handoff contract for an external evaluator such as evaly.
This module does not import one.

### Second search and named weights

`strategy_comparison` contains two host-side experiments. Neither is a library
strategy.

- `weakSearch` keeps `FallbackOnEmpty` unchanged. After a complete, non-empty
  but insufficient catalog read it makes at most one search in an allowed local
  branch with the same access binding, filter, text and candidate limit. A
  partial, failed, canceled or denied read never causes this search. The web
  branch is rejected, and the clinic and patient profiles never reach it.
- `namedMerger` binds weights to branch names. `ResultMerger.Merge` receives no
  names, and an aggregate drops empty and failed branches first, so weights by
  argument position move to another branch. Unknown and repeated names, `NaN`,
  infinite and non-positive weights and weights outside 1e-6 to 1e6 are
  rejected. Only ranks are combined.

### Results of 2026-12-22

The clinic holdout has 17 answerable and 7 unanswerable questions, three
repeats and a limit of 1800 bytes per request. No candidate is promoted.

| Candidate | Baseline | Result on the clinic holdout | Decision |
|---|---|---|---|
| `bm25-assessed` | `baseline` | False deliveries 0 of 21 instead of 18. Complete questions 15 of 17 instead of 17 | No |
| `second-on-weak` | `catalog-first` | Complete questions 10 of 17 instead of 5, with 126 searches instead of 87. Parts are lost in 7 questions | No |
| `hybrid-named` | `hybrid-rrf` | Recall@3 0.91 instead of 0.85. Parts are lost in 2 questions, and one BM25 search over both collections is still better | No |

One BM25 search over both collections delivers all 17 questions. Searching the
collections separately is the main loss, and a second search repairs only a
part of it. On the English dataset the rule of two shared terms removes 9 of 9
false deliveries on `dev` and 3 of 9 on its holdout, so the rule does not
transfer between datasets without calibration.

The recorded `dev` figures for query rewriting, multiple queries,
decomposition, reranking, candidate MaxSim and graph expansion reproduce
exactly. None gains 0.05 in Recall@3 over BM25. The ranking rule cannot be met
there: the best possible Recall@3 is 0.9833, and BM25 is less than 0.05 below it.
