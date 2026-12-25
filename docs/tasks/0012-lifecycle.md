---
id: 0012
title: "независимые retrieval contracts, lifecycle и evidence в ragy"
status: done
priority: low
created: 2026-12-26
---

## Зачем

независимые retrieval contracts, lifecycle и evidence в ragy. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/d541ca710bdc7cb876467b6ae181af11ee11873c). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/docs/task12.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# ТЗ: независимые retrieval contracts, lifecycle и evidence в ragy

## 1. Основание и обязательный результат

Источник: [GitHub issue #3](https://github.com/skosovsky/ragy/issues/3), актуальный полный scope от 3 октября 2026 года. Настоящий документ заменяет прежний сокращённый `task12.md`. Все семь карточек обязательны; промежуточный MVP определяет порядок работ, но не исключает оставшиеся части из приёмки. Issue #1 и #2 закрыты, их уже реализованные механизмы повторно не создавать.

Перед составлением ТЗ прочитаны текущие Go-контракты, execution/planning/composition, score/result contracts, filters, chunking/artifact rendering, index/store adapters и contract tests. Сверенный локальный commit: `b6298eeaadcea64796994f2796d2f87deda5bdaa`. При начале реализации проверить последующую delta. Здесь задаются требования, а не утверждается наличие новых API или прохождение их приёмки.

| ID | Обязательная поставка |
|---|---|
| RAG-001 | Lifecycle dense, lexical, tensor и graph; single-target и dense+lexical, dense+tensor, dense+graph profiles; durable manifests, publication, tombstone, recovery, bootstrap inventory и provenance-aware cleanup |
| RAG-002 | Три optional bounded recipes: single rewrite, multi-query, non-recursive decomposition; budgets, evidence selection, partial/insufficient outcomes и сравнительный эксперимент |
| RAG-003 | Рабочий persistent tensor index/query adapter, MaxSim, bounded candidate reranking, scope/lifecycle integration, oracle и сравнительный эксперимент |
| RAG-004 | Typed extraction/resolution, BYOT ontology/policies, source support lifecycle; local expansion, community summary и global summary; внешний model extractor adapter и сравнительный эксперимент |
| RAG-005 | Immutable evidence export: stage/rank/score/revision association, schema validation, redaction, recording policies и failures |
| RAG-006 | Mandatory scope для всех поставляемых retrieval, traversal, composition, fallback/rescue, hydration и cache paths; публичная conformance suite для custom adapters |
| RAG-007 | Text, PDF/page/layout, table/cell и image/region locators; рабочий parser adapter, projector, resolver, partial/OCR coverage, original/derived mapping |

Поставить работающий adapter path для каждого target. Dense и tensor требуют integration suite на persistent backend. Lexical и graph могут использовать существующие host storage/injected ports, но их lifecycle, scope и retrieval должны реально исполняться. Одних интерфейсов и fake-only happy path недостаточно. Не требуется поддержка любого неизвестного adapter, всех algorithms и modalities. Audio/video timestamps, универсальная ontology, community detection engine, рекурсивный research и не перечисленные query strategies в scope не входят.

## 2. Архитектурные границы и clear break

### 2.1 Ответственность ragy

Ragy владеет retrieval composition, capability contracts, source/index artifact lifecycle, механическим scope enforcement, source provenance и evidence. Optional recipes ограничены поисковой задачей, возвращают typed evidence/artifacts и не запускают произвольные действия приложения.

- Core не получает обязательных зависимостей на соседние библиотеки, model provider, parser engine, telemetry или recorder. Базовые scope/lifecycle/evidence пути работают без model calls.
- Сохраняется Bring Your Own Types: domain/request/source/execution metadata, ontology и policy decisions принадлежат host. JSON wire maps допустимы только внутри storage/transport boundaries; публичные доменные contracts не превращать в `map[string]any`.
- Host предоставляет authentication, authorization decisions, freshness/revocation authority, credentials, source storage/retention, durable state implementation и scheduler. Ragy проверяет привязку и исполняет source transitions, но не становится IAM, blob service или workflow runtime.
- Model calls, OCR и parsing подключаются отдельными adapters. Ragy определяет валидацию и propagation evidence, но не реализует собственный OCR/model engine и не обещает OCR accuracy.
- Summary recipes возвращают retrieval-derived summaries с source support. Они не владеют разговором, system prompt, пользовательским UI, памятью приложения или генерацией окончательного ответа пользователю.
- Usage reservations ограничивают только выполняемый recipe: calls/tokens/cost/deadline. Pricing предоставляет host port; billing, pricing catalog и общая квота организации остаются снаружи.
- Lifecycle checkpoints описывают только состояние index artifacts. Recovery/cleanup вызываются явно, scheduling/retries задаёт host. Не запускать скрытые фоновые workers и бесконечные retry loops.
- Cache — optional порт/decorator с reference implementation и проверенным invalidation profile. Core не получает обязательный cache server.
- Evidence экспортируется по явной политике. Метрики, datasets, judges, experiment runner и release quality gates принадлежат consumer; для приёмки допустимы воспроизводимые examples/scripts, не новый framework внутри core.

### 2.2 Обязательный clear break

Обратную совместимость заменяемых contracts не сохранять. Выбрать один целевой публичный API, удалить устаревшие типы, deprecated aliases, переходные overloads, дублирующую реализацию и обходы, существующие только ради legacy. Обновить все adapters, examples, tests и документацию одновременно. Не поддерживать старый небезопасный путь внутри нового scoped/lifecycle API.

Это не требование менять корректные APIs без причины. Существующие planner, route switch, aggregate, fallback/rescue, RRF, chunking и source projection использовать как основу и менять только по новому единому контракту. Опциональность capabilities — осмысленная композиция, а не compatibility shim.

Изменения persistent data требуют явной migration/reindex процедуры: clear break публичного API не разрешает удалять чужие или неизвестные records. Bootstrap inventory, retained revisions и transformation fingerprints проверяются до destructive cleanup.

## 3. Проверенный код и необходимые изменения

| Код / текущий контракт | Вывод для реализации |
|---|---|
| `retrieval/query.go`: `Request`, `PlannedQuery`, `WithPlan`, `ProjectPlannedQuery`; `retrieval/orchestrator.go`: `applyPlannedQuery` | Planner уже существует; непустой plan filter заменяет query filter. Mandatory binding хранить отдельно, учитывать shallow request copies и все projection paths |
| `retrieval/execution.go`: `Execute`, `WithPlanBinder`, root graph и post-processing | Binder возвращает новый request, root принимает его после validation. Нужны immutable binding до planner, enforcement в leaves и freshness gate до downstream/result delivery |
| `retrieval/backend.go`: `ProjectedBackend`, `RequestBackend`, `PostProcessor`; `retrieval/route_switch.go` | Проектор не должен сбрасывать scope/publication identity; post-processing сейчас не получает context. Новый processing path обязан поддерживать deadlines, cancellation и source mapping |
| `retrieval/options.go`: `Filters`, `Vector`, `Graph`, `MinSimilarity`; `filter/condition.go`, `filter/builder.go` | Добавить schema-checked AND готовых conditions, capability negotiation и explicit unsupported. Tensor request не маскировать под dense Vector |
| `retrieval/document.go`: `ValidateDocument`; `retrieval/resultset.go`, `score_merger.go`, `postprocessor_chain.go` | Даже native Score ограничен [0,1], MaxSim fixture содержит 2 и -1. Нужен clear break score contract; merge/min-threshold/sort/render/rerank должны знать semantics |
| `dense/dense.go`, `tensor/tensor.go` | Есть Index/Embedder; tensor validation проверяет только ID и непустую внешнюю матрицу. Добавить model/space/dimension identity, формы/finite validation, query/scoring capability и lifecycle integration |
| `documents/documents.go`: `FindByIDs`, delete ports | Lookup по IDs не несёт scope/publication. Scoped hydration и mutation contracts должны принимать binding и expected source state |
| `lexical/bm25.go`: `Index`, `Upsert`, `removeLocked`, `Retrieve` | Есть индексирование/замена и filter matching; публичного source manifest и revision delete нет. Реализовать lifecycle target без имитации удаления только из новых chunk IDs |
| `graph/graph.go`: `TraversalRequest`, `Store`, `NormalizeSnapshot`; `graphingest/graphingest.go`: `Provider`, `Stage.Run` | Graph store имеет Traverse/Upsert, но не source-support delete. NodeFilter сейчас относится к returned snapshot; для scope нужна проверка проходимости nodes/edges. Extraction/validation уже имеются |
| `chunking/chunk.go`, `chunking/project.go`, `chunking/chunking.go`: `Contextual.Split` | Source/chunk projector и separate Context уже есть; добавить revision-bound identity, source mapping, coverage; не генерировать повторно contextual chunking |
| `retrieval/artifact.go`: renderer, `Provenance`, trimming/dedup; `retrieval/postprocess.go`: `DefaultMergeStrategy` | Provenance ограничен ID/URI/Label; group merge конкатенирует content с meta одного документа. Новая композиция сохраняет support всех фрагментов либо явно теряет точность |
| `retrieval/resultset.go`: `copyDocuments`; execution metadata и branch aggregation | Копия slice не обеспечивает deep immutability BYOT metadata. Для binding/evidence определить snapshot projection/ownership, исключить aliasing и межветочные data races |
| `adapters/*`, текущие dense Client/DB и graph Runner boundaries | Текущих upsert/search/traverse ports недостаточно для объявления CAS/publication/snapshot capability. Расширить adapters и реально проверить гарантии; имена concrete providers не становятся core contracts |
| `internal/contracttest/*`, `testutil/*`, `Makefile` | Текущие contract helpers закрыты internal boundary. Вынести поддерживаемую generic suite в публичный test package для внешних adapters; сохранить AAA, race и module-wide checks |

Отсутствие новых lifecycle/scope capabilities само по себе не считается найденной критической ошибкой прежнего API. Подтверждённые дефекты действующего поведения выделены отдельно в разделе аудита.

## 4. Целевые контракты и инварианты

Сначала зафиксировать Go API и исполняемые contracts, затем реализацию. Для каждого порта описать inputs/results/state/errors/invariants, ownership, cancellation, concurrency и capability negotiation. Для сохраняемых manifests, evidence и locator envelopes поставить schema validation, round-trip fixtures и отказ от неизвестной несовместимой schema identity. Ни software/release pins, ни зависимости на соседние библиотеки не являются частью ТЗ; revision/schema/config identities в fixtures — данные контракта.

### 4.1 Scope и publication binding

- Доверенный host создаёт binding до planner. Scoped-вызов без binding отклоняется; unrestricted режим выбирается явно. Planner, binder, query rewrite и request projection не могут менять mandatory predicate, policy snapshot и publication snapshot.
- Effective filter = mandatory AND query/planner filter, проверенный по schema каждого target. Несовместимые schema/operator capabilities — ошибка до I/O. Противоречие predicates даёт пустой результат, не расширяет доступ.
- Enforcement обязателен в dense/lexical/tensor/graph leaves, aggregate, route, fallback, rescue, hydration, source resolver и cache. Не ограничиваться merge фильтра на входе pipeline.
- Стабильный binding отделён от host freshness check: scope snapshot неизменяем в рамках попытки, но новая revocation epoch запрещает выдачу результата. Gate выполняется перед cache hit, внешним reranker/assessor/model/export и final delivery. Required gate failure — fail closed.
- Scope violations не превращать обычным rescue в успешный неограниченный запрос. Explicit partial profile может пропустить unsupported ветку до I/O; coverage сохраняется в envelope и evidence. Hidden IDs/counts/content не попадают в diagnostics/side outputs.
- Graph capability различает allowed output и allowed traversal. Проверять node/edge доступ до expansion; scoped FindByIDs не загружает запрещённый payload. Если backend не умеет это гарантировать, он не поддерживает данный profile.
- Cache keys учитывают query/options, scope/policy identity, publication/index/recipe/config identity, requested capabilities. Не смешивать результаты разных tenants, revisions, TopK/filter/candidate profiles.
- Custom adapter admission подтверждается публичной conformance suite и capabilities. Это договор с host adapter, а не sandbox для произвольного пользовательского Go-кода.

### 4.2 Lifecycle state machine

Вход: namespace/source/revision или tombstone, expected active publication, content/transform/access fingerprints, required/optional targets и idempotency key. Manifest хранит полный перечень обслуживаемых artifacts и source supports, progress, per-target revision/outcome, publication/cleanup state. Storage/CAS port должен иметь durable implementation для integration tests.

Состояния: planned → staging → ready → published → cleanup-pending → complete; failed/canceled/unknown сопровождаются последним подтверждённым checkpoint. Cancellation после publication не выдаётся за rollback. Reconcile выясняет фактический исход timeout, не объявляет успех по отсутствию ответа.

- Artifact identity различает namespace/source/revision/transform. Staging не перезаписывает старую читаемую revision. Publication использует CAS; stale writer не вытесняет новый source.
- Default profile публикует общую logical revision только после ready всех required targets. Это logical read binding, не обещание распределённой backend-транзакции. Read фиксирует один snapshot до fan-out; mixed revisions допускаются только explicit partial profile с per-target evidence.
- Cleanup использует сохранённый manifest и reference accounting, а не новый набор chunk IDs. Общая graph связь удаляется после последнего managed support; host-owned facts не удаляются.
- Retry того же key/payload продолжает операцию; другой payload под тем же key — conflict. Пропуск ingestion требует совпадения content/transform/access fingerprints и подтверждённой полноты targets. ACL-only изменения обрабатываются.
- Tombstone acknowledgement означает запрет новых supported reads. При unknown barrier не подтверждать deletion. Старый read может закончить pinned snapshot только при действующем host access gate; недоступный snapshot не подменять latest.
- Delta inventory не удаляет отсутствующие sources. Complete inventory требует namespace, watermark и подтверждённой coverage. Bootstrap не приписывает manifest неизвестным artifacts.
- Ошибки различают invalid input, stale revision/idempotency conflict, unsupported guarantee, partial target failure, snapshot unavailable, canceled, unknown outcome. Согласовать `errors.Is`/`errors.As` с `ragy.ErrInvalidArgument`, `ErrUnsupported`, `ErrProtocol`, `ErrUnavailable`; не скрывать context errors.

### 4.3 Scores, tensor и immutable evidence

Новый score contract разделяет absent/rank-only, finite native score с объявленной semantics и явно normalized score. Native MaxSim допускает отрицательные значения и значения выше единицы. Не применять clamp/logistic автоматически ради прежнего [0,1]. Порог фильтрации указывает score semantics; несопоставимые шкалы не сравниваются и не складываются без явной policy. Обновить ResultSet validation, mergers, RRF, ranking, artifacts и adapters; source evidence сохраняет raw score и информацию о преобразованиях.

Tensor query и records содержат matrix shape, model/config/vector-space identity. Проверять все строки, dimensions, finite values, допустимую normalization и совместимость до backend I/O. Candidate path bounded и фиксирует actual candidate IDs/budget; отсутствие кандидата не маскировать как exhaustive ranking. Lifecycle и scope относятся к tensor столь же строго, как к dense.

Evidence строится из реально выполненных stages и полученных source revisions. Публикация следующей revision после retrieval не меняет record. Snapshot typed metadata выполнять через явный projector/clone/serialized representation с документированным ownership; shallow copy произвольного `TMeta` недостаточна. Не требовать reflection-based deep copy всех доменных объектов.

Not-run, unsupported, missing observation, complete-empty, partial, recording-disabled и recording-failed различаются. Raw query/content/auth и даже identifiers экспортируются только по allowlist; diagnostics не обходят policy. Required sink error сохраняет факт retrieval, но не возвращает общий success и не запускает повторный retrieval.

### 4.4 Bounded recipes и graph semantics

Recipes используют существующие planner/backend/composition/rerank/RRF ports. Общие typed inputs: original query/intent, immutable scope/publication binding, recipe config, deadline/call/token/cost budgets, injected planner/assessor/extractor. Results: selected evidence, executed queries/stages, stop reason, partial/subquestion coverage, reservations/actual usage и diagnostics.

Reservations проверяются атомарно до dispatch, включая parallel variants; timeout/error/результат без usage учитывается по объявленной policy. Запретить перерасход через concurrency, hidden retry или незарегистрированный model call. Общий deadline передаётся во все I/O/processing ports. Оценка assessor — сигнал стратегии, не доказательство истинности. No-answer и insufficient допускаются как штатные результаты.

Graph identity/resolution задаёт host policy и schema. Совпадение display name не означает merge. Conflicts сохраняют оба source refs; source support привязан к revision, а derived summaries — к support set и transformation identity. После удаления/отзыва support summary инвалидируется или пересчитывается до выдачи. Community membership предоставляет host. Cycles ограничиваются visited set и budgets; universal ontology и autonomous actions не вводить.

### 4.5 Locators и transformations

Document/span, page/region, table/cell и image/region входят в общий tagged locator contract с typed host extension. Text offsets — zero-based half-open UTF-8 bytes, границы только между code points, с явной source representation identity. Это заменяет прежнее предложение rune offsets. Rendering budget и source byte offsets — разные величины; преобразование должно хранить mapping.

Locator identity включает source revision и location, не rank. Original и derived content сохраняются отдельно. Rerank/dedup/grouping/truncation/enrichment сохраняют references всех исходных частей; точный mapping пересчитывается либо precision становится unavailable. Нельзя склеить несколько sources и приписать их текст provenance одного победителя.

Parser adapter сохраняет native→normalized coordinate transform, coverage и diagnostics. Partial parse не становится complete после chunking. Resolver проверяет scope и source revision; deleted/denied/unavailable возвращаются явно без latest substitution. Source storage/retention и UI остаются у host. Legacy corpus мигрируется через inventory/reparse; неизвестные coordinates не выдумываются.

## 5. Обязательные reference profiles и fixtures

Ниже перенесены конкретные требования актуальной issue. Они обязательны для executable fixtures и acceptance tests. Примеры доменных полей, численные бюджеты и политики действуют только в этих профилях; не зашивать их в универсальные defaults. Синтетические данные проверяют contracts, а не доказывают production quality. JSON-поля иллюстративны: целевой Go API проектируется с учётом разделов 2–4.

### 5.1 RAG-001 — targets, inventory и consistency

Синтетический complete inventory одного namespace:

```json
{
  "namespace": "fixture-a", "inventory_kind": "complete",
  "sources": [
    {"id": "policy", "revision": "r1", "chunks": ["p1", "p2"],
     "targets": ["dense", "lexical", "tensor", "graph"]},
    {"id": "faq", "revision": "r1", "chunks": ["f1"],
     "targets": ["dense", "lexical", "tensor", "graph"]}
  ],
  "replacement": {"id": "policy", "revision": "r2", "chunks": ["p3"]},
  "shared_edge": {"id": "e1", "from": "service-a", "relation": "depends_on", "to": "db-x",
                  "support": ["policy@r1:p1", "faq@r1:f1"]}
}
```

- Обязательный default publication profile: prepare всех required targets → publication общей logical revision через manifest/read binding. Пока required target не ready, новые reads используют старую publication. Общей backend-транзакции не предполагается; staged records не доступны через опубликованную read binding.
- При отказе tensor staging dense r2 уже может физически существовать, но новый обычный read остаётся на r1. Retry/reconcile завершает оставшиеся targets; stale writer не публикуется поверх более новой revision. Crash до publication и после publication до cleanup проверяются отдельно.
- Partial publication разрешена только явным opt-in profile: per-target revisions/coverage возвращаются в evidence, outcome partial, отсутствующий target не подменяется старой revision молча. Default profile не допускает смешанной публикации.
- Начатый read закрепляет publication snapshot; после swap он может завершить старую revision, но не смешивает revisions одного source незаметно. Если adapter не обеспечивает старый snapshot, возвращает явный snapshot unavailable, не смешанный result.
- После tombstone acknowledgement новые reads не возвращают source во всех поддерживаемых ветках. Уже начатые reads могут завершиться по snapshot только пока host access policy действительна; revocation обрабатывается отдельным scope gate RAG-006.
- Physical cleanup отделён от read barrier: reference worker profile — deadline 60 секунд fake-clock времени после tombstone, backoff 1/2/4 секунды, затем capped 4 секунды до deadline. При достижении deadline — cleanup overdue/pending, source остаётся закрытым для reads. После восстановления backend новый recovery завершает cleanup. Production deadline/backoff задаёт host; библиотека не скрывает бесконечный retry.
- Удаление policy@r1 снимает его support у e1; связь остаётся с faq@r1. Удаление последнего support удаляет производную связь, если она не имеет отдельного host-owned основания. Shared entity/edge не удаляется каскадом только по ID одного source.
- Delta inventory без faq не удаляет faq. Complete inventory имеет namespace, watermark/coverage; при неполном bootstrap неизвестные старые artifacts не удаляются «по догадке». ACL-only update не пропускается по совпадению content hash.

Приёмка: fault-injection каждого publication/cleanup stage; reconciliation unknown write/publish; scoped reads каждого target до/после swap/tombstone; delete shared evidence; idempotent retries. Контракт относится к доступу через ragy/adapters; прямой доступ к raw index администратором он не контролирует.

### 5.2 RAG-002 — corpus, recipes и эксперимент

Синтетический обезличенный corpus (source revision v1):

```json
[
  {"id":"d1","text":"Возврат оплаты за заказ: срок 10 дней."},
  {"id":"d2","text":"Сброс пароля: используйте ссылку восстановления доступа."},
  {"id":"d3","text":"Возврат устройства: срок 30 дней."},
  {"id":"d4","text":"Оплата банковской картой поддерживается."}
]
```

| Case | Query / scripted planning | Ожидаемые relevant IDs и поведение |
|---|---|---|
| Initial miss → полезный rewrite | «Когда вернут деньги?» → «возврат оплаты срок» | d1; baseline miss задан stub backend, retry возвращает d1 |
| Бесполезный rewrite | «Где мой чек?» → «кассовая квитанция» | В corpus ответа нет; bounded insufficient evidence |
| Ухудшающий rewrite | «Срок возврата оплаты» → «срок возврата устройства» | d1, не d3; с scripted assessor ухудшение отвергнуто, исходное evidence сохранено |
| Multi-query | «Как восстановить вход?» → «сброс пароля», «восстановление доступа» | d2; dedup не теряет provenance обеих queries |
| Decomposition | «Какой срок возврата оплаты и можно ли оплатить картой?» | d1+d4; два подзапроса, partial при отсутствии одной части |

Поставить три optional recipes. Reference limits: single rewrite ≤2 retrieval и ≤2 planner/assessor calls; multi-query ≤3 retrieval (original+2 variants) и ≤2 model calls; decomposition ≤3 retrieval и ≤3 model calls, depth=1. Общий deadline profile=5 секунд; model token reservation ≤2048 input / 512 output на recipe. Pricing/budget port проверяется до dispatch; mock cost cap=100 условных units, известная цена вызова=30. Это fixtures, не цены провайдера. Unknown pricing при required budget → отказ до вызова, при explicit advisory → unknown diagnostic. Exhausted budget/deadline → bounded partial или insufficient, без скрытого дополнительного вызова.

Вместо отсутствующего production baseline **в задание включён сравнительный эксперимент**: fixed corpus/config, baseline pipeline vs каждый recipe, qrels, Recall@3 и MRR@3, calls/tokens/latency, no-answer errors; raw results и конфигурация сохраняются как evidence. Deterministic contract tests используют scripted planner/assessor/backend и требуют точных outcomes выше. Integration experiment использует выбранные реальные adapters и не подменяет результаты scripted успехом.

Наличие положительного quality gain не является условием существования optional recipe. Если выигрыша нет, поставляется рабочий opt-in recipe, честный отчёт и default остаётся baseline. Для рекомендации включить рецепт в default profile на этом dataset: Recall@3 +0.10 absolute, MRR@3 без регрессии, no-answer errors не растут, соблюдены бюджеты. Это экспериментальный критерий, не обещание универсального выигрыша и не основание отложить реализацию. Собственный experiment runner в ragy не создаётся: использовать внешний runner или воспроизводимый пример с экспортом evidence.

### 5.3 RAG-003 — tensor oracle и полный путь

Требуемая semantics reference profile: float32 token vectors, dimension=2, declared model/version/vector space; нормированные vectors, dot-product similarity; score(Q,D)=sum по query tokens от max dot-product по document tokens. Query/document пустые, NaN/Inf и несовпадающие dimension/model/space отвергаются до I/O.

```json
{
 "query": [[1,0],[0,1]],
 "documents": {
   "t1": [[1,0],[0,1]],
   "t2": [[1,0]],
   "t3": [[-1,0]]
 },
 "expected_scores": {"t1":2,"t2":1,"t3":-1},
 "expected_ranking": ["t1","t2","t3"]
}
```

Рабочая стратегия — bounded dense/sparse candidates → MaxSim rerank; exhaustive search нужен как small-fixture oracle, не как production режим сканирования всего индекса. Reference candidate budget=100, TopK=10; small oracle включает все 3 docs. Negative fixture candidates=[t2,t3] демонстрирует потерю t1: evidence хранит candidate set/budget и не обещает global exact ranking.

Поставить один настоящий tensor index/query adapter с объявленной MaxSim/filter capability, lifecycle RAG-001 и scope RAG-006. Результат tensor path преобразуется в существующий ResultSet, raw scores не складываются с dense score без объявленного fusion.

Эксперимент входит в задание: baseline dense/hybrid vs candidate rerank, сохранённые tensors/qrels и воспроизводимый target. Отчёт: Recall@10/nDCG@10, candidate recall, p50/p95 latency, embedding/index size и model usage. Для positive recommendation: nDCG@10 +0.05 absolute, candidate recall ≥0.95, p95 ≤2× baseline и соблюдение declared budgets. Если fixture слишком мал для meaningful percentile, показать raw timings и ограничение, не выдумывать статистику. Отсутствие production corpus не блокирует contract/integration поставку; синтетический результат не выдаётся за production validation.

### 5.4 RAG-004 — ontology, identity и recipes

Reference BYOT ontology: entities Service/Database/Team, relations depends_on/owned_by. Source fixtures:

- s1@v1: «Сервис Billing (alias Pay) зависит от LedgerDB. Владелец — Team A.»
- s2@v1: «Billing использует LedgerDB.»
- s3@v1: «Сервис Billing в namespace staging принадлежит Team B.»

Ожидания: production Billing/Pay объединяются только по explicit alias policy; staging Billing — отдельная identity, совпадения display name недостаточно. Если namespace неизвестен → ambiguous/conflict, без автоматического merge. Два разных owner attributes в одном identity/revision → conflict record с обоими source refs; reference policy не выбирает победителя автоматически. Alias/identity policy version входит в provenance. Delete s1 оставляет depends_on с support s2, убирает source-only owned_by; удаление s2 снимает последний support связи. Новая revision пересчитывает поддержку, сохраняя историю решений.

Обязательные optional recipes и сценарии:

1. Local expansion: «Какой DB пользуется сервис команды A?» — owned_by → Service → depends_on → Database. Max depth=2, visited nodes≤50, edges≤100, graph calls≤4, без обязательного model call.
2. Community summary: сообщество C1={Billing,LedgerDB,Team A}; «Что делает C1 и от чего зависит?» — summary с immutable support refs, ≤2 model calls / ≤20 source snippets.
3. Global summary: C1 и C2={Search,IndexDB,Team B}; «Какие зависимости у сервисов команд A и B?» — bounded map/reduce по двум summaries, ≤3 model calls / ≤40 snippets, ответ с evidence обеих communities.

Для всех: deadline profile=5 секунд, token budget явно резервируется (≤4096 input / 1024 output), cycles обрезаются visited-set, недоступные nodes/edges не используются. Community membership в reference fixture предоставляет host; собственный универсальный community detection engine не требуется. Extractor output проходит schema/graph validation; модель не определяет полномочия и identity merge сама.

Поставляются deterministic resolver/extractor fixture и optional внешний model extractor adapter. Эксперимент baseline hybrid vs recipes входит в задачу; измеряются support retrieval Recall@K и стоимость/latency. Ground-truth fixtures требуют точный набор entities/edges/conflicts/source refs. Качество natural-language summaries оценивается внешним consumer, не считается гарантией graph core; отрицательный результат эксперимента сохраняется и не отменяет поставку opt-in capabilities.

### 5.5 RAG-005 — evidence record и recording policy

```json
{
 "schema_version":"fixture-v1", "retrieval_id":"q1", "outcome":"complete",
 "scope_ref":"host-policy-7", "publication_revision":"pub2", "recipe_revision":"baseline-1",
 "query":{"capture":"omitted"},
 "stages":[
   {"name":"dense","status":"observed","hits":[
     {"source_id":"policy","source_revision":"r2","chunk_id":"p3","rank":1,
      "score":{"value":0.8,"semantics":"fixture-similarity"}}]},
   {"name":"rerank","status":"not_run"}
 ],
 "coverage":"complete_for_declared_profile"
}
```

Обязательны version/identity, outcome/partial reason, scope/publication/source revision association, наблюдаемые stages/ranks/score semantics и explicit unavailable для отсутствующих сведений. Unknown score не становится 0; not_run, unsupported и missing observation различаются. Consumer-required field без capability → error. Optional judged relevance fixture: query=q1, source=policy@r2, chunk=p3, grade=2, rubric=fixture-ordinal-v1; отсутствие labels → ungradable для внешней оценки, не нулевое качество.

Default privacy reference profile записывает только caller-allowed identifiers и численные diagnostics. Raw query/text, credentials и raw auth scope запрещены; IDs тоже проходят export policy. Allowlisted snippet profile включается отдельно. Export immutable: мутация исходных hits не меняет record.

Recording disabled → sink не вызывается; best-effort sink failure → retrieval outcome плюс отдельная diagnostic; required sink failure → общий success не возвращается, факт состоявшегося retrieval сохранён, автоматического повторного запроса нет. Durability/retention задаёт sink contract, не наличие exporter. Spy sink проверяет redaction и все failure policies.

### 5.6 RAG-006 — scope, graph, hydration, caches и custom conformance

```json
{
 "documents":[
   {"id":"a-public","tenant":"a","visibility":"public"},
   {"id":"a-private","tenant":"a","visibility":"private"},
   {"id":"b-public","tenant":"b","visibility":"public"}
 ],
 "mandatory_scope":{"tenant_eq":"a","visibility_in":["public"]},
 "scope_snapshot":"host-policy-7", "policy_version":7
}
```

Обязательный predicate reference profile: scalar equality, membership и conjunction, mapping через BYOT schema. Проверить каждый dense/lexical/tensor/graph/fallback/rescue/hydration path: без planner filters возвращается только a-public; planner tenant=b даёт пустое пересечение/unsatisfiable, а снятие filters не снимает mandatory binding. Unsupported predicate → default error до I/O; explicit partial profile пропускает неподдерживаемую ветку без вызова и маркирует partial.

Graph policy для reference fixtures: traversal через недоступный node запрещён; его edges и сам факт связи не раскрываются. Путь A(public)→B(private)→C(public) не даёт reachability C через B. Видимый endpoint не делает private edge доступным. Allowed subgraph возвращается только с явным partial profile, без leaking скрытых IDs/counts. Это host policy fixture, а не жёстко встроенная политика всех приложений.

Hydration проверяет scope/revision до загрузки payload; запрещённый объект не попадает во внешний reranker/export. Custom adapter сообщает capabilities и проходит общую suite; «постфильтруем потом» не достаточен для обязательного enforcement до передачи данных.

Cache reference profile: key включает normalized query, scope identity/policy version, publication/index/recipe versions и requested capabilities. Для tenant a/b или policy v7/v8 reuse запрещён. Fake-clock TTL scope/cache=30 секунд; на t=31 требуется новая host validation, без неё отказ. Host revocation epoch=v8 на t=10 инвалидирует v7 даже до TTL: gate проверяется до cache return и перед result delivery. Для mutation во время I/O повторная host validation блокирует выдачу отозванного result. Это проверяемый профиль с injected host policy port; автономное обнаружение revocation и универсальный SLA не обещаются. Если gate недоступен при required freshness — fail closed.

Поставить положительные/отрицательные fixtures каждого пути, cross-tenant cache tests и spy tests отсутствия запрещённых backend/downstream calls. Host владеет auth/identity/credentials; ragy — binding/enforcement и coverage отчётом.

### 5.7 RAG-007 — text, PDF/layout, table и image fixtures

Обязателен parser adapter для PDF/layout и преобразование typed parser output в versioned locator envelope. Разрешён внешний parser/OCR engine; реализация выбирает его с ограничениями: page geometry, word/span/table/image outputs, явные partial/unsupported diagnostics, без зависимости core от engine. Fixture ниже — ожидаемый нормализованный parser output; sample PDF/image assets создаются синтетически в тестовом наборе, без пользовательских документов.

```json
{
 "source_id":"manual", "revision":"r1", "page_count":2,
 "pages":[
  {"physical_index":0,"printed_label":"i","width_pt":600,"height_pt":800,"rotation_deg":0,
   "text":"Alpha beta. Gamma.",
   "elements":[
    {"id":"s1","kind":"text","utf8_span":[6,10],"expected":"beta","bbox_pt":[60,80,100,100]},
    {"id":"s2","kind":"text","utf8_span":[12,17],"expected":"Gamma","bbox_pt":[60,120,120,140]},
    {"id":"c1","kind":"table_cell","table_id":"t1","row":0,"col":0,"rowspan":1,"colspan":2,"text":"Revenue"},
    {"id":"img1","kind":"image_region","bbox_pt":[100,200,300,400],"derived_description":"fixture diagram"}]},
  {"physical_index":1,"printed_label":"1","width_pt":600,"height_pt":800,"rotation_deg":90,
   "coverage":"partial","diagnostics":["ocr_region_unreadable"]}
 ]
}
```

Reference coordinate contract: physical_index zero-based отдельно от printed label; points (1/72 inch), origin top-left unrotated page, bbox=[left,top,right,bottom], rotation отдельно clockwise. Adapter переводит native parser coordinates и фиксирует transform; для страницы width=600,height=800 при 90° point (x,y)→(800-y,x), обратно — inverse transform. Unsupported/invalid geometry отклоняется, а не угадывается. Table cell identity=source revision+table element ID+row/col+rowspan/colspan; merged cell не дублируется как два независимых sources.

Text-only profile: zero-based half-open UTF-8 offsets. `Alpha beta. Gamma.` [6,10)→`beta`; `АБВ` [2,4)→`Б`; offset внутри code point → invalid locator. Locator span указывает source representation/version (например parser-normalized page text), не byte offset внутри PDF binary. Выделение текстовой/табличной/визуальной цитаты не смешивает эти representations.

Точные ожидания: s1 и s2 на одной странице получают разные revision-bound citation IDs; rerank/dedup сохраняет location; derived image description не выдаётся за дословный original text; prefix enrichment не сдвигает original offsets. Truncate beta→be даёт [6,8) при точном mapping, иначе precision unavailable. Page 2 partial OCR означает partial document coverage; coverage не повышается после chunking.

Resolver возвращает ровно r1 с host scope; при наличии r2 не подменяет r1. Host source fixture сначала хранит r1/r2, затем удаляет r1: resolve старой citation→revision unavailable, без ссылки на r2. Access denied→без content. Retention duration задаёт host; tests покрывают available/deleted/denied. UI highlight, OCR accuracy, blob durability и entailment ответа остаются внешними.


## 6. Реализация по пакетам и поставляемые artifacts

1. В `filter` реализовать immutable schema-checked condition composition и capability validation. В `retrieval` определить единые binding, freshness gates, result/evidence/score contracts; провести их через planner, binder, projector, route, aggregate, fallback/rescue и post-processing. Raw storage access не объявлять scoped retrieval.
2. Выделить source lifecycle package с manifest/CAS/target ports и явными prepare/publish/reconcile/cleanup operations. Добавить working target adapters для dense, lexical, tensor и graph; reference worker example соблюдает fake-clock cleanup profile, но scheduler не входит в core.
3. В `tensor` добавить query, compatibility и scoring contracts. Поставить persistent index/query adapter, MaxSim oracle, bounded candidate reranking и negative candidate fixture. Не смешивать tensor с dense `Vector` через невалидируемый union.
4. Расширить `graph`/`graphingest` source-support deletion, scoped traversal, typed resolver/conflict output и derived artifact invalidation. Поставить три recipes и внешний model extractor adapter с injected client; deterministic fixture не заменяет adapter implementation.
5. Добавить optional retrieval recipes package поверх существующих primitives, typed model/assessment и usage ports. Разделять functional conformance и measured quality; default pipeline сохраняет baseline, optional features подключаются явно.
6. Расширить `chunking` projectors и `retrieval` artifacts, добавить source locator/resolver contracts и optional PDF/layout parser adapter. Создать synthetic PDF/image assets и expected normalized output: реальные parser integration tests плюс deterministic mapping fixtures. OCR failure симулировать отдельно от проверки реального parsing path.
7. Публичную conformance suite сделать доступной внешнему Go module, с generic host types/factories. Проверить reference conforming adapter и adapter, отвергаемый по capability до I/O. Использование suite не добавляет test dependencies в runtime core.
8. Подготовить executable schema/round-trip fixtures manifests/evidence/locators, API docs, migration guide, capability matrix и reproducible experiment artifacts. Матрица указывает implementation, supported operators, scope/traversal guarantees, persistence/snapshot/publication guarantees и фактическую проверку.

Adapter/model/parser selection фиксируется в design rationale по требуемым capabilities. Persistent dense/tensor integration нельзя заменять заглушкой с тем же interface. Если выбранный backend не обеспечивает guarantee, выбрать подходящий путь/adapter либо явно заявить недовыполненную приёмку; не сокращать scope без решения пользователя.

## 7. Приёмка AAA и эксперименты

Каждый тест оформлять Arrange–Act–Assert; для времени использовать injected fake clock, для side effects — spy/fault injection. Проверить обязательные cases всех reference profiles из раздела 5 и следующие cross-cutting сценарии:

| Arrange | Act | Assert |
|---|---|---|
| Binding A, planner B, prebuilt plan и binder с новым request | Выполнить каждый путь и projector | Mandatory scope не потерян; запрет до I/O либо пустое пересечение |
| Parallel branches и mutable BYOT metadata | Изменить original/request/result после snapshot | Binding/evidence неизменяемы, race отсутствует, scope другого запроса не переиспользован |
| Revocation во время backend I/O или до внешнего reranker | Продолжить execution | Freshness gate блокирует payload/downstream/final delivery, diagnostics не раскрывают запретные IDs |
| Unsupported rescue/custom adapter | Выполнить strict и explicit partial profiles | Нет unscoped вызова, partial не маскируется success complete |
| Required target не ready, dense staging уже записан | Читать до/после общей publication | До swap только старая publication; после swap новая без незаявленного смешения |
| Crash/timeout на каждом lifecycle transition | Перезапустить executor и reconcile durable state | Известный результат либо unknown; CAS защищён, cleanup не удаляет новый concurrent source |
| Publication прошла, ctx отменён; cleanup backend недоступен | Resume и fake-clock recovery | Никакого ложного rollback; tombstone read barrier действует, overdue отражён |
| Graph fact поддержан двумя sources, summary от него зависит | Удалить/отозвать один, затем последний support | Reference accounting корректен; summary не содержит отозванного evidence |
| Native MaxSim 2/1/-1 и rank-only источник | Validate, merge, rerank, threshold, render/export | Raw semantics сохранена; несопоставимая арифметика отвергнута, absent не становится zero score |
| Budget остаётся на один вызов, два concurrent variants | Зарезервировать и dispatch | Лимит не превышен; отказ имеет stop reason, hidden retry отсутствует |
| Required recording failure, retrieval уже выполнен | Экспорт | Общего success нет; retrieval outcome сохранён; второй retrieval не запущен |
| UTF-8 и transformed/grouped snippets нескольких sources | Trim/dedup/render/resolve | Byte spans точны либо explicit unavailable; поддержка всех фрагментов сохранена |
| Real synthetic PDF/table/image и partial OCR output | Parse → chunk → index → retrieve → resolve | Geometry/coverage/revisions корректны, derived description не выдаётся за original |
| Source ревизия исчезла после новой publication | Resolve старую citation | Revision unavailable без подмены новым источником |

Conformance должна покрыть все поставляемые targets и joint profiles, public suite — успешно запускаться из отдельного внешнего module. Persistent integration включает restart, CAS races, tombstone и unknown outcome. Проверить независимое применение с custom struct metadata, без planner/model/observer/recorder там, где соответствующая capability не нужна.

Для RAG-002/003/004 сохранить отдельные experiment artifacts: corpus/qrels, config/seed/adapter identity, actual result IDs, scope/publication refs, budgets, raw usage/timings, measured metrics и ограничения. Scripted contract test и real-adapter experiment обозначить отдельно. Пороги positive recommendation взять из reference profiles; отрицательный gain не отменяет рабочую optional feature и не превращается в выдуманное улучшение. Невыполненный эксперимент не считается отрицательным результатом. При отсутствии credentials/infrastructure перечислить непройденную приёмку и не закрывать issue.

Финальные проверки реализации: `make lint`, `make test` (включая race и examples), новые public conformance checks, persistent adapter/parser integration и все сравнительные эксперименты. Baseline тесты до реализации не подтверждают новые гарантии. Подготовка ТЗ не требует запуска release.

### 7.1 Уточнение live-приёмки: отдельный consumer executor profile

Основание: [ответ автора issue об экспериментальной приёмке](https://github.com/skosovsky/ragy/issues/3#issuecomment-6011559475). Это уточнение критериев RAG-002/RAG-004, а не сокращение семи обязательных карточек.

Для live-сравнения допустим выбранный внешний CLI executor, вызываемый только из consumer example/внешнего runner. В core ragy не добавлять зависимости на CLI, способ авторизации, конкретную модель, experiment framework или обязательный tokenizer executable. Модель возвращает данные соответствующих planner/assessor/extractor/summarizer ports; retrieval, scope enforcement, identity resolution и validation исполняются компонентами ragy. Executor не должен самостоятельно искать ответы в файлах/интернете или обходить recipe. В модель передаются только предназначенные для вызова входы, без qrels/ожидаемых ответов. Неисключённые дополнительные tools/context явно описываются; такой run нельзя называть изолированным сравнением.

Исходные reference profiles остаются без ослабления в deterministic/conformance tests: text2048/512 tokens и5 секунд, graph4096/1024 и5 секунд, исходные call/depth/scope limits. Отдельный live host profile выбирается реализацией: сначала calibration, затем фиксируются config, prompts, модель/executor identities, доступные параметры генерации и лимиты, после этого исполняется полный comparative run. Не изменять лимиты задним числом для отдельных неудачных cases и не объединять такие результаты с исходным run.

В отчёте раздельно показать:

1. Библиотечную reference reservation/enforcement, отказ до dispatch, unknown pricing и exhausted budget, подтверждённые contract tests.
2. Реально обеспечиваемые CLI call caps, deadline/termination и ограничения генерации, включая область их действия. Если полный input/output расход до вызова надёжно не ограничивается, live token budget — advisory, hard token-bound не подтверждён. Это допустимо для данного эксперимента; библиотечный required budget контракт не обходить.
3. Все фактические usage/end-to-end timings, включая startup и весь executor context, ошибки/timeouts/retries. Не вычитать системный/агентский контекст, неизвестную стоимость не считать нулевой. Preparation extraction/summary и query-time расходы показывать отдельно.

Дополнительный live-run именно в исходных token/deadline profiles для завершения issue не требуется. Нужен полный baseline-vs-each-recipe run на фиксированных corpus/qrels/configuration с actual model responses, validated extraction, actual IDs/source refs/ranking/evidence и метриками. Scope/corpus revision/retrieval settings одинаковы, кроме предмета сравнения. Сохранять executor/model/config/prompt identities, поддерживаемый seed либо явное отсутствие, доступные generation параметры, raw observations и ограничения. Для малого sample — raw timings без выдуманной статистической значимости/percentiles. Воспроизводимость — сохранённые входы и процедура, не побитовый повтор модели.

Natural-language graph summaries проверяет внешний consumer по rubric; для небольшого fixture достаточно сохранённой ручной таблицы «утверждение → source refs → supported/unsupported/contradicted» и checklist: ожидаемые facts/relations покрыты либо omissions перечислены; ambiguity/conflicts сохранены; unknown не представлен как факт; при недостатке evidence ответ ограничен либо abstains. Самооценка модели без сверки с источниками недостаточна. Новый grader framework в ragy не создавать.

Отрицательный quality результат допустим; нарушение библиотечного invariant требует исправления и не закрывается negative report. Default остаётся baseline. CLI-run не подтверждает исходный performance profile и не включает recipes автоматически. Issue закрывается только после фактической приёмки всех семи карточек и полного closure report. Release по-прежнему требует отдельной команды.

## 8. Независимый аудит критических ошибок

Отдельный read-only субагент проверил текущую библиотеку и воспроизвёл две ошибки P1. Основной агент повторно прочитал указанные места и запустил воспроизведение: оба результата подтверждены. Их исправление обязательно в рамках этого задания и должно предшествовать заявлению новых гарантий scope/lifecycle. P0 не обнаружены; выборочный аудит не доказывает отсутствие других ошибок.

### 8.1 BUG-001 / P1: округление integer metadata нарушает фильтрацию

Места: `retrieval/codec.go:42–46`, `retrieval/match.go:12–20`, `lexical/bm25.go:334` (`filterScoredDocs`). Аналогичная потеря точности при чтении сохранённой metadata находится в `adapters/pgvector/store.go:345–352`, `attributesFromJSON`. Это ссылки на текущий код, а не требование использовать определённый provider в новой архитектуре.

Причина: `JSONCodec.Encode` сериализует struct в JSON, затем вызывает `json.Unmarshal` в `filter.RawAttributes` (map с `any`). Целочисленные значения превращаются в `float64`, соседние значения выше точного integer диапазона сливаются. Последующая schema normalization не восстанавливает потерянные биты. `MatchDocument` использует этот codec для проверки filters, поэтому проблема затрагивает текущую изоляцию документов независимо от будущего mandatory scope API.

Воспроизведение на default codec:

1. Создать struct metadata `Tenant int64` с JSON field `tenant` и schema `Int("tenant")`.
2. Закодировать `Tenant=9007199254740993`. Фактический результат attributes и обратного decode: `9007199254740992`, ошибка отсутствует.
3. Создать стандартный BM25 index с `SearchFields=["content"]`, добавить документ `ID="secret", Content="secret", Tenant=9007199254740993`.
4. Выполнить поиск `secret`, TopK=10, filter `Eq(tenant, 9007199254740992)`.
5. Фактически возвращается документ tenant `9007199254740993` без ошибки. Ожидание: пустой результат для соседнего tenant.

Исправление: сохранять exact JSON numbers на всех metadata boundaries через `Decoder.UseNumber` либо эквивалентную типизированную процедуру; использовать schema-aware integer normalization без промежуточного float. Проверить аналогичные encode/decode пути adapters и graph metadata, включая целочисленные array/membership values. Дробные, overflowing и non-finite значения должны отклоняться; support `json.Number` уже есть в filter normalization, его необходимо использовать корректно. Заменить повреждающий путь целиком, без legacy codec mode.

AAA regression:

- Arrange: два документа с одинаковым текстом и соседними tenant IDs `9007199254740992`/`9007199254740993`; отдельные round-trip cases около `math.MinInt64` и `math.MaxInt64`.
- Act: codec encode/decode, Eq/In/NotEq retrieval, JSON storage round-trip через persistent adapter и graph metadata normalization.
- Assert: числа сохраняются точно, чужой документ не проходит условие, отсутствует ложное совпадение; fractional/out-of-range input отклоняется до записи. Explicit floating-point fields сохраняют свою объявленную semantics.

Миграция: ранее сохранённое округлённое значение нельзя исправить арифметическим предположением. При затронутой integer metadata требуется reindex/backfill из достоверного source, включая filter/ACL attributes. До восстановления нельзя объявлять такие records безопасно мигрированными.

### 8.2 BUG-002 / P1: неуспешный rebuild уничтожает действующий BM25 индекс

Место: `lexical/bm25.go:96–114`, `BM25Index.Index`; сброс docs/postings/statistics в строках 100–104 происходит до проверки incoming records в 106–111.

Воспроизведение:

1. Создать непустой BM25 index с документом `ID="secret", Content="secret"`; убедиться, что поиск возвращает его.
2. Вызвать `Index` с replacement `[{ID:"bad", Content:""}]`.
3. Получить `ErrEmptyText`; следующий поиск `secret` возвращает пустой результат без ошибки. Если невалидный документ стоит после валидного, остаётся частичный replacement.

Ошибка rebuild не сохраняет прежнее рабочее состояние, хотя новый индекс не удалось построить. Это дефект локальной публикации index state, не запрос распределённой транзакции.

Исправление: построить и полностью проверить отдельные docs/postings/statistics, затем одним защищённым swap опубликовать готовое состояние. Любая ошибка до swap оставляет прежний индекс целиком. Согласовать сериализацию с concurrent Upsert/rebuild, чтобы более поздняя запись не терялась из-за публикации snapshot, построенного до неё. Явный успешный `Index(nil)` по контракту очищает индекс; это отличается от failed replacement.

AAA regression:

- Arrange: действующий corpus и эталонная выдача; replacement с валидным префиксом и затем invalid document, no-indexable-tokens или codec failure.
- Act: выполнить неуспешный rebuild и повторить исходные запросы.
- Assert: прежние docs, postings, counts, document lengths и scores сохранены; ни пустое, ни частично построенное состояние не опубликовано.
- Для success проверить полную замену corpus, для `Index(nil)` — явную очистку. Под `-race` concurrent readers видят целиком старый либо новый snapshot; concurrent Upsert не теряется вне объявленного порядка операций.

Миграция: если failed rebuild уже уничтожил in-memory corpus, требуется успешная повторная индексация из source. Одно обновление бинарника не восстанавливает потерянные документы.

### 8.3 Что проверено при подготовке ТЗ

Субагент выполнил `go test ./retrieval ./lexical ./filter` с отдельным cache — успешно. Отдельная runtime-программа воспроизвела обе ошибки; основной агент повторил запуск. Временная программа не является поставленным regression test: реализация должна добавить устойчивые AAA tests в соответствующие пакеты. Просмотрены также index adapters, graph ingestion, filters, post-processing и orchestration.

Аудит выборочный, без живых внешних хранилищ и полного race/integration прогона. Дефект persistent JSON decode установлен чтением кода; live storage exploitation не заявляется. Новые возможности issue пока не реализованы. Исходники библиотеки при подготовке ТЗ не менялись.

### 8.4 DEFECT-INSPECT-01 / P1: ложный ready при recovery неполного inventory

При реализации воспроизведён дефект в `dense/persistent/storage_unix.go` и
`tensor/persistent/storage_unix.go`: `Inspect` сравнивал identity и payload fingerprint,
но не фактический artifact inventory. После записи трёх artifacts новый экземпляр
adapter подтверждал `ready` для manifest с пропущенным artifact, подменённым artifact ID,
дубликатом либо отсутствующим запрошенным target. Это допускает ложное подтверждение
полноты recovery и последующую publication неполного target.

Требование: до чтения файлов валидировать manifest и наличие named target; до `ready`
сравнивать точный набор artifact references catalog с запрошенным inventory. Порядок
artifacts не меняет набор. Проверка payload checksums не заменяет проверку полноты.
Cancellation перед подтверждением результата возвращает context error. Поддержка
источников остаётся частью доверенного lifecycle manifest; сравнение references не
доказывает подлинность source supports и не заменяет fenced bootstrap verifier.

AAA regressions: durable stage → новый adapter → изменённый manifest отклоняется;
durable stage → удаление одного descriptor из catalog при сохранённых payload files →
новый adapter не подтверждает `ready`; перестановка неизменного набора допускается.
При обнаружении повреждения consumer останавливает publication и восстанавливает
artifacts из достоверного source, не угадывает inventory и не объявляет `complete`.

### 8.5 DEFECT-INSPECT-02 / P1: volatile targets подтверждают чужой inventory

При реализации на фактических lexical и graph targets воспроизведены ложные `ready`
для пропущенного/substituted artifact, отсутствующего named target и дубликатов;
lexical также подтверждал другой payload fingerprint. Проверка только operation ID
или identity недостаточна для recovery полного target.

Требование: хранить owned manifest staging checkpoint; перед `ready` валидировать
manifest/target и сравнивать точные artifact и original-support sets, полную identity
и payload fingerprint. Порядок элементов не является изменением inventory. Staging
всех targets отклоняет supports, отличающиеся от зарегистрированного durable plan,
без записи данных. Копировать nested artifacts/supports, чтобы последующая мутация
caller request не меняла retained checkpoint. Истинность original sources по-прежнему
проверяет host/source admission: совпадение inventory не является IAM или proof of content.

AAA regressions: actual installed volatile target → изменённый request → отказ;
перестановка неизменного набора → ready; изменение supports → отказ; durable dispatch
registration → forged support при неизменных artifact refs/payload → отсутствие записи
для dense, lexical, tensor и graph. Безуспешный recovery не трактовать как completion.


### 8.6 DEFECT-CLEANUP-01 / P1: lexical удаляет неподтверждённый retired inventory

При реализации проверен `lexical/managed/cleanup.go`. До исправления Cleanup сверял
только active publication и ID retained revision. Проверки durable cleanup job,
unknown dispatch checkpoint и original support inventory отсутствовали. На реальном
retained BM25 воспроизведены два нарушения: запрос без зарегистрированного cleanup job
и запрос с подменённым original support оба удаляют revision и возвращают complete.
Это нарушает границу durable recovery и provenance-aware destructive cleanup.

Обязательное исправление: до destructive mutation подтвердить в durable snapshot
существование owner/retired manifests, точный identity и artifact/support inventory
retired target, registered owner/retired/target cleanup item и unknown checkpoint
перед dispatch. InspectCleanup также требует зарегистрированный item и точный inventory,
но не выполняет deletion. Pending item сам по себе не разрешает destructive call.
Сохранить active-publication fencing, idempotent confirmed completion, context errors
и запрет удаления чужих/неизвестных revisions.

Приёмка на работающем lexical target: unregistered и pending-only dispatch отклоняются,
подмена original support отклоняется; исходная revision остаётся inspectable/readable.
Корректный Cleaner dispatch удаляет только retired target; потерянный ответ после
реального удаления восстанавливается одним Inspect после restart без второго deletion.
Другой source, новая revision и host facts сохраняются. В migration guide указать,
что авторы вызывают Begin/Attempt/Reconcile через durable Cleaner, а не удаляют retired
inventory прямым неподтверждённым CleanupRequest. Изменение входит в release-break scope.

### 8.7 DEFECT-PLAN-01 / P2: несогласованная admission planner filters

Внешняя consumer conformance на фактических persistent dense/tensor воспроизвела
неверную классификацию unmapped planner filter: отказ до payload I/O возвращал raw
schema error вместо protected unsupported capability. При проверке общего PrepareRead
обнаружено, что preflight учитывал query filters, но не Plan.Filters; leaves имели
отдельные пересечения с разной классификацией или могли игнорировать planner predicate.

Исправление: общий admission до I/O валидирует query AND plan по schema provider,
затем пересекает с immutable mandatory scope. Empty plan — identity; противоречие —
пустая выборка; unmapped predicate — protected unsupported capability. Удалить
дублирующее предварительное пересечение из persistent leaves; использовать общий
контракт в bounded candidate search. Graph node/plan negotiation сохраняет ту же
классификацию. Не превращать leaf execution failure в skippable partial branch.

AAA приёмка: public external persistent fixtures с actual durable Stage/Publish,
новым adapter и наблюдением physical payload reads; пустой, противоречащий и
unsupported plan; composition preflight не вызывает ни одного backend для unmapped
plan. Actual graph backend отклоняет unsupported plan до metadata projection.
Авторам передавать целый planned request через PrepareRead и удалить собственные
несогласованные preliminary intersections. Изменение входит в общий clear break.

### 8.8 DEFECT-INTEGER-CATALOG-01 / P2: normalization результата catalog не сохраняется

На actual durable dense/tensor targets воспроизведён integer filtering defect после
Stage/Publish и создания нового adapter. Stored JSON и decoded metadata сохраняли
точные int64, но readCatalog вызывал Schema.NormalizeAttributes только для validation
и отбрасывал полученные typed attributes. Matcher затем получал json.Number вместо
int64: Eq/In возвращали пустой результат; query NotEq возвращал исключённое значение.
Mandatory Eq также давал ложную пустую выдачу. В рамках объявленного mandatory profile
Eq/In/And утечка authorization не подтверждена: mandatory NotEq запрещён при binding.

Требование: после строгого decode и проверки schema сохранять owned normalized
attributes каждого catalog descriptor до matching, inspection и inventory verification.
Не использовать промежуточный float; не менять payload/reference/support identity.
Fractional/overflow integer attributes отклоняются до index files writes даже при
невалидном injected host codec. Failed stage не становится published.

AAA приёмка из внешнего consumer module: actual JSON files и durable lifecycle,
новый adapter; соседние 9007199254740992/9007199254740993, MinInt64/MaxInt64; Eq/In/NotEq,
mandatory Eq и его противоречие; фактически материализованные artifact IDs совпадают
с разрешёнными values. Отдельно подтвердить отказ unsupported mandatory NotEq и
отрицательные stage cases с fractional/overflow/excessive exponent/precision input.
Дефект повторяется в изолированной source copy без присваивания normalization result;
исправленная worktree проходит тот же набор. Это P2 correctness defect, а не доказанная
утечка через supported mandatory authorization profile.

Авторам custom persistent adapters после JSON decode применять schema normalization
и использовать её результат в matcher. Если stored numeric JSON точен, его не округлять
и не угадывать identity; уже повреждённые прежним codec данные восстанавливать из
достоверного source согласно BUG-001 migration. Исправление входит в общий clear break.

### 8.9 DEFECT-CODEC-WRITE-01 / P2: invalid host codec output достигает write port

При проверке supplied wire adapters воспроизведено отсутствие schema validation
после custom MetadataCodec.Encode перед write dispatch: fractional/overflow integer
attributes и NaN/Inf передавались в injected Client.Upsert, который возвращал success.
В другом supplied SQL path validation выполнялась после JSON serialization: NaN/Inf
не вызывали DB I/O, но возвращали raw serialization error вместо ErrInvalidArgument.
Это нарушение input contract; результаты получены через injected transport, а не live
внешние services. Metadata codec не получает права обходить declared adapter schema.

Требование: до построения serialized payload и до первого write port call выполнить
Schema.NormalizeAttributes и использовать её owned результат. Invalid/fractional/
overflow/non-finite attributes отклоняются с ErrInvalidArgument; никаких partial writes
или скрытых повторов. Целочисленные значения не проходят через float; floating-point
fields сохраняют явно объявленную semantics. Обновить supplied adapters без codec modes.

AAA regressions: valid typed caller metadata и deliberately invalid custom codec output;
spy Client/DB подтверждает zero writes для всех invalid cases. Positive fixtures
проверяют соседние IDs и int64 bounds через Encode → transport JSON → actual adapter
Decode, а также exact integer membership arrays/query arguments. Read projection не
выдаёт invalid metadata за успешный document. Пройти полный adapter module suite.

Авторам custom codecs/adapters сохранять exact JSON numbers до schema-aware normalization,
использовать полученный owned attributes snapshot и обрабатывать ErrInvalidArgument
до transport dispatch. Если прежний путь уже сохранил повреждённые значения, выполнять
trusted-source reindex; неизвестные значения не восстанавливать arithmetic guesses.

## 9. Миграция: что авторам issue изменить в своём коде

1. Перенести host restrictions из query/planner filters в отдельный mandatory binding. Предоставить freshness/revocation policy port, перевести все custom branches/projectors/hydration/cache paths на единый контракт и пройти public conformance.
2. Обновить custom backends, processors и adapters под новые context/binding/capability contracts. Удалить обходы через mutable request metadata и `context.Context`; не использовать raw storage lookup как scoped hydration.
3. Перейти с ручного upsert/delete на source lifecycle operations с namespace/revision, fingerprints, expected publication и idempotency key. Предоставить durable manifest/CAS implementation и host scheduling для explicit recovery/cleanup.
4. Выполнить bootstrap из проверенного complete inventory либо reindex в managed namespace. Не удалять неизвестные artifacts; delta отсутствие не трактовать как tombstone. Обработать conflict, unknown, snapshot unavailable, partial и cleanup overdue отдельно от success.
5. Привести собственные score consumers к semantics-aware contract. Удалить предположение, что native score всегда [0,1]; normalized score получать только по выбранной policy. Обновить thresholds, fusion, exports и tests.
6. Для tensor указать model/config/space identity, shape и scoring capability; выбрать candidate budget. Для recipes явно задать planner/assessor, budget/deadline и обработку insufficient/partial. Обычный baseline не требует model adapter.
7. Для graph передавать собственную schema, namespace/identity/conflict policies и community membership. Хранить source supports, обновлять derived summaries при mutation/revocation, не объединять entities по одному имени.
8. Потреблять immutable evidence вместо реконструкции по logs или текущему индексу. Настроить export allowlist и disabled/best-effort/required recording. Labels, graders и experiment storage остаются на стороне consumer.
9. Перевести source projectors/renderers на revision-bound locators и UTF-8 byte offsets. Различать source representations, original/derived content, partial coverage; group/dedup/truncation callbacks возвращают mapping либо explicit precision unavailable.
10. Для старых документов без geometry выполнить reparse/backfill; до этого допустимо только честное document-level evidence. Source resolver получает host scope и retention policy, не заменяет старые citations latest revision.
11. Удалить заменённые legacy wrappers/types и обновить compile-time consumers, fixtures и migrations. Соответствие API после clear break подтверждается compilation и conformance, а не compatibility aliases.
12. Проверить integer metadata, записанную прежним JSON codec: при повреждении переиндексировать из точного source, а не угадывать исходные IDs. При ранее неуспешном BM25 rebuild восстановить corpus успешным rebuild; добавить обе ошибки в consumer regression cases.

## 10. Этапы, release policy и закрытие issue

Порядок поставки: устранение подтверждённых критических дефектов и базовые contracts → scope/evidence/public conformance → lifecycle всех targets → tensor/graph → bounded recipes → PDF/layout/table/image path → cross-capability checks, experiments и migration guide. Этапы могут выпускаться раздельно, но все входят в это задание.

Definition of Done:

- Все семь карточек реализованы в конечном объёме разделов 1 и 5. Нет исключённых recipes/targets/modalities из обязательной таблицы.
- Подтверждённые критические дефекты из раздела 8 устранены с regression tests.
- Выполнены все functional, fault-injection, race, public conformance, persistent/parser integration проверки и сравнительные эксперименты; ссылки на actual results сохранены.
- Core независим, BYOT сохранён, optional integrations не обязательны; нет дублирования существующих primitives и legacy compatibility слоя.
- Схемы, API docs, examples, capability matrix и инструкция авторам соответствуют фактической реализации. Guarantee заявляется только для проверенного profile.

Release policy: `make release-patch` для несущественных изменений; `make release-break` для существенных изменений. Данный clear break выпускается через `make release-break`. Числовые обозначения software releases и обязательные зависимости на другие библиотеки в ТЗ не задаются.

**После реализации и проверенной приёмки всех семи карточек и исправления критических дефектов GitHub issue #3 закрывается.** Дочерние issues допускаются для организации работы, но parent открыт до их завершения. Одной реализации прежнего сокращённого среза, отметки «отложено» или переноса остатка недостаточно. Сокращение scope требует нового явного решения пользователя.

Closure report содержит ссылки на изменения, результаты AAA/integration/conformance и experiments, заявленные consistency/capability limits, migration guide с действиями авторов, фактическую release-команду и статус её исполнения. Отсутствие production quality gain у optional recipe описывается честно; отсутствие выполнения теста/эксперимента не считать приёмкой. Подготовка этого ТЗ не меняет issue и не запускает release.

~~~~~~~~~~~~
