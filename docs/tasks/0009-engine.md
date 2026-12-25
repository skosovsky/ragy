---
id: 0009
title: "Enterprise RAG Engine (Архитектурный рефакторинг)"
status: done
priority: low
created: 2026-12-26
---

## Зачем

Enterprise RAG Engine (Архитектурный рефакторинг). Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/77f5a51ceb598d666d50b7622a31cef01d64427f). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/docs/task9.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# Техническое задание: Enterprise RAG Engine (Архитектурный рефакторинг)

## 1. Концепция и цели

**Суть:** Библиотека должна эволюционировать из простой обертки над векторной базой в полноценный, декларативный движок оркестрации поиска (Retrieval Planner) со строгой проверкой типов на этапе компиляции.

**Цели:**

1. Уничтожить использование `map[string]any` и магических строковых ключей в метаданных.
2. Инкапсулировать логику маршрутизации, fallback-цепочек и гибридного поиска внутри библиотеки.
3. Предоставить стабильные семантики слияния и дедупликации результатов (Identity & Merge Semantics).

---

## 2. Архитектурные спецификации

### Фаза 1. Строгая типизация метаданных (Generics-based Documents)

Отказ от бессхемных словарей (schema-less bags) на границах загрузки и индексации. Библиотека больше не принимает и не отдает `map[string]any`.

* **Требования к API:**
* Ввести параметризацию типов (Generics) для всех базовых сущностей: `Document[TMeta any]`, `Chunk[TMeta any]`.
* Обновить контракты сплиттеров (Chunkers) и индексаторов:
```go
type Splitter[TMeta any] interface {
    Split(ctx context.Context, doc Document[TMeta]) ([]Chunk[TMeta], error)
}

```


* Адаптеры к базам данных обязаны предоставлять `MetadataCodec[TMeta]`, который отвечает за сериализацию/десериализацию доменной структуры хост-приложения в формат хранения, не пропуская `map` в публичный API.



### Фаза 2. Инкапсуляция семантики результатов (Identity & Merge)

Хост-приложение не должно заниматься ручным объединением срезов (`slices`) и дедупликацией по косвенным признакам вроде URI.

* **Требования к API:**
* Ввести обязательное понятие `Identity` для документа: `DocumentID` и `MergeKey`.
* Ретриверы должны возвращать не сырой массив `[]Document[TMeta]`, а специальную коллекцию `ResultSet[TMeta]`.
* `ResultSet` должен из коробки поддерживать семантику слияния:
```go
type ResultSet[TMeta any] interface {
    Documents() []Document[TMeta]
    Merge(other ResultSet[TMeta]) (ResultSet[TMeta], error) // Highest score per MergeKey; tie → first seen
    Dedup() (ResultSet[TMeta], error)
}

```





### Фаза 3. Первоклассный лексический поиск (First-Class Lexical Retrieval)

Устранить необходимость писать самописные фильтры на регулярных выражениях на стороне приложения.

* **Требования к API:**
* Добавить в библиотеку встроенный абстрактный `LexicalRetriever`.
* Предоставить контракты для токенизации, поддержки синонимов (Synonym Map) и базового скоринга (BM25 или аналог).
* Хост-приложение должно лишь передать конфигурацию словарей и указать, по каким полям `TMeta` искать, а библиотека берет на себя вычисление релевантности.



# Historical Note

This task describes the pre-task11 ResultSet-only pipeline shape. The current
retrieval orchestration contract is execution-envelope-first:
`NewExecutionPipelineBuilder` / `NewRequestExecutionPipelineBuilder`,
`ExecutionNode`, `RetrievalResult`, and route-switch nodes.

### Фаза 4. Декларативный пайплайн маршрутизации (Retrieval Planner)

Уничтожить ручные `switch`-роутеры на стороне хоста. Библиотека предоставляет абстрактный конвейер поиска, где приложение лишь задает начальную топологию.

* **Требования к API:**
* Ввести типизированный запрос `Query[TIntent any]`, где `TIntent` — доменный контекст приложения (surface, scopes, rbac gates).
* Разработать typed retrieval pipeline (current equivalent: `ExecutionPipeline[TIntent, TMeta, TExecMeta]`, собираемый через `NewExecutionPipelineBuilder`).
* Пайплайн должен поддерживать композитные узлы (Nodes):
* `Fallback(primary, secondary)` — secondary только при успехе primary (`err == nil`) и пустом `ResultSet`.
* `Rescue(primary, secondary)` — secondary при ошибке primary и пустом `ResultSet`; rescue с непустым secondary возвращает `nil` error; пустой secondary success **пропагирует primary error**.
* `Aggregate(nodes ...Node)` — параллельный запуск; по умолчанию `ReciprocalRankFusion` (`k=60`). При ошибке merger — degraded fallback через последовательный `ResultSet.Merge` (score-by-MergeKey), не RRF.
* `Conditional(predicate func(Query[TIntent]) bool, node Node)` — предикат читает `Query` (включая `Intent`); бэкенды `Intent` не получают напрямую.


* Вызов поиска со стороны хост-приложения сужается до одной строки: `pipeline.Execute(ctx, query)`.



---

## 3. Критерии приемки (Definition of Done)

1. **Type Safety:** Бизнес-атрибуты документов передаются только через типизированный `TMeta`. Допустимые исключения: `filter.RawAttributes` на storage boundary, Elasticsearch HTTP wire/query DSL (`map[string]any` в адаптере ES), fake ES test fixtures. `map[string]any` для доменной meta в тестах и публичном API не используется.
2. **Отсутствие Shadow Search:** Инструменты хост-приложения для поиска по ключевым словам легко заменяются на `LexicalRetriever` из библиотеки без потери функциональности (с поддержкой синонимов).
3. **Декларативность:** Маршрутизация (Catalog -> Vector -> Fallback) описывается один раз при инициализации пайплайна. На этапе исполнения хост-приложение не принимает решений о том, какой внутренний механизм поиска дергать.
4. **Clear Break:** Все старые интерфейсы, возвращающие голые срезы данных (`[]Document`) или принимающие нетипизированные запросы, полностью удалены. Обратная совместимость не поддерживается.

### 3.1 Traceability matrix

| DoD criterion                            | Evidence (tests / files)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Type Safety — no map TMeta in public API | `retrieval/codec_test.go` map reject + `TestJSONCodecDecodeWrapsUnmarshalError`; `graph/graph_test.go` (`TestNormalizeMetaRejectsMapStringAny`, `TestNodeValidateRejectsMapStringAny`, `TestEdgeValidateRejectsMapStringAny`, `TestNormalizeSnapshotRejectsMapStringAny`, `TestNormalizeMetaDecodeWrapsUnmarshalError`); grep `map[string]any` only ES wire + `filter.RawAttributes`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Shadow Search replaceable                | `TestShadowSearchContentParityBM25AndES`, `TestShadowSearchSynonymParityBM25AndES`, `TestShadowSearchSynonymMultiDocRankParityBM25AndES`, `TestShadowSearchFilterParityBM25AndES` (filter DSL assert), `TestShadowSearchMetaOnlyParityBM25AndES`, `TestShadowSearchMultiDocRankParityBM25AndES`, `TestShadowSearchMultiFieldRankParityBM25AndES`, `TestRetrieveProjectsCanonicalDocumentShape` (filter DSL assert) in `adapters/elasticsearch/elasticsearch_test.go`; `examples/planner/vector_bm25_aggregate/topology_test.go` (`TestVectorBM25Aggregate_FusesBothBranches`, `TestVectorBM25Aggregate_EmptyVectorStillReturnsLexical`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Declarative routing                      | `examples/planner/partial_failure_aggregate/topology_test.go` (`TestPartialFailureAggregate_ReturnsPartialWithSiblingHit`), `examples/planner/vector_bm25_aggregate/topology_test.go`, `examples/planner/rescue_fallback_aggregate/topology_test.go`, `examples/planner/catalog_vector_fallback/topology_test.go` (`TestCatalogVectorFallback_VectorBranchReturnsVectorHit`), `examples/resilience/rescue_search/main_test.go`, `internal/contracttest/pipeline_test.go`, `RunPipelineNodeSemanticsSuite` (fallback skip-secondary, rescue-propagates-primary-empty-secondary, …), `TestFallbackNodeSkipsSecondaryWhenPrimaryHasResults`, `TestPipelineBuilderSecondWithResolverOverwritesFirst`, `TestRescueNodePropagatesPrimaryErrorWhenSecondaryEmpty`, `TestRescueNestedFallbackRespectsIntentGate`, `TestMapOrderedDeliversAllResultsOnContextCancel`, `TestAggregateNodeFailsOnContextCancelWithHighConcurrency`, `TestPipelineBuildRejectsNilAggregateChild`, `TestAggregateNodeReturnsErrorOnNilChild`, `TestConditionalNodeReturnsErrorOnNilChild`, `TestPipelineBuildRejectsNilRetrieverBackend`, `TestAggregateNodeReturnsEmptyWhenNoChildren` (+ nil Fallback/Rescue/Conditional), builder shorthand ×8, WithResolver ×6 |
| Clear Break                              | grep 0 legacy symbols (`NewRetrieverBuilder`, `RouterRetriever`, `WrapRetriever`, `RetrievalPipeline`); no bare `[]Document` retriever returns                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| HTTP retry contract                      | `errors_http_test.go` 503; transport failure ×6 HTTP clients; `errors.Is(err, raw)` in pgvector/qdrant/elasticsearch/neo4j wrap tests; `TestRetrieveWrapsRawSearchError` (elasticsearch subtests `upstream`, `transport`); `TestRetrievePartialProjectionConformance` / `TestDecodeStoredMetaWrapsCorruptJSON` (pgvector corrupt JSON → `ErrProtocol`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Options validation matrix                | `RunRetrieveOptionsInvalidSuite` (5 subtests incl. zero topk+fetch limit); `RunGraphRetrieveOptionsInvalidSuite` neo4j (5 subtests); `RunPipelineRetrieveOptionsInvalidSuite` (5 subtests); `TestRetrieveOptionsValidateRejectsZeroTopKAndFetchLimit`; `TestRetrieveOptionsValidateMinSimilarityOutOfRange` (TopK:1); current execution node invalid-options tests                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| CI / examples                            | Makefile `test-examples` (build 4/4 planner + resilience + `go test -race ./...` in `examples/planner` **and** `examples/resilience`; `TestRescueSearch_EmptySecondaryPropagatesPrimaryError` in gate); `.github/workflows/ci.yml` job `examples` runs `make test-examples`; resilience: build `retry_embedder` + test `rescue_search`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Identity / Merge semantics               | `retrieval/resultset_test.go`; tie-break table in `.cursor/docs/INTEGRATION.md`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |

~~~~~~~~~~~~
