---
id: 0004
title: "Глобальный рефакторинг `ragy` (Стратегия \"Clear Break\")"
status: superseded
priority: low
created: 2026-12-26
---

## Зачем

Глобальный рефакторинг `ragy` (Стратегия "Clear Break"). Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

В [`ec8ce7c`](https://github.com/skosovsky/ragy/commit/ec8ce7c94aaa5fee5661f31fb8df4e2b64399566) разделены роли хранилищ и переработаны фильтры. Контракты поиска изменились в [`e91ea88`](https://github.com/skosovsky/ragy/commit/e91ea888256c65bbbd76c763a9b122b9c56b88e2) и [`d541ca7`](https://github.com/skosovsky/ragy/commit/d541ca710bdc7cb876467b6ae181af11ee11873c). Часть исходных критериев относится к удалённым API, включая семантический кеш.

Источник `.cursor/docs/task4.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
> **Superseded by Tasks 9-11:** router/multi-query retriever drafts → `ExecutionPipeline`, `AggregateNode`, `BackendNode`, and route-switch nodes. See [README.md](../../README.md), [task9.md](task9.md), and [task11.md](task11.md).

> **Historical reference only.** Content below describes pre-Task-9 `SearchRequest`/`VectorStore` decomposition plans.

# 📄 ТЗ: Глобальный рефакторинг `ragy` (Стратегия "Clear Break")

**Цель:** очистить `ragy` от скрытого легаси, ложных универсальных интерфейсов, God-реализаций и публичных компромиссов. Библиотека должна стать строгой, предсказуемой и легковесной. Никакой обратной совместимости.

---

## 0. Валидация исходного `task4`

### Подтверждено
- `Reranker` и `RRF` смешаны неправильно: `RRFReranker` в `rerankers/rrf.go` игнорирует `ctx` и `query`, а реальная логика живет в `MergeRankedLists`.
- `HierarchyRetriever` концептуально не относится к similarity search и сейчас протащен рядом с `VectorStore`.
- `EntityExtractor` действительно является публичным legacy-артефактом в `interfaces.go`.
- `RecursiveSplitter` и `SemanticSplitter` перегружены внутренней логикой и прячут сложность за `//nolint:gocognit`.
- `pgvector` действительно раздут опциями схемы и совмещает несколько ролей.
- В `README.md` и коде остались прямые маркеры страха миграции: `Migration (clean break)`, `legacy`, `use ... instead`, `future release`, `roadmap`.

### Требует коррекции формулировки
- Проблема `SemanticSplitter` не в том, что сеть вызывается "внутри цикла". Сейчас `Embed` вызывается один раз на весь список предложений. Реальная проблема в другом: I/O, математика и сборка чанков смешаны в одном методе `Split`.
- Проблема с `ctx` тоже была описана слишком широко. Многие генераторы уже проверяют `ctx.Err()`. Реальные нарушения точечные: игнорирование `ctx` в `RRF`, отсутствие единых гарантий для ordered-parallel middleware и слабый контракт на отмену в обертках.
- Поле `upsertUnnestSQL` в `pgvector.Store` само по себе не является главным злом. Это симптом. Настоящая проблема в том, что адаптер вообще имеет mutable-config shape и сам собирает SQL под десятки режимов.

### Что было недооценено в исходном `task4`
- Главный источник грязи находится в публичных контрактах `SearchRequest`, `VectorStore`, `Retriever` и `Document.Metadata`.
- `GraphRetriever` и `SelfQueryRetriever` маскируют специализированные сценарии под единый `Retriever`.
- `GraphExtractor` и `ContextualSplitter` дублируют почти один и тот же runtime оркестрации.
- `Qdrant` и `Neo4j` протаскивают dual-ID модель: business ID снаружи, hash/internal ID внутри.
- `filter.Expr` компилируется в 4 разных монолитных переводчика (`pgvector`, `qdrant`, `elasticsearch`, `neo4j`) с разными ограничениями и `nolint`-оправданиями.
- В ядре зашит legacy-контракт "embedding в `Document.Metadata`", который заражает кэш, адаптеры и тестовые double-реализации.

---

## 1. Ядро и публичные контракты

Главная проблема `ragy` не в отдельных длинных методах. Главная проблема в том, что само публичное API уже собрано из компромиссов.

### 1.1. Разрезать `SearchRequest` по capability-типам
- **Проблема:** `document.go` держит `SearchRequest` как union-мешок: `Query`, `Media`, `DenseVector`, `TensorVector`, `SparseVector`, `Filter`, `ParsedQuery`, `GraphSeedEntityIDs`.
- **Почему это грязь:** такой контракт гарантированно рождает реализации, которые принимают больше, чем умеют. Это уже видно в:
  - `adapters/qdrant/store.go`: использует только `DenseVector`, не поддерживает `TensorVector`.
  - `retrievers/graph.go`: игнорирует обычный retrieval-контракт и живет только через `GraphSeedEntityIDs`.
  - `retrievers/selfquery.go`: превращает `SearchRequest` в транспорт для `ParsedQuery`.
- **Решение:**
  - Удалить текущий универсальный `SearchRequest`.
  - Ввести отдельные типы: `DenseSearchRequest`, `TensorSearchRequest`, `LexicalSearchRequest`, `GraphTraversalRequest`, `SelfQueryPlan`.
  - Разбить интерфейсы по capability: `DenseSearcher`, `TensorSearcher`, `DocumentRetriever`, `GraphTraversal`, `QueryPlanner`.
- **DoD:** в публичном API больше нет структуры, которая одновременно содержит dense, tensor, sparse, graph и self-query поля.

### 1.2. Разделить `Reranker` и `RankedListsMerger`
- **Проблема:** `RRFReranker` в `rerankers/rrf.go` притворяется `ragy.Reranker`, хотя метод `Rerank` просто режет список по `topK`.
- **Почему это грязь:** интерфейс заставили обслуживать два разных use case: semantic rerank по `(query, doc)` и merge уже ранжированных списков. Это ложная унификация.
- **Дополнительная грязь:** `RRF` падает назад на `Document.Content`, если `Document.ID` пустой. Это legacy-режим дедупликации, замаскированный под "удобство".
- **Решение:**
  - Оставить `Reranker` только для query-aware моделей.
  - Создать отдельный контракт `RankedListsMerger`.
  - Удалить `Rerank` из RRF полностью.
  - Сделать `Document.ID` обязательным для всех merge-алгоритмов.
- **DoD:** `RRF` больше не реализует `ragy.Reranker`; документы без `ID` не проходят через merger.

### 1.3. Вынести lookup по ID в отдельный `DocumentStore`
- **Проблема:** `HierarchyRetriever.FetchParents` живет как пристройка к retrieval API.
- **Почему это грязь:** similarity search и lookup по бизнес-ID это разные оси системы. Их нельзя держать под одной вывеской.
- **Решение:**
  - Удалить `HierarchyRetriever`.
  - Ввести отдельный storage-контракт, например `DocumentStore` с `FindByIDs(ctx, ids []string) ([]Document, error)`.
  - Parent-child стратегии должны зависеть от `DocumentStore`, а не от `VectorStore`.
- **DoD:** `VectorStore` больше не знает про родителей, детей и lookup по ID.

### 1.4. Уничтожить `EntityExtractor`
- **Проблема:** `interfaces.go` публично экспортирует `EntityExtractor`, а комментарий сам признает его `legacy callback`.
- **Почему это грязь:** если API сам маркирует себя как legacy, значит он уже не должен существовать.
- **Решение:**
  - Полностью удалить `EntityExtractor` из публичного API.
  - Для graph ingestion оставить только `ChunkGraphProvider`.
- **DoD:** `grep -R "legacy" .` по production-коду не находит `EntityExtractor`.

### 1.5. Убрать embedding из `Document.Metadata`
- **Проблема:** `EmbeddingMetadataKey` и комментарии в `doc.go`, `document.go`, `cache/vector.go`, `adapters/pgvector/store.go` закрепляют контракт "dense embedding хранится в `Metadata`".
- **Почему это грязь:** в typed API embedding засунут в `map[string]any`. Это хрупко, непрозрачно и ломает границы модели документа. Документ и payload для индексации не должны быть одним и тем же объектом.
- **Решение:**
  - Удалить `EmbeddingMetadataKey` из ядра.
  - Ввести отдельный тип для записи в индекс, например `VectorRecord` или `UpsertRecord` с typed-полем `DenseVector`.
  - `Document.Metadata` оставить только для пользовательских метаданных.
- **DoD:** production-код больше не читает embedding из `Document.Metadata`.

### 1.6. Уничтожить двусмысленный контракт `Score` / `Confidence`
- **Проблема:** публичная модель `Document` одновременно тащит `Score` и `Confidence`, но смысл полей плавает между адаптерами. Это уже ломает кэш:
  - `cache/cache.go` и `cache/vector.go` сравнивают threshold с `Document.Score`, при этом сами комментарии признают, что scale store-specific.
  - `pgvector` пишет в `Score` одну метрику, `qdrant` другую, `cohere` дублирует score в confidence, `crossencoder` вообще выставляет только `Score`.
- **Почему это грязь:** публичный контракт не определяет одну каноническую шкалу. Значит любой код поверх него будет либо гадать, либо привязываться к конкретному адаптеру.
- **Решение:**
  - Выбрать один публичный семантический результат: либо нормализованный `Confidence`, либо typed `Relevance`.
  - Raw provider score убрать из публичной доменной модели или спрятать в adapter-specific diagnostics.
  - `SemanticCache` не должен принимать threshold в шкале "как получится". Ему нужен собственный нормализованный similarity contract.
- **DoD:** threshold-based логика не зависит от adapter-specific `Score`.

### 1.7. Заменить stringly-typed chunk metadata на явный контракт
- **Проблема:** splitters пишут в `Metadata` магические ключи `ParentID` и `ChunkIndex`, а иерархический retrieval читает другой ключ `ragy.ParentDocumentIDKey == "_parent_doc_id"`.
- **Почему это грязь:** система раскололась на две несовместимые схемы метаданных. Splitter pipeline генерирует одну модель чанков, storage/hierarchy слой ожидает другую.
- **Решение:**
  - Убрать magic-string ключи `ParentID` и `ChunkIndex`.
  - Ввести явный typed chunk metadata contract или отдельную `Chunk` модель.
  - Для parent-child retrieval использовать один canonical key/field, а не параллельные словари.
- **DoD:** production-код не содержит разрозненных строковых ключей `ParentID` / `ChunkIndex`; parent linkage выражен одним типизированным контрактом.

### 1.8. Убрать `SearchRequest` из `GraphStore`
- **Проблема:** `GraphStore.SearchGraph(ctx, entities, depth, req SearchRequest)` тащит в graph layer весь retrieval request bag.
- **Почему это грязь:** graph traversal зависит от чужой, перегруженной DTO-модели. Реализации используют оттуда максимум `Filter`, а остальное игнорируют. Это второй уровень фасада над старым универсальным контрактом.
- **Решение:**
  - Удалить `SearchRequest` из сигнатуры `SearchGraph`.
  - Ввести отдельный `GraphSearchOptions` с минимально необходимыми полями, например `Filter` и `Limit`, если они вообще нужны.
  - Неиспользуемые capability (`DenseVector`, `TensorVector`, `ParsedQuery`, `Media`) не должны пересекать границу graph layer.
- **DoD:** graph interfaces не принимают retrieval-wide request bags.

### 1.9. Удалить мертвый multimodal-capability из retrieval model
- **Проблема:** публичная модель `SearchRequest` содержит `Media []Media`, а ядро экспортирует `MultimodalEmbedder`, но production retrieval pipeline почти не использует этот capability. В кодовой базе `Media` живет в модели и Gemini adapter, но не встроен в общий retrieval flow.
- **Почему это грязь:** capability объявлен на уровне ядра, но не интегрирован в реальный pipeline. Это публичное обещание без архитектурной опоры.
- **Решение:**
  - Либо удалить `Media` из общего retrieval request до появления полноценного multimodal retrieval pipeline.
  - Либо ввести отдельный `MultimodalRetriever` и отдельный request type, а не держать `Media` мертвым полем в общем DTO.
- **DoD:** в публичном ядре нет полей и интерфейсов, которые не участвуют в реальном end-to-end pipeline.

### 1.10. Убрать text-only hooks из расширенного retrieval API
- **Проблема:** после разрастания `SearchRequest` часть extension-point’ов осталась в старом text-only мире:
  - `RouterFunc func(ctx, query string) (string, error)`
  - `QueryTransformer.Transform(ctx, query string) ([]string, error)`
- **Почему это грязь:** API уже поддерживает filters, vectors, media и graph-specific данные, но роутинг и query-expansion по-прежнему видят только строку. Это fossilized interface из эпохи "в запросе есть только текст".
- **Решение:**
  - Удалить text-only hooks из общего ядра.
  - Ввести typed routing/transform contracts поверх capability-specific request types.
  - Если компонент действительно text-only, это должно быть видно из отдельного, а не универсального интерфейса.
- **DoD:** маршрутизация и query-transformation не используют урезанные string-only интерфейсы поверх расширенного request contract.

### 1.11. Переписать публичные docs, которые продолжают обучать legacy-контрактам
- **Проблема:** плохая архитектура закреплена не только в коде, но и в публичных документах:
  - `README.md` рекламирует "strict contracts" и "streaming", хотя production surface уже полон псевдо-streaming и capability drift.
  - `README.md` в Quick Start учит писать embedding в `chunks[i].Metadata[testutil.EmbeddingKey]`.
  - `doc.go` прямо фиксирует adapter contract "documents must have Metadata[EmbeddingMetadataKey]".
  - `document.go` и `splitters/splitter.go` продолжают продвигать stringly-typed vocabulary вроде `ParentID`.
- **Почему это грязь:** это уже не внутренний компромисс, а официально документированная модель. Пока docs учат старому контракту, любой рефакторинг будет немедленно заражаться обратно через примеры и package docs.
- **Решение:**
  - Полностью переписать `README.md`, `doc.go`, `document.go` comments и splitter docs под новый capability-specific API.
  - Удалить из примеров embedding-in-metadata, `ParentID`, старый `SearchRequest` и любые обещания "streaming", которые не подтверждены реальными incremental implementations.
  - Quick Start должен показывать только новый canonical flow, а не тестовый compatibility path.
- **DoD:** в публичных docs и package comments нет инструкций хранить embedding в `Metadata`, использовать `ParentID` или полагаться на псевдо-streaming.

### 1.12. Перестать называть `filter.Expr` type-safe DSL
- **Проблема:** `filter/filter.go` и `doc.go` рекламируют filter AST как "type-safe", но публичный DSL построен на `Field string`, `Value any`, `Values []any`.
- **Почему это грязь:** это не type-safe API, а stringly-typed mini-language. Валидация поля и типа значения не существует на уровне контракта, поэтому все backend'ы вынуждены позже санитизировать строки, дропать выражения или падать каждый по-своему. Ложное обещание "type-safe" маскирует корневую причину divergence в фильтрах.
- **Решение:**
  - Убрать claim про type-safe filters из docs, если API остается string/any.
  - В Clear Break варианте заменить текущий AST на typed field descriptors или schema-bound predicate builders.
  - Поле фильтра должно быть не произвольной строкой, а известным контрактом; значение должно быть валидировано до backend rendering.
- **DoD:** публичный filter API либо действительно типизирован, либо больше не притворяется type-safe при raw `string` / `any`.

### 1.13. Дать `SemanticCache` явный scope вместо глобального query-key
- **Проблема:** `cache.SemanticCache` экспортирует только:
  - `Get(ctx, query, threshold)`
  - `Set(ctx, query, response)`
  При этом `cache.VectorCache` делает `docID = sha256(query)`, а `README.md` прямо рекламирует хранение cache и knowledge-base в одном store.
- **Почему это грязь:** публичный cache contract не знает ничего про tenant, model, embedder version, prompt policy, locale, safety profile или любой другой scope. В результате exact-key overwrite и semantic hits происходят в глобальном пространстве "строка запроса", что неизбежно ведет к cross-tenant / cross-model contamination.
- **Решение:**
  - Удалить `SemanticCache` в текущем виде.
  - Ввести typed `CacheKey` / `CacheScope` с обязательными измерениями изоляции.
  - Exact identity cache-entry не должна строиться только из `query`; scope обязан быть частью ключа и retrieval filter.
- **DoD:** semantic cache не хранит и не ищет ответы в глобальном пространстве одного `query string` без явного scope.

### 1.14. Прекратить притворяться, что у `Retriever` есть единые preconditions
- **Проблема:** один и тот же интерфейс `Retriever.Retrieve(ctx, req SearchRequest)` имеет несовместимые входные инварианты:
  - `BaseVectorRetriever` и `ColBERTRetriever` требуют непустой `req.Query` и возвращают `ErrEmptyQuery`;
  - `HyDERetriever` не валидирует пустой query вообще и передает его в `HypothesisGenerator`;
  - `GraphRetriever` игнорирует текстовый query и требует `GraphSeedEntityIDs`;
  - `elasticsearch.Retriever` на пустой query возвращает пустой список, а не ошибку.
- **Почему это грязь:** общий интерфейс обещает взаимозаменяемость, которой нет. Caller не может знать заранее, является ли пустой запрос ошибкой, пустым результатом или допустимым graph-mode сценарием. Это behavioral split, замаскированный под единый API.
- **Решение:**
  - Удалить единый `Retriever` для всех режимов.
  - Для каждого capability-specific интерфейса зафиксировать строгие preconditions и error semantics.
  - Пустой/неполный request должен валидироваться детерминированно до входа в конкретную стратегию.
- **DoD:** внутри одной retrieval-family нет расхождения между "ошибка", "пустой результат" и "допустимый другой режим" для одного и того же shape входа.

### 1.15. Перестать притворяться, что `VectorStore.Upsert([]Document)` имеет единый смысл
- **Проблема:** публичный контракт `interfaces.go` обещает простой `Upsert(ctx, docs []Document) error`, но реализации вкладывают в него разный смысл:
  - `adapters/pgvector/store.go` и `adapters/qdrant/store.go` требуют embedding внутри `Document.Metadata` и падают на `missing embedding`;
  - `testutil.InMemoryVectorStore` принимает любой `Document`, даже без embedding, и просто складывает его в map;
  - комментарий интерфейса говорит только про micro-batching, но не фиксирует минимально валидный shape write-record.
- **Почему это грязь:** это не единый write-contract, а несколько разных режимов записи под одной сигнатурой. Caller не знает, является ли `Document` без vector недопустимым, inert payload'ом или валидной записью. Это прямое следствие того, что index record замаскирован под доменный `Document`.
- **Решение:**
  - Удалить `Upsert([]Document)` из vector-index contract.
  - Ввести отдельный typed `UpsertRecord` / `IndexedChunk` с обязательными vector fields для индексируемых backends.
  - Хранение raw documents и запись в vector index развести по разным контрактам.
- **DoD:** write-path в vector storage принимает тип, который явно содержит все обязательные index fields; `Document` больше не используется как двусмысленный transport для записи.

### 1.16. Конструкторы должны fail-fast, а не создавать zombie-объекты
- **Проблема:** значительная часть `New...()` конструкторов вообще не валидирует обязательные зависимости:
  - `NewBaseVectorRetriever(embedder, store)`
  - `NewHyDERetriever(gen, embedder, store)`
  - `NewGraphRetriever(graph, ...)`
  - `NewSelfQueryRetriever(inner)`
  - `NewRouterRetriever(router, targets)`
  - `NewEnsembleRetriever(retrievers, ...)`
  - `cache.NewVectorCache(store, embedder)`
  Эти объекты создаются даже в заведомо невалидном состоянии и либо падают позже по nil dereference, либо начинают вести себя как inert no-op (`EnsembleRetriever` с пустым списком возвращает `nil, nil`).
- **Почему это грязь:** конструктор должен устанавливать инварианты типа. Когда `New...()` создает полуживой объект, runtime error переносится далеко от причины, а часть invalid config маскируется под "успешный" пустой результат.
- **Решение:**
  - Все публичные конструкторы, у которых есть обязательные зависимости, должны валидировать их сразу.
  - Либо возвращать `(T, error)`, либо panic только для truly programmer-error internal constructors.
  - Пустые/неполные dependency sets не должны порождать рабочий объект с отложенным взрывом.
- **DoD:** публичные конструкторы не создают объекты с отсутствующими обязательными зависимостями и не кодируют invalid config как будущую nil-panic/no-op семантику.

### 1.17. Перестать считать source `Document.ID` опциональным для splitter pipeline
- **Проблема:** несколько splitters генерируют chunk IDs по схеме `doc.ID + "_" + i`, но при пустом `doc.ID` тихо падают назад на просто `itoa(i)`:
  - `splitters/markdown.go`
  - `splitters/recursive.go`
  - `splitters/semantic.go`
- **Почему это грязь:** это создает междокументные коллизии chunk IDs и одновременно теряет provenance чанка. Два разных source document без ID порождают одинаковые `"0"`, `"1"`, `"2"`. При этом сама система уже завязана на stable IDs для merge, parent linkage и graph enrichment.
- **Решение:**
  - Либо сделать `Document.ID` обязательным до входа в splitters.
  - Либо ввести явный `SourceRef` и deterministic/generated chunk key, который не зависит от "пусто или нет".
  - Splitter не должен производить index-only ID, не уникальные в пределах системы.
- **DoD:** production splitters не эмитят chunk IDs вида `"0"`, `"1"` из-за отсутствующего source ID; происхождение чанка всегда однозначно выражено.

### 1.18. Графовая доменная модель не должна терять multi-label semantics
- **Проблема:** ядро фиксирует `ragy.Node.Label string`, а `adapters/neo4j/neo4j.go` в `neo4jNodeToRagy` просто берет `n.Labels[0]`.
- **Почему это грязь:** доменная модель уже на уровне core обрезает реальную graph semantics backend’а. Для Neo4j узел может иметь несколько labels, но после проекции в `ragy.Node` информация безвозвратно теряется. Это не адаптерная мелочь, а неверная форма базовой модели.
- **Решение:**
  - Заменить `Node.Label string` на `Labels []string`, если библиотека претендует на graph abstraction.
  - Либо явно определить normalized single-type graph IR и не называть его универсальным `Node` для backend’ов с multi-label semantics.
  - Адаптер не должен молча выбирать "первый label" как будто это каноническая истина.
- **DoD:** graph domain model либо сохраняет multi-label semantics, либо явно ограничивает их до нормализованной модели без скрытой потери информации.

### 1.19. У `GraphStore` должна быть одна traversal semantics, а не две несовместимые
- **Проблема:** одинаковый `GraphStore.SearchGraph` сейчас означает разные вещи:
  - `testutil.InMemoryGraphStore` делает направленный BFS только по `edgesBySource` (`SourceID -> TargetID`);
  - `adapters/neo4j/neo4j.go` делает undirected traversal через `MATCH (n)-[r*1..depth]-(m)`.
- **Почему это грязь:** это уже не "разные backends", а разные graph models под одним интерфейсом. Код, протестированный на in-memory directed BFS, в production на Neo4j получает другой reachability set и другую глубину обхода.
- **Решение:**
  - Явно разделить directed и undirected traversal contracts.
  - Если библиотека выбирает directed graph model, все реализации должны ей следовать.
  - Тестовый `GraphStore` обязан повторять production semantics, а не изобретать собственную.
- **DoD:** все `GraphStore` реализации имеют одинаковую traversal semantics по направлению и глубине обхода.

### 1.20. Scope `GraphStore.Filter` должен быть определен, а не подразумеваться
- **Проблема:** один и тот же `req.Filter` в graph layer трактуется по-разному:
  - `testutil.InMemoryGraphStore.SearchGraph` вообще игнорирует `req`;
  - `adapters/neo4j/neo4j.go` применяет filter только к alias `n`, то есть стартовым узлам, а не ко всему traversal subgraph.
- **Почему это грязь:** интерфейс принимает filter без определения, к чему он относится: seed nodes, visited nodes, edges, path, result projection. Это порождает невоспроизводимое поведение между реализациями и делает graph filtering случайной деталью backend’а.
- **Решение:**
  - Удалить общий `Filter` из graph API, пока не определена точная область применения.
  - Либо ввести typed graph predicates: `SeedFilter`, `NodeFilter`, `EdgeFilter`, `PathPredicate`.
  - Тестовые и production backends обязаны реализовывать одну и ту же filter scope semantics.
- **DoD:** graph filtering имеет явный и единый scope; `GraphStore` не принимает двусмысленный filter bag.

### 1.21. Перестать считать `Document.Metadata` стабильным retrieval-contract
- **Проблема:** одинаковый `Document` после retrieval имеет радикально разный shape в зависимости от backend'а:
  - `adapters/elasticsearch/elasticsearch.go` делает `doc.Metadata = src`, то есть возвращает весь `_source` целиком, включая `content`;
  - `adapters/pgvector/store.go` возвращает только JSON из metadata-колонки, без `content`;
  - `adapters/qdrant/store.go` специально вырезает из payload `content` и внутренний `_ragy_id`, а остальное складывает в `Metadata`;
  - `retrievers/graph.go` вообще заворачивает `Metadata` в искусственную структуру `{"label": ..., "properties": ...}`.
- **Почему это грязь:** `Document.Metadata` уже давно не доменная модель, а adapter-specific dump zone. Caller не может опереться ни на один инвариант: лежит ли там `content`, плоские поля payload, nested `properties` или уже очищенный projection. Это скрытая backend leakage прямо в публичный результат.
- **Решение:**
  - Убрать `Document.Metadata` из роли универсального retrieval-payload.
  - Ввести явный canonical result contract: либо typed `Attributes`, либо backend-agnostic `DocumentFields`, либо adapter-specific raw payload за пределами доменной модели.
  - Graph retrieval не должен притворяться, что его `Node` projection совместим с тем же `Document.Metadata`, что и search adapters.
- **DoD:** shape публичного retrieval-result не зависит от конкретного backend'а; `Metadata` не используется как бесконтрольный контейнер для adapter-specific payload.

---

## 2. Retrieval и Splitter Pipeline Redesign

### 2.1. `GraphExtractor` и `ContextualSplitter` перестроить как stage, а не как монолиты
- **Проблема:** `splitters/graph.go` и `splitters/contextual.go` содержат почти одинаковый runtime: сбор чанков, worker pool, per-index каналы, ordered yield, cancellation.
- **Почему это грязь:** один и тот же orchestration-код копипастится в двух middleware. Это не "естественная сложность", это пропущенная абстракция.
- **Дополнительная проблема:** `GraphExtractor.Split` мутирует receiver в рантайме: если `Concurrency <= 0`, он пишет в `g.Concurrency = 1`.
- **Решение:**
  - Вынести общую ordered-parallel primitive, например `MapOrdered`.
  - `GraphExtractor` и `ContextualSplitter` переписать как тонкие stage над общей primitive.
  - Запретить любые мутации конфигурации внутри `Split`.
- **DoD:** в `splitters/graph.go` и `splitters/contextual.go` нет дублирования worker-pool orchestration; нет мутации receiver внутри `Split`.

### 2.2. `GraphExtractor` переименовать или вынести из `splitters`
- **Проблема:** в пакете, где все называется `*Splitter`, один объект называется `GraphExtractor`, хотя фактически это middleware над splitter-пайплайном с побочным эффектом записи в граф.
- **Почему это грязь:** это стилевой диссонанс и ложный vocabulary. Тип делает больше, чем обещает названием.
- **Решение:**
  - Либо переименовать в `GraphEnricherSplitter`.
  - Либо вынести из `splitters` в отдельный ingestion stage package.
- **DoD:** в `splitters` остаются только типы, которые реально split'ят.

### 2.3. `GraphRetriever` перестать маскировать graph traversal под `Retriever`
- **Проблема:** `retrievers/graph.go` принимает `SearchRequest`, но реально живет только через `GraphSeedEntityIDs`, затем насильно проецирует `Node` в `Document`.
- **Почему это грязь:** specialized graph traversal выдают за общий retrieval-контракт. Это фасад над другой моделью данных.
- **Дополнительная проблема:** контент документа угадывается через `properties["content"]` и `properties["text"]`.
- **Решение:**
  - Удалить `GraphRetriever` из общего `Retriever` family.
  - Ввести отдельный `GraphTraversalService`.
  - Если нужны документы, использовать явный `NodeProjector`, а не магические ключи в `Properties`.
- **DoD:** graph traversal не реализует `Retriever`.

### 2.4. `SelfQueryRetriever` превратить в planner/apply stage
- **Проблема:** `retrievers/selfquery.go` не является ретривером в полноценном смысле. Он просто мутирует `SearchRequest` на основе `ParsedQuery` и делегирует дальше.
- **Почему это грязь:** planning-phase и retrieval-phase слиты в один интерфейс ради совместимости с остальным пайплайном.
- **Решение:**
  - Удалить `SelfQueryRetriever` как `Retriever`.
  - Ввести отдельный `SelfQueryPlanner` или `QueryPlanApplier`.
  - На вход принимать typed `SelfQueryPlan`, а не прятать его в `SearchRequest`.
- **DoD:** `ParsedQuery` больше не живет внутри общего retrieval request.

### 2.5. Убить фальшивый `Stream`
- **Проблема:** ядро и docs обещают streaming/TTFT-friendly consumption, но значительная часть production-реализаций просто материализует весь результат и заворачивает его через `YieldDocuments`:
  - `adapters/pgvector/store.go`
  - `adapters/qdrant/store.go`
  - `adapters/elasticsearch/elasticsearch.go`
  - `retrievers/vector.go`
  - `retrievers/colbert.go`
  - `retrievers/hyde.go`
  - `retrievers/graph.go`
  - `retrievers/ensemble.go`
  - `retrievers/multiquery.go`
- **Почему это грязь:** новый streaming-интерфейс нарастили поверх старой eager-архитектуры без реального изменения execution model. Это не streaming, это косметика.
- **Решение:**
  - Либо удалить `Stream` из контрактов до тех пор, пока нет реального incremental execution.
  - Либо ввести отдельные streaming-capability интерфейсы только для тех адаптеров, которые реально умеют row/cursor/partial streaming.
  - `YieldDocuments` оставить как internal helper, но не как маску для псевдо-streaming.
- **DoD:** публичный `Stream` есть только там, где данные реально производятся инкрементально.

### 2.6. `SemanticSplitter` разделить на чистые фазы
- **Проблема:** `splitters/semantic.go` сейчас смешивает:
  - sentence splitting,
  - вызов embedder'а,
  - расчет split points,
  - сборку и yield чанков.
- **Почему это грязь:** код тестируется как один комок; математику нельзя проверять отдельно от orchestration.
- **Решение:**
  1. `splitSentences(text) []string`
  2. `embedSentences(ctx, embedder, sentences) ([][]float32, error)`
  3. `calculateSplitPoints(embeddings, threshold) []int`
  4. `buildChunks(doc, sentences, splitPoints, minChunkSize) []Document`
- **DoD:** `semantic.go` не содержит `//nolint:gocognit`.

### 2.7. `RecursiveSplitter` переписать в итеративный алгоритм
- **Проблема:** `splitRecursive` держит ветвистую рекурсию с fallback по separator'ам.
- **Почему это грязь:** стековая рекурсия здесь не нужна; она только маскирует реальный state machine.
- **Решение:**
  - Переписать на explicit queue/stack задач.
  - Сделать separator progression явным состоянием.
- **DoD:** `recursive.go` не содержит `//nolint:gocognit`.

### 2.8. `MultiQueryRetriever` перестать схлопывать результаты по принципу "первый выжил"
- **Проблема:** `retrievers/multiquery.go` просто собирает все результаты, а затем вызывает `mathutil.DeduplicateDocuments`, который оставляет первый документ с данным `ID` и выбрасывает остальные.
- **Почему это грязь:** это скрытая потеря информации:
  - лучший score от позднего запроса может быть выкинут;
  - нет явной merge policy;
  - документы с пустым `ID` схлопываются в один.
- **Решение:**
  - Удалить `DeduplicateDocuments` как глобальный helper для retrieval merge.
  - Ввести явный merger policy: `max-score`, `rrf`, `first-wins`, `aggregate`.
  - Документы без `ID` не допускать в combinator layer.
- **DoD:** multi-query merge использует явную стратегию объединения, а не helper "оставь первый ID".

### 2.9. `ContextualSplitter` перестать портить исходный контент
- **Проблема:** `splitters/contextual.go` не хранит generated context отдельно, а физически делает `chunk.Content = context + "\n\n" + chunk.Content`.
- **Почему это грязь:** enrichment-layer необратимо переписывает первичный документ. Это смешение оригинального контента и derived annotation в одном поле.
- **Решение:**
  - Удалить prepend-мутацию `chunk.Content`.
  - Хранить generated context в отдельном typed field/metadata-структуре либо в отдельной модели `ContextualChunk`.
  - Индексация должна явно выбирать, индексировать raw content, context, или их composed representation.
- **DoD:** contextualization не мутирует raw content без явного отдельного контракта.

### 2.10. Убрать implicit mode-switch по случайно заполненным полям
- **Проблема:** `pgvector.Store.Search` выбирает hybrid path по условию `s.hybrid && req.Query != ""`, хотя интерфейс `VectorStore` декларирует поиск как vector-driven. При этом:
  - `BaseVectorRetriever` вычисляет `DenseVector`, но сохраняет `req.Query`;
  - `HyDERetriever` строит vector из гипотезы, но тоже сохраняет исходный `req.Query`.
- **Почему это грязь:** итоговый режим поиска зависит не от явного типа запроса, а от incidental комбинации полей. В случае HyDE это особенно токсично: vector семантически от гипотезы, а lexical branch берется из исходного query.
- **Решение:**
  - Убрать mode-switch из `Store.Search`.
  - Hybrid retrieval выражать отдельным типом/strategy, а не bool-флагом и наличием `req.Query`.
  - Запретить adapters принимать mutually ambiguous request shapes.
- **DoD:** режим retrieval определяется типом/strategy, а не случайным сочетанием заполненных полей DTO.

### 2.11. Удалить `RouterRetriever` как stringly-typed service locator
- **Проблема:** `retrievers/router.go` держит `RouterFunc`, который принимает только `query string`, возвращает имя цели строкой, а затем ищет retriever в `map[string]ragy.Retriever`.
- **Почему это грязь:** это не архитектура, а service locator, замаскированный под `Retriever`. Он:
  - не видит полный request и не может честно маршрутизировать vector/filter/media/graph-capability;
  - зависит от строковых имен целей вместо типизированной композиции;
  - на неизвестную цель возвращает обезличенный `ErrInvalidInput`, теряя сам факт, какой target отсутствовал.
- **Решение:**
  - Удалить `RouterRetriever` из core retrieval family.
  - Роутинг делать либо на application-composition уровне, либо через typed `RouteDecision` над capability-specific request.
  - Строковые target names и `map[string]Retriever` убрать из публичного API.
- **DoD:** маршрутизация retrieval не использует string keys и service-locator map.

### 2.12. Удалить публичную пару `YieldDocuments` / `Collect`
- **Проблема:** ядро экспортирует сразу два универсальных адаптера:
  - `stream.go: YieldDocuments` превращает готовый `[]Document` в `iter.Seq2`;
  - `collect.go: Collect` превращает `iter.Seq2` обратно в `[]Document`.
- **Почему это грязь:** это публичная фиксация раздвоенной execution model. Вместо одного честного контракта библиотека держит официальный eager↔lazy переходник в обе стороны. Именно поэтому псевдо-streaming так легко продолжает жить: старую eager-архитектуру не ломают, а просто заворачивают helper’ами.
- **Решение:**
  - Выбрать один первичный execution contract на слой.
  - Если streaming остается, убрать из public core generic eager/lazy bridge и оставить только real streaming producers.
  - Если streaming откладывается, удалить `Stream` и `Collect/YieldDocuments` из ядра.
- **DoD:** публичное ядро не экспортирует generic helper’ы для конвертации eager slices в lazy stream и обратно.

### 2.13. Убрать безлимитный goroutine fan-out из combinator и reranker layer
- **Проблема:** в ядре уже живут скрытые mini-runtime'ы без явного concurrency contract:
  - `retrievers/parallel.go` запускает `n` goroutine на каждый `MultiQueryRetriever` и `EnsembleRetriever`;
  - `rerankers/crossencoder.go` запускает `len(docs)` goroutine, по одной на документ.
- **Почему это грязь:** степень параллелизма определяется входным размером, а не архитектурным контрактом. При композиции `multi-query -> ensemble -> cross-encoder` fan-out становится мультипликативным. Это скрытый runtime scheduler, пришитый к "простым" strategy-типам.
- **Решение:**
  - Убрать неограниченный `go func` fan-out из core strategies.
  - Ввести bounded executor / worker-pool contract с явной concurrency policy.
  - Либо вынести распараллеливание на orchestration boundary, а сами combinator'ы оставить чистыми и последовательными.
- **DoD:** core retrieval/rerank combinators не создают неограниченное число goroutine на основе количества запросов или документов.

### 2.14. Убрать nil-driven dual-mode из `GraphExtractor`
- **Проблема:** `splitters/graph.go` использует один и тот же type в двух разных режимах:
  - `Provider == nil` => просто passthrough splitter;
  - `Provider != nil` => graph enrichment + `GraphStore.UpsertGraph`.
  Для этого же type нужен reflect-based `isNilGraphStore`, чтобы ловить typed-nil в interface.
- **Почему это грязь:** это фальшивая расширяемость через `nil`-зависимости. Один объект одновременно притворяется и обычным splitter middleware, и graph-ingestion stage. Наличие `reflect`-хака для nil-проверки показывает, что API уже сломан на уровне конструктора и инвариантов.
- **Решение:**
  - Удалить dual-mode `GraphExtractor`.
  - Сделать отдельный explicit `GraphEnrichmentStage`, конструктор которого требует все обязательные зависимости и не допускает `nil`-режимы.
  - Passthrough поведение не должно жить внутри graph-specific компонента.
- **DoD:** graph enrichment не переключается между no-op и side-effect mode через `nil` callback/store и не использует reflection для поддержания инвариантов.

### 2.15. Разорвать phase-coupled mutation pipeline вокруг `SearchRequest`
- **Проблема:** retrieval pipeline сейчас строится как последовательная мутация одного и того же bag-of-fields:
  - `retrievers/selfquery.go` переписывает `Query`, `Filter`, `Limit`;
  - `retrievers/vector.go` дописывает `DenseVector`;
  - `retrievers/hyde.go` подменяет vector, но оставляет исходный `Query`;
  - `retrievers/colbert.go` дописывает `TensorVector`.
- **Почему это грязь:** planning, embedding и backend execution связаны через один общий mutable envelope. Из-за этого каждый следующий шаг обязан знать, какие поля уже кто-то мог переписать, оставить или проигнорировать. Это pipeline из побочных эффектов, а не композиция явных стадий.
- **Решение:**
  - Перестать прокидывать один `SearchRequest` через все фазы.
  - Сделать явные stage outputs: `PlannedQuery`, `DenseEmbedding`, `TensorEmbedding`, `BackendSearchRequest`.
  - Каждая стадия должна производить новый typed результат, а не мутировать предыдущий bag.
- **DoD:** retrieval pipeline не передает один и тот же request-object через planner, embedder и store с последовательной подменой полей.

### 2.16. `SemanticSplitter` не должен лечить битый embedder тихой деградацией
- **Проблема:** `splitters/semantic.go` при `len(embeddings) != len(sentences)` не возвращает ошибку, а молча падает назад на один большой chunk из всего текста.
- **Почему это грязь:** это silent protocol healing. Если embedder вернул неполный или кривой результат, splitter маскирует нарушение контракта вместо fail-fast поведения. В итоге баг в embedding layer выглядит как “просто странный chunking”.
- **Решение:**
  - Cardinality mismatch между входными sentences и embeddings считать жесткой ошибкой.
  - В typed embedding stage длина результата должна быть частью проверяемого контракта.
  - Никаких fallback-to-whole-document при нарушении provider/embedder protocol.
- **DoD:** `SemanticSplitter` не превращает protocol mismatch embedder’а в "успешный" fallback chunking.

### 2.17. `SemanticSplitter` не должен притворяться language-agnostic, оставаясь ASCII-эвристикой
- **Проблема:** `splitters/semantic.go:splitSentences` смешивает rune-итерацию с byte-indexing (`text[i+1]`) и режет предложения только по `.`, `!`, `?`.
- **Почему это грязь:** публичный splitter выглядит как общий semantic-stage, но внутри зашит англоцентричный ASCII-only sentence boundary detector. Для UTF-8 текста, локалей с другой пунктуацией и сложных boundary rules это не "упрощение", а скрытый контракт на входные данные. Архитектура снова обещает универсальность, а реализует частный исторический happy path.
- **Решение:**
  - Либо честно переименовать компонент в простой punctuation-based splitter и вынести за пределы semantic abstraction.
  - Либо сделать boundary detection отдельной зависимостью/стратегией с явным locale-aware contract.
  - Byte/rune смешение убрать полностью; generic splitter не должен зависеть от ASCII-формы строки.
- **DoD:** sentence segmentation либо является явно ограниченной стратегией с честным названием, либо поддерживает UTF-8/locale-safe boundary detection без скрытого ASCII-контракта.

---

## 3. Адаптеры хранения: жесткое разделение ролей

### 3.1. `pgvector.Store` разрезать на отдельные адаптеры
- **Проблема:** `adapters/pgvector/store.go` на 600+ строк совмещает:
  - dense search,
  - hybrid vector+FTS,
  - upsert,
  - delete by filter,
  - parent fetch,
  - schema customization,
  - SQL construction.
- **Почему это грязь:** один тип обслуживает несколько ортогональных use case и скрывает это за опциями.
- **Решение:**
  - Разделить на `PGVectorStore`, `PGHybridRetriever`, `PGDocumentStore`.
  - Удалить `WithHybridSearch` как runtime-flag. Hybrid должен определяться типом, а не bool-опцией.
  - Parent fetch вынести из vector store.
- **DoD:** ни один production-type в `pgvector` не делает одновременно ANN, FTS fusion и ID lookup.

### 3.2. `pgvector`: opinionated schema, минимум опций
- **Проблема:** `WithEmbedColumn`, `WithIDColumn`, `WithContentColumn`, `WithMetadataColumn`, `WithFTSColumn`, `WithLanguage`, `WithRRFConstant` раздувают адаптер.
- **Почему это грязь:** адаптер вынужден обслуживать чужие исторические схемы вместо того, чтобы диктовать одну ясную модель.
- **Решение:**
  - Зафиксировать схему колонок внутри адаптера.
  - Оставить максимум `WithTable(name)` и, если нужно, отдельный typed config для FTS-языка в hybrid-адаптере.
  - Базовые SQL-конструкции сделать статическими.
- **DoD:** базовый dense-адаптер `pgvector` не принимает имена колонок через опции.

### 3.3. `pgvector`: убрать скрытый `LIMIT 1000` из hybrid path
- **Проблема:** `searchHybrid` хардкодит `LIMIT 1000` внутри CTE.
- **Почему это грязь:** один из ключевых параметров качества retrieval зашит в код и не выражен контрактом.
- **Решение:**
  - Вынести candidate-limit в explicit config hybrid-адаптера.
  - Запретить неявные SQL magic numbers в merge path.
- **DoD:** в SQL гибридного поиска нет хардкоженных candidate-limit значений.

### 3.4. `Qdrant` разрезать по capability и перестать притворяться полным `VectorStore`
- **Проблема:** `adapters/qdrant/store.go` в package comment заранее оправдывается: dense-only, tensor not yet supported, sparse not yet supported, roadmap.
- **Почему это грязь:** API принимает больше capability, чем адаптер реально имеет.
- **Решение:**
  - Ввести отдельный `QdrantDenseStore`.
  - Не заставлять dense-only реализацию принимать tensor/sparse-поля вообще.
  - Будущие multivector и sparse реализации добавлять как новые типы, а не как обещания в комментариях.
- **DoD:** в `qdrant` нет комментариев `not yet supported`, `roadmap`, `future release`.

### 3.5. Убрать dual-ID схему из `Qdrant`
- **Проблема:** `Qdrant` хеширует business ID в uint64 через `idToUint64`, а исходный ID хранит отдельно в payload (`_ragy_id`).
- **Почему это грязь:** система начинает жить в двух идентичностях сразу. Это компромисс-слой, который обязательно всплывет в дедупликации, отладке и parent fetch.
- **Решение:**
  - Использовать только один canonical business ID.
  - Если библиотека/SDK мешает, адаптер должен брать на себя нормальный слой преобразования без утечки dual-ID в доменную модель.
- **DoD:** у документа и у точки в индексе одна идентичность, а не hash + payload override.

### 3.6. Убрать dual-ID схему из `Neo4j`
- **Проблема:** `adapters/neo4j/neo4j.go` возвращает то business ID, то `ElementId`, а для ребер использует внутренние идентификаторы драйвера.
- **Почему это грязь:** graph API перестает быть детерминированным. Один и тот же edge/node может иметь разную идентичность в зависимости от shape результата.
- **Решение:**
  - Использовать только бизнес-ID узлов и ребер.
  - Если в графовой модели нет business ID у ребра, ввести его явно и прекратить использовать `ElementId`.
- **DoD:** `neo4j.Store` никогда не возвращает internal driver IDs наружу.

### 3.7. Вырезать semantic cache из общего `VectorStore`
- **Проблема:** `cache.VectorCache` хранит cache entries в том же общем `VectorStore`, что и knowledge-base документы, размечая их magic metadata-полями `_cache_type` и `_cache_query`.
- **Почему это грязь:** это не композиция, это контрабанда второй предметной области внутрь первой. Кэш и knowledge base не должны делить одну доменную модель через секретные метки в `Metadata`.
- **Решение:**
  - Удалить режим "semantic cache поверх любого VectorStore".
  - Ввести отдельный storage contract для semantic cache.
  - Для `pgvector`/`qdrant` сделать отдельные cache adapters с собственной таблицей/collection и собственной схемой.
- **DoD:** в production-коде нет `_cache_type` и `_cache_query`.

### 3.8. Разрезать `jina` на два явных адаптера и вычистить naming debt
- **Проблема:** `adapters/jina/jina.go` содержит странный словарь:
  - `Embedder` означает tensor/ColBERT adapter.
  - `DenseEmbedder` означает другой adapter в том же файле.
  - `Option`/`WithBaseURL` живут рядом с `DenseOption`/`DenseWithBaseURL`.
  - `New` и `NewDense` сосуществуют как след incremental bolt-on.
- **Почему это грязь:** dense capability была не спроектирована, а навешена сбоку на уже занятые имена. Это чистый стилевой диссонанс, оставшийся после расширения API без clear break.
- **Решение:**
  - Разделить на два пакета или два файла с одинаково честным словарем: `colbert` и `dense`.
  - Убрать prefix-based костыли `DenseWith*`.
  - Названия конструкторов и option-типов сделать симметричными.
- **DoD:** в одном пакете нет пары `New`/`NewDense` и `With*`/`DenseWith*`, описывающей два разных продукта.

### 3.9. Разделить `Gemini` dense и multimodal на разные типы
- **Проблема:** `adapters/gemini/gemini.go` держит один `Embedder`, который одновременно реализует `ragy.DenseEmbedder` и `ragy.MultimodalEmbedder`, несет в себе rate limiter, timeout, task type, HTTP transport и две существенно разные execution-path ветки.
- **Почему это грязь:** один adapter-type обслуживает два capability-контракта с разной семантикой и разной формой запросов. Это уже не "удобство", а мини-фреймворк в одном struct.
- **Решение:**
  - Разделить на `TextEmbedder` и `MultimodalEmbedder`.
  - Общий HTTP transport вынести в internal client.
  - Конфиги разделить по capability, чтобы dense adapter не знал про multimodal path и наоборот.
- **DoD:** ни один production adapter-type не реализует одновременно dense и multimodal embedding contracts.

### 3.10. Удалить фальшивую extensibility из `Neo4j`
- **Проблема:** `adapters/neo4j/neo4j.go` держит `type Option func(*Store)`, комментарий `reserved for future options`, и конструктор `New(driver, _ ...Option)`, который опции принимает и полностью игнорирует.
- **Почему это грязь:** это textbook ignored arguments. API уже выглядит расширяемым, но фактически врет.
- **Решение:**
  - Либо удалить `Option` и variadic args вообще.
  - Либо начать реально валидировать и применять typed config в constructor.
  - Никаких `reserved for future` в production API.
- **DoD:** в конструкторах production-кода нет variadic options, которые не влияют на итоговый объект.

### 3.11. Запретить невалидируемые batch/rate options
- **Проблема:** ряд адаптеров принимает batch/rate-конфиг без валидации:
  - `openai.WithBatchSize`
  - `gemini.WithBatchSize`
  - `gemini.WithBatchesPerMinute`
  - `jina.WithBatchSize`
  - `jina.DenseWithBatchSize`
  - `qdrant.WithBatchSize`
  - `pgvector.WithUpsertBatchSize`
- **Почему это грязь:** это fat-options без инвариантов. В нескольких местах `batchSize <= 0` может привести к бесконечному циклу в `for start += batchSize` / `for i += batchSize`; `rpm == 0` в Gemini ведет к делению на ноль при создании limiter'а.
- **Решение:**
  - Убрать "сырые" option-setters, которые не могут вернуть ошибку.
  - Все размерности/лимиты валидировать на этапе создания config.
  - Где это возможно, заменить variadic options на explicit validated config struct.
- **DoD:** ни один public option setter не позволяет создать невалидное runtime-состояние.

### 3.12. Удалить `openai.New(apiKey string)` с dummy fallback
- **Проблема:** `adapters/openai/openai.go` в `New` создает client с `"dummy"` token, если `apiKey` пустой.
- **Почему это грязь:** это скрытый compatibility hack. Конструктор вместо строгого контракта производит полу-валидный объект, который упадет позже и дальше от причины.
- **Решение:**
  - Либо требовать non-empty API key в `New`.
  - Либо удалить `New(apiKey string)` и оставить только explicit `NewWithClient`.
  - Никаких dummy credentials в production constructors.
- **DoD:** конструкторы provider adapters не создают заведомо фальшивые клиенты.

### 3.13. Убрать fake batching из `Gemini`
- **Проблема:** `adapters/gemini/gemini.go` и комментарии обещают batching (`WithBatchSize`, `Embed batches texts`), но `embedBatch` внутри все равно делает HTTP request на каждый текст по отдельности.
- **Почему это грязь:** публичная опция и docs обещают один performance-profile, а runtime делает другой. `batchSize` здесь управляет только размером внешнего цикла, но не реальным batch request shape. Это ложный контракт производительности и rate-limiting semantics.
- **Решение:**
  - Либо реализовать настоящий provider-side batching.
  - Либо убрать `WithBatchSize` и любые claims про batching из dense Gemini adapter.
  - Rate limiter должен работать в терминах реальных HTTP запросов, а не вымышленного "батча".
- **DoD:** если adapter декларирует batching, один batch действительно соответствует одному provider request или другому явно зафиксированному batch primitive.

### 3.14. Перестать лечить битые provider responses позиционным fallback в `Jina`
- **Проблема:** `adapters/jina/jina.go` в обоих путях (`Embedder.embedBatch`, `DenseEmbedder.embedBatch`) при некорректном `data[i].index` не падает, а тихо записывает embedding в `out[i]`.
- **Почему это грязь:** адаптер маскирует нарушение provider protocol и придумывает собственную "исправляющую" семантику. В результате битый или неожиданно отсортированный ответ превращается в молчаливую перестановку embeddings вместо явной ошибки.
- **Решение:**
  - Удалить positional fallback.
  - На invalid/out-of-range index возвращать ошибку, как это уже делает `OpenAI` adapter.
  - Contract "provider preserves index mapping" должен быть строгим и одинаковым для всех embedders.
- **DoD:** embedding adapters не скрывают битые response-indexes под позиционным fallback; нарушение provider mapping приводит к fail-fast ошибке.

### 3.15. Сделать destructive write-операции наблюдаемыми и fail-fast
- **Проблема:** `VectorStore.DeleteByFilter` сейчас и слабый, и непрозрачный:
  - `adapters/pgvector/store.go` возвращает ошибку на invalid filter через SQL visitor;
  - `adapters/qdrant/store.go` при `qFilter == nil` тихо возвращает `nil`, то есть destructive request может “успешно” ничего не сделать;
  - `testutil.InMemoryVectorStore` вообще игнорирует структуру expr и удаляет все документы при любом non-nil filter;
  - сам интерфейс не возвращает ни `deletedCount`, ни `matchedCount`, поэтому caller не может отличить no-op, invalid filter и реальное удаление.
- **Почему это грязь:** destructive API без результата и с divergent error semantics не поддается безопасной композиции. Такой контракт неизбежно рождает silent no-op и тесты, которые закрепляют ложную уверенность.
- **Решение:**
  - Заменить `DeleteByFilter(ctx, f) error` на explicit command/result contract, например `Delete(ctx, req) (DeleteResult, error)`.
  - Невалидный filter должен детерминированно падать во всех backend’ах.
  - Удаление без эффекта должно быть наблюдаемым через count/result, а не неотличимым от успеха.
- **DoD:** destructive write APIs возвращают наблюдаемый результат и не маскируют invalid/no-op сценарии под успешный `nil`.

### 3.16. Убрать silent schema coercion из `Neo4j` write-path
- **Проблема:** `adapters/neo4j/neo4j.go` в `UpsertGraph` и helper’ах silently исправляет вход:
  - `sanitizeLabel` подменяет невалидный node label на `"Node"` и relation на `"RELATES"`;
  - `copyProps` просто выкидывает property keys, не прошедшие `fieldSanitize`.
- **Почему это грязь:** адаптер не исполняет переданный graph model, а незаметно переписывает схему на лету. Это особенно токсично в write-path: caller думает, что записал один граф, а в БД оказался другой.
- **Решение:**
  - Удалить silent defaults `"Node"` / `"RELATES"` и silent property drop.
  - Невалидные labels/keys должны быть ошибкой контракта до записи.
  - Если нужен normalization step, он должен быть явной отдельной фазой до adapter layer, а не скрытой магией внутри `UpsertGraph`.
- **DoD:** graph write adapters не подменяют labels/relations и не выкидывают property keys молча; schema-invalid input приводит к явной ошибке.

### 3.17. `Neo4j` не должен искажать направление ребер ради совместимости с undirected query
- **Проблема:** `adapters/neo4j/neo4j.go` сначала строит `ragy.Edge` из `Relationship.StartElementId/EndElementId`, а затем для single-edge path перезаписывает `SourceID`/`TargetID` на `start_id` / `end_id` из `MATCH (n)-[r*1..depth]-(m)`.
- **Почему это грязь:** undirected traversal query уже стирает ориентацию пути, а этот post-processing еще и может подменить реальное направление ребра на "как путь был сматчен". В итоге `ragy.Edge` с directed fields перестает означать directed edge.
- **Решение:**
  - Либо использовать directed traversal query, если `Edge.SourceID/TargetID` важны.
  - Либо перестать возвращать directed `Edge` из undirected graph search.
  - Никаких post-hoc overrides направления после чтения relationship из backend’а.
- **DoD:** graph search не возвращает directed edge model из undirected traversal без явной и корректной нормализации.

### 3.18. `Neo4j` edge upsert не должен обходить node-type semantics
- **Проблема:** в `adapters/neo4j/neo4j.go` запись ребер делает `MERGE (a {id: $sid}) MERGE (b {id: $tid})`, то есть связывает/создает узлы только по `id`, без label/type.
- **Почему это грязь:** как только в доменной модели существует `Node.Label`, ребро, создающее или матчящее узлы без label, делает type semantics неавторитетной. При коллизии `id` между типами или при неполном наборе nodes edge write может связать не тот узел или создать unlabeled узлы вне модели.
- **Решение:**
  - Edge upsert должен работать только с уже известными typed nodes либо явно требовать node type в endpoint identity.
  - Если `id` глобально уникален по всей системе, это должно быть жестко зафиксировано в контракте, а не предполагаться адаптером.
  - `MERGE` по unlabeled `{id: ...}` не должен существовать в graph adapter без явной доменной гарантии.
- **DoD:** edge write-path не игнорирует node type/label semantics и не создает/матчит узлы по голому `id` без явного контракта.

---

## 4. `filter.Expr` и дублирование компиляторов

### 4.1. Убрать четыре разных recursive compiler-а
- **Проблема:** одна и та же AST `filter.Expr` транслируется в:
  - SQL (`adapters/pgvector/visitor.go`)
  - Qdrant filter (`adapters/qdrant/store.go`)
  - Elasticsearch bool query (`adapters/elasticsearch/elasticsearch.go`)
  - Cypher WHERE (`adapters/neo4j/neo4j.go`)
- **Почему это грязь:** это четыре God-реализации с почти одинаковой структурой, разными ограничениями и `nolint`-оправданиями. Поведение фильтров начинает расходиться между адаптерами.
- **Решение:**
  - Ввести промежуточное нормализованное представление фильтра.
  - Либо вынести общую recursive normalization-pass в пакет `filter`, оставив адаптерам только backend-specific rendering.
  - Backend renderer должен получать уже валидационный IR, а не сырой AST.
- **DoD:** production-код не содержит четырех отдельных `switch expr.(type)` компиляторов с `nolint:gocognit`.

### 4.2. Запретить silent coercion и silent drop в фильтрах и adapter config
- **Проблема:** backends ведут себя по-разному на невалидном вводе:
  - `pgvector` возвращает ошибку на invalid field.
  - `qdrant`, `elasticsearch`, `neo4j` часто молча возвращают `nil` и фактически выбрасывают часть фильтра.
  - `elasticsearch.sanitizeSearchFields` при полностью невалидном input тихо подменяет поля на `["content"]`.
- **Почему это грязь:** это не просто backend difference, это разные semantic contracts под одним API. Пользователь не может предсказать, где система упадет, а где silently broaden query.
- **Решение:**
  - Валидация фильтра и field names должна происходить до backend rendering.
  - Невалидный filter/config должен детерминированно приводить к ошибке во всех адаптерах.
  - Никаких fallback-подмен типа `["content"]` вместо явной ошибки.
- **DoD:** все backends имеют одинаковое поведение на невалидный filter/config: fail-fast, без silent drop.

### 4.3. Задать каноническую семантику для degenerate filter AST
- **Проблема:** публичный DSL позволяет строить вырожденные выражения:
  - `filter.OneOf(field)` создает `In` с пустым списком;
  - `filter.All()` и `filter.Any()` создают пустые boolean nodes.
  Дальше backend'ы трактуют это по-разному:
  - `pgvector` для `In{Values:0}` рендерит SQL `false`;
  - `qdrant`, `elasticsearch`, `neo4j` для пустого `In` возвращают `nil` / пустой clause и фактически выкидывают фильтр.
- **Почему это грязь:** один и тот же AST может означать "верни ничего" в одном backend и "не фильтруй вообще" в другом. Это уже semantic corruption, а не просто implementation detail.
- **Решение:**
  - Запретить построение вырожденных `In/And/Or/Not` на уровне builder API либо нормализовать их в единый IR заранее.
  - Для каждого degenerate-case задать одну каноническую семантику: `true`, `false` или `invalid`.
  - Backend renderer должен получать уже нормализованное выражение, а не придумывать смысл сам.
- **DoD:** пустые boolean/value nodes имеют одну и ту же семантику во всех backend’ах либо считаются ошибкой до этапа рендеринга.

### 4.4. Убрать stringification filter values в `Qdrant`
- **Проблема:** `adapters/qdrant/store.go` для `Eq`, `Neq` и `In` прогоняет все значения через `filterValueToString`, то есть equality-семантика для `1`, `true`, `1.5` и других типов превращается в строковое сравнение.
- **Почему это грязь:** один backend тихо меняет тип значения, тогда как `pgvector`, `elasticsearch` и `neo4j` передают typed values дальше. Это делает filter DSL непереносимым: один и тот же `filter.Equal("tenant", 1)` имеет разную физическую семантику в разных store.
- **Решение:**
  - Удалить blanket string coercion из Qdrant renderer.
  - Ввести typed payload-schema mapping для equality filters.
  - Если backend не может корректно выразить типизированное сравнение, он должен fail-fast, а не подменять тип на строку.
- **DoD:** equality и `IN` filters сохраняют тип значения во всех backend’ах; нет adapter-specific принудительного stringify path.

### 4.5. Перестать скрывать ASCII-only schema policy за свободными строками
- **Проблема:** сразу несколько адаптеров держат один и тот же скрытый контракт `^[a-zA-Z0-9_]+$`:
  - `adapters/pgvector/store.go` / `identifiers.go` через `fieldSanitize` и `sanitizeIdent`;
  - `adapters/elasticsearch/elasticsearch.go` через `fieldSanitize` и `sanitizeSearchFields`;
  - `adapters/qdrant/store.go` через `fieldSanitize`;
  - `adapters/neo4j/neo4j.go` через `fieldSanitize` и `sanitizeLabel`.
- **Почему это грязь:** публичный API делает вид, что metadata keys, search fields, labels и property names это обычные строки. На практике переносимый контракт уже давно гораздо уже: ASCII alnum + underscore. Эта граница не выражена типами и не валидируется на входе, поэтому backend'ы позже либо silently drop/coerce поля, либо падают каждый по-своему.
- **Решение:**
  - Вынести schema/field policy в явный публичный контракт вместо повторяющихся regexp в адаптерах.
  - Либо ввести typed field descriptors / schema registry.
  - Либо fail-fast валидировать имена на boundary слое и перестать выдавать `map[string]any` / raw field strings за универсальную модель.
- **DoD:** допустимые имена полей, labels и property keys определены одним явным контрактом; адаптеры не держат собственные скрытые regexp-правила переносимости.

---

## 5. Context, ресурсная дисциплина и sanitation

### 5.1. Убрать игнорируемые аргументы в production-реализациях
- **Проблема:** `RRF` реализует методы с `_ context.Context` и `_ string`.
- **Почему это грязь:** либо аргументы нужны, либо интерфейс неверен. Игнорируемый аргумент в production-реализации это публичное признание фальшивого контракта.
- **Решение:**
  - После разделения `Reranker` и `Merger` удалить эти сигнатуры.
  - В remaining CPU-heavy алгоритмах проверять `ctx.Err()` перед крупными аллокациями и сортировками.
- **DoD:** production-код не содержит `_ context.Context` в реализациях публичных интерфейсов ядра.

### 5.2. Удалить все миграционные и apologetic comments
- **Проблема:** репозиторий до сих пор разговаривает с пользователем языком миграции:
  - `README.md` содержит секцию `Migration (clean break)`.
  - `interfaces.go` содержит `legacy callback`.
  - `rerankers/rrf.go` содержит `use MergeRankedLists instead`.
  - `qdrant` и `neo4j` package comments содержат `roadmap`, `future release`, `not implemented yet`.
- **Почему это грязь:** пользователь библиотеки не должен читать историю внутренних компромиссов.
- **Решение:**
  - Переписать README так, как будто текущая модель была единственной с самого начала.
  - Удалить все слова `legacy`, `deprecated`, `roadmap`, `future release`, `instead`.
- **DoD:** `grep -R -i 'legacy|deprecated|roadmap|future release|instead of|Migration (clean break)' .` по production-докам и коду возвращает 0.

### 5.3. Свести `nolint` к нулю в ключевых пакетах
- **Проблема:** `splitters`, `pgvector`, `qdrant`, `neo4j`, `elasticsearch` скрывают сложность за `//nolint:gocognit`, `//nolint:funlen`, `//nolint:nestif`, `//nolint:cyclop`.
- **Почему это грязь:** эти директивы фиксируют архитектурный компромисс вместо его устранения.
- **Решение:**
  - Переписать код так, чтобы `nolint` не требовался.
  - Удалить package-specific поблажки из `.golangci.yml`, если они есть или появятся.
- **DoD:** в production-коде нет `nolint:gocognit`, `nolint:gocyclo`, `nolint:cyclop`, `nolint:funlen`, `nolint:nestif`.

### 5.4. Декораторы должны сохранять capability-поверхность
- **Проблема:** `WrapVectorStore` в `adapters/observability/otel/vectorstore.go` возвращает только `ragy.VectorStore`, хотя реальные inner adapters (`pgvector`, `qdrant`) дополнительно реализуют `HierarchyRetriever`. После декорирования capability просто исчезает.
- **Дополнительная проблема:** в `WrapVectorStore.Stream` создается span context, но derived `ctx` не передается во внутренний `Stream`; span начинает жить вне вложенного pipeline.
- **Почему это грязь:** optional-interface модель оказалась некомпозируемой. Обертка не может безопасно сохранить реальную surface area объекта.
- **Решение:**
  - После clear-break разделения контрактов сделать capability-decorators явными и type-safe.
  - Декораторы должны либо сохранять все поддерживаемые интерфейсы, либо система должна перестать полагаться на hidden optional interface assertions.
  - Все stream wrappers обязаны передавать derived tracing context вниз.
- **DoD:** observability wrappers не режут capability surface и не теряют derived `ctx`.

### 5.5. Удалить мертвые артефакты старой observability-схемы
- **Проблема:** `README.md` говорит, что OpenTelemetry moved from `ragy/obs` в `adapters/observability/otel`, но директория `obs/` все еще существует как пустой shell.
- **Почему это грязь:** пустые package-артефакты после миграции это структурное легаси. Они оставляют ложный след в дереве проекта и закрепляют историю переезда прямо в репозитории.
- **Решение:**
  - Полностью удалить пустой `obs/`.
  - В tree проекта не должно оставаться ни package shells, ни migration stubs от старой observability-модели.
- **DoD:** в корне нет пустых legacy-директорий, оставшихся после переезда подсистем.

### 5.6. Ошибки не должны ссылаться на текущие class names
- **Проблема:** `errors.go` содержит ошибки вроде `ErrMissingParsedQuery = "... required for SelfQueryRetriever"` и `ErrMissingGraphSeeds = "... required for GraphRetriever"`.
- **Почему это грязь:** доменные ошибки завязаны на названия текущих concrete strategies. Это утечка текущей архитектуры в public contract и еще один маркер миграционного мышления.
- **Решение:**
  - Переписать ошибки в терминах capability, а не class names.
  - Например: `parsed query is required for self-query planning`, `graph seed entities are required for graph traversal`.
- **DoD:** тексты public sentinel errors не зависят от имен текущих типов/реализаций.

### 5.7. Централизовать pagination и запретить silent-нормализацию request policy
- **Проблема:** одна и та же policy размазана по слоям:
  - `adapters/pgvector/store.go`, `adapters/qdrant/store.go`, `adapters/elasticsearch/elasticsearch.go`, `retrievers/multiquery.go`, `retrievers/graph.go`, `retrievers/ensemble.go`, `testutil/store.go` независимо подставляют `limit = 10`, если `req.Limit <= 0`;
  - `adapters/neo4j/neo4j.go` молча заменяет `depth <= 0 || depth > maxDepth` на `maxDepth`.
- **Почему это грязь:** смысл request перестает быть единым. Комбинаторы и адаптеры начинают по-своему "чинить" вход, а stacked pipeline может несколько раз независимо обрезать результаты. Это скрытая policy drift, а не harmless convenience.
- **Решение:**
  - Нормализовать pagination/depth один раз на boundary слое либо сделать их обязательными в typed request.
  - Невалидные `Limit` / `Depth` должны приводить к детерминированной ошибке, а не к тихой подмене на `10` или `maxDepth`.
  - В адаптерах оставить только исполнение уже валидированного контракта.
- **DoD:** production-код не содержит разбросанных дефолтов `limit = 10` и не корректирует depth молча внутри адаптеров.

### 5.8. Вынести fat test-double из `testutil`
- **Проблема:** официальный `testutil.InMemoryVectorStore` в `testutil/store.go` уже сам стал God-реализацией:
  - `sync.RWMutex` и внутреннее mutable state;
  - dense и tensor search в одном type;
  - filter traversal, сортировка, pagination, score/confidence normalization;
  - `//nolint:gocognit,funlen` прямо на `Search`.
- **Почему это грязь:** если даже тестовый double не может быть маленьким и честным, значит основная абстракция уже перегружена. Хуже того, `README.md` использует этот test-double в Quick Start, то есть плохой контракт нормализован как публичный onboarding path.
- **Решение:**
  - Удалить `InMemoryVectorStore` как универсальный fake.
  - Сделать маленькие capability-specific doubles: `DenseSearchFake`, `TensorSearchFake`, `DocumentStoreFake`, `GraphStoreFake`.
  - Quick Start и тестовые примеры перестроить так, чтобы тестовый helper не выглядел canonical production architecture.
- **DoD:** в `testutil` нет одного in-memory store, который реализует весь fat retrieval contract разом.

### 5.9. Зафиксировать каноническую семантику пустого результата
- **Проблема:** одинаковые сценарии "ничего не найдено / пустой вход" в кодовой базе возвращают разные формы результата:
  - `testutil.InMemoryVectorStore.Search` часто возвращает `nil, nil`;
  - `adapters/qdrant/store.go`, `adapters/pgvector/store.go`, `adapters/elasticsearch/elasticsearch.go` часто возвращают `[]Document{}, nil`;
  - `retrievers/ensemble.go` при пустом списке retrievers возвращает `nil, nil`;
  - `cohere.Rerank`, `crossencoder.Rerank`, embedding adapters на пустом входе тоже местами возвращают `nil, nil`.
- **Почему это грязь:** API не определяет, является ли "пусто" nil-слайсом, empty-slice или отдельной sentinel-ошибкой. Это создает дрейф в тестах, сериализации, сравнениях и обвязке вокруг библиотечных combinator’ов.
- **Решение:**
  - Для каждого публичного метода зафиксировать одну каноническую empty-result semantics.
  - Обычно это должен быть пустой slice, а не `nil`, если метод логически возвращает коллекцию.
  - "Ничего не найдено", "вход пуст" и "невалидный request" должны быть тремя разными, предсказуемыми сценариями.
- **DoD:** публичные методы, возвращающие коллекции, имеют одну и ту же пустую семантику во всех реализациях; nil и empty не используются вперемешку как случайный побочный эффект.

### 5.10. Удалить мертвые public sentinel errors
- **Проблема:** `errors.go` экспортирует `ErrNotFound` и `ErrNoResults`, а комментарий учит использовать `errors.Is`, но в production-коде эти sentinel-ошибки вообще не возвращаются и не используются.
- **Почему это грязь:** это публичный словарь обещаний без реального контракта. Пользователь видит официальные ошибки, которых система никогда не эмитит. Это типичный legacy-residue от старой модели, которую не довели до конца и не удалили.
- **Решение:**
  - Либо начать реально возвращать эти sentinel errors в строго определенных местах.
  - Либо удалить их из публичного API вместе с misleading комментариями.
  - Exported error vocabulary должен быть минимальным и исполняемым.
- **DoD:** в публичном error API нет sentinel-ошибок, которые не возвращаются ни одной production-реализацией.

---

## 6. Definition of Done

1. В публичном ядре больше нет универсального `SearchRequest`; вместо него есть capability-specific request types.
2. `RRF` больше не реализует `Reranker`; `Reranker` используется только для query-aware reranking.
3. `HierarchyRetriever`, `EntityExtractor`, `EmbeddingMetadataKey` удалены из публичного API.
4. `GraphRetriever` и `SelfQueryRetriever` больше не маскируются под общий `Retriever`.
5. `GraphExtractor` и `ContextualSplitter` используют общий ordered-parallel runtime и не мутируют receiver state.
6. Публичный `Stream` отсутствует там, где нет реального incremental production of results; псевдо-streaming через `YieldDocuments` не считается.
7. `pgvector` разделен на отдельные роли; dense-адаптер не содержит конфигуратор колонок.
8. `Qdrant` и `Neo4j` не возвращают и не используют dual-ID схему на уровне доменной модели.
9. `filter.Expr` больше не компилируется четырьмя разными God-функциями с `nolint`.
10. Metadata contracts для chunk hierarchy выражены одним типизированным способом; нет конкурирующих ключей `ParentID` и `_parent_doc_id`.
11. Graph interfaces не используют `SearchRequest` и не импортируют capability из retrieval layer.
12. Мертвые multimodal поля/capabilities не висят в общем ядре без end-to-end pipeline.
13. Text-only hooks (`RouterFunc`, `QueryTransformer`) не висят поверх расширенного request contract.
14. `README.md` и production-комментарии не содержат `legacy`, `deprecated`, `roadmap`, `future release`, `Migration (clean break)`, `use ... instead`.
15. Semantic cache не делит storage/model с knowledge-base документами через magic metadata flags.
16. Observability decorators сохраняют полную capability surface объекта и корректно прокидывают derived `ctx`.
17. Конструкторы и option-setters валидируют batch/rate/timeout параметры и не допускают невалидное runtime-состояние.
18. Retrieval combinators используют явные merge/dedup policies и не теряют score semantics из-за helper’ов вроде `DeduplicateDocuments`.
19. Contextualization не переписывает raw content без отдельного типизированного контракта.
20. Retrieval mode не переключается неявно по incidental заполненности полей DTO.
21. Public sentinel errors не содержат имен concrete strategy types.
22. Публичные docs и примеры не учат embedding-in-metadata, stringly chunk keys и псевдо-streaming.
23. Retrieval routing не использует string target names и `map[string]Retriever` как service locator.
24. Публичное ядро не экспортирует generic eager↔lazy helper-пару вроде `YieldDocuments` / `Collect`.
25. Production-код не размазывает дефолты `limit = 10` и silent depth-clamp по адаптерам и combinator’ам.
26. `testutil` использует capability-specific doubles вместо одного fat in-memory store.
27. Публичный filter DSL не строится на raw `Field string` и `Value any` под вывеской "type-safe".
28. Core combinator/reranker layer не порождает безлимитный goroutine fan-out по размеру входа.
29. Semantic cache использует явный scope/key model, а не глобальный `query string` как единственную identity.
30. Graph enrichment не живет в dual-mode через `nil` callback/store и reflection-based nil checks.
31. Degenerate filter AST (`OneOf()` без values, пустые `All/Any`, и т.п.) имеет каноническую семантику до backend rendering.
32. `Qdrant` не приводит equality/IN filter values к строке.
33. `Retriever` family имеет единые и явные preconditions/error semantics для пустого или неполного input.
34. Retrieval pipeline не мутирует один общий request-bag между planning, embedding и backend execution стадиями.
35. `Gemini` не декларирует batching там, где реально делает N одиночных HTTP запросов.
36. Embedding adapters не лечат provider response mismatch позиционными fallback’ами.
37. Vector write-path не использует двусмысленный `Upsert([]Document)`; индексируемая запись выражена отдельным typed contract.
38. Destructive write APIs возвращают наблюдаемый результат и не имеют divergent no-op/error semantics между backend’ами.
39. Публичные конструкторы не создают zombie-объекты с отсутствующими обязательными зависимостями.
40. Публичные collection-returning методы имеют одну каноническую empty-result semantics.
41. Exported sentinel errors реально участвуют в production contract или отсутствуют вовсе.
42. Source `Document.ID` не является скрыто опциональным для splitter pipeline; chunk identity всегда уникальна и трассируема.
43. Graph domain model не теряет multi-label semantics молча.
44. `SemanticSplitter` не маскирует embedder protocol mismatch fallback-чанкингом.
45. `Neo4j` write-path не применяет silent schema coercion к labels/relations/property keys.
46. Все `GraphStore` реализации имеют одинаковую traversal semantics по направлению и глубине.
47. Graph filtering имеет явный единый scope; filter не игнорируется и не применяется к разным сущностям в разных backend’ах.
48. `Neo4j` graph search не искажает направление ребер post-processing'ом после undirected traversal.
49. `Neo4j` edge upsert не матчит и не создает узлы по голому `id` в обход type/label semantics.
50. `golangci-lint run ./...` проходит без `nolint:gocognit`, `nolint:gocyclo`, `nolint:cyclop`, `nolint:funlen`, `nolint:nestif` в production-коде.
51. `Document.Metadata` не является adapter-specific dump zone; retrieval result имеет один стабильный публичный shape.
52. Допустимые field names, labels и property keys заданы единым явным schema-contract, а не четырьмя скрытыми ASCII-only regexp в адаптерах.
53. Sentence segmentation в semantic pipeline не держится на скрытой ASCII-only эвристике и byte-based boundary logic.

~~~~~~~~~~~~
