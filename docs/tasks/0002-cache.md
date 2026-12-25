---
id: 0002
title: "`ragy/cache` (Семантическое кэширование)"
status: done
priority: low
created: 2026-12-26
---

## Зачем

`ragy/cache` (Семантическое кэширование). Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/6206db65140eeeb7c7413765c858ecca9db5b3f0). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/docs/task2.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
> **Superseded:** Pre-Task-9 API (`VectorStore`, `Metadata[embedding]`). See [README.md](../../README.md).

# Техническое Задание: `ragy/cache` (Семантическое кэширование)

**Цель:** Создать универсальный интерфейс для семантического кэширования запросов, который прозрачно работает поверх любого `ragy.VectorStore` (pgvector, qdrant и др.) и позволяет оркестраторам (вроде `flowy`) обходить (short-circuit) вызовы LLM при совпадении намерений.

## Фаза 1: Интерфейсы (`ragy/cache/cache.go`)

Подпакет `cache` абстрагирует пользователя от `Document` и работает со строками (запрос → ответ).

- **SemanticCache**: `Get(ctx, query, threshold) (response string, hit bool, err error)` и `Set(ctx, query, response) error`.
- При промахе (нет результата или score < threshold) `Get` возвращает `("", false, nil)`; `err` задаётся только при реальных сбоях (ошибка embedder/store).
- Отдельная ошибка `ErrCacheMiss` не используется (идиоматичный Go: промах через `hit == false`).

## Фаза 2: Базовая реализация (`ragy/cache/vector.go`)

**VectorCache** использует `ragy.VectorStore` и `ragy.DenseEmbedder`.

**Контракт ragy:**

- **DenseEmbedder:** `Embed(ctx, texts []string) ([][]float32, error)` — один вектор на строку.
- **VectorStore.Search:** `Search(ctx, req SearchRequest) ([]Document, error)`, где `SearchRequest` содержит `Query`, `DenseVector`, `Limit`, `Filter` (например `filter.Equal("_cache_type", "semantic")`).
- **VectorStore.Upsert:** `Upsert(ctx, docs []Document) error`. Документ для dense-поиска должен иметь `Metadata[ragy.EmbeddingMetadataKey] = []float32`.

**Логика VectorCache:**

- **Get:** эмбеддинг запроса через `embedder.Embed(ctx, []string{query})`; поиск `store.Search(ctx, SearchRequest{Query: query, DenseVector: vecs[0], Limit: 1, Filter: filter.Equal("_cache_type", "semantic")})`; при отсутствии результатов или score < threshold — `("", false, nil)`; иначе возврат `results[0].Content`.
- **Set:** эмбеддинг запроса; ID документа — `hex.EncodeToString(sha256.Sum256([]byte(query)))` (дедупликация по exact query); документ с `Content: response`, `Metadata: _cache_type=semantic`, `_cache_query=query`, `ragy.EmbeddingMetadataKey=vec`; `store.Upsert(ctx, []Document{doc})`. Повторный `Set` для того же query перезаписывает запись.

## Фаза 3: Тестирование (`ragy/cache/vector_test.go`)

- Unit-тесты с моками и `testutil`: Hit, Miss (below threshold, empty store), изоляция кэша в смешанном store (`_cache_type=semantic`), пустой вектор (ошибка), контролируемый semantic stub (hit при одинаковом векторе для разных строк, miss при разном).
- Error-path: ошибка embedder, `len(vecs)==0`, ошибка Search, ошибка Upsert.
- OTel: обёртка `NewTracedSemanticCache` (тест без реального экспорта).

## Фаза 4: Документация

- **README:** секция Semantic Caching с примером `NewVectorCache` и `Get`; указание изоляции по `_cache_type=semantic` и перезаписи по тому же query.
- **INTEGRATION.md:** использование `ragy/cache`, контракт store (`EmbeddingMetadataKey`), трассировка.

## Реализовано

- Интерфейс `SemanticCache` без `ErrCacheMiss`; контракт промаха через `(_, false, nil)`.
- `VectorCache` с `DenseEmbedder` и `VectorStore`, фильтром `_cache_type=semantic`, ID = hex(sha256(query)).
- Константа `ragy.EmbeddingMetadataKey` и её использование в doc/adapter contract.
- Тесты: hit/miss, mixed store, empty vector, semantic stub, error-path, traced decorator.
- README и INTEGRATION обновлены под runtime-семантики (isolation, overwrite).

~~~~~~~~~~~~
