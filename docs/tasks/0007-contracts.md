---
id: 0007
title: "Модернизация контрактов RAG-библиотеки (Clear Break)"
status: done
priority: low
created: 2026-12-26
---

## Зачем

Модернизация контрактов RAG-библиотеки (Clear Break). Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

В [`833a782`](https://github.com/skosovsky/ragy/commit/833a782124330324a607b4d325146da911f6b711) введены типизированные метаданные и постобработка, в [`77f5a51`](https://github.com/skosovsky/ragy/commit/77f5a51ceb598d666d50b7622a31cef01d64427f) они включены в конвейер исполнения. Проверки охватывают [построение фильтров](../../filter/builder_test.go) и [группировку по селектору](../../retrieval/postprocess_test.go).

Источник `.cursor/docs/task7.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
> **Historical reference:** Pre-Task-11 API snapshot. Canonical contracts: [README.md](../../README.md), [INTEGRATION.md](INTEGRATION.md), [task10.md](task10.md), [task11.md](task11.md).

# Техническое Задание: Модернизация контрактов RAG-библиотеки (Clear Break)

## 1. Концепция и принципы

Данное техническое задание описывает радикальное обновление внутренней архитектуры и публичных контрактов библиотеки для работы с Retrieval-Augmented Generation (RAG). Библиотека позиционируется как строгий, независимый и универсальный фреймворк для извлечения знаний, работающий поверх любых векторных или гибридных хранилищ.

**Ключевые принципы релиза (Clear Break):**

1. **Нулевая обратная совместимость:** Удаление устаревших абстракций. Фреймворк проектируется "с чистого листа" в рамках своих интерфейсов.
2. **Строгая типизация (Generics):** Публичные retrieval/processing контракты не используют `map[string]any` для метаданных; `TMeta` задаёт хост-приложение (struct или map-like тип). `filter.RawAttributes` допустим только на границе хранения/адаптеров.
3. **Изоляция предметной области:** Библиотека ничего не знает о бизнес-логике хост-приложения, конкретных базах данных или моделях нейросетей.
4. **Инкапсуляция пайплайна:** Склейка чанков, дедупликация и реранжирование должны быть частью контракта библиотеки, а не перекладываться на плечи вызывающего кода.

---

## 2. Архитектурные изменения по модулям

### 2.1. Типизация данных и метаданных (Generics)

**Проблема:** Использование нетипизированных словарей для атрибутов документов приводит к ошибкам приведения типов и хрупкому коду на стороне приложения.
**Требования:**

* Внедрить обобщенные типы (Generics) для базовой модели документа.
* Метаданные (`TMeta`) должны передаваться и возвращаться строго в том виде, в котором их определило хост-приложение.
* **Целевой контракт:**
```go
// retrieval/document.go
type Document[TMeta any] struct {
    ID      string
    Content string
    Score   float64
    Meta    TMeta
}

// retrieval/backend.go
type Backend[TIntent, TMeta any] interface {
    Retrieve(ctx context.Context, req Query[TIntent]) (ResultSet[TMeta], error)
}
```



### 2.2. Изоляция параметров поиска (Search Options)

**Проблема:** Смешивание параметров настройки алгоритма поиска (например, минимальный порог схожести) с доменными фильтрами (например, ID автора) в едином дереве выражений.
**Требования:**

* Выделить системные параметры векторного/гибридного поиска в отдельную структуру `RetrieveOptions`.
* **Целевой контракт:**
```go
// retrieval/options.go
type RetrieveOptions struct {
    TopK          int
    MinSimilarity float64
    HybridWeight  float64
    Filters       filter.Condition
    Vector        []float32
}
```



### 2.3. Инкапсуляция построения фильтров (Filter Builder)

**Проблема:** Экспорт низкоуровневого внутреннего представления (IR / AST) заставляет приложение писать адаптеры и обходчики (walkers) для создания простых запросов.
**Требования:**

* Скрыть внутреннее дерево AST/IR от публичного API.
* Предоставить безопасный, строго типизированный паттерн Builder (Fluent API) для конструирования доменных фильтров.
* **Целевой контракт:**
```go
// filter/builder.go — filter.Eq, filter.In, filter.NotEq
builder, _ := filter.NewBuilder(schema)
cond, err := filter.Eq(filter.In(builder, category, "docs", "articles"), tenant, "acme").Build()
// adapters read cond.IR()
```

### 2.4. Пайплайн постобработки (Post-Processing & Reducers)

**Проблема:** Библиотека возвращает "сырые" чанки, вынуждая приложение самостоятельно писать логику дедупликации, группировки по исходным документам и ограничения результатов.
**Требования:**

* Внедрить механизм расширяемых процессоров (Post-processors), которые применяются к результатам до их возврата вызывающему коду.
* Библиотека должна предоставлять "из коробки" базовые реализации для частых сценариев RAG.
* **Реализация:** `retrieval/postprocess.go` — `GroupBy`, `TopPerGroup`, `Rerank`, `DefaultMergeStrategy`; оркестрация в `retrieval/pipeline.go`.



---

## 3. Критерии приемки (Definition of Done)

1. **Type Safety:** В публичных контрактах `Backend`, `ExecutionPipeline`, `Document[TMeta]`, и `PostProcessor` отсутствует использование `map[string]any` для доменной meta (допустимы `filter.RawAttributes` на storage boundary и документированные wire-исключения в README).
2. **Encapsulation:** Структуры внутреннего AST (IR) не требуются для выполнения базовых операций поиска и скрыты за `FilterBuilder`.
3. **Pipeline Completeness:** Текущий контракт принимает `Query[TIntent]`, выполняет поиск через `ExecutionPipeline.Execute`, опционально пост-обработку и возвращает `RetrievalResult[TMeta, TExecMeta]`.
4. **Zero Domain Knowledge:** В библиотеке отсутствуют захардкоженные имена полей (например, `source_uri` или `category`), вся маршрутизация и группировка выполняется через передаваемые функции-селекторы или абстрактные ключи.

---

## 4. Реализация (code review fixes)

### 4.1. Единый typed document

- Корневой `ragy.Document`, `Attributes`, `Chunk` удалены из публичного API.
- Базовый контракт: `retrieval.Document[TMeta]` во всех retrieval/processing путях (`chunking`, `ranking`, `graph`, adapters).
- Граница хранения: `filter.RawAttributes` — только для decode/encode в адаптерах, не для прикладного кода.

### 4.2. Capability-контракты

- `dense`, `lexical`, `tensor`, `documents` — retrieval-first typed модель (`Index`, `Backend`, `Store` с `[TMeta]`).
- Удалены переходные searcher/request интерфейсы.

### 4.3. Filter encapsulation

- Пользовательский путь: `filter.NewBuilder` → `Eq`/`In`/`NotEq` → `Build()`.
- Публичный bypass `MustCondition` удалён; IR доступен адаптерам только через `Condition.IR()`.

### 4.4. Pipeline validation

- `retrieval.NewExecutionPipelineBuilder` валидирует каждый документ после backend retrieve и после каждого post-processor (`ID`, `Score` invariants).
- Негативные тесты в `retrieval/orchestrator_test.go` и `retrieval/postprocessor_chain_test.go`.

### 4.5. Neo4j на retrieval-контракте

- `adapters/neo4j.Store[TMeta]` реализует `Retrieve(ctx, Query[struct{}])` и проецирует узлы обхода в `[]Document[TMeta]`.
- Graph-параметры: `RetrieveOptions.Graph` (`GraphOptions`: seeds, direction, depth, node/edge filters, page).
- Сохранена совместимость с `graph.Store[TMeta]` для upsert/traversal.

### 4.6. Адаптеры и observability

- `pgvector`, `qdrant`, `elasticsearch` — typed `Store[TMeta]` + `Retrieve`, decode в `TMeta` через schema.
- `lexical.Backend[TMeta]` — typed lexical capability; реализует `adapters/elasticsearch`.
- `adapters/observability/otel` — retrieval minimum: `WrapBackend[TIntent, TMeta]`, `WrapExecutionPipeline`. Additional `Wrap*` helpers (`WrapDenseEmbedder`, `WrapGraphStore`, `WrapDocumentStore`, `WrapQueryReranker`, `WrapMerger`, …) remain for non-retrieval capabilities.
- Adapter-level unit tests: struct decode для `Retrieve` и `FindByIDs` (pgvector/qdrant/elasticsearch).
- Cross-package contract suites: struct-based в `internal/contracttest/structmeta.go`, `indexes.go`, `graph.go`, `rerank.go`, `codec.go`; прогон через `testutil`.

### 4.7. Проверка

```bash
go test ./...
go build ./...   # examples/resilience
```

---

## 5. Доработки после второго code review

### 5.1. Compatibility API

- Удалён alias `ClampRelevance`; используется только `ClampScore`.

### 5.2. Filter surface

- DSL-узлы (`expr`, `equal`, `all`, …) и `normalize` — internal API пакета `filter`.
- Публичный путь построения фильтров: `NewBuilder` → `Eq`/`In`/`NotEq` → `Build()`.

### 5.3. Negative coverage

- `retrieval/postprocessor_chain_test.go`: invalid `Score` от backend, invalid output post-processor.
- Адаптеры pgvector/qdrant/elasticsearch: negative struct-decode тесты.
- `internal/contracttest/structmeta.go` + `testutil/structbackend.go`: struct-based contract suites.

---

## 6. Доработки после третьего code review

### 6.1. Lexical capability

- `lexical.Backend[TMeta]` объединяет `retrieval.Backend[struct{}, TMeta]` и `Schema()`; `adapters/elasticsearch` реализует typed lexical backend.

### 6.2. Filter runtime path

- Публичный `EmptyCondition()` удалён; пустой фильтр получают через `Builder.Build()` без предикатов.
- Zero-value `filter.Condition{} в option-структурах означает «без фильтра».

### 6.3. Negative coverage

- `retrieval/postprocessor_chain_test.go`: invalid `Score` после post-processor.
- `FindByIDs` struct decode позитив/негатив в pgvector/qdrant adapter tests.

~~~~~~~~~~~~
