---
id: 0008
title: "План реализации Task 8 (Скорректированный)"
status: done
priority: low
created: 2026-12-26
---

## Зачем

План реализации Task 8 (Скорректированный). Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

Лимиты разделены в [`c1ce1bf`](https://github.com/skosovsky/ragy/commit/c1ce1bf174c31fcc6894044fa5539b161887908e). В [TestPipelineGroupByWithBackendFetchLimit](../../retrieval/postprocess_test.go) десять документов образуют пять пар. При `TopK=3` и `FetchLimit=10` возвращаются три группы. При `FetchLimit=0` бэкенд отдаёт первые три документа, которые образуют две группы.

Источник `.cursor/docs/task8.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
> **Superseded:** old pipeline draft replaced by `retrieval/postprocessor_chain.go` + `retrieval.ExecutionPipeline`. See [README.md](../../README.md).

# План реализации Task 8 (Скорректированный)

## Цель

Разделить лимиты выборки из БД (`FetchLimit`) и финального результата пайплайна (`TopK`), чтобы гарантировать стабильный размер выдачи после работы post-processors (например, `GroupBy`), не ломая при этом контракты консистентности.

## Шаг 1. Обновление контракта RetrieveOptions

**Файл:** `ragy/retrieval/options.go`

- Добавить поле `FetchLimit int` в `RetrieveOptions`.
- Обновить метод `Validate()`:
  - проверить, что `FetchLimit >= 0`;
  - опционально: если `FetchLimit > 0 && FetchLimit < TopK`, возвращать ошибку, так как нет смысла запрашивать из базы меньше, чем хотим отдать в итоге.

## Шаг 2. Обновление Pipeline

**Файл:** `ragy/retrieval/postprocessor_chain.go` (post-processors) и `ragy/retrieval/orchestrator.go` / `execution.go` (`ExecutionPipeline[TIntent,TMeta,TExecMeta]`)

Перенести применение `TopK` в конец метода `Retrieve`.

Логика:

1. Вызов `backend.Retrieve(...)` (адаптеры теперь должны опираться на `FetchLimit`).
2. `applyMinSimilarity` (остается до процессоров).
3. Цикл `for _, processor := range p.processors { ... }`.
4. Новое место: `docs = applyTopK(docs, opts.TopK)` выполняется строго после всех процессоров.

## Шаг 3. Адаптация Backend-сторов (Adapters)

**Файлы:**

- `ragy/adapters/pgvector/store.go`
- `ragy/adapters/qdrant/store.go`
- `ragy/adapters/elasticsearch/elasticsearch.go`
- `ragy/adapters/neo4j/neo4j.go`

Изменить логику формирования лимита для базы данных.

Безопасный паттерн:

```go
limit := opts.FetchLimit
if limit <= 0 {
	limit = opts.TopK // fallback
}
// передать limit в SQL/Qdrant/ES/Neo4j запрос
```

## Шаг 4. Обновление тестов

**Файлы:** `ragy/retrieval/postprocess_test.go`, `ragy/retrieval/orchestrator_test.go`

Добавить тест-кейс:

- мок-адаптер возвращает 10 документов;
- процессор `GroupBy` склеивает их в 5;
- `TopK` установлен в 3;
- проверить, что на выходе ровно 3 документа.

## Ограничение по области изменений

- `ragy/ranking/ranking.go` и `ragy/ranking/ranking_test.go` оставить без изменений.
- Обратная совместимость не требуется (clear-break).

~~~~~~~~~~~~
