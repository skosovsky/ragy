---
id: 0005
title: "Валидация и точечная архитектурная чистка `ragy`"
status: done
priority: low
created: 2026-12-26
---

## Зачем

Валидация и точечная архитектурная чистка `ragy`. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

Отмена RRF реализована в [`ec8ce7c`](https://github.com/skosovsky/ragy/commit/ec8ce7c94aaa5fee5661f31fb8df4e2b64399566). С [`77f5a51`](https://github.com/skosovsky/ragy/commit/77f5a51ceb598d666d50b7622a31cef01d64427f) при отмене сохраняется частичный результат вместе с ошибкой. [Тесты RRF](../../retrieval/ranking_contract_test.go) проверяют отмену до запуска и на разных этапах слияния.

Источник `.cursor/docs/task5.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
> **Superseded:** Pre-Task-9 API (`SearchRequest`, slice-based `Merge`). See [README.md](../../README.md).

# ТЗ: Валидация и точечная архитектурная чистка `ragy`

**Статус валидации:** описание пересобрано по текущему состоянию репозитория на 2026-03-25.

**Проблема исходного ТЗ:** исходная версия ссылалась на старую структуру проекта и частично описывала состояние, которое уже достигнуто. В текущем репозитории нет `splitters/`, `rerankers/`, `interfaces.go` и `adapters/pgvector/options.go`; вместо них используются `chunking/`, `ranking/`, capability-specific пакеты и `documents.Store`.

**Цель:** не повторять уже выполненный clear-break, а зафиксировать актуальный scope и добить реальные незакрытые архитектурные хвосты без случайных breaking changes.

**Versioned audit record:** `docs/adr/0001-task5-audit.md`.

## Согласованные решения

1. **Публичный API не ломаем.**
   - `ranking.Merger` принимает `...retrieval.ResultSet[TMeta]` (Task 9); сигнатура `Merge(ctx, lists ...[]ragy.Document)` — **historical**, заменена на ResultSet API.
   - Любые изменения допускаются только внутри реализации и тестов.
2. **`pgvector` сохраняет текущие имена колонок.**
   - Остаются `attributes` и `vector`.
   - Архитектурная цель в этой зоне: отсутствие fat-options для переопределения колонок, а не косметическое переименование схемы.
3. **Подход смешанный.**
   - Этап 1 (`RRF`) — реальный code-change.
   - Этапы 2 и 3 (`chunking`, `pgvector`) — audit-only фиксация уже достигнутого состояния.
4. **Поведение при отмене `ctx` — fail-fast.**
   - `ReciprocalRankFusion.Merge` возвращает строго `nil, ctx.Err()`.
   - Partial result недопустим, потому что он математически искажает результат слияния.

## Что уже выполнено и не должно входить в активный scope

1. **Декомпозиция chunking уже сделана.**
   - Актуальный файл: `chunking/chunking.go`.
   - В коде уже выделены хелперы `splitIterative`, `processSplitTask`, `splitBySeparator`, `appendSplitPiece`, `semanticGroups`.
   - `//nolint:gocognit` по этим участкам отсутствует.
2. **Интерфейсы ranking уже сегрегированы.**
   - Актуальный файл: `ranking/ranking.go`.
   - В проекте уже существуют отдельные интерфейсы `ranking.QueryReranker` и `ranking.Merger`.
   - RRF уже моделируется как merger, а не как query-aware reranker.
3. **Lookup-контракты уже вынесены в отдельную capability.**
   - Актуальный файл: `documents/documents.go`.
   - Получение документов по ID уже живет в `documents.Store` через `FindByIDs`.
   - `EntityExtractor`, `HierarchyRetriever` и `FetchParents` в текущем коде отсутствуют.
4. **PGVector уже opinionated по схеме колонок.**
   - Актуальный файл: `adapters/pgvector/store.go`.
   - Адаптер уже использует фиксированные колонки `id`, `content`, `attributes`, `vector`.
   - Конфигурация идет через `Config{Table, Schema}`; option-setter API для колонок отсутствует.

## Активный scope

### Этап 1. Сделать RRF корректно context-aware
**Файлы:** `ranking/ranking.go`, `ranking/ranking_test.go`

**Проблема:** `ReciprocalRankFusion.Merge` принимает `context.Context`, но сейчас игнорирует его через сигнатуру `Merge(_ context.Context, ...)`. Это ломает ожидаемый контракт долгой CPU-bound операции и делает отмену таймаутов фиктивной.

**Шаги реализации:**
1. Перестать игнорировать `ctx` в `ReciprocalRankFusion.Merge`.
2. Добавить проверку `ctx.Err()`:
   - в начале `Merge`;
   - перед обработкой каждого входного списка;
   - внутри цикла обхода документов в `mergeList`.
   - перед финальной сборкой результата;
   - перед сортировкой и сразу после нее.
3. Сохранить текущий публичный интерфейс `ranking.Merger` без breaking changes.
4. При любом `ctx.Err() != nil` возвращать строго `nil, ctx.Err()`.
5. Добавить тесты на отмененный `ctx` и убедиться, что текущая merge-семантика не меняется.

### Этап 2. Зафиксировать, что chunking не требует повторного рефакторинга
**Файлы:** `chunking/chunking.go`, `chunking/chunking_test.go`

**Проблема:** исходное ТЗ требует рефакторинга, который в текущем коде уже выполнен. Повторный рефакторинг ради самого рефакторинга создает риск дрейфа поведения без архитектурной пользы.

**Шаги реализации:**
1. Считать этап audit-only.
2. Не вводить новый helper вроде `calculateSplitIndices`, если текущий набор чистых функций уже дает нужную тестируемость.
3. Если все же планируется дополнительная декомпозиция, она должна быть обоснована конкретной проблемой читаемости, покрытия или расширяемости.
4. Не менять внешнее поведение `Recursive`, `Markdown` и `Semantic` без отдельного кейса и тестов на регрессию.

### Этап 3. Не раздувать scope PGVector фиктивной оптимизацией
**Файлы:** `adapters/pgvector/store.go`, `adapters/pgvector/store_test.go`

**Проблема:** исходное ТЗ описывает удаление options API, которого уже нет, и требует "статический" UPSERT, хотя количество SQL placeholders зависит от размера батча и не может быть полностью константным.

**Шаги реализации:**
1. Считать этап audit-only.
2. Не вводить обратно option-setter API и не переписывать `Config{Table, Schema}`.
3. Не переименовывать публично используемые колонки `attributes` и `vector` в `metadata` и `embedding` без явного migration plan.
4. Любую микрооптимизацию SQL-рендеринга делать только при наличии понятного профита и отдельного бенчмарка.

## Явно вне scope

1. Возвращать в код `interfaces.go` или старые пакеты `splitters` / `rerankers`.
2. Создавать новый интерфейс `RankedListsMerger`, если текущий `ranking.Merger` уже покрывает задачу.
3. Удалять несуществующие типы вроде `EntityExtractor`.
4. Делать breaking change сигнатуры `Merge(ctx, lists ...[]Document)` в `Merge(ctx, [][]Document)` без отдельного решения по публичному API.
5. Переименовывать `documents.Store` или снова переносить lookup-операции между capability-пакетами.

## Definition of Done

1. `make lint` проходит во всех модулях workspace.
2. `go test -race ./...` проходит из корня workspace.
3. `ReciprocalRankFusion.Merge` уважает отмененный `ctx` и при отмене возвращает строго `nil, ctx.Err()`.
4. В `ranking` есть тесты на pre-canceled и mid-merge canceled context.
5. В описании задачи нет ссылок на отсутствующие в репозитории файлы, пакеты и интерфейсы.
6. Scope задачи не требует повторно "исправлять" то, что уже реализовано в `chunking`, `documents`, `ranking` и `adapters/pgvector`.

~~~~~~~~~~~~
