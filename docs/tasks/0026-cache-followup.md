---
id: 0026
title: "План исправлений для task2"
status: superseded
priority: low
created: 2026-12-26
---

## Зачем

План исправлений для task2. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

Семантический кеш из [`6206db6`](https://github.com/skosovsky/ragy/commit/6206db65140eeeb7c7413765c858ecca9db5b3f0) удалён в [`ec8ce7c`](https://github.com/skosovsky/ragy/commit/ec8ce7c94aaa5fee5661f31fb8df4e2b64399566). Старые конструкторы и обработка промаха больше не применяются. У [кеша результатов поиска](../../retrieval/cache.go) отдельный контракт с явным признаком попадания.

Источник `.cursor/plans/task2_final_fixes_9b8f8480.plan.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
---
name: task2 final fixes
overview: "Довести `ragy/cache` до идиоматичного и без-legacy контракта: cache miss не является ошибкой, убрать лишнюю backward-compat API-поверхность и синхронизировать код, тесты и документацию с текущим `.cursor/docs/task2.md`."
todos:
  - id: restore-bool-only-miss
    content: Вернуть контракт cache miss как ('', false, nil) и убрать публичную зависимость от ErrCacheMiss
    status: pending
  - id: sync-cache-tests
    content: Переписать miss-тесты под bool-only контракт, сохранив regression и empty-vector checks
    status: pending
  - id: remove-legacy-cache-api
    content: Убрать duplicate alias в traced cache API и синхронизировать doc.go/package comments
    status: pending
  - id: clean-task2-docs-drift
    content: Обновить README и INTEGRATION docs под выбранный контракт и текущий scope task2
    status: pending
isProject: false
---

# План исправлений для task2

## Findings

Критично:

- В `[cache/cache.go](cache/cache.go)`, `[cache/vector.go](cache/vector.go)` и `[cache/vector_test.go](cache/vector_test.go)` cache miss сейчас трактуется как `ErrCacheMiss`. Это конфликтует с уже выбранным целевым контрактом `("", false, nil)` и ломает естественный flowy-паттерн `if err != nil { ... }`, превращая штатный miss в псевдо-сбой.

Средний приоритет:

- В `[README.md](README.md)` semantic cache snippet всё ещё описывает miss через `cache.ErrCacheMiss`, то есть документация расходится с целевым API.
- В `[cache/traced.go](cache/traced.go)` есть duplicate API surface: `TracedSemanticCache(...)` и `NewTracedSemanticCache(...)`, где второй является только alias. Для проекта без требования обратной совместимости это лишняя legacy-style поверхность.
- В `[.cursor/docs/INTEGRATION.md](.cursor/docs/INTEGRATION.md)` осталась привязка к external follow-up по flowy. Это не ошибка ядра, но это stale-документация относительно текущего scope `task2.md`, где flowy-фаза больше не является частью задачи.

Низкий приоритет:

- Текущая core-реализация `task2` по существу завершена: интерфейс, `VectorCache`, unit-тесты и README-секция есть. Дальнейшие правки — это в основном API cleanup и устранение drift между кодом и документацией.

## Fix Strategy

### 1. Вернуть идиоматичный miss-контракт

- Обновить `[cache/cache.go](cache/cache.go)`: задокументировать `Get()` как `("", false, nil)` на miss.
- Обновить `[cache/vector.go](cache/vector.go)`: при `len(results) == 0` или `score < threshold` возвращать `("", false, nil)`.
- Удалить или де-публичизировать `ErrCacheMiss`, если он больше не нужен. Так как обратная совместимость не требуется, предпочтительно удалить sentinel из public API, а не сохранять его «на всякий случай».

### 2. Синхронизировать тесты с выбранным API

- Обновить `[cache/vector_test.go](cache/vector_test.go)`: miss-тесты должны ожидать `err == nil` и `hit == false`.
- Сохранить regression-test на cache isolation.
- Сохранить defensive-tests на empty vector как реальные error-scenarios, отличные от miss.

### 3. Убрать legacy-style API surface

- Принять только одно имя для traced-конструктора в `[cache/traced.go](cache/traced.go)`.
- Рекомендуемый вариант без легаси: оставить `NewTracedSemanticCache(...)` или `TracedSemanticCache(...)`, но не оба сразу.
- После выбора одного имени синхронизировать `[cache/vector_test.go](cache/vector_test.go)`, package comments и `[doc.go](doc.go)`.

### 4. Подчистить docs drift

- Обновить `[README.md](README.md)`: snippet semantic cache должен показывать обычный miss-path без `ErrCacheMiss`.
- Подправить `[.cursor/docs/INTEGRATION.md](.cursor/docs/INTEGRATION.md)`, чтобы не закреплять stale-следы старой flowy-фазы как часть текущего `task2` scope.

## Затрагиваемые файлы

- `[cache/cache.go](cache/cache.go)`
- `[cache/vector.go](cache/vector.go)`
- `[cache/vector_test.go](cache/vector_test.go)`
- `[cache/traced.go](cache/traced.go)`
- `[doc.go](doc.go)`
- `[README.md](README.md)`
- `[.cursor/docs/INTEGRATION.md](.cursor/docs/INTEGRATION.md)`


~~~~~~~~~~~~
