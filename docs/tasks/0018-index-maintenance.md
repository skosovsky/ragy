---
id: 0018
title: "TASK-18. Масштаб embedded retrieval и bounded lifecycle history"
status: done
priority: low
created: 2026-12-26
---

## Зачем

TASK-18. Масштаб embedded retrieval и bounded lifecycle history. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/13c37b67689be736bb05d575b41f2446d2b90c50). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/task/task18.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# TASK-18. Масштаб embedded retrieval и bounded lifecycle history

Статус: TODO. Приоритет: P2. Зависимости: TASK-13; embedding contracts согласовать с TASK-15.
Обязательны [общие условия](README.md#общий-контракт-выполнения).

## Результат

У локальных реализаций известны и измерены стоимость запросов, пределы памяти и хранения. Устранены очевидные лишние полные копии/перестроения; долгоживущий namespace имеет явный безопасный путь обслуживания history. Scope, snapshot semantics и cleanup correctness не ослаблены ради скорости.

## Основание в коде

- `lexical/bm25.go`: `recomputeAvgLength` проходит все длины после обновлений; `snapshotLocked` копирует весь corpus/postings для чтения.
- `lexical/managed/read.go`: на каждом Retrieve строится новый `NewBM25Snapshot` из admitted records.
- `graph/managed/read.go`: сначала материализуется admitted view; обход рассматривает edges. Result limits сами по себе не ограничивают стоимость построения view.
- `dense/persistent/query_unix.go`: exact scan; `tensor/persistent/query_unix.go`: exact MaxSim внутри candidates. Это честные algorithm profiles, не ошибки отсутствия ANN.
- `lifecycle/filestore/store_unix.go`: каждый CAS читает/сериализует весь snapshot; достижение maxSnapshotBytes прекращает новые mutation.
- `lifecycle/manifest.go`, `lifecycle/store.go`, `lifecycle/cleanup.go`: history содержит identity, публикации и reconciliation state; удалять её как обычный cache нельзя.

## Целевой контракт и работа

1. До оптимизаций зафиксировать benchmark workload: corpus sizes, documents/terms/edges, updates, concurrency, scope selectivity, pinned revisions, filesystem и Go version. Измерять allocations/bytes, CPU, latency и размер snapshot; не выдумывать абсолютный SLO без workload.
2. Убрать повторный полный пересчёт средней длины BM25 через корректную aggregate statistics. Перепроектировать read snapshots так, чтобы редкий term query не копировал весь postings corpus. Сохранить atomic rebuild, immutable reader view и score correctness.
3. Устранить безусловную per-request rebuild managed BM25: переиспользование допустимо только по полному identity scope/publication/config и при повторных freshness gates. Нельзя вычислять статистику запрещённых документов под видом scoped snapshot. Capacity/eviction должны быть явными и bounded.
4. Для graph traversal использовать подходящее индексирование admitted edges и явно ограничить/описать pre-traversal scan. MaxNodes/MaxEdges не выдавать за полный CPU/memory bound. Проверить correctness на cycles, private bridges, conflicts и shared supports.
5. Определить storage-local maintenance contract для lifecycle history: защищённые pins, active/unknown jobs, reuse/idempotency identities и cleanup fences; host явно разрешает retirement. Реализовать безопасный bounded путь compaction/segmentation либо замену filestore формата в пределах local filesystem profile. Точный алгоритм выбрать после модели ссылок и benchmark, не добавлять distributed storage.
6. Maintenance не удаляет source payload и не отменяет authority/retention решения. Выбранный формат либо сохраняет нужную identity, либо явно инвалидирует старый handle; никогда не переиспользует его для других данных. Crash/CAS conflicts не оставляют полусостояния.
7. Опубликовать actual capability/scale matrix: volatile lexical/graph, persistent dense/tensor, exact scan и candidate-only MaxSim, local flock/fsync профиль. Не обещать ANN, distributed transactions или автоматическое восстановление volatile corpus.

## Приёмка

- [ ] Before/after benchmark воспроизводим; показаны allocations/latency и scaling curves, а не одна удачная цифра.
- [ ] BM25 bulk build не выполняет полный проход docLengths на каждый insert; редкий query не копирует весь postings index.
- [ ] Повторный managed read одной допустимой версии не перестраивает безусловно индекс; scope/revision changes и revoke не используют чужой snapshot.
- [ ] Graph оптимизация сохраняет scope-before-traversal и provenance, а стоимость admission явно измеряется.
- [ ] Maintenance переживает restart/crash, concurrent CAS и active cleanup; live pin/unknown operation/незавершённая работа не удаляются.
- [ ] Без разрешённого retirement превышение capacity даёт явный диагностируемый отказ, не auto-delete и не silent data loss.
- [ ] Persistent tests и adversarial concurrent suites проходят `-race`; документация содержит реальные пределы и правила reindex/maintenance.

## Границы

Никакого scheduler, фонового GC, managed database service и универсального ANN engine. External store adapter может оставаться правильным выбором для большого corpus; библиотека обязана честно описывать пределы своего local профиля.

~~~~~~~~~~~~
