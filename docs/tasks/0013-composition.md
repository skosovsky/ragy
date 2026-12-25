---
id: 0013
title: "TASK-13. Единые контракты retrieval и прозрачная композиция"
status: done
priority: medium
created: 2026-12-26
---

## Зачем

TASK-13. Единые контракты retrieval и прозрачная композиция. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/87ad47ae3c64f2babc0bf7f2e6c9c5ed0ee072a1). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/task/task13.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# TASK-13. Единые контракты retrieval и прозрачная композиция

Статус: TODO. Приоритет: P1. Зависимости: нет.
Обязательны [общие условия](README.md#общий-контракт-выполнения).

## Результат

Добавление cache, tracing или projection сохраняет admission и семантику результата backend. Fusion не завышает relevance из-за дублей; graph readers сохраняют точную identity и provenance выбранной версии.

## Основание в коде

- `retrieval/access.go`: `ReadCapabilityProvider`, `PublicationAdmission`, `PrepareRead`, `admitBackendRead`. Partial pin требует отдельного интерфейса.
- `retrieval/cache.go`: `CachedBackend` forwards schema/capabilities, но не publication admission. `retrieval/backend.go`: `ProjectedBackend` уже имеет forwarding.
- `adapters/observability/otel/otel.go`: `RequestBackend` предоставляет только `Retrieve`; scoped/pinned admission теряется после wrapping.
- `retrieval/rrf.go`: `mergeList` добавляет вклад для каждого элемента; `NewResultSet` не гарантирует уникальность merge keys.
- `graph/managed/basis.go`: release удаляет единственную память о basis ID; тот же ID можно снова связать с другими фактами.
- `graph/managed/read.go`: `supports` ищет artifact reference по всем manifest targets и возвращает первое совпадение. Этот риск дополнительно подтвердить regression test с одинаковым ref в двух targets.
- `retrieval/execution.go`: fan-out передаёт shallow copies request/execution state; ownership ссылочной BYOT metadata должно быть явно определено.

## Целевой контракт и работа

1. Зафиксировать минимальный согласованный capability/admission contract для leaves и decorators. Изменение интерфейсов разрешено; не заставлять backend объявлять гарантии, которых он не имеет. Unsupported остаётся отличимым от denial, protection errors не становятся rescue/fallback.
2. Обновить cache, projected и OTel wrappers и все остальные поставляемые decorators. Неподдерживаемая capability остаётся неподдерживаемой независимо от порядка обёрток. Проверять не только методы, но и реальный preflight через pipeline.
3. В RRF учитывать один вклад merge key на входной список, по его лучшей исходной позиции. Повторы сохраняют source supports/score observations без повторного голоса. Конфликтующие payloads не скрывать dedup. Вклад того же документа из другого списка остаётся отдельным голосом.
4. Исправить identity host basis: после release старый reader остаётся unavailable и не начинает читать новые факты по прежнему handle. Выбрать явный identity/retention contract; если нужен новый handle/generation, заменить API целиком. Не обещать durable identity для volatile adapter без соответствующего хранилища.
5. Привязать graph support lookup к конкретному target и artifact reference. Порядок targets в manifest не должен менять provenance.
6. Зафиксировать ownership parallel branches: inputs immutable либо branch-owned snapshot через host clone port. Исключить обещание deep copy при копировании struct со slices/maps. Не вводить reflection-based cloning доменных типов.

## Приёмка

- [ ] Plain backend, cache, tracing, projection и их перестановки одинаково проходят supported scoped/current/complete-pin/partial-pin reads.
- [ ] Исключённый target, чужой scope, revoked binding, missing retained revision и unsupported capability не вызывают payload I/O; cache hit не обходит freshness.
- [ ] RRF `[A,B,B]` сохраняет преимущество A; межсписочный consensus повышает B; conflicting payload всё ещё отвергается; supports не теряются.
- [ ] `Set(A) → release → Set(B)` с тем же внешним ID не подменяет данные старого reader; выбранная семантика закреплена тестом.
- [ ] Два targets с одинаковым reference и разными supports не смешивают provenance; перестановка targets не меняет результат.
- [ ] Public conformance проверяет custom backend с пользовательским struct metadata; concurrent composition проходит `-race`.
- [ ] Старые заменённые signatures/aliases удалены; consumers обновлены во всех затронутых модулях.

## Проверка и границы

Добавить AAA regressions в retrieval и graph/managed, расширить `contracttest` и внешний consumer в `examples/conformance/joint_read`, проверить отдельный OTel-модуль. Не внедрять IAM, общий wrapper framework или новые telemetry fields — последние принадлежат TASK-17.

~~~~~~~~~~~~
