---
id: 0011
title: "явный route graph, execution result envelope и plan binding"
status: done
priority: low
created: 2026-12-26
---

## Зачем

явный route graph, execution result envelope и plan binding. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/b6298eeaadcea64796994f2796d2f87deda5bdaa). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/docs/task11.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# Техническое задание: явный route graph, execution result envelope и plan binding

## 1. Контекст

После выноса retrieval request, planner и artifact contracts в `ragy` в приложениях все еще может оставаться теневой orchestration слой вокруг route-aware fallback graph, execution-side metadata и позднего связывания plan-derived filters.

`ragy` должна оставаться универсальной библиотекой в своих границах:

- без импорта типов приложений или соседних библиотек;
- без hardcoded доменных маршрутов, keyword taxonomies и runtime-правил;
- с Bring Your Own Types для intent, request metadata, route, diagnostics и side outputs.

Обратная совместимость не требуется. Если для чистого публичного контракта нужен clear break, его нужно делать.

---

## 2. Цель

Убрать необходимость:

- собирать route-specific fallback graph в сервисном коде приложения;
- возвращать executed route, branch trace и side outputs через мутацию request metadata;
- разрывать retrieval pipeline на внешние шаги только ради plan-derived binding filters/options.

После реализации route dispatch, execution metadata и позднее plan binding должны жить внутри явных контрактов `ragy`, а не в application-side orchestration.

---

## 3. Scope

### 3.1 In scope

1. First-class typed route-switch graph для retrieval pipeline.
2. Typed retrieval result envelope с execution metadata и diagnostics.
3. Plan binding stage между planning и retrieval execution.
4. Route-aware fallback/rescue semantics и branch trace.
5. Тесты и документация для новых контрактов.

### 3.2 Out of scope

- Доменные enum, keyword rules, медицинские/commerce/catalog категории и иные application-specific классификаторы.
- Привязка к конкретному agent/runtime framework.
- Указание dependency versions.
- Сохранение совместимости со старыми pipeline return contracts, если они мешают чистому API.

---

## 4. Архитектурные требования

### 4.1 Typed route-switch graph

Текущий набор route/fallback/conditional nodes недостаточен, если приложению нужно один раз вычислить route decision и затем декларативно описать route-specific ветви, fallback edges и default behavior.

Требования:

- Ввести first-class route-switch contract или builder для retrieval graph.
- Route switch должен:
  - принимать typed request и planned query;
  - вычислять route decision ровно один раз на execution;
  - выбирать child branch по typed route key;
  - поддерживать `Case(route, node)`, `Default(node)` или эквивалентный декларативный API.
- Поверх route graph должны декларативно задаваться:
  - fallback on empty result;
  - conditional fallback;
  - rescue branch при ошибке;
  - aggregate branch при необходимости.
- Route diagnostics и executed branch path должны фиксироваться как часть execution result, а не теряться внутри node chain.
- `ragy` не должна знать конкретные route names, ключевые слова или бизнес-правила; только generic contracts `TRoute`, `TSignal`, `TPredicate`, `TExecMeta`.

### 4.2 Retrieval result envelope

Текущий pipeline return contract ограничен `ResultSet[TMeta]`. Этого недостаточно, если приложению нужны executed route, branch trace, planner diagnostics или typed side outputs без мутации request metadata.

Требования:

- Ввести typed retrieval result envelope поверх `ResultSet`.
- Envelope должен уметь нести:
  - `ResultSet[TMeta]`;
  - executed route или route decision summary;
  - branch trace / execution path;
  - planner and route diagnostics;
  - typed side outputs;
  - optional execution metadata summary.
- Nodes/backends должны публиковать side outputs через typed result channel/envelope, а не через pointer fields внутри request metadata.
- Финальный дизайн должен сохранять строгую типизацию и не превращать public API в unstructured `map[string]any`.
- Если для этого требуется заменить pipeline return type или ввести новый основной pipeline contract, выбирать чистый public API даже ценой breaking change.

Ожидаемая форма API может отличаться, но должна сохранять смысл:

```go
type RetrievalResult[TMeta, TExecMeta any] struct {
	ResultSet   ResultSet[TMeta]
	Executed    TExecMeta
	Diagnostics []Diagnostic
	BranchTrace []BranchStep
}
```

Финальный дизайн может разделить route summary, diagnostics и side outputs на несколько typed полей, если это делает контракт чище.

### 4.3 Plan binding stage

Планирование само по себе уже может быть first-class stage, но приложению также нужен официальный этап, где по `Request + PlannedQuery` можно связать поздние filters/options/metadata, не разрывая pipeline наружу.

Требования:

- Ввести `PlanBinder`, `RequestBinder` или аналогичный contract.
- Binder должен получать typed request и planned query.
- Binder должен иметь возможность:
  - обновить `RetrieveOptions`;
  - добавить или заменить typed request metadata;
  - зафиксировать binder diagnostics;
  - подготовить route/execution metadata seed, если это нужно downstream nodes.
- Binder stage должен выполняться внутри pipeline после planner и до retrieval execution.
- Request с уже готовым `Plan` должен по-прежнему позволять binder stage без повторного планирования.
- Planner, binder и route switch должны работать как единая declarative pipeline contract, а не как набор внешних ручных шагов.

### 4.4 Route-aware fallback semantics

Нужен единый контракт для fallback graph, который зависит не только от пустого результата, но и от выбранного route, policy flags и typed execution signals.

Требования:

- Fallback/rescue contracts должны уметь читать:
  - typed request;
  - planned query;
  - executed route;
  - текущий `ResultSet`;
  - typed execution signals.
- Должна быть возможность выразить:
  - fallback только для конкретных routes;
  - fallback только при пустом результате;
  - fallback по условию из execution metadata;
  - default branch без дополнительного service-layer router.
- Branch trace должен однозначно отражать, какие ветви были выбраны, пропущены, fallback-нуты или rescue-нуты.

### 4.5 Public API cleanup

Удалить или заменить публичные контракты, которые вынуждают приложение собирать orchestration outside of `ragy`:

- pipeline APIs, возвращающие только `ResultSet`, если для полноценных execution contracts нужен result envelope;
- public patterns, где side outputs передаются только через mutable request metadata;
- route helpers, которые не позволяют декларативно выразить route-aware switch graph;
- planner entrypoints, которые заставляют пользователя вручную делать `plan -> bind -> retrieve` вне pipeline.

Если нужны transitional adapters внутри репозитория, они не должны рекламироваться как основной public API.

---

## 5. Definition of Done

1. Retrieval pipeline поддерживает first-class typed route-switch graph с route-specific branches и fallback semantics.
2. Route decision вычисляется один раз и переиспользуется внутри execution.
3. Pipeline возвращает typed retrieval result envelope с branch trace, diagnostics и side outputs.
4. Request metadata больше не нужно мутировать ради executed route, branch trace или других execution-side данных.
5. Plan binder stage позволяет поздно связать filters/options/request metadata без внешнего `plan -> retrieve` split.
6. README и integration docs показывают новый end-to-end flow без application-side orchestration костылей.
7. Старые public contracts удалены или relegated to internal-only, если они мешают чистому API.
8. Все тесты проходят через `make test`.

---

## 6. Release policy

- Если изменение ограничится документацией, тестами или внутренними уточнениями без изменения публичных retrieval contracts, выкатывать через `make release-patch`.
- Если меняются pipeline return types, route graph contracts, binder stages или semantics execution metadata, выкатывать через `make release-break`.

Ожидаемый путь для этого task: `make release-break`, потому что route-switch graph, result envelope и binder stage затрагивают основной public retrieval API.

---

## 7. Issue closeout requirement

После реализации GitHub issue #2 закрывается.

В closing comment нужно указать:

1. Какой task реализован.
2. Какие новые `ragy` contracts заменяют прежний application-side orchestration слой.
3. Что авторам issue теперь нужно изменить в своем коде:
   - заменить ручной service-layer route graph на declarative route-switch graph внутри retrieval pipeline;
   - перестать возвращать executed route, branch trace и side outputs через mutable request metadata и читать их из retrieval result envelope;
   - заменить внешний `plan -> bind filters/options -> retrieve` split на binder stage внутри pipeline;
   - обновить custom backends, nodes и tests под новые pipeline/result contracts.
4. Какой release command использован.

Closing comment не должен ссылаться на конкретные приложения или соседние библиотеки. Он должен описывать только новые контракты `ragy` и migration steps для пользователей библиотеки.

~~~~~~~~~~~~
