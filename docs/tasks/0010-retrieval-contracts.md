---
id: 0010
title: "явные retrieval-контракты без application leaks"
status: done
priority: low
created: 2026-12-26
---

## Зачем

явные retrieval-контракты без application leaks. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/e91ea888256c65bbbd76c763a9b122b9c56b88e2). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/docs/task10.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# Техническое задание: явные retrieval-контракты без application leaks

## 1. Контекст

GitHub issue #1 описывает один общий дефект: приложение вынуждено держать рядом с `ragy` теневой слой retrieval orchestration. В этот слой уехали request metadata, query planning, route decisions, score normalization, chunk identity и сборка prompt-safe контекста.

`ragy` должна оставаться универсальной библиотекой. Она может использоваться рядом с другими библиотеками и приложениями, но не должна импортировать их типы, правила, доменную модель или runtime-соглашения. Все новые контракты проектируются через Bring Your Own Types: пользователь передает свои intent/meta/policy types, а `ragy` дает типизированные границы и предсказуемую семантику.

Обратная совместимость не требуется. Если чистый публичный контракт требует удаления старого интерфейса, делаем clear break.

---

## 2. Цель

Убрать необходимость передавать retrieval-состояние через неявные side channels и сервисные костыли.

После реализации приложение должно описывать retrieval workflow через явные типизированные контракты `ragy`, а не через:

- значения, спрятанные в execution context;
- prebuilt plans, прокинутые вне retrieval API;
- ручные keyword routers в сервисном слое;
- искусственные score values для rank-only источников;
- ручную починку chunk identity после splitter;
- самодельную сборку retrieval context для prompt/runtime слоя.

---

## 3. Scope

### 3.1 In scope

1. Типизированный retrieval request/envelope, доступный pipeline nodes и backend adapters.
2. First-class query planning stage: исходный query -> planned query.
3. Declarative routing stage: intent derivation и route predicates внутри retrieval graph.
4. Score contract для rank-only и score-bearing результатов.
5. Chunk identity/source projection policy для storage-ready documents.
6. Retrieval context artifact: безопасный, бюджетируемый, source-aware результат для downstream prompt/render слоя.
7. Тесты и документация для всех новых контрактов.

### 3.2 Out of scope

- Импорт типов из приложений или соседних библиотек.
- Требование конкретного внешнего runtime, executor, agent framework или prompt framework.
- Автоматическая бизнес-классификация доменных интентов.
- Сохранение совместимости со старыми retrieval backend signatures.
- Указание dependency versions.

---

## 4. Архитектурные требования

### 4.1 Retrieval request/envelope

Текущий backend contract получает только query text и options. Из-за этого request metadata уходит в side channels. Нужно сделать request явным.

Требования:

- Ввести типизированный request/envelope, который несет:
  - исходный текст запроса;
  - typed intent;
  - typed request metadata;
  - retrieve options;
  - optional planned query.
- Backend/node path должен получать request целиком, а не только text/options.
- Старый backend contract, принимающий только строку и options, удалить или оставить только как internal adapter shim для миграции внутри репозитория.
- Execution context остается только для cancellation, deadlines и tracing values, но не для business retrieval state.

Ожидаемая форма API может отличаться, но должна сохранять смысл:

```go
type Request[TIntent any, TMeta any] struct {
	Text    string
	Intent  TIntent
	Meta    TMeta
	Options RetrieveOptions
	Plan    *PlannedQuery[TIntent]
}

type Backend[TIntent any, TDocMeta any] interface {
	Retrieve(ctx context.Context, req Request[TIntent, any]) (ResultSet[TDocMeta], error)
}
```

Финальный дизайн должен избегать `any` там, где можно сохранить полную типизацию без ухудшения ergonomics.

### 4.2 Query planning

Query expansion, time windows, filters and cacheable decisions должны стать first-class stage, а не prebuilt side data.

Требования:

- Ввести `QueryPlanner` contract.
- Planner должен принимать typed request и возвращать typed planned query.
- Planned query должен поддерживать:
  - normalized query text;
  - optional expanded query text;
  - typed filters;
  - optional time/range constraints через универсальный range contract;
  - planner diagnostics для observability и тестов.
- Pipeline должен уметь запускать planner до retrieval graph.
- Planner result должен быть доступен route predicates и backend adapters через request/envelope.
- Планирование должно быть cacheable: одинаковый input request может переиспользовать prepared plan без повторной expansion.

### 4.3 Declarative route planning

Роутинг по keyword heuristics не должен жить в сервисном слое приложения.

Требования:

- Добавить typed route planner или classifier node.
- Route predicates должны читать request/envelope и planned query.
- Predicate/result должны быть generic: `TIntent`, `TRoute`, `TSignal`, без доменных enum внутри `ragy`.
- Pipeline graph должен позволять выразить:
  - route-specific retrieval branch;
  - fallback branch при пустом результате;
  - rescue branch при ошибке и пустом результате;
  - aggregate branch для нескольких источников;
  - explicit gate для optional branches.
- Нельзя добавлять hardcoded keywords, языки, медицинские/каталожные/коммерческие категории или другие доменные правила.

### 4.4 Score and rank contract

Rank-only источники не должны получать искусственные relevance scores только потому, что текущая модель требует число.

Требования:

- Разделить score-bearing и rank-only результат.
- В `ResultSet` или `Document` добавить явную модель score state:
  - score present;
  - score absent but rank/order present;
  - score normalized by explicit policy.
- Ввести `ScorePolicy` / `RankToScoreNormalizer` как явный, настраиваемый компонент.
- По умолчанию `ragy` не должна выдумывать score из позиции.
- Merge/rerank contracts должны явно описывать поведение при смешивании scored и rank-only источников.
- Тесты должны фиксировать, что rank-only source не превращается в scored source без выбранной policy.

### 4.5 Chunk identity and source projection

Splitter output не должен требовать ручной дозаписи source uri, chunk index, total chunks, tenant/category и storage id в приложении.

Требования:

- Ввести `SourceDescriptor[TSourceMeta]` или аналогичный универсальный descriptor.
- Ввести `ChunkIdentityPolicy`, которая отвечает за:
  - stable chunk id;
  - source id;
  - chunk index;
  - total chunks;
  - merge key;
  - storage id projection.
- Ввести metadata projector, который переносит source-level data в typed document meta без `map[string]any`.
- Splitter/chunking pipeline должен уметь вернуть storage-ready `Document[TMeta]`.
- Identity policy должна быть конфигурируемой пользователем и не знать доменные поля приложения.

### 4.6 Retrieval context artifact

`ragy` не должна останавливаться только на raw docs, если downstream layer ожидает безопасный retrieval context with provenance and budget.

Требования:

- Ввести `RetrievalContextArtifact[TMeta]`.
- Artifact должен содержать:
  - ordered source snippets;
  - source metadata;
  - provenance;
  - score/rank state;
  - budget accounting;
  - untrusted-data boundary marker;
  - diagnostics.
- Ввести renderer contract, который превращает `ResultSet` в artifact.
- Renderer должен быть configurable:
  - budget;
  - snippet extraction;
  - source formatting;
  - dedup/merge behavior;
  - policy for untrusted content.
- Renderer не должен зависеть от конкретного prompt/runtime framework.
- Приложение должно иметь возможность inject artifact как structured value или rendered text.

---

## 5. Public API cleanup

Удалить или заменить публичные интерфейсы, которые мешают clear contract:

- backend retrieve signatures, где request распадается на `query string + options`;
- публичные paths, где business retrieval state можно передать только через execution context;
- обязательный numeric score для источников, где есть только order/rank;
- chunking APIs, которые теряют source identity и требуют post-split mutation;
- helpers, которые делают доменный routing через строки или неявные side effects.

Если нужен transitional adapter внутри репозитория, он не должен рекламироваться как основной public API.

---

## 6. Definition of Done

1. Backend/node retrieval path принимает typed request/envelope целиком.
2. Execution context больше не используется для business retrieval state в tests/examples.
3. Query planner stage покрыт unit tests и pipeline integration tests.
4. Route planner/predicate contracts позволяют собрать route graph без service-layer switch/router.
5. Rank-only results представлены без fake scores; score normalization возможна только через explicit policy.
6. Chunking pipeline умеет возвращать storage-ready documents через source descriptor и identity policy.
7. Retrieval context artifact покрывает budget, provenance, source metadata и untrusted-data boundary.
8. README и integration docs показывают новый end-to-end flow без упоминания внешних библиотек.
9. Старые public contracts удалены или помечены internal-only, если нужны для адаптации внутри репозитория.
10. Все тесты проходят через `make test`.

---

## 7. Release policy

- Если изменение ограничится внутренними уточнениями, документацией, тестами или non-breaking extension поверх текущих контрактов, выкатывать через `make release-patch`.
- Если меняются public retrieval/chunking/result contracts, backend signatures или semantics score/rank, выкатывать через `make release-break`.

Ожидаемый путь для этого task: `make release-break`, потому что request envelope, score/rank semantics и backend signatures являются существенными public API changes.

---

## 8. Issue closeout requirement

После реализации GitHub issue #1 закрывается.

В closing comment нужно указать:

1. Какой task реализован.
2. Какие новые `ragy` contracts заменяют прежние application-side workarounds.
3. Что авторам issue теперь нужно изменить в своем коде:
   - перестать передавать retrieval metadata через execution context;
   - заменить prebuilt plan side channel на `QueryPlanner` / `PlannedQuery`;
   - перенести route decisions в declarative retrieval graph;
   - убрать fake relevance scores для rank-only источников и выбрать explicit score policy при необходимости;
   - заменить post-split mutation chunk metadata на source descriptor + identity policy;
   - заменить ручную сборку prompt context на retrieval context artifact или renderer.
4. Какой release command использован.

Closing comment не должен требовать изменений, завязанных на конкретное приложение или соседнюю библиотеку. Он должен описывать только новые контракты `ragy` и migration steps для пользователей библиотеки.

~~~~~~~~~~~~
