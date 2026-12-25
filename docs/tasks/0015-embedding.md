---
id: 0015
title: "TASK-15. Единый embedding contract и рабочие provider adapters"
status: done
priority: medium
created: 2026-12-26
---

## Зачем

TASK-15. Единый embedding contract и рабочие provider adapters. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/becf3cdc6f530febfb9819cadc867d6683e8f26a). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/task/task15.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# TASK-15. Единый embedding contract и рабочие provider adapters

Статус: TODO. Приоритет: P1. Зависимости: нет; синхронизировать consumers TASK-14.
Обязательны [общие условия](README.md#общий-контракт-выполнения).

## Результат

Embedding capabilities сохраняют identity пространства, форму данных и известный usage от provider boundary до query/index. Поставляемые HTTP adapters реализуют реальные документированные протоколы и ограничивают локальную работу. Один целевой API заменяет старые слабые варианты.

## Основание в коде

- `dense/dense.go`: `Record.Vector` и `Embedder.Embed` используют голые vectors; validation Record проверяет только ID/nonempty. `dense/embedding.go` уже имеет Space/Embedding, но только normalized-dot профиль.
- `tensor/tensor.go`, `tensor/query/query.go`, `multimodal/multimodal.go`, `retrieval/options.go`: связанные входы/выходы и query consumers нужно согласовать.
- `adapters/gemini/dense/client.go`: `:embed`, `{texts}`, `index/vector`; `adapters/gemini/multimodal/client.go`: `:embedMultimodal`, `{inputs}`.
- `adapters/jina/tensor/client.go`: `/tensor`, `data[].tensor`, нет query/document mode.
- `adapters/openai/dense/client.go`, Jina/Gemini clients и `adapters/cohere/rerank/client.go`: успешный body без явного byte bound, usage не передаётся, provider error body попадает в error.
- `adapters/openai/structured/client.go`: существующий пример bounded request/response, sanitized errors, usage и reserved limits; не копировать его generation-specific требования в embedding API без необходимости.

## Целевой контракт и работа

1. Определить provider-neutral request/result для dense, tensor и multimodal encoding: space identity, dimension/shape, query/document purpose там, где он влияет на encoding, output ordering и usage с explicit known/unknown. Не унифицировать vector и token matrix в один неоднозначный массив.
2. Пронести совместимость space через record, query, index configuration и adapter validation. Одинаковая размерность не означает совместимость. Учитывать retrieval-pair semantics: query/document modes могут различаться, оставаясь совместимыми в одном пространстве.
3. Сохранить универсальность: не навязывать всем cosine, unit normalization или конкретные model names. Normalized-dot остаётся явно объявляемым профилем; raw dot/L2/другие реализованные профили имеют собственные ограничения. Не добавлять алгоритм только ради перечисления enum.
4. Заменить старые embedding interfaces и обновить dense/tensor/multimodal consumers, stores, chunking, OTel, test fakes и examples. Для backend без подтверждаемой space identity явно определить host-configured profile, не выдумывать metadata от имени сервиса.
5. Исправить Gemini/Jina по официальному API. Зафиксировать URL и дату источника в wire fixtures; повторно проверить документацию при реализации. Unsupported modality/model/mode отвергать явно. Не оставлять адаптер с несуществующим endpoint как «универсальный gateway».
6. Для HTTP adapters ввести явные input/output/body/time bounds, propagating parent deadline, finite/shape/cardinality validation, sanitized errors и наблюдаемый usage. Один вызов — без скрытых retry/redirect dispatch. Host-supplied transport имеет явный no-hidden-retry contract; библиотека не может аттестовать произвольный transport.
7. Pricing/tokenization передаются извне; provider counters используются только когда реально доступны. Не обещать hard remote token bound, если API его не умеет. Неподдерживаемую гарантию показывать до dispatch при строгой политике.

## Приёмка

- [ ] Исполняемые fixtures проверяют точные path, headers, body и response из официального контракта, включая query/document modes; mock не повторяет придуманный протокол клиента.
- [ ] Gemini и Jina tensor имеют корректный default path; unsupported capabilities проверяются без вызова сервиса.
- [ ] Несовместимые spaces одинаковой размерности отвергаются; NaN/Inf, ragged tensor, лишние/пропавшие/дублированные outputs не принимаются.
- [ ] Oversized response, timeout/cancel, refusal/error, redirect и неизвестный usage проверены; ни credentials, ни raw input/body не попадают в обычные error strings.
- [ ] Store/query integration не теряет identity и score semantics; bounded recipes получают реальные accounting возможности или explicit unsupported.
- [ ] Есть opt-in smoke tests реальных providers; без credentials они явно skipped, а не passed. Не делать платный live вызов обязательным для обычного unit suite.
- [ ] Старые API удалены, все затронутые вложенные модули собираются и проходят tests. Для persistent format change описан reindex, без silent reinterpretation старых vectors.

## Источники и границы

- [Gemini embeddings API](https://ai.google.dev/api/embeddings).
- [Jina ColBERT API example](https://jina.ai/news/jina-colbert-v2-multilingual-late-interaction-retriever-for-embedding-and-reranking/).

Это provider integration, не model registry, router моделей, billing engine или общий quota service. SDK и transport зависимости остаются в adapter modules.

~~~~~~~~~~~~
