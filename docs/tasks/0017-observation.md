---
id: 0017
title: "TASK-17. Наблюдаемое выполнение и безопасный evidence trace"
status: done
priority: low
created: 2026-12-26
---

## Зачем

TASK-17. Наблюдаемое выполнение и безопасный evidence trace. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/dd3b0f1b379ce0d5fbcfd543336b2d6093228a5b). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/task/task17.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# TASK-17. Наблюдаемое выполнение и безопасный evidence trace

Статус: TODO. Приоритет: P2. Зависимости: TASK-13, TASK-15, TASK-16.
Обязательны [общие условия](README.md#общий-контракт-выполнения).

## Результат

Host может объяснить, какие retrieval стадии выполнились, почему выбрана evidence, где исчерпан ресурс и что не наблюдалось. OTel и immutable evidence используют согласованные факты выполнения, не запускают работу повторно и не раскрывают содержимое по умолчанию.

## Основание в коде

- `adapters/observability/otel/otel.go`: wrappers выполняют Start/End, но не записывают status/errors/attributes.
- `retrieval/execution.go`: branch trace есть, first-class timings/usage отсутствуют.
- `evidence/contracts.go`: `WireStage`/`Snapshot` содержат hits и исходный Query, но не отдельный decision envelope.
- `recipe/recording/recording.go`: plan/assess представлены observed stages без структурированного decision payload.
- `evidence/recording.go`, `recipe/failed_journal_test.go`: уже есть exactly-once execution и различие not-run/missing-observation; сохранить эти гарантии.
- `docs/task12/schemas/evidence.schema.json`: wire schema должна изменяться вместе с Go validation.

## Целевой контракт и работа

1. Определить небольшой optional observer/event contract на границах retrieval/recipe/encoding и index lifecycle операций. OTel не импортируется в core; event не получает arbitrary mutable host objects. Ограничить размеры, cardinality и callback overhead, определить concurrency и порядок.
2. События различают start/completion/failure/cancel/partial/unsupported, stage/branch identity, counts, elapsed time и known/unknown usage. Не выдавать локальный cancel за подтверждённую отмену remote billing.
3. Добавить privacy-controlled decision record: query ordinal/варианты при разрешённом text export, selection, sufficiency signal, coverage до/после packing, stop reason, host-supplied model/prompt/config/recipe revisions. Недоступная identity остаётся unavailable. Не собирать chain-of-thought или внутренние рассуждения модели.
4. Default-deny для query/content/meta/locations, отсутствие credentials/auth fingerprints/raw provider errors. Решить политику export IDs/hashes: hashing чувствительного текста не делает его автоматически безопасным. Не использовать высококардинальные IDs как metric labels.
5. OTel пишет корректный status и sanitized error classification, bounded counts/usage и stage correlation. Проверить актуальные GenAI semantic conventions, явно назвать выбранную версию; custom attrs держать в namespace ragy. Сам факт scope/failure не раскрывает domain данные.
6. Observer не управляет retrieval. Его failure policy отличается от required evidence sink: диагностический exporter не должен молча повторять или менять операцию; required recording продолжает возвращать предусмотренную recording error. Сохранить подавление payload/journal при protection failure.
7. Обновить schema version, строгий decoder, независимые JSON Schema fixtures и примеры. Не обещать детерминированный model replay: record делает решение проверяемым настолько, насколько captured inputs доступны.

## Приёмка

- [ ] Успех, partial failure, fallback/rescue, cache hit, exhausted budget и cancellation различимы через test observer и OTel exporter.
- [ ] Disabled telemetry не запускает serializer/model/sink; observer/sink failures не вызывают повторного retrieval/model dispatch.
- [ ] По record можно связать query → retrieval → fusion → delivered contributors и обнаружить потерянное coverage.
- [ ] Unknown usage, unexecuted stage и failed dispatch без результата различаются; fabricated zero/success отсутствуют.
- [ ] Default export не содержит query/snippet/meta/auth/error body; отдельные opt-in policy проверены отрицательными тестами.
- [ ] Go validation и JSON Schema принимают/отклоняют одинаковые fixtures; старый формат отвергается явно, исторические records не переписаны.
- [ ] Core остаётся без OTel/provider dependencies; race checks покрывают observer concurrency.

## Границы

Без observability backend, dashboard product, experiment database и встроенного judge. Forwarding capability интерфейсов OTel уже исправляется TASK-13; здесь не создавать второй decorator API ради instrumentation.

~~~~~~~~~~~~
