---
id: 0019
title: "TASK-19. Сквозная conformance и доказательная оценка retrieval"
status: done
priority: low
created: 2026-12-26
---

## Зачем

TASK-19. Сквозная conformance и доказательная оценка retrieval. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/b63d5e19a52c7d4e621b1a85a3ce428a92acbcb7). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/task/task19.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# TASK-19. Сквозная conformance и доказательная оценка retrieval

Статус: TODO. Приоритет: P2. Зависимости: финальная проверка после TASK-13–18; fixtures и runner можно готовить раньше.
Обязательны [общие условия](README.md#общий-контракт-выполнения).

## Результат

Публичные guarantees подтверждены реальной композицией модулей, а качество retrieval оценивается отдельно от correctness. Consumer может воспроизвести эксперимент, увидеть цену/ограничения и обоснованно выбрать baseline или recipe.

## Основание в коде и результатах

- `contracttest/read_scope.go`, `examples/conformance/joint_read`: хорошая база admission-before-I/O и внешнего BYOT consumer; дополнить новыми contracts.
- `testutil/structbackend.go`, `testutil/fake_retrieve.go`: простой fake не подтверждает scope/filter correctness.
- `examples/conformance/recipe_comparison`, `graph_comparison`, `tensor_comparison`: существующие сравнения переиспользовать, не создавать второй framework.
- `docs/task12/results/text-cli-v2-report.json`: 4 documents/5 queries, улучшение Recall, но recipes не проходят reference budget criteria; CLI token bounds advisory и price unavailable.
- `docs/task12/results/graph-cli-v2-report.json`: local без прироста, community/global хуже baseline на маленьком fixture. Проверить consumer binding из `graph-cli-summary-review.md`, не приписывать весь результат generic graph algorithm.
- `README.md`: осталось утверждение, что pinned lifecycle/scoped graph ещё реализуются; часть task12 docs одновременно содержит старые pending и новые completed claims.
- `go.work`, `Makefile`: 14 модулей; root suite сам по себе не проверяет весь repository.

## Целевой контракт и работа

1. Обновить public conformance и внешний `GOWORK=off` consumer: capability-preserving decorators, fusion, embedding space, provenance/packing/coverage, shared budgets, schema/privacy и lifecycle maintenance. Проверять настоящие реализации, не только fake happy paths.
2. Разделить результаты unit/contract/integration/live/performance/quality. Skipped real PDF engine, недоступная БД или credentials не считаются успехом соответствующего профиля. Fake backend документировать как fake.
3. Добавить версионированный evaluation dataset с независимым holdout и provenance/qrels. Покрыть lookup, multi-hop/decomposition, no-answer, harmful rewrite, дубликаты, conflicting/stale facts, ограниченные scopes, multilingual inputs и malicious retrieved instructions. Конкретный домен/объём dataset описать; не переносить его типы/онтологию в core.
4. Сравнить baseline, hybrid/rerank, text recipes и graph/tensor profiles на одинаковом доступном corpus и resource policy. Метрики: Recall/MRR/nDCG по применимости, retrieved/delivered coverage, citation/source correctness, abstention, calls, known/unknown tokens/cost, elapsed time и failures. Качество финального ответа допустимо как отдельный consumer experiment, не встроенный judge ragy.
5. Зафиксировать corpus/split/config/prompt/model/provider revisions, seed support, tokenizer, usage source и budget enforcement profile. CLI capture с посторонним executor context не называть isolated provider comparison; неизвестные расходы не считать бесплатными.
6. До запуска определить пороги/проверяемые гипотезы, не подгонять их после получения цифр. Для stochastic результатов — repeated runs и uncertainty; p95 не вычислять по единичным наблюдениям. Более сложная стратегия может проиграть: это допустимый результат, не повод менять qrels.
7. Обновить README и capability matrix по фактическим поддерживаемым путям, отделив implemented от verified-on-real-service. Сохранить исторические отчёты с датой и ограничениями; новый отчёт связать с новым commit/schema.

## Приёмка

- [ ] Один документированный запуск проверяет все затронутые модули; matrix фиксирует passed/failed/skipped, cache/race/live режимы и версии окружения.
- [ ] Actual composition проверяет новые API после clear break; отсутствуют deprecated examples и legacy-only helpers.
- [ ] Provider wire fixtures из TASK-15 проверяются независимо от client implementation; opt-in live checks не подменяются mock responses.
- [ ] Dataset и конфигурация позволяют повторить baseline/recipe comparisons; holdout не используется для настройки prompt/thresholds.
- [ ] Отчёт разделяет quality gains и resource compliance; failed/unknown outcomes не исключены из denominator без объяснения.
- [ ] Adversarial tests доказывают границы ragy: сохранение scope/provenance/budgets. Prompt injection success внешнего агента измеряется отдельно и не выдаётся за библиотечную гарантию.
- [ ] Default меняется только при заранее заданном подтверждённом выигрыше; отсутствие выигрыша оставляет baseline и фиксирует ограничение.
- [ ] Итоговая документация не использует процент закрытых требований task12 как показатель production/agent readiness.

## Границы

Experiment runner и datasets живут в examples/docs или отдельном consumer-модуле; core остаётся универсальным. Не строить SaaS eval platform, LLM judge framework, agent runtime и обязательную интеграцию с конкретным telemetry vendor.

~~~~~~~~~~~~
