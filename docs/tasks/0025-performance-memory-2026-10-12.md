---
id: 0025
title: "Устранить квадратичную обработку retrieval evidence и повторные сканы в ragy"
status: done
priority: medium
created: 2026-12-26
---

## Зачем

Устранить квадратичную обработку retrieval evidence и повторные сканы в ragy. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/14e4e857a8050cc7d24700574ba5b06ad8caf358). Источник `.cursor/tasks/performance-memory-2026-10-12.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# Устранить квадратичную обработку retrieval evidence и повторные сканы в ragy

Статус: DONE; W1–W3 реализованы, независимая приёмка A — 100% (32/32), B — APPROVE, найденных неисправленных ошибок нет. Дата: 2026-10-12.

## Цель задачи

Уменьшить CPU и временную память на библиотечных путях ragy, сохранив результат, provenance, score semantics, изоляцию, BYOT и authority/cancellation contracts. Устранить подтверждённый квадратичный рост при Dedup одинаковых payload с различающимися источниками; сделать MemoryCache eviction независимым от полного прохода по capacity. Устранить повторную UTF-8 валидацию полного текста при chunking, сохранив все входные проверки.

Scope: только ragy; никакого изменения потребителей, dependency pins, релизов или соседних библиотек. Go source при аудите не менялся; probes выполнялись в `git archive` checkout `/tmp/audit-ragy-20261012`.

## Baseline и evidence

HEAD `9cb6bbf111d4e1769c12529bd4192b0d16ce80cb`, исходный working tree чистый. Evidence: `../ai-libs/reviews/library-performance-2026-10-12/ragy/`, включая переносимые probe files, raw logs и этот draft. При переносе задачи приложить probes/evidence в `ragy/.cursor/tasks/evidence/performance-memory-2026-10-12/`, чтобы воспроизведение не зависело от соседнего checkout.

Замеры: Go 1.27.1 (проверено в isolated checkout, `environment.log`), darwin/arm64, Apple M1 Max, benchmark suffix `-10` (GOMAXPROCS=10), `GOWORK=off`, общий `GOCACHE=/tmp/library-performance-gocache-20261012`. Команды выполнялись последовательно относительно остальных Go audits через `/tmp/library-audit-run-20261012.py`; wrapper сохраняет команду, UTC-время получения lock и exit code в каждом log. Три samples по 150ms, ниже медианы. Это библиотечные synthetic workloads; они не доказывают production p95 или memory leak.

| Fixture | ns/op | B/op | allocs/op |
| --- | ---: | ---: | ---: |
| Dedup, 128 одинаковых payload, distinct source supports | 6 858 812 | 10 960 483 | 17 902 |
| Dedup, 256 | 26 908 910 | 43 315 240 | 68 600 |
| Dedup, 512 | 109 011 688 | 170 121 608 | 268 290 |
| Dedup, 512 без supports (score history остаётся) | 1 478 371 | 7 173 591 | 1 078 |
| Recursive.Split, ASCII 16KiB / chunk 256 | 136 912 | 676 301 | 159 |
| Recursive.Split, ASCII 64KiB / chunk 256 | 765 134 | 2 572 196 | 553 |
| Recursive.Split, ASCII 256KiB / chunk 256 | 6 687 380 | 10 827 070 | 2 867 |
| Recursive.Split, ASCII 1MiB / chunk 256 | 80 199 708 | 42 788 152 | 12 093 |
| Cache eviction, capacity 64, empty document entry | 620.9 | 0 | 0 |
| Cache eviction, capacity 512 | 4 342 | 0 | 0 |
| Cache eviction, capacity 4 096 | 38 147 | 0 | 0 |
| Cache eviction, capacity 16 384 | 146 550 | 0 | 0 |

Fixtures создаются до ResetTimer. Dedup измеряет публичный `ResultSet.Dedup`; cache benchmark предварительно заполняет cache, затем циклически вставляет capacity+1 заранее созданных ключей, каждый раз вызывая eviction. Он изолирует eviction CPU, не стоимость реальных документов. Количество сохранённых данных не растёт сверх capacity; 0 B/op не означает отсутствие стоимости cache storage.

## Подтверждённые причины и работа

### W1. Retrieval aggregation

- `retrieval/resultset.go:188–208 keepWinner`: на каждом duplicate заново копируются растущие ScoreHistory и SourceSupports. `SourceLocations` и `combineLocatorSupports` пересоздают map и slice для всей накопленной evidence. `validateComparable` также повторно валидирует накопленный reference.
- SourceSupports case удваивает input 128→256→512, но B/op растёт почти ×4 на каждом шаге. Итоговая evidence имеет только 512 locators; это временная квадратичная allocation cost, не доказанная утечка.
- Ввести private, operation-scoped accumulation с амортизированным append и dedup locator set, финальным snapshot на public boundary. Нельзя делать mutable alias с входными ResultSet или выдаваемыми slices. Проверить совместимые участки Merge/RRF/DefaultMergeStrategy/GroupBy; не заявлять их ускорение без отдельных benchmarks.
- Сохранить first-seen tie winner, ranked ordering, custom IdentityResolver, mixed-score rejection, exact SourceSupports order/union, score observations и различие equal/different payload. Evidence loser с другим payload не должна попадать winner. Не «исправлять» в этой performance-задаче наблюдаемую score-history семантику без отдельного контракта.
- AAA regression matrix: distinct/duplicate supports, mixed payload same merge key, rank-only/scored, incompatible scores, invalid locators/history, owned output mutation, custom BYOT metadata, callbacks/resolver. Один success fixture недостаточен.

### W2. MemoryCache

- `retrieval/cache.go:112–121`: каждый insert в заполненный cache сканирует всю map под mutex, чтобы найти LRU.
- Реализовать bounded O(1) amortized promotion/eviction, сохранив LRU (включая Load promotion), TTL и host clock, Store overwrite, error/cancel behavior, metadata cloning и concurrent ownership. Host callbacks не переносить под lock; документировать дополнительные metadata bytes per entry.
- Добавить benchmarks overwrite/hit/miss/eviction на 64/512/4096/16384 и parallel смешанный workload. Нельзя ускорять через отключение копий или смену LRU на произвольное eviction.

### W3. Chunking validation

- CPU profile 1MiB: `source.ByteSpan.ValidateText` имеет 84.96% cumulative samples, `unicode/utf8.ValidString` — 85.40% cumulative. Эти вложенные проценты нельзя складывать (`profile-top.log`).
- `chunking/chunking.go:72` вызывает `source.ByteSpan.ValidateText(doc.Content)` для каждого chunk; `source/locator.go:34` сначала делает `utf8.ValidString(text)` по полному исходному тексту, который уже проверен в `validateSource`.
- Измерить отдельно unmapped/mapped input, ASCII/multibyte, 16KiB/64KiB/256KiB/1MiB с chunk size 256 и overlap=0, затем representative overlap. Рост подтверждён: 256KiB→1MiB даёт ~12× CPU при 4× input, bytes растут ~4×. Проверять UTF-8 исходного immutable snapshot однократно, сохраняя bounds/rune-boundary validation каждого span.
- Публичный ByteSpan.ValidateText остаётся безопасным для произвольного ввода; не добавлять публичный trusted/alreadyValidated switch. Сохранить source mapping, exact spans, malformed UTF-8 rejection, trimming, overlap и своевременную cancellation. Raw результаты: `chunking-bench.log`; CPU profile: `chunking-cpu.pprof`, `profile-run.log`, `profile-top.log`.

## Количественная приёмка

Сначала перенести probes в self-contained repository benchmarks, расширить fixtures и записать baseline/candidate на одном host/toolchain/GOMAXPROCS, минимум 5 samples. Числа ниже — цели реализации, не уже доказанный эффект:

1. W1, exact 512 supports fixture: B/op ≤34 024 322 и allocs/op ≤53 658 (не менее 80% сокращения от baseline), median ns/op ≤54 505 844 (не менее 50%). B/op ratio 512/256 ≤2.7, 256/128 ≤2.7. Для no-supports fixture B/op ≤1 434 718. Побочные public isolation copies сохраняются.
2. W2, exact 16 384 eviction fixture: median ns/op ≤29 310 (≥80% reduction), ratio median ns/op at 16 384 / 4 096 ≤2.0. Empty-entry eviction ≤2 allocs/op (baseline 0; допустима bounded LRU-node allocation, предпочтительно reuse). Отдельно представить retained metadata footprint; никаких неограниченных tombstone/list entries.
3. W3, exact 1MiB ASCII fixture: median ns/op ≤20 049 927 (≥75% reduction относительно 80 199 708); ratio median ns/op 1MiB/256KiB ≤6.0 вместо ~12.0 baseline. B/op ≤47 066 967 (не хуже +10% относительно 42 788 152), allocs/op ≤13 302. Дополнительно проверить mapped/multibyte variants и cancellation. Сопоставить before/after profile: repeated full-input UTF-8 scan должен исчезнуть.
4. Для distinct-payload/обычного small-input контрольного набора median B/op и allocs/op не хуже baseline более 10%; timing guard ±15% только на повторяемых samples, при шуме повторить serial runs, не прятать регрессию.
5. `go test ./...` root module; `go test -race ./retrieval ./chunking ./internal/parallel ./embedding`; затронутые modules/contracttests из go.work отдельно с зафиксированной командой. Никаких реальных remote provider requests. AAA для новых correctness tests. Leaks проверять живой памятью/retention отдельно от allocations, если вводится долгоживущее состояние.

## Что проверено и границы

Probe `TestAuditDedupEvidenceIsolation` подтверждает сохранение 128 supports, существующей history cardinality и изоляцию выдаваемых slices; `TestAuditCacheLRUAndCapacity` подтверждает eviction именно least-recently-used и capacity. Они прошли вместе с тремя benchmark samples (`bench.log`). `TestAuditRecursiveCoverage` и 3 scaling samples прошли (`chunking-bench.log`). `go test -race ./retrieval ./chunking ./internal/parallel ./embedding` прошёл, включая существующие cancellation/concurrency/authority и ownership tests (`race.log`). CPU profile 1MiB успешно записан (`profile-run.log`). Полный root suite и optional modules в текущем аудите не запускались; они обязательны при реализации.

Статический осмотр internal/parallel показывает bounded worker pool и join cooperative callbacks; embedding core уже имеет finite limits. Отдельного доказанного leak или дефекта provider batching здесь нет; не включать непроверенные гипотезы как обязательные исправления. Optional provider adapters, persistent vector scan, graph/history не покрыты данным фокусным аудитом.

## Финальная приёмка двумя независимыми субагентами

На одном финальном commit/candidate после всех исправлений:

1. **Полнота:** независимо проверить W1–W3, все numeric gates, reproducibility и contract matrix. Выдать checklist и процент выполненного; требуется **100%**. Не считать skipped/неизмеренное выполненным.
2. **Корректность:** независимо искать ошибки ownership, provenance, scoring/order, BYOT, cache TTL/LRU/concurrency, cancellation/authority, bounds/UTF-8. Требуется **нет найденных неисправленных ошибок** с описанием реально проверенных путей; это не утверждение математического отсутствия всех bugs.

Если после review меняется код или contract, оба verdict должны относиться к обновлённому кандидату. Приложить SHA, raw before/after benchmarks, tests/race logs и два verdict. Релиз и consumer adoption не входят в Definition of Done.


## Локальный пакет доказательств и правила завершения

Самодостаточный пакет исходного аудита расположен рядом с задачей: `.cursor/tasks/evidence/performance-memory-2026-10-12/` от корня этой библиотеки. Он содержит probes, raw logs и описание исследования; упоминания `ai-libs` и `/tmp` выше обозначают исходное место аудита, а не обязательные зависимости будущих проверок. Репозиторий библиотеки является единственным scope реализации.

Для воспроизведения создать изолированный checkout указанного baseline SHA, перенести probe-файлы в пакеты, указанные в report/README, и выполнить сохранённые команды с `GOWORK=off` и writable `GOCACHE`. Сохранённый `audit-run.py` сериализует Go-процессы, если воспроизводятся несколько аудитов: вызвать `python3 <путь-к-evidence>/audit-run.py go test ...` из нужного пакета/модуля. Установки cache/lock сами по себе не влияют на контракты библиотеки. Benchmark запускать отдельно от компиляции/race/другой тяжёлой нагрузки. Если baseline требует свою Go toolchain, сохранить её для candidate comparison.

Исходные characterization tests намеренно фиксируют старую неэффективность/retention. Их PASS подтверждает finding, а не завершение задачи; после исправления создать regression assertions на целевой контракт, не сохранять ожидание старого дефекта. Перенести постоянные regression tests/benchmarks в обычные test packages библиотеки. Не переносить затраты measured invocation в fixture setup ради gate.

Для окончательной приёмки заранее зафиксировать атомарный список обязательных требований. Reviewer A считает `100 × PASS / total`; FAIL, NOT RUN и частичные результаты не засчитываются. Reviewer B независимо ищет correctness/concurrency/compatibility ошибки и контрпримеры. DONE требует 100%/APPROVE A, APPROVE B без найденных неисправленных ошибок, все обязательные gates/checks PASS на одном final commit/tree. Новые изменения после verdict требуют повторной проверки затронутых требований обоими. Не менять знаменатель/пороги задним числом ради приёмки. Указать ограничения проверки: отсутствие найденных ошибок не является абсолютной гарантией.

Эта постановка не разрешает публикацию релиза, обновление consumer pins, изменения соседних библиотек или ослабление защит ради производительности. Результат реализации и независимой приёмки зафиксирован ниже; описание исходного аудита сохранено как baseline.

## Goal

```text
Выполни .cursor/tasks/performance-memory-2026-10-12.md. Доведи до приёмки двумя независимыми субагентами: полнота 100%, отсутствие найденных неисправленных ошибок.
```

## Выполнение и приёмка — 2026-10-12

W1–W3 выполнены. Финальный кандидат рабочего дерева SHA256: `8d9b8ac9689104251341d394dc7425c4aea5648df4556e051a69dc2132fa4adc` (не новый Git commit).

- Полнота: независимый reviewer A — APPROVE, 32/32, **100%**.
- Корректность: независимый reviewer B — APPROVE, **нет найденных неисправленных ошибок** в проверенных путях.
- 160 benchmark cases по 5 samples; 61/61 количественных gates PASS.
- Root suite, обязательный race, retention и все 13 дополнительных go.work-модулей PASS.
- Пороговые значения и знаменатель приёмки не менялись. Scope, dependency pins и consumer adoption сохранены.

Доказательства: [итоговый отчёт](evidence/performance-memory-2026-10-12/acceptance/report.md), [вердикт A](evidence/performance-memory-2026-10-12/acceptance/reviewer-a.md), [вердикт B](evidence/performance-memory-2026-10-12/acceptance/reviewer-b.md), [manifest кандидата](evidence/performance-memory-2026-10-12/acceptance/candidate-manifest.json), [воспроизведение](evidence/performance-memory-2026-10-12/acceptance/README.md). Raw logs, profiles и независимый probe находятся в том же каталоге. Результат ограничен проверенными контрактами и synthetic workloads; отсутствие найденных ошибок не является математической гарантией.

## Коммит и релиз по отдельному поручению пользователя

Коммит `14e4e857a8050cc7d24700574ba5b06ad8caf358`. После строгих lint-правок повторная независимая приёмка A — 32/32 (100%), B — APPROVE; 61/61 numeric gates PASS. `make release-patch` опубликовал `v0.11.1` (candidate `4bb44326c8845e44466fce4888a8e9ce8866d5d3`), `make release-finish` завершил и архивировал запись. Публикация разрешена отдельным сообщением пользователя после исходной приёмки. [Актуальный отчёт](evidence/performance-memory-2026-10-12/acceptance/release/report.md).

~~~~~~~~~~~~
