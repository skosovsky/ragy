---
id: 0023
title: "Сохранить recovered causes до позднего read gate и host delivery"
status: done
priority: medium
created: 2026-12-26
---

## Зачем

Сохранить recovered causes до позднего read gate и host delivery. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/bbed79185d138a31f631b0c1703572afa3d6a0c8). Источник `.cursor/tasks/post-review-recovered-causes-delivery.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# Сохранить recovered causes до позднего read gate и host delivery

Статус: **DONE** — v0.10.0 опубликован и проверен; reviewers A/B APPROVE на одном final code SHA. Capture удалён в отдельной копии Kosmify; активное дерево и production не изменены.

Это продолжение выполненной задачи `post-review-preserve-callback-errors.md`. Её immediate callback+gate fix не переделывать и не объявлять отсутствующим.

## Проверенная база и цель

Локальный ragy: `2f1cfd4f3cdd1e504ea254b3ea8816af578ca4e7`. Опубликованный v0.9.2: Origin `93ba541d171456e5b145c34cd37e270000cdb577`, Sum `h1:83LwYqj0Kc96r/EDVDE26LCuvJft8Rpzm51EF+Ocykc=`. Перед реализацией сверить текущие HEAD, status и release: номера строк ниже относятся к этому срезу.

Исследование: `../ai-libs/reviews/kosmify-post-upgrade-2026-10-11/ragy-v092-recovered-cause.md`. Executable repro: `../ai-libs/reviews/kosmify-post-upgrade-2026-10-11/evidence/ragy-v092-recovered-cause/` (пути от корня ragy).

Primary failure → successful nonempty secondary сейчас возвращает `nil error`, но primary cause исчезает как error identity. Поздние gates возвращают только revoke/cancel. Probe подтвердил потерю на последних четырёх из 76 authority positions, включая final host delivery. Число 76 не является API-контрактом.

Цель: successful rescue остаётся успешным; при последующем protection/freshness/cancellation failure errors.Is/errors.As сохраняют причины реально выполненных recovered ветвей, а документы и side outputs подавляются. Потребитель получает явный SDK delivery API вместо context+mutex capture.

## Границы

- Без global/context error registry, event bus, error-history framework, хранилищ и background workers.
- Error diagnostics живут только в результате текущего исполнения, не сериализуются и не экспортируются автоматически в telemetry.
- Scope/tenant/SQL/River/domain projection остаются у Kosmify. SDK не зависит от других AI-библиотек.
- Не превращать recovered cause в terminal error при успехе, не включать из-за неё retry или rescue.
- Не убирать late read gates ради сохранения причины. Не изменять политику восстановления partial/protection failures.
- Основное рабочее дерево Kosmify не менять: consumer migration доказывается в отдельной копии, итоговая интеграция — его задачей 01.

## 1. Носитель диагностической причины

В `retrieval/execution.go:RetrievalResult` добавить private поле. Это **предлагаемая реализация**, её пока нет:

```go
type RetrievalResult[TMeta, TExecMeta any] struct {
    // Все существующие поля сохраняются.
    recoveredCause error // in-memory diagnostics; never a success return error
}
```

Для минимального исправления публичный getter/setter не нужен: caller сохраняет envelope и передаёт его в delivery API. Private поле не попадает в JSON/string diagnostics. Документировать необходимость сохранять envelope до публикации: создание нового struct из отдельных публичных полей теряет diagnostics. Custom ResultSet interface не расширять.

Не хранить cause на wrapper вокруг ResultSet: `RewrapResultSet`, `ensureResultSet`, post-chain и terminal options пересоздают set из Documents. Результат должен переносить диагностику независимо от document set. Не кодировать sentinel в `BranchStep.Error`: строка не сохраняет errors.Is/errors.As.

Учесть source compatibility: добавление private поля может сломать внешние positional literals. Проверить фактический public compatibility/release policy; при break использовать предусмотренный release path, не маскировать его patch-тегом. Не менять SDK API шире необходимого.

## 2. Передача через rescue и композицию

В `RequestRescueNode.execute` (:440–483) сохранить существующие early return semantics. После successful nonempty secondary, непосредственно перед `return merged, nil`:

```go
// err — primary failure, после существующих protection/partial checks.
merged.recoveredCause = errors.Join(merged.recoveredCause, err)
return merged, nil
```

Это место не выполняется при отсутствии secondary, partial primary, protection primary, failed/empty secondary. Эти ветви сохраняют существующий error contract; уже накопленная recovered диагностика должна продолжать переноситься в envelope до delivery.

В `mergeExecutionBranchResult` (:1359+) вместе с Coverage/Diagnostics/BranchTrace объединить private causes `before` и `after`. Не мутировать ошибки и shared backing slices caller. Предпочесть небольшой private combine helper с nil fast paths, а не универсальный dedup framework.

В `RequestExecutionAggregateNode.finalizeExecutionAggregate` (:833+) накапливать child recovered causes в **порядке children**, не порядке завершения goroutines. Collect только реально выполненные child results. Child error не становится recovered автоматически: recovered — только ошибка, которую действительно поглотил успешный rescue.

Проверить все места создания/замены `RetrievalResult` (`rg 'RetrievalResult\[|emptyRetrievalResult|mergeExecutionBranchResult' retrieval`):

- route/case/fallback должны переносить diagnostics выбранных и реально выполненных ветвей согласно текущей композиции;
- post-chain, terminal options и rewrap меняют ResultSet, но не должны сбрасывать поле envelope;
- native execution backend, возвращающий полный envelope, не должен терять поле при нормализации;
- при rejection diagnostics переводятся в error до замены envelope на empty.

Не включать в diagnostic history ошибки неисполненных ветвей и не превращать любой fallback в retry journal. Nested rescue должен сохранить identities всех фактически recovered причин. Защита от неограниченного повторного добавления одной истории нужна на повторной delivery; глобальная дедупликация произвольных error graphs не требуется.

## 3. Общая обработка отказа и public delivery API

`retrieval/access.go:readDeliveryError` сохраняет свой контракт и один вызов binding.Check. Внести общий private helper обработки **уже обнаруженного** rejection; он не вызывает authority повторно:

```go
// Proposed helper; readErr уже получен readDeliveryError.
func suppressExecutionRead[TMeta, TExecMeta any](
    result RetrievalResult[TMeta, TExecMeta],
    readErr error,
    resolver IdentityResolver[TMeta],
) (RetrievalResult[TMeta, TExecMeta], error) {
    terminal := errors.Join(readErr, result.recoveredCause)
    var zero TExecMeta
    empty := emptyRetrievalResult[TMeta](resolver, zero)
    return empty, suppressErrorPayload(terminal, empty.ResultSet)
}
```

Использовать его:

1. В `finishReadResult` вместо текущего empty-return после `readDeliveryError`.
2. В `RequestExecutionPipeline.execute`, root-level `readDeliveryError(ctx, trustedRead, retrieveErr)` (:1246), где result сегодня обнуляется раньше outer finish.
3. В других существующих rejection branches, которые имеют выполненный result с diagnostics, но сейчас возвращают новый empty envelope. Не присоединять diagnostics к успешной ветке или произвольной unrelated error.

Публичный минимальный port (имя предлагаемое; выбрать одно, не создавать параллельные варианты):

```go
// DeliverExecutionRead performs the final gate with execution diagnostics.
// Callers must retain the original envelope until publication.
func DeliverExecutionRead[TMeta, TExecMeta any](
    ctx context.Context,
    binding access.Binding,
    result RetrievalResult[TMeta, TExecMeta],
    err error,
    resolver IdentityResolver[TMeta],
) (RetrievalResult[TMeta, TExecMeta], error) {
    return finishReadResult(ctx, binding, result, err, executionResolver(resolver))
}
```

Сверить нормализацию nil ResultSet с существующим public delivery contract; при необходимости применить existing `ensureResultSet`, без дополнительного read gate. `DeliverRead(ResultSet, error, ...)` остаётся для прежних callers, но не обещает восстановить отброшенный envelope. Private diagnostics доступны новой boundary без публичного error getter.

На rejection returned envelope пустой, включая Executed/side outputs; private cause перенесён в terminal error и очищен вместе с envelope. Повторная delivery обновлённого результата сохраняет causes и не дописывает ту же историю повторно. Caller должен использовать возвращённый envelope, а не повторять публикацию старого snapshot. Existing protection error переданный в err также требует suppression даже если следующая Check вдруг разрешила доступ.

Сохранить `suppressErrorPayload` для PartialFailureError/FusionFailureError: errors.As не должен дать получить старый запрещённый diagnostic ResultSet. Не мутировать исходные error objects. Для arbitrary caller-owned error types не обещать универсальное удаление их приватных данных; document existing BYOT responsibility. Raw error text не экспортировать как telemetry attribute/event.

## 4. Consumer proof в отдельной копии Kosmify

Два реальных пути:

- `internal/infrastructure/knowledgebase/knowledge_search_pipeline.go:retrieveRequest`: сейчас возвращает `result.ResultSet`; перед выходом сохранить **полный** результат до финального defer.
- `clinic_retrieval_orchestrator.go:executeWithRead`: domain mapping и дополнительные `read.Check` выполняются после pipeline; последний defer сейчас передаёт новый пустой ResultSet. Сохранять исходный envelope в локальной переменной и передавать его в новый delivery port с текущим `outErr`.

Эскиз порядка, а не готовая замена сигнатуры host:

```go
// publicationResult объявлен до defer; тип — фактический RetrievalResult pipeline.
defer func() {
    publicationResult, outErr = retrieval.DeliverExecutionRead(
        ctx, read, publicationResult, outErr, resolver,
    )
    if outErr != nil {
        // Zero result/side outputs согласно существующему host-контракту.
    }
    // Telemetry читает только окончательный gated outcome.
}()
publicationResult, outErr = pipeline.Execute(ctx, request) // не затенять :=
// Domain mapping использует publicationResult; все нынешние gates остаются.
```

Для knowledge path final gated ResultSet должен стать возвращаемым `out`; для clinical path любой delivery error обнуляет Documents/WebHits/Route. Сохранить suppression для прочих partial/error paths. Не делать условный обход final gate при err==nil: именно после success возникает исследуемый revoke.

После этого убрать begin/capture/restore/deliver callbacks из временного consumer. Сам backend/binder/route wiring и tracing остаются. Если реально требуется контекстное накопление даже после нового API — выяснить потерянный carrier; не выдавать tests с оставшимся rescue capture за доказательство SDK parity.

## AAA-регрессии и критерии приёмки

Добавить regression рядом с `execution_callback_error_test.go`, public API tests — package `retrieval_test`.

- [x] Primary sentinel → successful secondary: nil error, документы доступны; observer outcome не становится failure, retry не появляется.
- [x] Scoped fixture сначала считает все checks успешного вызова, затем делает sweep revoke positions для backend и execution-backend вариантов. Если primary callback уже выполнялся, errors.Is видит primary + denial; документы и side outputs пусты. Не закреплять число 76.
- [x] Отдельный явный final host delivery revoke после successful pipeline и domain mapping сохраняет обе причины без context capture.
- [x] Late cancel/deadline сохраняют контекстную и recovered причины; secondary/handler не вызывается повторно. Immediate v0.9.2 matrix остаётся зелёной.
- [x] Failed secondary, empty secondary, primary partial/protection errors сохраняют прежнюю rescue policy и returned error semantics.
- [x] Nested rescues и aggregate с recovered child сохраняют причины выполненных ветвей в детерминированном порядке; пропущенные ветви ничего не добавляют.
- [x] Post-chain, terminal options, ResultSet rewrap и projection с сохранённым envelope не теряют причины. Повторная delivery возвращённого rejected envelope не раздувает chain.
- [x] Несколько независимых concurrent/nested executions не смешивают error identities; -race PASS. Без глобального состояния/mutex capture.
- [x] Partial/fusion diagnostic error views после protection failure не возвращают документы; caller-owned errors не мутируют; telemetry не экспортирует raw error message автоматически.
- [x] В копии Kosmify `TestHostRescuePreservesRecoveredCauseAtEveryRevocationGate` проходит для clinical и knowledge **после удаления capture**, через публичный delivery API.
- [x] Успешный fallback, concurrent isolation, immediate cause tests и весь knowledgebase package проходят. Положительные tests не ослаблены для удаления workaround.
- [x] Docs/public example объясняют envelope lifetime и успешные recovered diagnostics. Consumer подтверждён на опубликованном исправлении без replace.

Команды из ragy (использовать существующие suites, не новый test runner):

```sh
GOWORK=off go test -race -count=1 ./retrieval ./access
make lint
make test
make test-integration
make test-e2e
```

Из отдельной копии Kosmify после миграции boundary и удаления capture:

```sh
go test -count=1 ./internal/infrastructure/knowledgebase -run '^(TestHostRescuePreservesRecoveredCauseAtEveryRevocationGate|TestClinicalSuccessfulFallbackIgnoresRecoveredCallbackError|TestClinicalSimultaneousExecutionsDoNotShareCallbackFailures|TestClinicalPipelinePreservesConcurrentCancellationCallbackCause|TestKnowledgePipelinePreservesConcurrentCallbackAndReadGateCauses)$'
go test -race -count=1 ./internal/infrastructure/knowledgebase
```

Probe из исследования проверял ожидаемую потерю причины. Новый regression должен проверять **наличие** причины; не скопировать inverted assertion как условие исправления. Наличие теста/скопированный старый PASS не является новым запуском.

## Приёмка двумя независимыми субагентами

**A — correctness:** проверяет реальный final diff, все пути propagation/gates, error identity, partial suppression, cancellation, concurrency и regression evidence.

**B — completeness/integration:** независимо проверяет каждый критерий, два consumer paths без host capture, public compatibility, docs, отсутствие лишних API/абстракций и готовность публикации.

Оба читают код и tests самостоятельно, не только summary исполнителя. Для каждого критерия дают PASS/FAIL/NOT RUN и evidence. Исправить все подтверждённые блокирующие замечания; разногласия разрешить конкретным тестом/контрактом. После изменений повторить затронутые tests и review обоими. Приёмка только с APPROVE обоих на одном final code SHA. Обязательный NOT RUN, неполная host parity или необоснованно отклонённое замечание не позволяют Done.

## Публикация и handoff

После code acceptance выполнить существующий make release path: `make release-patch` для совместимого изменения; при break — предусмотренный репозиторием breaking path с ясной migration note. Не обходить checks ручным tagging. Проверить remote main с fix, release tag/source, CI на нужном SHA, скачиваемый module и checksum/Origin. Повторить consumer proof с опубликованной версией, `GOWORK=off`, без local replace.

Релизный commit может отличаться от принятого только ожидаемыми version metadata. Иной code diff требует повторной приёмки. До release proof статус «код принят, публикация не подтверждена»; capture Kosmify не объявлять удаляемым до полной consumer parity.

Записать здесь SHA, команды/результаты, verdict A/B, фактическую версию, module evidence и короткую migration recipe. Основной Kosmify и production deploy в эту задачу не входят.

## Goal для запуска в корне ragy

```text
Выполни .cursor/tasks/post-review-recovered-causes-delivery.md полностью.
Сохрани recovered primary causes в execution result и проведи их через
композицию до поздних read gates, включая финальную host publication boundary.
Успешный rescue обязан оставаться успешным; при revoke/cancel причины доступны
через errors.Is, документы и side outputs подавлены.
Реализуй минимальный публичный delivery API без context/global error registry.
Подтверди consumer parity в отдельной копии Kosmify после удаления host capture;
активное дерево Kosmify, бизнес-политику и production не изменяй.
Выполни AAA-регрессии, race, обязательные checks и полный knowledgebase suite.
Запусти двух независимых reviewer-субагентов A/B по ролям задачи.
Исправь замечания и получи APPROVE обоих на одном final code SHA.
Выпусти через существующий make release path, проверь remote source/tag/CI/module
и повтори consumer tests на опубликованной версии без replace.
Запиши evidence и результат в задачу. Неполная parity, обязательный NOT RUN
или неподтверждённая публикация не считаются завершением.
```


## Execution evidence — 2026-10-11

- Baseline ragy: `2f1cfd4f3cdd1e504ea254b3ea8816af578ca4e7`, clean; remote main matched baseline; published v0.9.2 source confirmed.
- Final implementation code SHA: `fde95a0a25c597a6f7e168a98cef4a62e8166548` (main). Private envelope carrier, nil-fast-path combine, rejection helper, one public `DeliverExecutionRead`; route-native rescue also covered.
- Release choice: **make release-break** (expected v0.10.0), because adding a private struct field breaks external positional `RetrievalResult` literals. Migrate to keyed literals. No ResultSet interface change.
- Consumer baseline: `2de8c9204f6108faaf06e2f329e0035e088c4003`; separate copy `/tmp/ragy-delivery-evidence/kosmify`; active ../kosmify unchanged. Capture implementation/calls removed only in the copy. Mechanism-only capture test removed; all existing positive host parity tests retained. Replacement SDK isolation regression covers concurrent/nested executions.
- Durable migration patch: `evidence/recovered-causes-delivery/kosmify-migration.patch` (relative to this task directory).
- Compiler: go1.27.1 darwin/arm64; golangci-lint 2.14.0. Retained PDF runtime `/tmp/ragy-callback-pdf/bin/python`: pdfplumber 0.11.9, pypdf 6.10.0.
- Fresh `GOWORK=off go test -race -count=1 ./retrieval ./access`: PASS. Local consumer required focused matrix and full `go test -race -count=1 ./internal/infrastructure/knowledgebase`: PASS.
- Initial sandbox cache failures rerun with cache access; initial integration/e2e missing RAGY_PDF_PYTHON rerun with retained runtime. These failed setup attempts are not counted as acceptance.
- Все обязательные проверки, code acceptance и release proof завершены; окончательные результаты ниже.


### Final SHA local acceptance evidence

All commands below ran freshly against code SHA `fde95a0a25c597a6f7e168a98cef4a62e8166548`, clean tracked tree:

| Command | Result | Evidence (`evidence/recovered-causes-delivery/`) |
|---|---|---|
| `GOWORK=off go test -race -count=1 ./retrieval ./access` | PASS | library-race.log |
| `make lint` | PASS, all modules 0 issues, exit 0 | library-lint.log / library-lint.exit |
| `RAGY_PDF_PYTHON=/tmp/ragy-callback-pdf/bin/python make test` | PASS, all modules, race/count=1 | library-test.log / library-test.status |
| `RAGY_PDF_PYTHON=/tmp/ragy-callback-pdf/bin/python make test-integration` | PASS, including real PDF/PostgreSQL/artifact fixtures | library-integration.log |
| `RAGY_PDF_PYTHON=/tmp/ragy-callback-pdf/bin/python make test-e2e` | PASS, tooling 70.163s | library-e2e.log / library-pdf-suites.status |
| Required five-test consumer matrix, `GOWORK=off go test -count=1 ... -run '^(TestHostRescuePreservesRecoveredCauseAtEveryRevocationGate\|TestClinicalSuccessfulFallbackIgnoresRecoveredCallbackError\|TestClinicalSimultaneousExecutionsDoNotShareCallbackFailures\|TestClinicalPipelinePreservesConcurrentCancellationCallbackCause\|TestKnowledgePipelinePreservesConcurrentCallbackAndReadGateCauses)$'` | PASS | consumer-focused-local.log |
| `GOWORK=off go test -race -count=1 ./internal/infrastructure/knowledgebase` (isolated consumer copy, temporary local replace) | PASS, full package 1.788s | consumer-suite-local.log |
| SDK gate/aggregate/observer verbose regression subset | PASS | library-gates.log |

Gate baseline was measured, never hardcoded: backend and native execution sweep observed 76 checks each, all 18 post-callback rejection positions preserved identities; last position is final host delivery. Separate route-native sweep, typed errors.As identity, JSON private carrier, nested/ordered aggregate, completed-child cancellation and parallel isolation regressions PASS. Existing immediate callback partial/fusion matrix and observer success tests remain green. No registry or mutex capture was introduced.


### Independent code acceptance

- Reviewer A (correctness/propagation/gates/errors/concurrency): **APPROVE** `fde95a0a25c597a6f7e168a98cef4a62e8166548`. All code-phase criteria PASS; own independent final-SHA race PASS. Full verdict: `evidence/recovered-causes-delivery/reviewer-a.md`.
- Reviewer B (completeness/consumer parity/API/docs/minimality): **APPROVE** the same SHA. All code-phase criteria PASS; own independent focused race PASS. Full verdict: `evidence/recovered-causes-delivery/reviewer-b.md`.
- No open blocking findings. Route-native propagation and additional proof coverage were added before final SHA. Public delivery nil normalization matches existing DeliverRead; it does not invoke caller ResultSet.Documents before authority gate.
- Publication started with `RAGY_PDF_PYTHON=/tmp/ragy-callback-pdf/bin/python make release-break RELEASE_SOURCE=fde95a0a25c597a6f7e168a98cef4a62e8166548`. The existing release path repeats all suites in its own checkout; no manual tagging or bypass.


### Published module and consumer proof

- **v0.10.0** published through `make release-break`, exit 0; all four release-path checks freshly repeated and passed in the isolated checkout. Remote source main: `fde95a0a25c597a6f7e168a98cef4a62e8166548`. Root and 15 nested release tags: `dd7ff153bcbc323fff58b203e95e421e64149c0d`.
- Candidate diff is only 14 `go.mod` files (internal requirements v0.10.0, development replaces removed). No implementation/doc/test diff after A/B acceptance. Evidence: release.log, release-metadata.diff, remote-refs.log.
- Fresh standard download: `GOWORK=off GOMODCACHE=/tmp/ragy-delivery-evidence/published-cache GOPROXY=https://proxy.golang.org GONOPROXY=none GONOSUMDB= GOSUMDB=sum.golang.org go mod download -json github.com/skosovsky/ragy@v0.10.0` — PASS. Origin Hash **dd7ff153bcbc323fff58b203e95e421e64149c0d**, Ref **refs/tags/v0.10.0**, URL https://github.com/skosovsky/ragy.
- Sum **h1:VLVQZU4ys1iX/QZEdiRudwUT0jqfyGdp4t3BjJf+qnU=**; GoModSum **h1:czJrWaKvukDTD9TbQJgz5oGPlgAnSQ4tUlCdoqwXlMg=**. Evidence: published-module.json.
- Isolated Kosmify: `go mod edit -dropreplace=github.com/skosovsky/ragy`; `GOWORK=off go get github.com/skosovsky/ragy@v0.10.0`. Consumer module JSON resolves v0.10.0 with identical Sum/GoModSum and no Replace. Consumer toolchain: go1.27.2 darwin/arm64.
- Fresh required consumer focused matrix, `GOWORK=off`, `-v -count=1` — **PASS 0.558s**. Clinical sweep observed **156 authority positions / 40 post-callback rejections**; knowledge sweep **153 / 38**. Both include final host gate; no fixed count asserted. Existing fallback, simultaneous execution isolation and immediate cancellation/revocation cause tests retained and passed.
- Fresh **full** knowledgebase suite: `GOWORK=off go test -race -count=1 ./internal/infrastructure/knowledgebase` — **PASS 1.861s**, published v0.10.0/no local replace. A independently repeated full package race **PASS 1.563s**; B independently repeated final-host sweep **PASS 0.320s** on published module.
- Existing full-inventory published artifact fixture: `RAGY_PUBLISHED_VERSION=v0.10.0 RAGY_PDF_PYTHON=/tmp/ragy-callback-pdf/bin/python GOWORK=off go test -race -count=1 -tags=e2e -run '^TestE2EPublishedRelease$' ./...` from tooling — **PASS 111.553s**; all root/nested published modules and consumer bridge resolved without replacements.
- Initial published consumer setup found missing baseline files in temporary copy. Rebuilt unmodified tracked files as byte copies from active baseline, preserving exactly the migrated files and dependency manifests; reran all published proof freshly. Final full tracked-content comparison: only expected eight migration files plus go.mod/go.sum differ. Evidence: consumer-copy-diff.json. Updated durable migration patch includes v0.10.0 manifests and passes `git apply --check` against baseline active tree (no application).
- Source CI: https://github.com/skosovsky/ragy/actions/runs/38134230011 (`fde95a0...`), release CI: https://github.com/skosovsky/ragy/actions/runs/38134317193 (`dd7ff15...`), completed/success. Release CI uses draft verification PR https://github.com/skosovsky/ragy/pull/7 because atomic push of >3 tags suppresses tag workflow events: https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#push. No retag, source edits or workflow bypass.
- Оба exact-SHA CI completed/success, final post-release A/B audit APPROVE; no production deploy or active Kosmify migration performed.


### Final completion and migration recipe

- Source CI [38134230011](https://github.com/skosovsky/ragy/actions/runs/38134230011): **completed/success**, head SHA `fde95a0a25c597a6f7e168a98cef4a62e8166548`.
- Release CI [38134317193](https://github.com/skosovsky/ragy/actions/runs/38134317193): **completed/success**, head SHA `dd7ff153bcbc323fff58b203e95e421e64149c0d`. Lint, unit/race, integration, e2e PASS in both runs. Verification PR #7 closed without merge after checks; candidate tree and PR merge tree identical (`8c7bf8bad77294626e9eac01fe2bce31dcf29508`).
- Reviewer A final post-release audit: **APPROVE**, original code acceptance SHA `fde95a0a25c597a6f7e168a98cef4a62e8166548` unchanged. Published source, module, consumer final gates, full race suite, published inventory, CI and isolation PASS.
- Reviewer B final post-release audit: **APPROVE**, same accepted code SHA. Completeness/API/docs/minimality, metadata-only release diff, published no-replace consumer parity, CI and isolation PASS.
- No open blocking findings or mandatory NOT RUN. Task complete; implementation success remains nil error, rejection joins recovered identities before payload suppression.

Migration for Kosmify task 01: upgrade to `github.com/skosovsky/ragy v0.10.0`; keep the original `RetrievalResult` envelope through domain projection and final deferred gate; call `DeliverExecutionRead(ctx, read, result, outErr, resolver)` and retain its returned envelope/error. Clear mapped documents/web hits/route when delivery rejects. Remove host callback capture implementation and calls. Use keyed `RetrievalResult` literals because the carrier is private. Apply the saved migration patch in the intended consumer task; this task only validated it against the unchanged baseline. No local ragy replacement is needed.

Release housekeeping: `make release-inspect` confirmed status complete; `make release-finish` exit 0 archived `v0.10.0-dd7ff153bcbc323fff58b203e95e421e64149c0d-shell`. Final tracked ragy tree clean at accepted SHA. Active Kosmify HEAD remains `2de8c9204f6108faaf06e2f329e0035e088c4003`; final status byte-identical to before snapshot; saved patch `git apply --check` PASS.

~~~~~~~~~~~~
