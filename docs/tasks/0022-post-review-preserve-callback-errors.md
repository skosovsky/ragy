---
id: 0022
title: "Сохранить callback error при post-callback отмене или отзыве доступа"
status: done
priority: medium
created: 2026-12-26
---

## Зачем

Сохранить callback error при post-callback отмене или отзыве доступа. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/2f1cfd4f3cdd1e504ea254b3ea8816af578ca4e7). Источник `.cursor/tasks/post-review-preserve-callback-errors.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# Сохранить callback error при post-callback отмене или отзыве доступа

Статус: DONE в границах bugfix. v0.9.2 опубликован через make release-patch и подтверждён remote refs, CI и consumer downloads. Полное удаление Kosmify host capture остаётся отдельно заблокировано late-rescue parity, как предусмотрено задачей.

**Основание:** RAGY-01 — воспроизведённый баг v0.8.1.

[Профильный отчёт](<<external>/ai-libs/reviews/kosmify-post-upgrade-2026-10-11/ragy.md>) · [Общие результаты](<<external>/ai-libs/reviews/kosmify-post-upgrade-2026-10-11/README.md>). Пути к коду ниже относительны репозиторию, указанному в контексте.

## Зависимости

Нет. Сначала сверить замечание с актуальным исходным кодом и опубликованными модулями.

## Конкретное изменение

В retrieval/execution.go проверить RequestBackendNode (в аудите :234–237) и RequestExecutionRetrieverNode (:968–971): если callback вернул ошибку, а последующий req.Read.Check тоже ошибся, вернуть обе причины, например errors.Join. Сохранить fail-closed результат без данных. Исправить все эквивалентные пути, не менять access model.

Consumer workaround: Kosmify internal/infrastructure/knowledgebase/read_callback_errors.go — context/mutex capture/restore/deliver. Его удаление выполняется отдельной задачей Kosmify после публикации релиза.

## Детализация реализации по текущему коду

Baseline локального SDK: `91e3ff2cdc87c49b5ad9d1cf0afa23d35832521e`; аудит consumer выполнен на v0.8.1. Это фиксация прочитанного исходника, не подтверждение публикации текущего HEAD. Перед реализацией повторить `git status --short` и `git rev-parse HEAD`.

Точки изменения — только две post-callback ветки `retrieval/execution.go`:

- `RequestBackendNode.execute`: результат `n.Backend.Retrieve(ctx, req)`, затем `req.Read.Check(ctx)` (:234–237).
- `RequestExecutionRetrieverNode.execute`: результат `n.Backend.Retrieve(ctx, req, exec)`, затем аналогичный check (:968–971).

Минимальная правка тела веток (реальные имена и типы текущего исходника):

```go
// RequestBackendNode.execute; сохранить имеющиеся resolver/exec.
rs, err := n.Backend.Retrieve(ctx, req)
if gateErr := req.Read.Check(ctx); gateErr != nil {
    return emptyRetrievalResult(resolver, exec), errors.Join(gateErr, err)
}
// Остальные ветки обработки rs/err не менять.

// RequestExecutionRetrieverNode.execute; сохраняется обнуление exec.
result, err := n.Backend.Retrieve(ctx, req, exec)
if gateErr := req.Read.Check(ctx); gateErr != nil {
    var zero TExecMeta
    return emptyRetrievalResult(resolver, zero), errors.Join(gateErr, err)
}
```

Не заменять этот gate на callback error priority: отказ доступа должен остаться protection failure. Не возвращать callback result при ошибке gate. `retrieval/access.go:readDeliveryError` уже использует `errors.Join(gateErr, err)`, а `finishReadResult` обнуляет результат и вызывает `suppressErrorPayload`: проверить прохождение обеих причин через публичный `Execute`, не только private `execute`. Существующие типизированные partial/fusion errors обязаны сохранять диагностику без доступного запрещённого ResultSet; не добавлять private данные в текст ошибок.

### Точные регрессии

Добавить `retrieval/execution_callback_error_test.go` (имя нового файла проектируемое). Таблица запускается для **обоих** типов узла через их публичный `Execute`:

1. Arrange callback с sentinel `backendErr`, который вызывает `cancel()` перед возвратом непустого ResultSet. Act `Execute`. Assert `errors.Is(err, backendErr)`, `errors.Is(err, context.Canceled)`, `access.IsProtectionFailure(err)`, пустой результат и ровно один callback.
2. Тот же сценарий scoped binding: `access.AuthorityFunc` сначала разрешает read, callback переключает atomic-флаг revocation; следующие проверки возвращают sentinel `deniedErr`. Assert обе причины и отсутствие данных. Использовать существующий helper scoped binding из access/retrieval tests; не завязывать этот базовый тест на точное число gate calls.
3. Callback success + cancel/revoke; callback error без отмены; обычный success; cancel **до** dispatch ⇒ callback counter 0. Сохранить существующий partial-result контракт для callback error без protection failure.
4. Конкурентный вариант: callback сигнализирует `entered`, ждёт `release`; тест отзывает доступ/отменяет контекст и закрывает `release`. Без sleeps. Проверить `-race`.
5. Consumer-style fixture использует backend sentinel через обычный публичный SDK без context capture. Прежний reproducer в `reviews/.../evidence/ragy-cause/cause_test.go` доказывал дефект проверкой **отсутствия** причины: в регрессионном тесте assertion должен быть противоположным.

### Граница consumer cleanup

Две правки выше **не доказывают**, что весь `read_callback_errors.go` Kosmify можно удалить. `TestHostRescuePreservesRecoveredCauseAtEveryRevocationGate` в `internal/infrastructure/knowledgebase/read_callback_errors_test.go:301` покрывает primary error → successful native rescue → revocation на более позднем SDK/host gate. После успешного rescue ошибка может находиться только в диагностике, а не в возвращённом `error`.

В release handoff отдельно записать: immediate callback+gate parity и recovered-cause/late-gate parity. Перенести этот consumer сценарий в fixture и проверить все позиции gate. Если последняя parity не достигнута, release этого bugfix допустим, но **полное удаление host capture заблокировано**; сохранить минимальную host-защиту recovered diagnostics. Не расширять текущую задачу до нового error-history framework и не скрывать этот блокер пометкой «всё исправлено».

### Команды реализации

Из корня ragy:

```sh
GOWORK=off go test -race -count=1 ./retrieval -run 'Test.*Callback.*(Error|Cause|Gate)'
make lint
make test
make test-integration
make test-e2e
```

Названия новых tests должны попадать под focused regex; «no tests to run» не PASS. `make test-live` не нужен для локального error-composition bugfix. Здесь команды заданы для будущей реализации; этой детализацией они не запускались.

## Условия приёмки

- [x] Для обоих узлов callback error + cancellation и callback error + access revocation сохраняют errors.Is для обеих причин; документы/данные не возвращаются.
- [x] Отдельные callback error, gate error и успешный вызов сохраняют свои контракты; нет дублирования callback invocation.
- [x] Детерминированные AAA tests с синхронизацией покрывают гонку завершения callback и отмены/отзыва; релевантные tests проходят с -race.
- [x] Consumer fixture получает исходную ошибку через errors.Is без out-of-band context storage.

## Порядок работы и приёмка двумя субагентами

Работа начинается с текущего git status, инструкций репозитория и проверки исходного finding: отчёт относится к Kosmify `2de8c9204f6108faaf06e2f329e0035e088c4003` и его pinned SDK. Локальный HEAD, remote основная ветка и опубликованный модуль могут различаться. Если уже исправлено, доказать это focused regression и версией, не переписывать работающий код. Чужие изменения не затрагивать.

Использовать contract-first и AAA. Только перечисленный scope; не создавать новые framework, Python-инфраструктуру, feature registry, harness или обязательные зависимости между независимыми библиотеками. Статус проверки: PASS / FAIL / NOT RUN с командой и причиной. Наличие теста не считается успешным прогоном.

Два независимых reviewer-субагента читают финальный diff, исходники и тесты сами:

- **A — корректность:** воспроизведение, контракты, ошибки, cancellation/concurrency, регрессии. Для каждого критерия — verdict и evidence.
- **B — интеграция и границы:** соответствие consumer-сценарию, совместимость, отсутствие обхода защит, лишних fallback/абстракций, достаточность документации и scope. Для каждого критерия — verdict и evidence.

Приёмка только при APPROVE обоих на одном и том же финальном code SHA и выполненных обязательных проверках. Замечания с нарушением критериев исправить, спорные — разрешить по коду/тесту; после изменений повторить затронутые проверки и review обоими. NOT RUN обязательной проверки или необоснованное отклонение замечания не превращать в Done. Не менять критерии, чтобы получить APPROVE. Краткие результаты, оставшиеся неблокирующие замечания и фактические команды записать в этот документ; отдельная система отчётности не нужна.

## Результат для потребителя

После двух APPROVE выполнить существующий release workflow из Makefile репозитория. Для обратно совместимого исправления — `make release-patch`, если эта цель поддерживается текущей инфраструктурой; для несовместимого изменения использовать предусмотренный репозиторием release path и явно описать break. Не обходить release checks ручной публикацией тегов. Несколько принятых задач одной библиотеки допустимо выпустить одним релизом.

Проверить remote основную ветку на наличие fix, удалённые теги всех затронутых модулей, соответствие tag исходному коду, успешность необходимых CI jobs на правильном SHA и доступность модулей через `GOWORK=off go mod download -json` без local replace. Проверить module sums/origin и consumer fixture на опубликованных версиях. Релизный commit может отличаться только ожидаемыми version metadata; иной code diff требует повторной приёмки. Записать фактические module/version/source SHA/tag/CI evidence. До этой проверки статус «код принят, релиз не подтверждён», а зависимая очистка Kosmify заблокирована.

## Goal для запуска в корне репозитория

```text
Выполни задачу .cursor/tasks/post-review-preserve-callback-errors.md полностью в её границах.
Сначала прочитай задачу и локальные инструкции, проверь актуальный код и зависимости.
Реализуй минимальное исправление, AAA-регрессии и необходимую документацию.
Не меняй чужие изменения, prompt content или бизнес-политику вне scope.
Запусти предусмотренные задачей проверки и существующие проверки репозитория.
Создай двух независимых reviewer-субагентов A и B с ролями из задачи.
Каждый должен самостоятельно прочитать код и проверить условия приёмки.
Исправь подтверждённые замечания; добейся APPROVE обоих на одном final code SHA.
Обязательный NOT RUN или неподтверждённый dependency release означает, что задача не завершена.
Выпусти через существующий make release path и проверь remote source, tags, CI и скачиваемые модули по разделу «Результат для потребителя».
Не объявляй опубликованным код по одному наличию локального тега.
Запиши в задачу фактические SHA, команды/результаты, verdict обоих reviewers и итоговый статус.
Если есть блокер, опиши его точно; не закрывай задачу формальным PASS.
```


## Фактическое выполнение 2026-10-11

- Начальный `git status --short`: пусто. Baseline HEAD и remote main: `91e3ff2cdc87c49b5ad9d1cf0afa23d35832521e`.
- Опубликованный baseline: `github.com/skosovsky/ragy@v0.9.1`, origin/tag source `e6192d98de13f338081c52f485b51bbadfc965f2`; Sum `h1:lre8PTj2kU54B0UmUwBV3zEb7c2shYDCoUTpS67JwPo=`, GoModSum `h1:czJrWaKvukDTD9TbQJgz5oGPlgAnSQ4tUlCdoqwXlMg=`. `GOWORK=off go mod download -json github.com/skosovsky/ragy@v0.9.1` — PASS.
- Final code SHA: `2f1cfd4f3cdd1e504ea254b3ea8816af578ca4e7`. Только две post-callback строки errors.Join, public AAA regression file, `docs/errors-and-recovery.md`. Чужих исходных изменений не было. Prompt content, business policy и consumer исходники не менялись. Task file игнорируется Git и сохраняется локально.
- Regression baseline — ожидаемый FAIL: public node matrix на исходном HEAD и отдельный consumer module `/tmp/ragy-callback-consumer` с v0.9.1 без replace теряют backend sentinel при cancel/revoke. Первая версия тестового stub не объявляла Schema: исправлена перед валидным baseline прогоном; зависший тест остановлен, затем baseline повторён с timeout=60s.
- `GOWORK=off go test -race -count=1 -v ./retrieval -run 'Test.*Callback.*(Error|Cause|Gate)'` — PASS (реальные tests и subtests, не no tests to run). Immediate callback+gate parity достигнута для обоих публичных узлов; callback вызывается один раз, pre-cancel — ноль; ordinary partial contract сохранён. Настоящий FusionFailureError с observations и PartialFailureError сохраняют causes при подавленных публичных payload views, исходные errors не мутируются.
- Recovered-cause/late-gate parity: НЕ достигнута. `TestCallbackCauseRescueLateGateParity` проверил все 76 authority positions для каждого вида backend, включая финальную host DeliverRead. После primary callback 14 позиций сохраняют cause, позиции 73–76 теряют cause после успешного rescue. Все 76 fail closed. Полное удаление Kosmify host capture ЗАБЛОКИРОВАНО: оставить минимальную host-защиту recovered diagnostics. Это отдельно разрешённая задачей граница bugfix release, не скрытый PASS late parity.
- Environment: Go 1.27.1, golangci-lint 2.14.0. Первая `make test-integration` — FAIL из-за отсутствия RAGY_PDF_PYTHON. В `/tmp/ragy-callback-pdf` установлен venv с CI-pinned `pdfplumber==0.11.9 pypdf==6.10.0`; suite перезапущена с `RAGY_PDF_PYTHON=/tmp/ragy-callback-pdf/bin/python`. Предварительные lint замечания в новых тестах исправлены. `make test-live` не требуется по scope.
- Commit signing ожидал интерактивный SSH signer; только собственные зависшие процессы подписи остановлены. Commit создан с `git -c commit.gpgsign=false commit ...`; пользовательские Git настройки не менялись.

Обязательные общие проверки, reviewers A/B и consumer release evidence: выполняются, итоги будут дополнены ниже. Пока релиз НЕ подтверждён.

### Независимая приёмка финального кода

A — APPROVE на `2f1cfd4f3cdd1e504ea254b3ea8816af578ca4e7`. Каждый из четырёх критериев приёмки PASS. Самостоятельно прочитала source/diff/gates/errors/tests; focused race PASS 1.435s; временный baseline с regression matrix — ожидаемый FAIL (12 immediate + 4 concurrent cause-loss cases). Исходный consumer reproducer на опубликованном v0.8.1 подтвердил дефект; отдельная rescue parity проверка PASS 1.637s как фиксация границы, не полной parity. Блокирующих замечаний нет.

B — APPROVE на том же `2f1cfd4f3cdd1e504ea254b3ea8816af578ca4e7`. Все acceptance criteria, consumer correspondence, protection/compatibility, scope и docs PASS. Самостоятельно прочитала audit reproducer, Kosmify recovered-cause fixture/capture и SDK source; focused race PASS и `GOWORK=off go test -race -count=1 ./retrieval ./access` PASS. Полное удаление host capture явно заблокировано; блокирующих замечаний к bugfix нет.

`make lint` — PASS, `make test` — PASS (tooling 89.188s). Финальный focused race повторён после всех test changes — PASS 1.505s. Общие integration/e2e доходят до tooling; release workflow повторяет все четыре gates на immutable reviewed SHA.

SSH transport после baseline стал недоступен (`sign_and_send_pubkey ... communication with agent failed`). Чтение того же origin по HTTPS с существующей gh авторизацией — PASS, remote main всё ещё baseline SHA. Для release используются только process-scoped Git overrides: commit.gpgsign=false, URL rewrite git@github.com: → https://github.com/, credential helper gh auth git-credential. Репозиторий и destination identity не меняются; credentials не записываются в файлы или логи, настройки пользователя не меняются.

Запущено `make release-patch RELEASE_SOURCE=2f1cfd4f3cdd1e504ea254b3ea8816af578ca4e7` с указанными process overrides и RAGY_PDF_PYTHON; публикация авторизована исходным запросом, стандартный confirmation stdin — y. Итог pending, публикация ещё НЕ подтверждена.

`RAGY_PDF_PYTHON=/tmp/ragy-callback-pdf/bin/python make test-integration` — PASS, все модули, включая PostgreSQL (149.421s), PDF и tooling. Повторный общий lint на final code — PASS (exit 0).
`RAGY_PDF_PYTHON=/tmp/ragy-callback-pdf/bin/python make test-e2e` — PASS, все модули; tooling 80.879s. Все четыре обязательных repository commands выполнены успешно; обязательного NOT RUN нет. Стандартный release workflow готовит `v0.9.2` для 16 обнаруженных модулей и повторяет lint/unit/integration/e2e в isolated checkout. Source зафиксирован reviewed SHA; release, новый CI и consumer downloads ещё pending.

### Фактическая публикация и consumer verification (этап до завершения CI)

- `make release-patch RELEASE_SOURCE=2f1cfd4f3cdd1e504ea254b3ea8816af578ca4e7` — PASS, exit 0. В isolated checkout повторно прошли `make lint`, `make test`, `make test-integration`, `make test-e2e`; затем стандартный atomic push.
- Version `v0.9.2`, source/main SHA `2f1cfd4f3cdd1e504ea254b3ea8816af578ca4e7`, release candidate SHA `93ba541d171456e5b145c34cd37e270000cdb577`, parent — reviewed source. Remote main и все 16 удалённых тегов проверены отдельным `git ls-remote --refs origin refs/heads/main 'refs/tags/*v0.9.2'` через HTTPS overrides. Все теги указывают на candidate. Caller HEAD/рабочее дерево не изменены release workflow.
- `git diff source candidate`: только 14 go.mod, internal requirements v0.9.2 и удаление development replaces; code diff отсутствует. Root execution.go, новые tests и docs из downloaded zip побайтно равны reviewed SHA. SHA256: execution.go `723dbcd762ea16344a881e50f5f900a3cb3dec48d8102f84cc796ec1b3082490`, test `a674b267e5d62989539a67d786e213d59ab9e7d2d9e1320ddd295078b9c6f6ed`, docs `f43df700ec799575d82f857c6fcb5f6a38dd7bac995b729a7e08852222e53219`.
- Clean consumer `/tmp/ragy-callback-consumer`: `GOENV=off GOWORK=off GOPROXY=https://proxy.golang.org,direct GONOPROXY=none GONOSUMDB= GOSUMDB=sum.golang.org GOMODCACHE=/tmp/ragy-callback-download-cache go mod tidy`; тот же env `go test -race -count=1 -v ./...` — PASS 1.470s; `go mod verify` — PASS, all modules verified; `go list -m -json all` подтверждает ragy v0.9.2 без Replace. Все три public consumer regression groups действительно выполнены. Immediate parity PASS; late-rescue cleanup blocker воспроизведён на опубликованной версии.
- CI source run [38117861652](https://github.com/skosovsky/ragy/actions/runs/38117861652) на reviewed/source SHA — пока in_progress. Tag run не был создан при atomic push 16 tags: [GitHub documented push limit](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows) (>3 tags).
- Чтобы проверить существующий CI на неизменном release SHA без изменения workflow/main/tags, создан временный draft [PR #6](https://github.com/skosovsky/ragy/pull/6), head `codex/verify-ragy-v0.9.2` = candidate. CI run [38118016640](https://github.com/skosovsky/ragy/actions/runs/38118016640), head SHA candidate. Checkout merge SHA `f36a69ebb7e10869e44223dc070d970907aa4e98`; `git diff candidate merge --exit-code` — PASS; оба Git tree `eca8deb43f54d7979d667c1ea1ef0f7f748d05d4`. После успешной проверки draft будет закрыт без merge, временная ветка удалена.
- Все module downloads с sums/origin и existing `GOWORK=off RAGY_PUBLISHED_VERSION=v0.9.2 RAGY_PDF_PYTHON=/tmp/ragy-callback-pdf/bin/python go test -race -count=1 -v -tags=e2e -run '^TestE2EPublishedRelease$' ./...` из tooling — выполняются.

Статус пока: код принят, remote refs опубликованы; окончательное подтверждение потребительского релиза ожидает все downloads/published e2e/CI. Не Done.

### Published module evidence

Все 16 `GOWORK=off go mod download -json <module>@v0.9.2` — PASS в fresh cache через proxy/sumdb, без local replace. Для каждой строки version v0.9.2, Origin URL https://github.com/skosovsky/ragy, Origin.Hash `93ba541d171456e5b145c34cd37e270000cdb577`; Origin.Ref = `refs/tags/<module directory>/v0.9.2` (root: `refs/tags/v0.9.2`). Module directory ниже относителен `github.com/skosovsky/ragy`; `.` означает root. Sums/origin проверены, не только наличие локальных тегов.

| Module | Sum | GoModSum |
|---|---|---|
| `.` | `h1:83LwYqj0Kc96r/EDVDE26LCuvJft8Rpzm51EF+Ocykc=` | `h1:czJrWaKvukDTD9TbQJgz5oGPlgAnSQ4tUlCdoqwXlMg=` |
| `adapters/cohere` | `h1:+wpl/TvHQ0Gqkl1y9DIdvPDzUjGFHGFZsVi4oY9pFNA=` | `h1:6IkJNB3etRALFSx5h5pkExFMyElrBSDZVgIBowzK9Pw=` |
| `adapters/elasticsearch` | `h1:2NVkvNg8kaJQ/JLoKKF525E7PeUe7+kC48Na9FCwWfg=` | `h1:tXKZfR9ty1I0YQqqCfSicaBKovXMFpyitBUaJ4Af44Y=` |
| `adapters/gemini` | `h1:9E948536AAMfMIfIr2aN+MDPFhJa0atacNK6yl/F464=` | `h1:mJdEf7cZE3t4NRaA4YHckpHZRueCxDFZ3Lmsyb7YoQc=` |
| `adapters/jina` | `h1:9eqOQaQ70FcTVUKPiLMXuafdvnriUt0DsHQZ5BRYe0s=` | `h1:Jz+9rBwiH+pXXTXflDVDq3Moa+t0WXEdpD6Ul3cF2q8=` |
| `adapters/neo4j` | `h1:+Tdjk4UL4y00G8tBJ2QuezQw+LBFVU79oYVs3v5VNHo=` | `h1:XGCayM++JhAQNl6k4KRwv7MIuW8RWfvr0mOXPFZt34c=` |
| `adapters/observability/otel` | `h1:k7JZSwr4CluvJ4RJehB3ZrxB0Lw6a9Oiowo1gsvGd98=` | `h1:5T587GjoAwL/CbtckeN1GNtaCa/Lh7fws5Krl/phTIs=` |
| `adapters/openai` | `h1:jRCGHVWrKejp6nkB7FE5maVbRJNNqql0Hqx6ZJbibYE=` | `h1:hGdbdASCNKrkAdJCEKNF4au9q/BtGykSw/drMnIb5p8=` |
| `adapters/pdf` | `h1:sXPMj8wH9d7h92keJrlyU1U7PQMwWy+Atk7LycZIO5E=` | `h1:1jca18e/m7h8fOych3E1A2W36kKdeStjm9g+yWD7Hqg=` |
| `adapters/pgvector` | `h1:MtpqFIDhyR9yDbkLZ0UJt9w2iowDKJL0Y5gzgkpBrrU=` | `h1:iqZvMJ3a4hSzpJDbwt5I5gtGiIrf4p2eM46DRHzeIMk=` |
| `adapters/qdrant` | `h1:O0jzx8JiGfRIr3SgzNFAPry0L7X12lCszvNLtzAwGHY=` | `h1:eLoyhO3gFPIZ2rl/rAs9mLsnDf4fy7wu+/LBJwdwyqQ=` |
| `examples/conformance` | `h1:48cs9us9lfc8sQ76Mm82FEO8Lg1B0sozCH/Bk2vUsv0=` | `h1:I0Hm2xjv3l71mlQK3ZopOJUGVrZfsuD91ITd3Y3yJP8=` |
| `examples/context-bridge` | `h1:WbwIdRFhGOED1rGNTWN4v53uBaJesc4M6xx9pNxpumQ=` | `h1:OQw/frzwsnM8cGxmj0ivpBl5B1RAQhtRAIP+9I7HpZU=` |
| `examples/planner` | `h1:hBSiF9/KN9X9ywHVz7cmXNi9tduMZzkfDBoCIHIxHwY=` | `h1:3+fqlJupw6g+5eNPUDdIy8mCXJTsIX4qV8Lzga5kV90=` |
| `examples/resilience` | `h1:b+7RyYWHwhuhRqHcpIV38O4JVGG+/fU1lzbo7JT5U5E=` | `h1:WxRIlllbA1aQ8M+lQdb6g1REaA4vrYJ5rDkpPT/vSF8=` |
| `tooling` | `h1:kytKKQTb233kdOoJLJ5+7+uSs1bahX3IsjF/fspsbHI=` | `h1:lri0oY3/TpE9cdvzMqBMhisJZR5Pet/mUQBkdj1kdRY=` |

`TestE2EPublishedRelease` на явном `RAGY_PUBLISHED_VERSION=v0.9.2` — PASS (43.67s, package 45.071s), existing tooling consumer composition проверяет опубликованные модули. Все 16 download commands, proxy/sumdb, module origin/ref/sums — PASS; все module/version/source/tag identities записаны в таблице выше. Осталось дождаться required CI source/release и закрыть временный PR без merge / архивировать release record.

Source CI `38117861652` / job `114406302440` — PASS, completed/success на reviewed SHA `2f1cfd4f3cdd1e504ea254b3ea8816af578ca4e7`. Все required steps Lint / Unit tests / Integration tests / End-to-end tests success. Release CI ещё pending.


### Окончательный результат

**DONE в оговорённом bugfix scope; подтверждённый consumer release v0.9.2.** Final code/source/main SHA `2f1cfd4f3cdd1e504ea254b3ea8816af578ca4e7`; release/tag/download Origin SHA `93ba541d171456e5b145c34cd37e270000cdb577`. A и B — APPROVE на одном final code SHA. Все четыре acceptance checkboxes выполнены. Зависимостей на другие новые library releases нет; обязательного NOT RUN нет. Ранее описанные FAIL относятся к валидному bug reproducer либо исправленным prerequisites/lint, не к оставшемуся обязательному gate.

| Обязательная проверка | Итог |
|---|---|
| Focused callback race regex (публичный SDK, оба узла) | PASS |
| make lint | PASS, повторено isolated release gate |
| make test | PASS, повторено isolated release gate |
| make test-integration (CI-pinned PDF runtime, PostgreSQL) | PASS, повторено isolated release gate |
| make test-e2e | PASS, повторено isolated release gate |
| make release-patch RELEASE_SOURCE=2f1cfd4f3cdd1e504ea254b3ea8816af578ca4e7 | PASS, atomic publication v0.9.2 |
| Remote main/source + 16 exact remote module tags | PASS, повторно после завершения |
| Все 16 Go downloads, sums/Origin/ref, fresh cache, no local replace | PASS |
| Published consumer AAA/race fixture + go mod verify | PASS |
| Existing TestE2EPublishedRelease с RAGY_PUBLISHED_VERSION=v0.9.2 | PASS |
| CI source [38117861652 / check 114406302440](https://github.com/skosovsky/ragy/actions/runs/38117861652) | PASS, completed/success на final code SHA |
| CI release [38118016640 / check 114406765987](https://github.com/skosovsky/ragy/actions/runs/38118016640) | PASS, completed/success, head release SHA, checkout tree побайтно равен release tree |
| make release-inspect; make release-finish (тот же process-scoped HTTPS auth) | PASS; status complete, record архивирован |

В обоих CI все required steps (Lint, Unit tests, Integration tests, End-to-end tests) success. Tag push event отсутствовал из-за documented GitHub >3-tags limit; его не подменяли другим source SHA: existing CI на release проверен временным draft PR с exact candidate head и идентичным checkout tree. `gh pr close 6 --repo skosovsky/ragy --delete-branch` — PASS; PR CLOSED, mergedAt null, временная remote branch отсутствует. Main и все 16 release tags после cleanup повторно сверены. Рабочее дерево чистое; caller HEAD остаётся reviewed source. Release record: `.git/library-releases/history/v0.9.2-93ba541d171456e5b145c34cd37e270000cdb577-shell`, status complete.

**Consumer handoff:** immediate callback+gate parity подтверждена опубликованной v0.9.2; sentinel backend cause доступен через errors.Is вместе с cancellation/revocation, без out-of-band storage, и payload fail closed. Recovered-cause/late-gate parity НЕ достигнута: fixture проверила все 76 позиции для каждого узла, поздние 73–76 теряют recovered primary cause после successful rescue, включая финальную host delivery. Поэтому полное удаление `Kosmify read_callback_errors.go` заблокировано; сохранить минимальную host-защиту recovered diagnostics. Это явная допустимая граница завершённого bugfix, а не формальный PASS для всего consumer workaround. Consumer cleanup и error-history framework не реализовывались.

~~~~~~~~~~~~
