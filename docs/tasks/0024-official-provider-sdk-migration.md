---
id: 0024
title: "Перевести provider adapters ragy на официальные SDK"
status: done
priority: medium
created: 2026-12-26
---

## Зачем

Перевести provider adapters ragy на официальные SDK. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/9cb6bbf111d4e1769c12529bd4192b0d16ce80cb). Источник `.cursor/tasks/official-provider-sdk-migration.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# Перевести provider adapters ragy на официальные SDK

Статус: **COMPLETE — all mandatory criteria met; A 50/50 = 100%, B APPROVE on the same final snapshot.**
Дата: 11 октября 2026.
Baseline исследования: `fde95a0a25c597a6f7e168a98cef4a62e8166548`. Перед работой сверить HEAD, status, локальные инструкции и актуальные опубликованные SDK. Существующие задачи и пользовательские изменения не перезаписывать.

## Цель и границы

Заменить собственные API-клиенты OpenAI, Gemini и Cohere официальными SDK, сохранив retrieval/embedding/rerank контракты ragy. Наш код отвечает за доменное преобразование и проверки, официальный SDK — за запросы, DTO, transport, auth и provider errors. Работать Spec/Contract-First; архитектурный принцип — небольшие адаптеры и документированные upstream limitations без форков.

Обязательная реализация:

| ID | Текущая часть | Целевое направление |
| --- | --- | --- |
| R-SDK-01 | adapters/openai/dense/client.go | OpenAI embeddings через github.com/openai/openai-go/v3; актуальную major/version подтвердить до изменения |
| R-SDK-02 | adapters/openai/structured/client.go | Structured completions через официальный OpenAI SDK, сохраняя текущую операцию chat/completions и schema/refusal semantics; не переводить автоматически на Responses |
| R-SDK-03 | adapters/gemini/dense, multimodal, internal/wire | google.golang.org/genai; соответствие text/multimodal embedding endpoints и task/profile mapping |
| R-SDK-04 | adapters/cohere/rerank/client.go | github.com/cohere-ai/cohere-go/v2; mapping рангов, индексов, score и usage |
| R-SDK-05 | internal/providerhttp | Удалить provider-specific transport/DTO code, ставший ненужным; не ломать оставшихся потребителей |

Официальные проекты: https://github.com/openai/openai-go, https://github.com/googleapis/go-genai, https://github.com/cohere-ai/cohere-go. SDK наличие не доказывает поддержку каждой используемой модели/операции: проверить конкретные публичные API.

Отдельный обязательный inventory, без самовольного расширения реализации:

- Jina dense/tensor: установить, есть ли официальный поддерживаемый Go SDK для используемых endpoints. Не подменять его community package и не утверждать, что он существует, без проверки primary sources. Если подходящего SDK нет, оставить текущую интеграцию как явно обоснованное исключение этой задачи; отразить потребление providerhttp. Если SDK найден и покрывает операции, описать отдельный follow-up scope, не скрывать его под завершённой миграцией OpenAI/Gemini/Cohere.
- Qdrant/Elasticsearch/Neo4j: сейчас это BYO Client/Runner bridges, а не самостоятельные native drivers. Проверить связь с официальными клиентами и зафиксировать пробелы; реализация новых storage bridges не входит в эту задачу. Не удалять interfaces лишь из-за отсутствия driver dependency.
- Не связывать ragy с prompty ради доступа к SDK. Соседние библиотеки, приложение Kosmify, stores и core retrieval algorithms не мигрировать в рамках этой задачи.

## Контракты, которые необходимо сохранить

Прочитать embedding/README.md, adapter README, access/delivery, budget и текущие error-cause contracts. Учесть выполненные задачи post-review-preserve-callback-errors и post-review-recovered-causes-delivery; не откатывать их гарантии.

- Config.Space: model revision, preprocessing, dimension и metric — host-owned identity. SDK model string не заменяет identity и не доказывает совместимость сохранённых векторов.
- Query/document/similarity task mapping, входной порядок, batch cardinality, duplicate/missing/out-of-range response indices, dimensions и finite vector values проверяются адаптером.
- Не добавлять скрытую normalization, truncation, batching, retry, re-embedding или смену model. Изменение chunking/call count требует явного контракта и tests.
- Gemini multimodal: bytes/MIME/content order, supported backend/model и task type; не подменять multimodal text-only вызовом.
- Cohere: map provider result index на исходный document, top-N, score semantics, частичный ответ и корректный порядок. Score не считать probability.
- Structured completion: явная schema, host Validate и CountTokens, отказ модели, incomplete result, max tokens и parsing. Не подменять provider refusal ошибкой схемы. Различать capability SDK/model/backend.
- Limits: input count/bytes, encoded request/response limits, deadlines, token budgets. Byte limit не является token или billing limit. Там, где точный прежний wire budget невозможно измерить через публичный SDK, документировать изменённую гарантию, а не создавать capture parser.
- Usage Known/Unknown и единицы accounting сохраняются; observed usage не исчезает при последующем отклонении payload. SDK-неизвестные counters не заменяются нулевым известным usage.
- Access/freshness/final delivery gates, отмена, protected errors и recovered causes сохраняют текущие гарантии. Нельзя оправдывать их нарушение upstream limitation.
- Provider SDK error types/cause сохраняются там, где это не раскрывает private payload; не включать secret/body в пользовательский Error(). SDK restriction и domain validation имеют разные причины.

## Проектирование API и карта миграции

1. Составить пооперационную матрицу текущих constructor/config/port методов, request/result fields, limits и ошибок.
2. Спроектировать injection официального клиента либо узкого operation port, который SDK реально реализует без consumer-written wire layer. Для optional interface поставить готовое concrete SDK binding.
3. Host-конфигурация SDK отвечает за credentials, endpoint, transport, retries; настройки adapter — за Space, metadata, validation и доменные limits. Не копировать все SDK options в Config.
4. Сопоставить default endpoint, private/custom endpoint, auth и retry semantics; не наследовать изменённые defaults незаметно.
5. Breaking changes оформить одним migration guide с before/after examples. Не сохранять старый HTTPClient/Doer путь как альтернативный production API-клиент.
6. providerhttp удалять только после inventory всех callers. Jina или другие out-of-scope consumers могут законно оставить общий helper; исключение указать в cleanup report.

## Проверки, специфичные для ragy

- Реальный официальный SDK + локальный server: OpenAI embedding, structured completion, Gemini text/multimodal embedding, Cohere rerank.
- Batch order/count, dimension mismatch, nonfinite/malformed values, empty response, duplicate indices и ragy.ErrUnsupported для неподдерживаемого профиля.
- Structured schema, refusal/incomplete, provider failure, usage до error, invalid schema до dispatch.
- Source authority и cancellation на final delivery, error identity прежних исправлений, no-success payload при protection failure.
- Retry fixture считает network attempts; explicit SDK config и deadline не вызывают скрытую вторую операцию вопреки контракту.
- Known SDK precision/normalization limitations оформлены отдельными fixtures; доменная точность не объявляется гарантированной, если SDK её теряет.

## Этапы

- [x] R0. Baseline и SDK inventory; Jina/storage disposition; exact version selection.
- [x] R1. Контракт и матрица current → SDK → ragy, registry ограничений и migration API.
- [x] R2. Реализация OpenAI dense/structured на официальном SDK.
- [x] R3. Реализация Gemini dense/multimodal и Cohere rerank на официальных SDK.
- [x] R4. Removal собственного provider wire code, cleanup dependencies, обновление examples/docs.
- [x] R5. AAA regression/integration и all-module checks, GOWORK=off consumer fixtures.
- [x] R6. Два независимых reviewers, исправления, recheck и итоговый отчёт.

## Обязательное решение о зависимостях

- Использовать официальные опубликованные версии SDK, закреплённые в go.mod/go.sum. Перед реализацией проверить доступные релизы и выбрать точную версию по fixtures; текущий pin не объявлять последним без проверки.
- **Форки, patched vendor, replace на изменённую копию, cherry-pick upstream-кода, собственный HTTP/SSE/NDJSON parser ради обхода SDK запрещены.** Не импортировать internal packages SDK и не использовать unsafe/reflection для доступа к ним.
- Известные upstream-ограничения принимаются и документируются; не нужно ждать их исправления или создавать свой клиент. Это не оправдывает ошибки нашего mapping, потерю доступных SDK данных или обход authorization.
- Для каждого ограничения завести запись: ID, provider/operation, точная SDK version, воспроизводящий input, наблюдаемое поведение и влияние, ссылка на issue/PR либо явное отсутствие найденной ссылки, принимаемая семантика, characterization test, условие повторной проверки при обновлении. Комментарий у затронутого кода ссылается на запись.
- Characterization tests показывают поведение зависимости; passing такого теста не означает корректность upstream. При изменении поведения в новой версии явно пересмотреть запись и ожидаемые результаты, затем заменить проверкой исправленного поведения. Не использовать бессрочный Skip/xfail вместо evidence.
- Не обещать lossless числа, source fidelity, неизвестные usage counters, schema support или отмену удалённого эффекта, если SDK их не обеспечивает. Потерю после декодирования нельзя исправлять json.Marshal уже округлённого DTO.
- Где неподдерживаемый ввод распознаётся до вызова, вернуть явный unsupported до I/O. Если SDK не предоставляет целую операцию, обозначить capability unavailable и миграционное последствие; не скрывать исчезновение операции и не подменять её другой. Для обязательной пользовательской операции без SDK пути вынести scope-решение пользователю, не создавать fallback wire client.
- Использовать публичные настройки SDK для retry, HTTP client, endpoint, timeout и auth. Зафиксировать фактическую retry/cancellation семантику. Отключить SDK retries там, где это поддерживается и нужно host contract; не обещать single-dispatch при непроверенной настройке.
- Host владеет secrets, HTTP/SDK client и lifecycle. Не мутировать переданную конфигурацию, не закрывать заимствованный клиент/transport, не вводить глобальную конфигурацию. SDK-типы допустимы на границе optional adapter; core сохраняет BYOT и не зависит от provider SDK.

## Проверка двумя независимыми субагентами

После реализации и обязательных checks запустить двух отдельных review-субагентов, не участвовавших в реализации. Оба читают задачу, новый контракт, исходники/diff и evidence одного snapshot. До собственных verdict они не получают выводы друг друга. Самооценка основного агента и ранее зелёные тесты не заменяют ревью.

**Reviewer A — полнота в процентах.** Разложить обязательный scope на проверяемые пункты со стабильными ID, зафиксировать знаменатель и evidence по каждому. Полнота = 100 × полностью выполненные и подтверждённые пункты / все обязательные пункты. Показать числитель, знаменатель, процент и разбивку по адаптерам, контрактам, тестам, cleanup и docs. Частично, blocked и непроверено не засчитываются. Документированное и протестированное принятое ограничение SDK закрывает требование обработки ограничения, но не означает исправления upstream. Не уменьшать знаменатель ради 100%; исключения scope требуют явного решения пользователя. Verdict COMPLETE только при 100%, иначе INCOMPLETE с gaps.

**Reviewer B — ошибки и регрессии.** Независимо проверить mapping, ownership/concurrency, privacy, errors, cancellation, retries, usage, schemas и поведение на adversarial inputs. Каждый finding: severity, файл/строка, repro или проверяемое обоснование, влияние и условие закрытия. Известный принятый upstream defect не повторять как дефект адаптера; недокументированную зависимость от него или неверное обещание считать finding. Verdict APPROVE либо REQUEST_CHANGES; непроверенные области назвать явно.

Основной агент исправляет findings/gaps, запускает затронутые проверки и получает recheck. Финальные **100% + APPROVE** относятся к одному конечному snapshot: SHA и идентификатор uncommitted diff при его наличии. После содержательных изменений прежние verdict не выдавать за новое ревью. Неразрешённые подтверждённые дефекты адаптера блокируют завершение; принятые и зафиксированные SDK-ограничения — нет.

## Общие проверки и evidence

- Новые tests по AAA. Настоящий официальный SDK в локальных HTTP/stream fixtures; fake interface unit tests сами по себе не доказывают интеграцию SDK.
- Проверить request serialization, результат, ошибки и дополнительные фактические запросы; auth headers/secrets не записывать в evidence.
- Cancellation до dispatch, во время ответа и при остановке consumer; конкурентное использование; malformed/partial response; отсутствие ложного success и утечек goroutine/body.
- SDK upgrade regression fixtures, GOWORK=off consumer compile/run, корректный граф optional modules без скрытого workspace replace.
- Прочитать актуальный Makefile; выполнить make test, make lint и применимые integration/e2e targets. Root go test ./... не покрывает nested modules. Фиксировать команды, exit codes, версии и snapshot. Пустой набор tests не считать выполненной integration-проверкой.
- Не выполнять платные live calls без отдельной авторизации. Offline fixtures не объявлять live certification. Не публиковать релиз, не запускать release-* targets, не создавать внешние issues/PR и не менять соседние приложения.

## Общие критерии завершения

- [x] Для каждой включённой операции официальный SDK владеет provider wire protocol; обходной production backend удалён.
- [x] Core независим от provider SDK, BYOT и публичные execution/ownership границы сохранены.
- [x] Полная матрица current → target содержит owner, SDK API/version, status, evidence и миграционное последствие.
- [x] Известные ограничения зависимости зарегистрированы, отражены в коде/docs и characterization tests; гарантии не завышены.
- [x] Нет форков, patched vendor, обходных парсеров и скрытых fallback/retry.
- [x] Legacy cleanup, examples, migration docs и обязательные module/consumer checks завершены.
- [x] Reviewer A подтвердил 100% scope, Reviewer B выдал APPROVE на том же final snapshot; findings закрыты с recheck.
- [x] Итоговый отчёт разделяет implemented, SDK-limited, unsupported и not verified; upstream limitations не названы исправленными.

## Goal на реализацию

Текст для отдельного запуска; создание этого файла не активирует goal:

> Реализуй задачу `.cursor/tasks/official-provider-sdk-migration.md` в ragy по Spec/Contract-First до выполнения всех обязательных критериев. Переведи OpenAI embeddings/structured completions, Gemini text/multimodal embeddings и Cohere rerank на официальные SDK; для Jina и storage bridges выполни только определённый задачей inventory/disposition. Используй только официальные опубликованные SDK и публичные API, закрепи версии. Форки, patched vendor, private API, копирование SDK-кода и собственные provider transport/parser обходы запрещены. Сохрани независимость core, BYOT, host ownership и корректность нашего mapping. Известные ограничения SDK прими явно: воспроизведи, зарегистрируй со ссылками/версиями, добавь комментарии и characterization tests, обнови документацию и процедуру проверки при upgrade. Они не блокируют завершение при выполненном требовании документирования, но не называй их исправленными и не обещай недоступных гарантий. Не теряй SDK-доступные возможности молча; неподдерживаемые операции отрази в capability/migration matrix, scope-конфликт вынеси пользователю без создания fallback. Удали заменённый legacy, поставь runnable examples, выполни AAA tests и применимые проверки всех модулей/GOWORK=off consumers. Запусти двух независимых review-субагентов: A — полнота обязательных требований в процентах с фиксированным знаменателем и evidence, B — ошибки/регрессии. Исправь замечания и получи 100% + APPROVE на одном конечном snapshot. Не запускай платные live calls, release/publish, внешние issues/PR и не меняй соседние приложения. Заверши отчётом о покрытии, проверках, обоих verdict и известных ограничениях зависимости.

## Implementation evidence (2026-10-11)

- Baseline SHA matches fde95a0a25c597a6f7e168a98cef4a62e8166548; initial tree clean.
- Spec/Contract-First decision: `docs/provider-sdk/contract.md`, written before adapter implementation.
- Official pins: OpenAI v3.76.0, genai v1.73.0, cohere-go/v2 v2.19.0, resolved from public Go module registry before implementation.
- Migration/capability/inventory: `docs/provider-sdk/matrix.md`; breaking constructor migration: `docs/provider-sdk/migration.md`.
- SDK limitations are accepted in `docs/provider-sdk/limitations.md`, with code comments and characterization tests; no patched SDK/fork/private API/provider parser fallback.
- Own OpenAI/Gemini/Cohere transport/DTO code removed; Jina retains providerhttp per inventory exception. Core remains SDK-independent.
- Offline real SDK HTTP fixtures pass, including concurrency/attempt-count and SDK error cause probes; no paid live/release/publish/external issue/PR/sibling application mutation.
- All four final all-module checks exit 0, logged under `evidence/official-provider-sdk-migration/final/`; reviewer A COMPLETE 50/50 = 100%, reviewer B APPROVE on the same final snapshot.


## Final acceptance report

Source manifest: `f87864bfa2cc1ecb617acae0ef0c5085c7abe04933781efdbc6f80ff9d7c07ec`.
Baseline HEAD: `fde95a0a25c597a6f7e168a98cef4a62e8166548`.
Diff SHA-256: `3bbb58bafc2ab5e95b141039d59f551b5bec4e5f951910007feeb23bdbd4e66e`.
Manifest excludes mutable task progress and evidence; exact file hashes are in [snapshot.json](evidence/official-provider-sdk-migration/snapshot.json).

### Implemented

All five required operations use official published pinned SDKs: OpenAI embeddings and strict structured chat (`openai-go/v3 v3.76.0`), Gemini text and multimodal embeddings (`genai v1.73.0`), Cohere V2 rerank (`cohere-go/v2 v2.19.0`). Host constructs and owns SDK/HTTP clients, credentials, custom endpoints and lifecycle. Per-call public retry options enforce one SDK attempt in offline fixtures; host retry example is explicit. Core has no SDK dependency, BYOT and domain execution contracts remain intact. Migration includes constructor changes, observable usage/cause propagation, safe error strings, mapping admission, runnable examples and deleted replaced provider wire implementation.

Jina and storage are inventory/disposition only: [matrix](../../docs/provider-sdk/matrix.md), [inventory evidence](evidence/official-provider-sdk-migration/inventory-evidence.md). Jina legacy providerhttp remains deliberately; storage bridges remain domain bridges with host mapping, without SDK adoption implied.

### SDK-limited (accepted, not fixed)

[SDK-L01–L08 registry](../../docs/provider-sdk/limitations.md) records exact versions, inputs, observed behavior, official source links, issue-search outcome, comments/tests and upgrade recheck procedure. Representation byte bounds do not guarantee wire/peak allocation bounds; OpenAI normalizes provider envelopes and has the characterized canceled-headers body lifecycle limitation/custom URL behavior; Gemini API SDK discards usage/model/shape; Cohere uses float64 billing counters, cannot expose scalar presence, and cannot salvage usage after typed decode failure. No custom transport/parser workaround restores these unavailable guarantees.

### Unsupported and not verified

[Capability matrix](../../docs/provider-sdk/matrix.md) identifies unsupported profiles/options explicitly, including Vertex embedding backend for these GeminiAPI profiles, and options outside the current domain port. No required operation lacks a public SDK path and no scope conflict/fallback was introduced. Paid/live provider behavior is not verified; validation uses real official SDKs against offline fixtures. No release/publish, external issue/PR or adjacent application change occurred.

### Checks and independent reviews

All-module `make test`, `make lint`, `make test-integration`, `make test-e2e` final repeat **PASS, all four exit 0**, across all 16 modules under [final evidence](evidence/official-provider-sdk-migration/final/). `make test` runs fresh race tests; lint reports 0 issues. Real SDK integration fixtures cover all five migrated operations; applicable tagged PostgreSQL/PDF and consumer fixtures executed. During the final run, the only source-manifest change was one documentation claim narrowed from content/config to content representation; all code, tests and module hashes remained unchanged, verified independently by both reviewers and recorded in run-meta.json. Initial all-module checks passed; intermediate frozen repeat exposed an unused nolint after adding the transport regression test and was corrected. All three adapter modules passed independent reviewer race checks and real-SDK fixtures. Applicable consumer tests use `GOWORK=off`, local source-candidate module artifacts without workspace replace, plus existing published consumer baseline; no new version was published. Python/PDF and PostgreSQL fixture setup is logged. Exact tool versions/pins: [versions](evidence/official-provider-sdk-migration/versions.log).

Reviewer A initial verdict: 47/50=94%, with only final checks, paired acceptance and report pending; denominator stays 50. Reviewer B initial REQUEST_CHANGES B-01 (Gemini transport failure mapped to protocol) was fixed using public `url.Error` cause classification. `TestSDKTransportFailureClassification` verifies unavailable/cause/privacy/single attempt via the real SDK; malformed response fixtures retain protocol classification. Reviewer B final recheck: **APPROVE**, B-01 CLOSED on the exact final source manifest above, including the documentation clarification. Reviewer A final recheck: **COMPLETE, 50/50 = 100%**, unchanged denominator, on the same final source manifest and diff. Breakdown: adapters 10/10, contracts 14/14, tests 12/12, cleanup/scope 6/6, docs/dependencies 6/6, final acceptance 2/2. Both reviewers independently verified all 769 hashes; no unresolved findings or mandatory gaps remain. Reports: [A report](evidence/official-provider-sdk-migration/reviewer-a.md), [B report](evidence/official-provider-sdk-migration/reviewer-b.md).

~~~~~~~~~~~~
