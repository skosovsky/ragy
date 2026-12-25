---
id: 0021
title: "безопасная передача retrieval evidence в host context"
status: done
priority: medium
created: 2026-12-26
---

## Зачем

безопасная передача retrieval evidence в host context. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/de1cabfd57c54cbb003f263e09477abc86951492). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/docs/task21.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# ТЗ: безопасная передача retrieval evidence в host context

Источник: https://github.com/skosovsky/ragy/issues/4

Статус: к реализации. Проверены описание issue, отсутствие комментариев, текущие contracts и существующие задачи. Следующий общий номер — 21: номера 13–20 уже заняты в соседних каталогах задач. Это follow-up по композиции, а не повтор прежнего roadmap.

## Результат и архитектурное решение

Поставить исполняемый optional consumer example, контракт mapping и regression suite для цепочки retrieval → canonical state validation → context materialization → durable serialization. Отсутствие автоматического mapping само по себе не дефект core. Использовать настоящие публичные API участников, указанных в issue; substitutes допустимы для offline retrieval transport, но не вместо canonical lifecycle, renderer или context codec.

Ragy отвечает за retrieval, source mappings, scores, evidence, index artifact lifecycle и enforcement переданного binding. Host отвечает за canonical identity/state, authority, принятие knowledge, context storage, роли сообщений, tokenizer, retry/reconciliation и распределённый purge. Core сохраняет BYOT и независимость: без новых обязательных внешних imports, общего доменного DTO, agent runtime и встроенной memory policy.

Интеграционный mapper, sidecar codec и внешние зависимости размещаются в отдельном optional Go module `examples/context-bridge`. Core менять только при воспроизводимом нарушении его собственного универсального контракта. Обратная совместимость не требуется: заменяемые API и glue удалить целиком, обновить всех затронутых consumers; не оставлять aliases и двойные пути. Чужие данные автоматически не удалять.

## Опора на текущую реализацию

- `retrieval/document.go`: `Document[TMeta]`, `ScoreState`, `ScoreSemantics`, `ScoreHistory`, `Rank`, `SourceMapping`, `SourceSupports` уже существуют; не создавать альтернативную модель retrieval.
- `retrieval/artifact.go`: `DefaultArtifactRenderer`, `ContextSnippet.RenderedSpan`, `ArtifactResourceUsage`, contributors и read checks уже существуют. `RenderedSpan` адресует конкретный `RenderedText`, а mapping — содержимое snippet.
- `source` предоставляет revision-bound locators и mapping; `evidence` — отдельный экспорт с политикой раскрытия. Redacted export нельзя объявлять lossless transport envelope.
- `docs/architecture.md`, `docs/integration.md` закрепляют границы; `scripts/verify.py` учитывает отдельные Go modules через inventory. Новую интеграцию включить в проверки, не в список публикуемых adapter modules.

## Контракт и реализация

Сначала сохранить `docs/context-bridge.md`: таблицу mapping полей, ownership/copy semantics, последовательность gates, ошибки, поддерживаемые capabilities и unsupported cases. Для durable sidecar определить typed contract, schema discriminator и проверяемую wire schema. Конкретные релизы зависимостей в этом ТЗ не фиксируются.

1. **Identity и authority.** Разделить retrieval artifact ID, canonical ID с namespace и source ID/revision/representation. Mapping задаётся host явно; совпадение строк не доказывает identity или доступ. Search возвращает canonical references. Перед publication host повторно проверяет canonical state, scope и revision через настоящий lifecycle API. Указать точку атомарной проверки/публикации или доказуемую гарантию предоставленного API; отдельный предварительный check не выдавать за защиту от гонки. Unsupported гарантия отклоняется явно. Retrieval payload не становится accepted knowledge автоматически.
2. **Scores и rank.** Сохранять absence, native scale, исходные observations и rank. `ScoreAbsent` не превращать в scored zero. Несопоставимые native scales не сортировать общей числовой шкалой; host задаёт rank/fusion policy с явным идентификатором её редакции и детерминированным tie-break. Производный rank не заменяет native evidence.
3. **Lossless sidecar.** Хранить связь final payload со snippets, source locators/revisions, supports, contributions, score evidence, coverage/omissions, truncation и extractor uncertainty. Host-owned uncertainty передавать typed extension, отсутствие оставлять unknown. Зафиксировать единицы offsets и привязку к конкретному тексту. Использовать настоящий context codec registry: encode → durable bytes → новый registry/decode. Unknown schema, отсутствующий codec, повреждённые данные и потерянный обязательный sidecar — явный отказ, не успешная деградация. Обычный marshal объекта с исключёнными из JSON extensions не считается сохранением.
4. **Citations после преобразований.** После formatting, JSON packing или truncation пересчитать mapping к фактически опубликованному тексту либо явно понизить precision. Не переносить старые byte offsets на другой текст. Exact допускается только при проверяемой связи с сохранённой source revision; label/URI недостаточны. Для approximate/unavailable не оставлять ложные exact spans. Различать координаты JSON bytes и декодированного текста.
5. **Forget и поздние события.** Host canonical Forget немедленно блокирует повторную publication удалённого knowledge, даже если retrieval index ещё содержит документ. Cleanup вызывается явно через существующий lifecycle, повторный cleanup безопасен в заявленном profile. Старый queued upsert/retry не восстанавливает удалённую canonical запись; fence задаёт host. Не обещать атомарный distributed purge или запускать фоновые workers.
6. **Ошибки, бюджет и раскрытие.** Denial, protocol failure, cancellation/deadline не превращаются в empty-success или fallback. Сохранять `errors.Is` и различие empty, partial coverage, omissions, truncation и uncertainty. Раздельно учитывать UTF-8 bytes, runes, serialized envelope size и финальные model tokens; tokenizer и final message materialization предоставляет host. Повторно измерять полный финальный payload после wrapping. Роль сообщения выбирает host policy, retrieval content остаётся untrusted. Tool JSON содержит только allowlist public projection; private metadata остаётся в разрешённом host storage, не в ответах или error strings.

## Acceptance criteria

Все строки обязательны. Тесты в AAA, через публичные API, с проверкой результата и отсутствия запрещённых side effects; PASS неправильного glue не считается подтверждением исправления.

| ID | Проверяемый результат |
|---|---|
| AC1 | Опубликованы mapping contract и wire schema; example компилируется отдельно; core не получил внешних интеграционных imports. Заменённые legacy пути удалены, существующие корректные contracts переиспользованы. |
| AC2 | Позитивная цепочка с настоящими renderer, canonical lifecycle и context codec возвращает разрешённый canonical ID и точную revision. Cross-scope, namespace collision, unknown/stale revision, denial и protocol failure не публикуют payload и не маскируются пустым успехом. |
| AC3 | Детерминированный барьер между retrieval и publication воспроизводит revocation/Forget. Повторная canonical проверка или атомарная admission не пропускает запись. Stale index и поздний upsert/retry после Forget не восстанавливают knowledge; retry cleanup проверен. |
| AC4 | Отдельные fixtures для absent score, настоящего нуля, negative native score, incompatible scales и равных ranks. После mapping/roundtrip сохранены states, scales, native observations, rank policy identity и стабильный порядок. |
| AC5 | UTF-8 текст с кириллицей, emoji, повторяющимися фрагментами, escaping и wrapper проходит formatting/truncation. Каждый exact span указывает на правильную подстроку финального текста и source revision; непроверяемый mapping явно approximate/unavailable. |
| AC6 | Durable roundtrip через новый context registry сохраняет всё evidence и typed uncertainty. Missing codec, unsupported schema, malformed spans и удалённый sidecar дают явную ошибку. Mutation исходной metadata/sidecar после materialization не меняет snapshot. |
| AC7 | Empty, partial, omitted, truncated и unknown остаются различимыми. Cancellation и deadline проверены через `errors.Is` на retrieval, mapping, serialization и publication boundaries; приватные данные не попадают в public JSON или ошибки. |
| AC8 | Бюджеты bytes/runes/JSON/model tokens проверены раздельно, включая рост из-за escaping и final wrapping. Превышение final budget даёт объявленный отказ или корректную truncation с обновлённым evidence. Retrieved text не повышает роль/authority сообщения. |
| AC9 | Переносимый CI исполняет semantic fixtures на текущих checkout зависимостей и отдельно на опубликованном наборе с `GOWORK=off`, без локальных replace во втором режиме. Нет абсолютных путей разработчика; fixture inputs хранятся в репозитории. Компиляция не заменяет semantic tests. |
| AC10 | Пройдены `make acceptance` и свежие `go test -race -count=1 ./...` для optional consumer в обоих режимах CI. Сохранены команды, dependency/source identities, exit codes и логи. Недоступная зависимость или skipped проверка отмечается blocked, не passed; live services и distributed purge не объявляются проверенными offline fixtures. |

Если опубликованный набор ещё не поддерживает нужные contracts, сначала подтвердить checkout mode, затем после публикации повторить published mode. Issue остаётся открытой до выполнения обоих режимов; не подменять published check локальным replace. Недостающий внешний API фиксировать как конкретный blocker со ссылкой на связанную issue, не реализовывать чужую ответственность в core.

## Приёмка двумя независимыми субагентами

После реализации запустить двух read-only reviewers на одном состоянии кода:

- **Полнота:** матрица AC1–AC10 → код → тест → фактический результат; процент = число полностью выполненных AC / 10 × 100. Partial, blocked и skipped не засчитываются. Отдельно проверить каждый пункт контракта, release и closeout; процент реализации не означает завершение поставки.
- **Ошибки:** adversarial review identity/scope, publication races, Forget/late events, scores, UTF-8 offsets, roundtrip, ownership, leaks и cancellation. Каждая находка содержит severity, location, воспроизведение и влияние. Вердикт формулируется как отсутствие найденных ошибок в проверенном scope, без обещания абсолютной безошибочности.

Исправить все подтверждённые ошибки в scope, повторить затронутые проверки и независимое ревью изменений. Gate реализации: полнота 100%, отсутствие открытых подтверждённых дефектов, успешные обязательные проверки. Разногласия reviewers разрешать воспроизводимым тестом, а не усреднением оценок.

## Release и closeout

- `make release-patch` — несущественные изменения: isolated example/docs/tests или исправление glue без существенного изменения публичного API/поведения.
- `make release-break` — существенные изменения contracts, обязательных полей, persistent envelope или публичного поведения. Clear break разрешён, но не обязателен ради самой задачи. Выбор обосновать фактическим diff. Для example-only поставки проверить, что release workflow действительно публикует предназначенные изменения, и зафиксировать результат команды.
- После реализации, приёмки и успешной поставки явно написать автору в issue, что изменить: подключить optional mapper; передавать namespace/canonical references и revision; включить publication gate/Forget fence; отказаться от сравнения native scales и scored zero для absence; зарегистрировать sidecar codec; пересчитывать spans после преобразований; задать public allowlist, финальный tokenizer и role policy. Указать реальные новые symbols и короткие before/after snippets. Если core API не менялся, сказать это явно и перечислить обязательные изменения host glue.
- Для старых сохранённых context без evidence описать безопасный rebuild из доверенного source либо явный отказ/снижение precision. Не реконструировать exact citations догадками и не удалять данные автоматически.
- Комментарий содержит ссылки на реализацию, migration guide, оба review, CI и release result. Затем закрыть issue #4. При непрошедшей приёмке, непоставленном результате или недоступном closeout оставить issue открытой и указать blocker. Подготовка данного ТЗ сама по себе не запускает реализацию, release или публикацию комментария.

## Goal для запуска

Реализуй `.cursor/docs/task21.md` полностью, начиная с исполняемого контракта mapping и wire schema. Сохрани универсальность, BYOT и архитектурные границы ragy; интеграцию размести в optional consumer module, core меняй только по доказанному дефекту его контракта. Обратную совместимость заменяемых API не сохраняй. Выполни все AC1–AC10, обнови docs/examples и migration guide, сохрани воспроизводимые результаты проверок. После реализации запусти двух независимых субагентов: первый оценивает полноту по AC в процентах с evidence, второй ищет ошибки через adversarial cases. Исправляй подтверждённые замечания и повторяй затронутую приёмку до 100% полноты и отсутствия найденных дефектов в scope. Выполни подходящую release-команду по ТЗ, проверь опубликованную композицию, явно сообщи автору issue необходимые изменения его кода с конкретными API и закрой https://github.com/skosovsky/ragy/issues/4. Не считать blocked/skipped проверки успехом и не объявлять goal завершённым до release и closeout; при внешнем blocker сохранить точное описание и фактический остаток работы.

~~~~~~~~~~~~
