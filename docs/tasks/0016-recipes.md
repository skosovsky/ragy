---
id: 0016
title: "TASK-16. Ограниченный контекст и согласованные retrieval recipes"
status: done
priority: medium
created: 2026-12-26
---

## Зачем

TASK-16. Ограниченный контекст и согласованные retrieval recipes. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/924b3c26afb0573c0ec68368b0e5b8de8d7db1be). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/task/task16.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# TASK-16. Ограниченный контекст и согласованные retrieval recipes

Статус: TODO. Приоритет: P1. Зависимости: TASK-13, TASK-14, TASK-15.
Обязательны [общие условия](README.md#общий-контракт-выполнения).

## Результат

Потребитель получает артефакт с проверенным полным размером, точным provenance и coverage фактически переданной evidence. Несколько bounded retrieval операций могут разделять один явно переданный attempt budget.

## Основание в коде

- `retrieval/artifact.go`: `BudgetUsage` считает runes только snippet content; `FormatSnippet`, labels, separators и boundary добавляются позже.
- `recipe/evidence.go`: fused docs обрезаются TopK/FetchLimit, но `finishOutcome` считает coverage по исходным Queries.
- `recipe/run.go`: каждый Run создаёт новый ledger; graph recipes уже принимают `*budget.Ledger` извне.
- `recipe/README.md`: text recipe backend обязан быть model-free; бюджетируемого text-to-vector encoding пути сейчас нет. Нельзя убрать этот запрет, просто разрешив precomputed Vector.
- `recipe/graphsummary/admit.go`: limits 2 communities/20 snippets зашиты в коде; `Global` требует ровно две communities.

## Целевой контракт и работа

1. Заменить неоднозначный artifact Budget на явный измеряемый resource contract: limit, unit/profile identity, observed usage и статус completeness. Host передаёт измеритель окончательно отформатированного артефакта; tokenizer не включать в core. Rune-based policy допустима как честно названный профиль.
2. Packing учитывает boundary, labels, separators и custom formatting. Нельзя предполагать аддитивность tokenizer по snippets или монотонность произвольного formatter. Ограничить число измерений/итераций и final output bytes; ошибка измерителя и непомещающийся обязательный envelope имеют явный исход. Не обрезать serialized text после сборки без пересчёта mappings.
3. Разделить admission coverage, retrieved evidence coverage и delivered evidence coverage. После fusion, TopK и context packing пересчитывать доступное механически покрытие по сохранённым contributors. Semantic sufficiency остаётся сигналом host assessor, а не гарантией истины.
4. Outcome не должен означать полное delivered покрытие, если часть подвопросов потеряна при truncation. Для неатрибутируемого частичного текста отмечать uncertainty; наличие supporting document не доказывает, что обрезанный snippet содержит нужный факт.
5. Ввести один явный execution budget contract для text/graph recipes: caller может передать общий ledger; отдельный запуск явно создаёт собственный. Резервировать до каждого фактического retrieval/model/encoding dispatch, не учитывать вложенный вызов дважды. Deadline — минимум parent/attempt bounds. Unknown usage удерживает reservation.
6. Интегрировать budget-aware query encoding из TASK-15 как отдельную capability либо явно возвращать unsupported. Каждый rewrite получает своё embedding; чужой/precomputed vector исходного запроса не переиспользуется. Generic Backend не становится доказательством отсутствия внутренних model calls.
7. Сделать graph summary bounded по явным host limits количества communities/snippets/bytes/calls, убрать требование «ровно две». Сохранить одноуровневый map/reduce и admission оригинальных supports; community discovery и рекурсивные стратегии не входят в задачу.

## Приёмка

- [ ] Измеренный размер всего returned artifact не превышает limit, включая custom labels/formatter/envelope; проверки на Unicode и неаддитивном счётчике.
- [ ] Не помещается даже envelope, oversized formatter, ошибка tokenizer, cancellation/revoke дают документированные bounded outcomes без утечки snippets.
- [ ] Два независимых подвопроса, два документа, TopK=1 не заявляют полное delivered coverage; Queries и selected/delivered provenance различимы.
- [ ] Общий последний budget slot при concurrent text/graph вызовах получает ровно один dispatch; ошибка/cancel/unknown usage не создают ложный refund.
- [ ] Переформулированный запрос получает своё encoding; encoding cost/tokens известны либо явно unknown/unsupported согласно политике.
- [ ] Summary работает для 1, 2 и N communities в пределах limits; N+1 и переполнение reducer input обрабатываются до неразрешённого вызова.
- [ ] Существующие model-free pipelines не требуют модели/tokenizer; records/schemas/examples согласованы с TASK-17.

## Границы

Budget здесь принадлежит одной явно составленной операции. История диалога, system/tools tokens, общая квота пользователя/организации и выбор оставшегося context window принадлежат host. Не добавлять agent loop, recursive research, автоматические retries или генерацию финального ответа. Строка untrusted boundary остаётся сигналом потребителю, а не обещанием prompt-injection immunity.

~~~~~~~~~~~~
