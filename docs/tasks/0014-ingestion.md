---
id: 0014
title: "TASK-14. Корректный ingestion со сквозным provenance"
status: done
priority: medium
created: 2026-12-26
---

## Зачем

TASK-14. Корректный ingestion со сквозным provenance. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/6e2d86dc8980cacea4f70d4168e1ff5dd1953e77). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/task/task14.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
# TASK-14. Корректный ingestion со сквозным provenance

Статус: TODO. Приоритет: P1. Зависимости: нет; embedding consumer согласовать с TASK-15.
Обязательны [общие условия](README.md#общий-контракт-выполнения).

## Результат

Стандартный путь source → chunks → index documents сохраняет исходный порядок, revision-bound provenance и честную точность координат. Contextual enrichment завершается вместе со своими callbacks. Graph ingestion использует существующие строгие стадии без второго неуправляемого high-level пути.

## Основание в коде

- `chunking/chunking.go`: FIFO в `splitIterative/processSplitTask` переставляет короткие поздние фрагменты перед длинными ранними; `Recursive.Split` игнорирует context.
- Там же `cosine/sqrt`: восемь итераций Newton дают неверное значение для больших ненормированных vectors; finite checks неполны.
- `chunking/chunk.go`: `Chunk` не содержит source mapping. `chunking/project.go`: `ProjectDocuments` переносит Content/Meta, но не mapping/supports и не задаёт контракт index text с Context.
- `internal/parallel/ordered.go`: fatal error завершает collector без отмены dispatch/workers. `Contextual.Split` использует этот helper для model callbacks.
- `source/mapping.go`, `documents/resolve.go`, `layout/project.go`: уже есть source mapping/resolution; переиспользовать их.
- `graphingest/graphingest.go`: `Stage.Run` делает Split → Extract → Normalize → Upsert. Соседние extraction/resolution/history/materialization уже реализуют более строгий путь.

## Целевой контракт и работа

1. Перепроектировать результат splitting так, чтобы оригинальные фрагменты не теряли порядок и исходные координаты. Поддержать повторяющийся текст, overlap, Unicode и разделители. Не восстанавливать offsets поиском подстроки после потери позиции.
2. Протянуть `source.MappedText`/supports через chunk projection. Для преобразованного текста сохранять derived/support-only состояние; точную цитату разрешать только при доказанном mapping. Источник без mapping остаётся явно без точных координат.
3. Разделить цитируемый original content и текст для indexing/contextual augmentation. Предоставить явную host-controlled проекцию index text; synthetic Context не становится оригинальной цитатой. BYOT source/chunk/document metadata сохраняются.
4. Исправить semantic similarity: стандартная численная реализация, finite/shape validation, отсутствие скрытого требования unit norm, если его не задаёт capability. Удалить дублирующую/неиспользуемую math-реализацию, если она становится legacy.
5. Определить structured concurrency для enrichment: при ошибке отменить дочерний context, остановить новые dispatch, дождаться завершения начатых cooperative callbacks. Проверять cancellation до/после callbacks. Не обещать принудительное завершение чужой функции, игнорирующей context; обязательный cooperative contract описать явно.
6. Заменить старый high-level `graphingest.Stage/Provider` композицией extraction → resolution → materialization с явными ports и lifecycle handoff. Удалить дублирующий high-level API. Самостоятельные низкоуровневые graph storage ports сохранить как честные raw capabilities; не превращать их в скрытый managed путь.

## Приёмка

- [ ] `Recursive(8,2,nil)` для `alpha beta gamma delta\n\nTAIL` возвращает fragments в исходном порядке с согласованными Index/ID.
- [ ] Одинаковые `[1,0]` и одинаковые `[1000,0]` дают одинаковое semantic grouping; NaN/Inf threshold/vectors отвергаются до дальнейшей работы.
- [ ] Mapping остаётся корректным на Unicode, повторяющихся строках, overlap, trimming и contextual augmentation; derived text не получает выдуманных exact spans.
- [ ] Полный пример split → project → index → retrieve → resolve возвращает исходную ревизию и правильный фрагмент; revoke/deletion/new revision не переключают resolution на latest.
- [ ] Ошибка одного generator callback отменяет siblings; после возврата Split не остаются выполняющиеся cooperative callbacks. Проверка через барьеры/счётчики, без flaky sleep assertions.
- [ ] Отменённый до вызова context останавливает splitting; длительные CPU loops проверяют отмену.
- [ ] Новый graph ingestion example проходит actual managed/lifecycle путь; partial stage failure не выдаётся за успешную публикацию.
- [ ] Обновлены chunking consumers, PDF/layout integration, graphingest examples и тесты; legacy high-level путь удалён.

## Проверка и границы

AAA unit/property tests и `-race` для parallel helper/enrichment; интеграция с существующими source/layout/PDF contracts. Не добавлять OCR engine, ontology, ingestion scheduler, retries или собственное хранение исходных документов. Provider signatures меняет TASK-15; эта задача определяет семантику ingestion.

~~~~~~~~~~~~
