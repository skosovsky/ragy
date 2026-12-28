# Документация ragy

Начните с [локального примера](../examples/local-bm25/main.go) и [AGENTS.md](../AGENTS.md). Для работы с библиотекой достаточно её репозитория.

| Вопрос | Где искать |
|---|---|
| Как связаны модули и где граница ответственности приложения? | [Архитектура](architecture.md), [интеграция](integration.md), [владение данными](ownership.md) |
| Какие операции доступны и как обработать сбой? | [Возможности](capabilities.md), [лимиты](limits.md), [восстановление](errors-and-recovery.md) |
| Как передать контекст и обновить сохранённые данные? | [Мост](context-bridge.md), [миграция](context-bridge-migration.md) |
| Как подключить провайдера? | [Контракт](provider-sdk/contract.md), [матрица](provider-sdk/matrix.md), [ограничения](provider-sdk/limitations.md), [миграция](provider-sdk/migration.md) |
| Как проверить и выпустить изменения? | [Проверки](verification.md), [разрешения для live](LIVE.md), [публикация](release/runbook.md), [политики](project-policies.md) |
| Какие решения приняты? | [Изоляция модулей](decisions/0001-modules.md), [проверки](decisions/0002-checks.md) |
| Что изменилось в v0.12.0? | [NOTICE](releases/v0.12.0/NOTICE.md) относится к этой версии. Текущие контракты описаны у пакетов. |

[Аудит и настройка облачного окружения](ai-native-audit.md)

## Работа с задачами

Создайте один файл в [tasks/](tasks/) с очередным свободным номером и коротким именем латиницей, например `0049-filter-order.md`. Копируйте шаблон и подставьте дату создания. Статусы — `todo`, `in-progress`, `blocked`, `done`, `superseded`. Приоритеты — `high`, `medium`, `low`.

```markdown
---
id: 0049
title: Проверить порядок фильтров
status: todo
priority: medium
created: 2026-12-26
---

## Зачем
Опишите наблюдаемую проблему и кого она затрагивает.

## Что сделать
Назовите контракт, границы изменения и затронутые модули.

## Критерии готовности
Укажите сценарии, измеримый результат и команды проверки.

## Заметки
Запишите решение, результат проверок и ссылку на коммит реализации.
```

Перед работой поставьте `in-progress`. При блокировке укажите причину и условие продолжения. После проверки поставьте `done` и свяжите задачу с коммитом. Если контракт заменён или удалён, поставьте `superseded` и укажите, какое изменение сделало задачу неактуальной. Обновляйте оглавление вместе с карточкой.

## Архив перенесённых задач

0001–0021 сохраняют прежние номера. 0022–0026 содержат отдельные исправления и план по кешу. 0027–0048 соответствуют номерам 00–21 перехода на v0.12.0. Дата создания относится к карточке. Приоритет отражает очередь миграции, исходные оценки сохранены в тексте. Старые пути, команды и статусы в блоках исходного текста даны для справки. Они могут относиться к снятым API или локальным материалам автора.

| ID | Статус | Задача |
|---|---|---|
| [0001](tasks/0001-contextualizer.md) | done | Контекстный поиск и Self-Query |
| [0002](tasks/0002-cache.md) | done | `ragy/cache` (Семантическое кэширование) |
| [0003](tasks/0003-architecture.md) | superseded | Архитектурный рефакторинг `ragy` v2.0 (Clean Break) |
| [0004](tasks/0004-retrieval.md) | superseded | Глобальный рефакторинг `ragy` (Стратегия "Clear Break") |
| [0005](tasks/0005-validation.md) | done | Валидация и точечная архитектурная чистка `ragy` |
| [0006](tasks/0006-resilience.md) | done | Интеграция паттернов отказоустойчивости (Resilience) в `ragy` |
| [0007](tasks/0007-contracts.md) | done | Модернизация контрактов RAG-библиотеки (Clear Break) |
| [0008](tasks/0008-pipeline.md) | done | План реализации Task 8 (Скорректированный) |
| [0009](tasks/0009-engine.md) | done | Enterprise RAG Engine (Архитектурный рефакторинг) |
| [0010](tasks/0010-retrieval-contracts.md) | done | явные retrieval-контракты без application leaks |
| [0011](tasks/0011-execution-graph.md) | done | явный route graph, execution result envelope и plan binding |
| [0012](tasks/0012-lifecycle.md) | done | независимые retrieval contracts, lifecycle и evidence в ragy |
| [0013](tasks/0013-composition.md) | done | TASK-13. Единые контракты retrieval и прозрачная композиция |
| [0014](tasks/0014-ingestion.md) | done | TASK-14. Корректный ingestion со сквозным provenance |
| [0015](tasks/0015-embedding.md) | done | TASK-15. Единый embedding contract и рабочие provider adapters |
| [0016](tasks/0016-recipes.md) | done | TASK-16. Ограниченный контекст и согласованные retrieval recipes |
| [0017](tasks/0017-observation.md) | done | TASK-17. Наблюдаемое выполнение и безопасный evidence trace |
| [0018](tasks/0018-index-maintenance.md) | done | TASK-18. Масштаб embedded retrieval и bounded lifecycle history |
| [0019](tasks/0019-conformance.md) | done | TASK-19. Сквозная conformance и доказательная оценка retrieval |
| [0020](tasks/0020-remediation.md) | done | Task 20 — ragy: исправить retrieval contracts, admission и release после ревью |
| [0021](tasks/0021-context-bridge.md) | done | безопасная передача retrieval evidence в host context |
| [0022](tasks/0022-post-review-preserve-callback-errors.md) | done | Сохранить callback error при post-callback отмене или отзыве доступа |
| [0023](tasks/0023-post-review-recovered-causes-delivery.md) | done | Сохранить recovered causes до позднего read gate и host delivery |
| [0024](tasks/0024-official-provider-sdk-migration.md) | done | Перевести provider adapters ragy на официальные SDK |
| [0025](tasks/0025-performance-memory-2026-10-12.md) | done | Устранить квадратичную обработку retrieval evidence и повторные сканы в ragy |
| [0026](tasks/0026-cache-followup.md) | superseded | План исправлений для task2 |
| [0027](tasks/0027-v012-00-release-contract.md) | done | 00 · Подготовить ragy к полному clear break и команде make release |
| [0028](tasks/0028-v012-01-access-expiry.md) | done | 01 · Закрыть выдачу при истечении разрешения внутри ValidateRead |
| [0029](tasks/0029-v012-02-bm25-identity.md) | done | 02 · Разделить ID индекса, ключ слияния и кодирование метаданных BM25 |
| [0030](tasks/0030-v012-03-toolchain-graph.md) | done | 03 · Обновить Go и проверить граф каждого модуля отдельно |
| [0031](tasks/0031-v012-04-provider-sdk.md) | done | 04 · Перенести адаптеры моделей на новые SDK и сохранить измеренный расход |
| [0032](tasks/0032-v012-05-storage-contracts.md) | done | 05 · Проверить индексируемость векторов и контракты хранилищ |
| [0033](tasks/0033-v012-06-delivery.md) | done | 06 · Проверить обязательные фрагменты в окончательном сообщении |
| [0034](tasks/0034-v012-07-context-bridge.md) | done | 07 · Довести проверку доставки до contexty и обновить канонический пример |
| [0035](tasks/0035-v012-08-quote.md) | done | 08 · Сверить дословную цитату с запросом и сохранённым оригиналом |
| [0036](tasks/0036-v012-09-strategy.md) | done | 09 · Отделить качество ранжирования от доставки и измерить пользу второго поиска |
| [0037](tasks/0037-v012-10-sections-window.md) | done | 10 · Исправить границы Markdown и измерить пользу соседних предложений |
| [0038](tasks/0038-v012-11-pdf-cells.md) | done | 11 · Проверить PDF-профиль и адресуемые строки таблиц |
| [0039](tasks/0039-v012-12-import.md) | done | 12 · Показать первичную загрузку и восстановление после сбоя |
| [0040](tasks/0040-v012-13-space-migration.md) | done | 13 · Испытать смену пространства эмбеддингов с безопасным откатом |
| [0041](tasks/0041-v012-14-jina-v5-text.md) | done | 14 · P1 · Реализовать Jina Embeddings v5 Text |
| [0042](tasks/0042-v012-15-cohere-rerank-5.md) | done | 15 · P1 · Проверить и обеспечить совместимость с Cohere Rerank 5 |
| [0043](tasks/0043-v012-16-compatible-embeddings.md) | done | 16 · P1 · Добавить OpenAI-совместимые текстовые эмбеддинги |
| [0044](tasks/0044-v012-17-tei-rerank.md) | done | 17 · P1 · Добавить локальное переранжирование через Hugging Face TEI |
| [0045](tasks/0045-v012-18-gemini-migration.md) | done | 18 · P1 · Показать проверяемую миграцию Gemini 001 → 2 |
| [0046](tasks/0046-v012-19-voyage-context.md) | done | 19 · P2 · Реализовать контекстные эмбеддинги Voyage AI |
| [0047](tasks/0047-v012-20-jina-rerank.md) | done | 20 · P2 · Реализовать Jina Reranker |
| [0048](tasks/0048-v012-21-notice-and-acceptance.md) | done | 21 · Проверить полный переход v0.11.1 → v0.12.0 и подготовить NOTICE |

## Текущая работа

| ID | Статус | Задача |
|---|---|---|
| [0049](tasks/0049-cloud-readiness.md) | in-progress | OpenAI Go v4 и матрица провайдеров |
