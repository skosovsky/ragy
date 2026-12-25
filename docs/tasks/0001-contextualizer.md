---
id: 0001
title: "Контекстный поиск и Self-Query"
status: done
priority: low
created: 2026-12-26
---

## Зачем

Контекстный поиск и Self-Query. Мотивировка и ограничения сохранены в исходной постановке ниже.

## Что сделать

См. раздел «Исходная постановка» с требованиями и примерами. Это архив, команды внутри приведены для истории.

## Критерии готовности

Сверить перечисленные в постановке сценарии и ожидаемые результаты с реализацией соответствующего периода.

## Заметки

[Коммит реализации](https://github.com/skosovsky/ragy/commit/5d0b2fc35b3e5dcc8af103ac9bd55df37a10aee4). Историческая запись. Старые API и планы могли быть заменены. Источник `.cursor/docs/task1.md`. Дата в шапке относится к переносу.

### Исходная постановка

~~~~~~~~~~~~markdown
> **Superseded:** Pre-Task-9 API (`SearchRequest`, untyped documents). See [README.md](../../README.md).

ТЗ: Расширение ragy v2.1 (Contextual Retrieval & Self-Query)
1. Contextual Retrieval (Слой Ingestion)
Суть: Классические сплиттеры теряют глобальный смысл документа при нарезке. Contextual Retrieval решает это, прося LLM сгенерировать короткий контекст для каждого чанка на основе всего документа, и приклеивает его к началу чанка.

1.1. Контракт Contextualizer

В ядре (или в пакете splitters) определяем интерфейс-коллбек. Реализацию этого интерфейса разработчик напишет сам на стороне приложения (используя OpenAI, Gemini или внутренние модели).

Go
package ragy

// Contextualizer генерирует обогащающий контекст для отдельного чанка.
type Contextualizer interface {
    // GenerateContext принимает весь текст исходного документа и текст конкретного чанка.
    // Возвращает 1-2 предложения, которые нужно добавить к чанку.
    GenerateContext(ctx context.Context, fullContent string, chunkContent string) (string, error)
}
1.2. Реализация ContextualSplitter

В пакете splitters создаем middleware-сплиттер, который оборачивает любой другой сплиттер (например, MarkdownSplitter). Параллелизм задаётся через functional options (по умолчанию 5 воркеров).

Go
package splitters

// ContextualSplitter оборачивает inner Splitter и обогащает каждый чанк контекстом от Contextualizer.
type ContextualSplitter struct {
    Inner          Splitter
    Contextualizer ragy.Contextualizer
    Concurrency    int
}

// ContextualSplitterOption настраивает ContextualSplitter (например, WithContextualConcurrency(n)).
type ContextualSplitterOption func(*ContextualSplitter)

// NewContextualSplitter оборачивает базовый сплиттер. Опции: WithContextualConcurrency(n).
func NewContextualSplitter(inner Splitter, c ragy.Contextualizer, opts ...ContextualSplitterOption) *ContextualSplitter {
    cs := &ContextualSplitter{Inner: inner, Contextualizer: c, Concurrency: 5}
    for _, o := range opts {
        o(cs)
    }
    return cs
}

// Split сохраняет семантику iter.Seq2, использует worker pool и Future/Promise для сохранения порядка чанков.
// При yield == false или отмене ctx вызывается cancel() до wg.Wait(), чтобы остановить in-flight вызовы LLM.
// Пустой ответ LLM (после TrimSpace) не добавляется к чанку.
2. Self-Query Retriever (Слой Retrieval)
Суть: Пользовательский ввод часто содержит и семантическую часть, и жесткие фильтры ("Найди жалобы пациента на головную боль за прошлый месяц"). SelfQueryRetriever использует LLM, чтобы отделить семантику ("жалобы на головную боль") от метаданных (created_at > '2026-02-01') и собирает из этого готовый ragy.SearchRequest.

2.1. Контракт QueryParser

Интерфейс для трансляции естественного языка в структурированный запрос.

Go
package ragy

import "github.com/skosovsky/ragy/filter"

// ParsedQuery - результат парсинга пользовательского запроса LLM-коллбеком.
type ParsedQuery struct {
    SemanticQuery string      // Очищенный запрос для векторного поиска
    Filter        filter.Expr // AST-дерево фильтров
    Limit         int         // Извлеченный лимит (опционально, например "найди 5 лучших...")
}

// QueryParser транслирует естественный язык в ParsedQuery.
type QueryParser interface {
    Parse(ctx context.Context, naturalQuery string) (ParsedQuery, error)
}
2.2. Реализация SelfQueryRetriever

Лежит в пакете retrievers. Является декоратором вокруг любого другого Retriever (например, BaseVectorRetriever или EnsembleRetriever).

Go
package retrievers

import (
    "context"
    "github.com/skosovsky/ragy"
)

type SelfQueryRetriever struct {
    inner  ragy.Retriever
    parser ragy.QueryParser
}

// NewSelfQueryRetriever создает ретривер, который сам понимает фильтры.
func NewSelfQueryRetriever(inner ragy.Retriever, parser ragy.QueryParser) *SelfQueryRetriever {
    return &SelfQueryRetriever{inner: inner, parser: parser}
}

func (r *SelfQueryRetriever) Retrieve(ctx context.Context, req ragy.SearchRequest) (ragy.RetrievalResult, error) {
    // 1. Парсим оригинальный текстовый запрос
    parsed, err := r.parser.Parse(ctx, req.Query)
    if err != nil {
        return ragy.RetrievalResult{}, err
    }

    // 2. Обогащаем исходный SearchRequest результатами парсинга.
    // Оригинальные фильтры (например, хард-фильтр по TenantID) объединяем с новыми через AND.
    finalReq := req
    finalReq.Query = parsed.SemanticQuery

    if parsed.Limit > 0 {
        finalReq.Limit = parsed.Limit
    }

    if parsed.Filter != nil {
        if req.Filter != nil {
            finalReq.Filter = filter.And(req.Filter, parsed.Filter) // Безопасное слияние RBAC и Self-Query
        } else {
            finalReq.Filter = parsed.Filter
        }
    }

    // 3. Передаем обогащенный запрос нижележащему ретриверу
    return r.inner.Retrieve(ctx, finalReq)
}
3. Observability First (Слой OTel)
Поскольку мы добавили два новых интерфейса-коллбека (Contextualizer и QueryParser), которые будут ходить по сети к LLM-провайдерам, для них критически необходимо написать OpenTelemetry декораторы в obs/traced.go.

3.1. TracedContextualizer

Span Name: ragy.contextualizer.generate

Attributes:

ragy.contextualizer.doc_length (длина исходного дока)

ragy.contextualizer.chunk_length (длина чанка до контекстуализации)

ragy.contextualizer.context_length (длина сгенерированного префикса)

ragy.duration_ms

3.2. TracedQueryParser

Span Name: ragy.query_parser.parse

Attributes:

ragy.query_parser.input_query (оригинальный запрос, например "жалобы за прошлый месяц")

ragy.query_parser.semantic_query (очищенный запрос, например "головная боль")

ragy.query_parser.has_filter (bool - смог ли LLM извлечь фильтр)

ragy.duration_ms

Резюме архитектурного решения
Инкапсуляция: Ядро ragy по-прежнему не знает ни про промпты, ни про JSON-схемы для LLM. Задачей реализации QueryParser (на стороне приложения) будет попросить LLM выдать JSON с фильтрами, распарсить его и перевести в ragy/filter.Expr.

Безопасность (RBAC): В SelfQueryRetriever реализовано безопасное слияние (filter.And). Если на уровне API был жестко задан фильтр filter.Eq("patient_id", 123), то даже если LLM сгаллюцинирует и попытается запросить данные чужого пациента, фильтры смержатся в безопасный AND, и утечки данных не произойдет.

Производительность: ContextualSplitter проектируется с пулом воркеров, чтобы не превращать стадию Ingestion в бутылочное горлышко.

~~~~~~~~~~~~
