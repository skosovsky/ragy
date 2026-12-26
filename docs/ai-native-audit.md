# Аудит и настройка ragy для разработки с агентами

26 декабря 2026. Исходная main — `22bcb75`. Репозиторий [skosovsky/ragy](https://github.com/skosovsky/ragy). Изменения готовились в `chore/ai-native`.

## Секреты и границы проверки

В 118 доступных коммитах до начала работы не обнаружено подтверждённых действующих секретов. Просмотрены добавленные строки `git log --all -p` по token, secret, password, api_key, apikey, BEGIN PRIVATE KEY и форматам ключей. Среди совпадений были тестовые строки, пароли одноразового PostgreSQL и параметры пагинации в старых записях. Подлинность значений через внешние сервисы не проверялась. Поиск по шаблонам не исключает все утечки. История сохранена.

## Аудит

| Пункт | До | После | Основание |
|---|---|---|---|
| Рабочие файлы | ⚠️ | ✅ | git status был чист, но задачи скрывала глобальная настройка исключений. 48 карточек теперь в [tasks](tasks/). |
| Remote и локальные коммиты | ✅ | ⚠️ | По git ls-remote исходная main совпала с GitHub, локальная origin/main отставала. Коммиты ветки отправляются только при выпуске из main. Этот снимок сделан до публикации, итог нужно сверять с удалёнными refs. |
| Пути и ссылки | ⚠️ | ✅ | Внешних symlink и внешних локальных replace не найдено. Четыре capture в tooling/testdata/recordings обезличены. Старые ссылки в архивных заданиях для сборки не нужны. |
| Исключения | ⚠️ | ✅ | [.gitignore](../.gitignore) покрывает локальные ключи, IDE, кеши, сборки, окружения и рабочие журналы. |
| Бинарники и дампы | ✅ | ✅ | Проверены git ls-tree и file. На старте самый крупный файл — JSON-схема 830636 байт. filtered_plans.sql — тестовый SQL. |
| Секреты | ⚠️ | ⚠️ | Область проверки и ограничения выше. [.env.example](../.env.example) без ключей. |
| Вводные инструкции | ❌ | ✅ | [AGENTS.md](../AGENTS.md) описывает старт, границы, правила и команды. |
| Проверка инструкций | ❌ | ✅ | Установка, сборка, vet, формат, lint, тесты и локальный пример проверены. |
| Инструкции модулей | ❌ | ✅ | По одному AGENTS.md для каждого из 21 модуля, включая корень. |
| Единые команды | ⚠️ | ✅ | [Makefile](../Makefile) добавляет setup, build, vet, fmt, run и check. |
| Чистый клон | ❌ | ✅ | Проверка описана ниже. |
| Проверки Go | ⚠️ | ✅ | Сборка, vet, gofmt через golangci-lint, гонки по всем модулям с GOWORK=off. |
| Версии | ✅ | ✅ | Go 1.27.5, golangci-lint 2.16.0, govulncheck 1.11.0, go.sum и [PDF-зависимости](../adapters/pdf/requirements.txt). |
| Установка с нуля | ❌ | ✅ | [setup.sh](../scripts/setup.sh) проверяет SHA-256 архива Go, создаёт venv и загружает тестовые графы. |
| Переменные | ❌ | ✅ | [.env.example](../.env.example) — справочник. Автоматической загрузки нет. |
| Внешние сервисы | ✅ | ✅ | Для обычных тестов используются локальные фикстуры. Для pgvector нужен Docker. |
| Скорость и независимость | ⚠️ | ⚠️ | Полный check занимает минуты. Проверки по модулям ускоряют итерацию. Перебор всех порядков не проводился. |
| Интеграционные проверки | ✅ | ✅ | [verification.md](verification.md) описывает build tags, Docker, PDF и доступ к сети. |
| Диагностика | ✅ | ✅ | scripts/check.py показывает команды, выбранные тесты, пропуски и коды выхода. |
| Оглавление | ❌ | ✅ | [docs/README.md](README.md). |
| Задачи и перенос | ❌ | ✅ | Нумерация, шаблон, источник, ссылки и границы миграции описаны в оглавлении. |
| Решения | ❌ | ✅ | [ADR 0001](decisions/0001-modules.md) и [ADR 0002](decisions/0002-checks.md). |
| Архитектура | ⚠️ | ✅ | [architecture.md](architecture.md) описывает модули, запись, чтение и доставку. |
| Устаревшие документы | ⚠️ | ⚠️ | Исторические постановки помечены. Локальные копии adapters 2–6 и adapters2 2–6 не являются действующей документацией. |
| Структура и мёртвый код | ⚠️ | ⚠️ | Пакеты собраны по возможностям, линтер включён. Отсутствие всех неиспользуемых публичных функций не доказано. |
| Точки входа | ⚠️ | ✅ | make run выполняет examples/local-bm25. Постоянного сервера нет. |
| CI | ⚠️ | ✅ | [CI](../.github/workflows/ci.yml) вызывает make setup и make check, отдельно сохраняет PDF, vuln, integration и e2e. Это проверка конфигурации, не результат удалённого запуска. |

## Проверки и ограничения

На macOS этапы сборки, инструкций, документации и CI прошли make check с GOPROXY=off. Каждый раз проверен 21 модуль, из 2002 выбранных тестов 2000 прошли и 2 пропущены. Чистая установка проверена в Debian bookworm amd64 и arm64. Для финального прогона используется новый Git-клон ветки на Linux arm64, повторный setup и make check без внешней сети.

После первых двух шагов make check завершился с отсутствующей целью. С третьего шага команда запускалась полностью. Два служебных TestActualPhysicalCrashChild учитываются как skip, их родительские проверки обязательны. На Linux обнаружены и устранены зависимость теста от прав root, служебные строки вложенного GNU Make и неполный кеш графов. Тест инвентаря требует настоящий Git-индекс, распакованного архива недостаточно. Реальные модели не вызывались.

## Что удалено и почему

Файлы из индекса не удалялись. В четырёх JSON-фикстурах домашний путь заменён на `<HOME>`. Из CI убраны повторные команды установки и раздельные lint и test, их выполняют общие цели. В тесте Gemini убраны chmod и временный файл-препятствие после имитации сбоя. Промежуточные контейнеры проверки одноразовые.

Исходные локальные постановки сохранены. Журналы, бандлы и черновики окружения из .cursor не опубликованы. Формулировки задач перенесены с нормализацией путей, ссылок и разметки. Статус done для старых карточек отражает связь с реализацией соответствующего периода. При переносе семь карточек получили статус `blocked`. После сверки с историей Git и тестами задачи 0005–0008 закрыты как выполненные, а 0003, 0004 и 0026 отмечены как `superseded`. Лицензия и канал сообщения об уязвимостях остаются решениями владельца по [политикам](project-policies.md).

## Облачная среда

| Поле | Что вписать | Почему |
|---|---|---|
| Название | ragy · Go 1.27.5 | Изолированное окружение разработки библиотеки |
| Описание | Изменения в ядре, адаптерах, примерах и документации. Обычные проверки без ключей. | Для интеграции нужны отдельные ресурсы |
| Репозиторий | https://github.com/skosovsky/ragy.git, main после публикации | Один checkout с историей и индексом. Внешних локальных replace нет |
| Установка | Bash ниже, рабочая папка — корень checkout | Debian bookworm amd64 или arm64 с root для apt. На подготовленном хосте нужны git, make, curl, cc, Python 3.10+ с venv и сертификаты |
| Навык при запуске | Прочитать AGENTS.md, ближайший AGENTS.md модуля, git status, make check | Отдельный плагин не требуется |
| Сеть | Ограничить установкой. Разрешить deb.debian.org и security.debian.org для apt, go.dev и dl.google.com для Go, proxy.golang.org, storage.googleapis.com и sum.golang.org для модулей и контрольных сумм, pypi.org и files.pythonhosted.org для PDF | Обычному check после установки достаточно loopback и кеша. Системные зеркала зависят от образа |
| Git | Только skosovsky/ragy через HTTPS, github.com | Пакеты Go скачиваются через proxy. Не передавать агенту права на публикацию по умолчанию |
| Дополнительная сеть | vuln.go.dev для make vuln. Для integration/e2e разрешить Go proxy и Docker Hub (auth.docker.io, registry-1.docker.io и CDN образов) либо подготовить образ заранее | Эти проверки отделены от check. Не подключать production Docker |
| Переменные | GOPROXY, GOMAXPROCS, RAGY_PDF_PYTHON — необязательные настройки прокси, параллелизма и интерпретатора. RELEASE_GATE — строгий режим. LIVE_PROBE, LIVE_CONFIRM и выборы моделей оставить незаданными | Подробности в [.env.example](../.env.example). Пустые переопределения лучше не экспортировать |
| HTTP-секреты | Нет. OPENAI_API_KEY, COHERE_API_KEY, JINA_API_KEY, GEMINI_API_KEY, VOYAGE_API_KEY не задавать | Для живых проб действует отдельный [порядок](LIVE.md) |
| HTTP-превью | Порты не открывать | Пример завершается сам, тестовые серверы используют loopback |
| SSH, VPN, Tailscale, OIDC | Не нужны | Публичные зависимости и локальные фикстуры |

```bash
set -euo pipefail
export GIT_ALLOW_PROTOCOL=https:file
export GOPROXY=https://proxy.golang.org
bash scripts/setup.sh
GOPROXY=off RELEASE_GATE=1 make check
```

Повторный запуск использует локальные кеши. Директив go:generate нет. Если среда разделяет установку и сессию, сохраняйте .tools и кеш модулей Go у того же пользователя.

## Коммиты до фиксации отчёта

Сам отчёт фиксируется отдельным коммитом docs: record agent onboarding audit and cloud settings. Его SHA можно получить через `git log -1 -- docs/ai-native-audit.md`.

- [00a9b52](https://github.com/skosovsky/ragy/commit/00a9b520df6ad43e93e4853940c3a5a815c005cd) chore: document environment overrides and ignore local state
- [f057e14](https://github.com/skosovsky/ragy/commit/f057e144b978c637c9c9c09394c42fcc9b5b9860) test: anonymize home paths in recorded CLI diagnostics
- [8170652](https://github.com/skosovsky/ragy/commit/8170652bddadae749c95bac8b2caf3ac207292cd) build: bootstrap pinned tools and check all standalone modules
- [e2698de](https://github.com/skosovsky/ragy/commit/e2698de0993d69544f9a80ce536242547629d5db) test(gemini): simulate publication failure even as container root
- [291652c](https://github.com/skosovsky/ragy/commit/291652c68d82ea90cbb1bc6bd648e986f29b057b) docs: guide agents through root and nested module workflows
- [d95931c](https://github.com/skosovsky/ragy/commit/d95931cc5ad6865b9b92c056dec556f4fe46a78b) build: cache complete test graphs and stabilize GNU Make previews
- [4dcf852](https://github.com/skosovsky/ragy/commit/4dcf8528fbaf56c40a55d4caa51e9d37538a2ebf) docs: migrate 48 task records and map architecture and decisions
- [9eb9b81](https://github.com/skosovsky/ragy/commit/9eb9b817ea37b12447b7a41ca0c7ddd39e0e84d4) ci: share setup and check with local development
