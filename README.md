# Task Manager Agent

Для ЛР №5: [запуск без Ollama](#лр-5-mcp-без-ollama) и [отчёт с результатами](agent/LAB5.md).

Консольный ИИ-агент для личных и учебных задач. Принимает команды на обычном языке: добавляет задачи с приоритетом, показывает их по статусу, читает файлы в рабочей папке и записывает их после подтверждения пользователя. История диалога и задачи сохраняются между запусками.

## ЛР №4: поиск по смыслу

Когда модель вызывает `search_docs`, агент ищет по Markdown-документам в `agent/workspace/docs/`. Он делит их на фрагменты, получает эмбеддинги через локальную Ollama (`bge-m3`) и выбирает фрагменты с наибольшим косинусным сходством с вопросом. Модель получает найденный текст и может сослаться на него в формате `[файл § раздел]`.

Векторы хранятся в `agent/index/docs_index.json`. Индекс создаётся при первом поиске и пересобирается при изменении документов, модели или параметров нарезки.

На 10 контрольных вопросах нужный файл попадал в первые три результата в **8 случаях** при векторном поиске и в **4 случаях** при поиске по словам. Сценарии, замеры и ограничения описаны в [отчёте ЛР №4](agent/LAB4.md).

## Запуск на Windows

Нужны Python 3.10+, установленная и запущенная [Ollama](https://ollama.com/download/windows) и ключ OpenRouter. В PowerShell из корня проекта:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r agent/requirements.txt
if (!(Test-Path agent/.env)) { Copy-Item agent/.env.example agent/.env }
ollama pull bge-m3
```

Впишите `OPENROUTER_API_KEY` в `agent/.env`, затем запустите:

```powershell
.\lab4-chat.cmd
```

Пример вопроса: «Как вернуться к прежней беседе после закрытия программы?». В ответе агент может сослаться на раздел в `agent/workspace/docs/sessions.md`.

| Команда | Назначение |
|---|---|
| `.\lab4-chat.cmd` | Запуск агента с сессией `lab4-demo` |
| `.\lab4-tests.cmd` | Автоматические тесты без обращения к моделям |
| `.\lab4-eval.cmd` | Повтор экспериментов с моделями; обновляет `agent/LAB4.md` и записывает журнал |

Чтобы открыть другой диалог или продолжить существующий, укажите нужный ID через `--session`:

```powershell
.\.venv\Scripts\python.exe agent/agent.py --session study
```

## Как устроен проект

| Компонент | Назначение |
|---|---|
| `agent/agent.py` | Диалог через OpenRouter, вызов инструментов задач, файлов и документации |
| `agent/rag.py` | Нарезка Markdown, эмбеддинги, индекс и поиск на NumPy |
| `agent/docs_search.py` | Поиск по словам для сравнения с векторным поиском |
| `agent/eval_search.py` | Сценарии оценки поиска и генерация отчёта |
| `agent/sessions.py`, `agent/context.py` | История в JSON и ограничение контекста модели; подробнее в [отчёте ЛР №3](agent/LAB3.md) |

Задачи хранятся в `agent/workspace/tasks.json`, диалоги — в `agent/sessions/`. Эти данные, индекс и `agent/.env` не входят в Git.

## ЛР №5: MCP без Ollama

В режиме ЛР №5 программа ищет по словам. Embedding-модель, Ollama и индекс из ЛР №4 для этого режима не требуются. Тот же сервер документации подключается к нашему агенту и к OpenCode. Сервер проверяется без языковой модели; для живого диалога выберите модель с поддержкой инструментов у своего провайдера, например через OpenRouter.

### Установка и запуски

Из корня проекта в PowerShell. Если окружение проекта уже создано, достаточно обновить зависимости:

~~~powershell
if (!(Test-Path .\.venv\Scripts\python.exe)) { py -3.12 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r agent/requirements.txt
.\.venv\Scripts\python.exe -c "from mcp.server import MCPServer; print('MCP SDK: OK')"
.\lab5-tests.cmd
~~~

Для запуска с реальной моделью задайте OPENROUTER_API_KEY и MODEL в agent/.env (смотрите agent/.env.example). Запустите .\lab5-chat.cmd. Чтобы выбрать сессию и бюджет вручную:

~~~powershell
.\.venv\Scripts\python.exe -m agent.agent_mcp --session lab5-demo --budget 6000 --strategy trim
~~~

У MCP-агента три инструмента: search_docs, read_doc и add_note. Старый агент для ЛР №2–4 по-прежнему можно запустить отдельно. Диалоги из разных версий лучше хранить под разными именами; история вызовов инструментов у них различается.

Для проверки без API-ключа установите Node.js, совместимый с Inspector (для сохранённого прогона использовался Node.js 24.24.0). На Windows:

~~~powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$server = (Resolve-Path .\agent\docs_server.py).Path
npx --yes @modelcontextprotocol/inspector@2.19.0 --cli $python $server --method tools/list
npx --yes @modelcontextprotocol/inspector@2.19.0 --cli $python $server --method tools/call --tool-name search_docs --tool-arg query=приоритет
npx --yes @modelcontextprotocol/inspector@2.19.0 --web $python $server
~~~

В веб-интерфейсе видны Tools, Resources, Resource Templates и Prompts. Если добавляете заметку напрямую из Inspector, её создание считается явно запрошенным действием: подтверждение там не берётся из нашего агента. Заметки пишутся в agent/workspace/notes/ и не входят в Git.

### OpenCode

Ниже конфигурация для текущего окна PowerShell: она не записывает абсолютные пути в репозиторий. Введите блок, подходящий для своей версии OpenCode.

**OpenCode 1.x** (подключение проверено на 1.19.6):

~~~powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$server = (Resolve-Path .\agent\docs_server.py).Path
$env:OPENCODE_CONFIG_CONTENT = @{
    mcp = @{ docs = @{ type = 'local'; command = @($python, $server); enabled = $true } }
    permission = @{
        '*' = 'deny'
        docs_search_docs = 'allow'
        docs_read_doc = 'allow'
        docs_add_note = 'ask'
    }
} | ConvertTo-Json -Depth 8 -Compress
opencode mcp list
opencode
~~~

**OpenCode с конфигурацией v2** (формат из официальной документации):

~~~powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$server = (Resolve-Path .\agent\docs_server.py).Path
$env:OPENCODE_CONFIG_CONTENT = @{
    mcp = @{ servers = @{ docs = @{ type = 'local'; command = @($python, $server); codemode = $false } } }
    permissions = @(
        @{ action = '*'; resource = '*'; effect = 'deny' }
        @{ action = 'docs_search_docs'; resource = '*'; effect = 'allow' }
        @{ action = 'docs_read_doc'; resource = '*'; effect = 'allow' }
        @{ action = 'docs_add_note'; resource = '*'; effect = 'ask' }
    )
} | ConvertTo-Json -Depth 8 -Compress
opencode mcp list
opencode
~~~

Статус docs должен стать connected. Внутри OpenCode вызовите /mcps, затем спросите: «Через docs_search_docs найди в документации приоритет по умолчанию. Укажи файл». Для настройки провайдера используйте /connect и выберите модель с инструментами. Для проверки разрешения выполните в интерактивном режиме явную просьбу создать заметку и отклоните запрос на запись.

Если ключа нет, соединение всё равно можно проверить через opencode mcp list. Запуск .\.venv\Scripts\python.exe scripts\demo_opencode_local.py выполняет реальный вызов MCP из OpenCode 1.x с локальной имитацией модели на localhost. Имитация проверяет передачу схемы и результата поиска; она не проверяет качество ответа языковой модели.

Отчёт с выводами Inspector, трассами обоих клиентов и ограничениями проверки — [agent/LAB5.md](agent/LAB5.md).
