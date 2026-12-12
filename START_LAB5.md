# ЛР №5 — запуск в Windows без Ollama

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

## OpenCode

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

Команды HTTP и результаты: [отчёт ЛР №5](agent/LAB5.md).
