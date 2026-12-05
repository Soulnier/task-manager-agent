# ЛР №4: запуск на Windows

Распакуйте `Lab4.zip`. В терминале **существующего** репозитория выполните, указав свой путь к bundle:

```powershell
git fetch "C:\Users\timka\Downloads\Lab4\lab4.bundle" refs/heads/lab4:refs/heads/lab4
git switch lab4
.\.venv\Scripts\python.exe -m pip install -r agent/requirements.txt
```

Bundle содержит ветку `lab4` от `424edf7`; исходники в архиве можно открыть отдельно. Существующие `.env`, задачи и сессии сохраняются при переключении ветки.

Установите и запустите [Ollama для Windows](https://ollama.com/download/windows). В терминале скачайте модель:

```powershell
ollama pull bge-m3
```

Агент по умолчанию обращается за эмбеддингами к локальной Ollama, а за ответами — к OpenRouter с вашим существующим `agent/.env`. Настройки эмбеддингов нужны в `.env`, только если вы хотите изменить значения из `agent/.env.example`.

| Скрипт | Что делает |
|---|---|
| `lab4-chat.cmd` | Открывает агента в сессии `lab4-demo`. Например: «Как вернуться к прежней беседе после закрытия программы?» |
| `lab4-tests.cmd` | Запускает 13 тестов без сети и моделей. |
| `lab4-eval.cmd` | Повторяет эксперименты с настроенной чат-моделью. На запись временной задачи можно ответить `y`. Обновляет `agent/LAB4.md` и создаёт новый журнал. |

