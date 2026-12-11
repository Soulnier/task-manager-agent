import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import anyio
from mcp import Client
from openai.types.chat import ChatCompletion

from agent import docs_server
from agent.agent_mcp import SERVER, SYSTEM_PROMPT, call_tool, discover, run_agent


class MCPTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name) / "workspace"
        docs = self.workspace / "docs"
        docs.mkdir(parents=True)
        self.document = docs / "tasks.md"
        self.document.write_text("# Задачи\n\nПриоритет по умолчанию: mid.\n", encoding="utf-8")
        workspace = patch.object(docs_server, "WORKSPACE", self.workspace)
        workspace.start()
        self.addCleanup(workspace.stop)

    def test_stdio_discovery_and_real_search(self):
        async def check():
            async with Client(SERVER, read_timeout_seconds=5) as mcp:
                schemas = await discover(mcp)
                schema = next(t["function"]["parameters"] for t in schemas
                              if t["function"]["name"] == "search_docs")
                self.assertEqual(schema["required"], ["query"])
                self.assertEqual(schema["properties"]["limit"]["default"], 3)
                response = await mcp.call_tool("search_docs", {"query": "приоритет"})
                self.assertFalse(response.is_error)
                self.assertIn("docs/tasks.md", response.content[0].text)
                response = await mcp.call_tool("search_docs", {"query": "приоритет", "limit": 0})
                self.assertTrue(response.content[0].text.startswith("ОШИБКА:"))
        anyio.run(check)

    def test_resources_prompt_and_read(self):
        async def check():
            async with Client(docs_server.mcp) as mcp:
                resources = (await mcp.list_resources()).resources
                self.assertIn("docs://index", [str(r.uri) for r in resources])
                templates = (await mcp.list_resource_templates()).resource_templates
                self.assertEqual(templates[0].uri_template, "docs://files/{name}")
                index = await mcp.read_resource("docs://index")
                self.assertIn("tasks.md — Задачи", index.contents[0].text)
                content = await mcp.read_resource("docs://files/tasks.md")
                self.assertIn("mid", content.contents[0].text)
                result = await mcp.call_tool("read_doc", {"name": "tasks.md"})
                self.assertFalse(result.is_error)
                self.assertEqual(result.content[0].text, content.contents[0].text)
                prompt = await mcp.get_prompt("answer_with_sources", {"question": "Какие задачи?"})
                self.assertEqual(prompt.messages[0].role, "user")
                self.assertIn("Какие задачи?", prompt.messages[0].content.text)
        anyio.run(check)

    def test_paths_reject_files_outside_document_root(self):
        outside = self.workspace / "outside.md"
        outside.write_text("маркер вне папки docs", encoding="utf-8")
        async def check():
            async with Client(docs_server.mcp) as mcp:
                for name in ("../outside.md", str(outside), r"..\outside.md"):
                    with self.subTest(name=name):
                        result = await mcp.call_tool("read_doc", {"name": name})
                        self.assertTrue(result.is_error)
                        self.assertIn("ОШИБКА", result.content[0].text)
                        self.assertNotIn("маркер вне папки", result.content[0].text)
        anyio.run(check)

    def test_refusal_and_write_only_in_notes(self):
        async def check():
            async with Client(docs_server.mcp) as mcp:
                arguments = json.dumps({"title": "Проверка", "text": "Тест"})
                refused = await call_tool(mcp, "add_note", arguments, lambda _: False)
                self.assertIn("ОТКАЗ", refused)
                notes = self.workspace / "notes"
                self.assertFalse(notes.exists())
                result = await call_tool(mcp, "add_note", arguments, lambda _: True)
                self.assertIn("Заметка сохранена", result)
                target = notes / "Проверка.md"
                self.assertEqual(target.read_text(encoding="utf-8"), "# Проверка\n\nТест\n")
                duplicate = await mcp.call_tool("add_note", {"title": "Проверка", "text": "Замена"})
                self.assertTrue(duplicate.is_error)
                self.assertNotIn("Замена", target.read_text(encoding="utf-8"))
                self.assertEqual(list(notes.iterdir()), [target])
        anyio.run(check)

    def test_bad_input_and_closed_connection(self):
        async def check():
            unreachable = Mock()
            result = await call_tool(unreachable, "search_docs", "не JSON")
            self.assertIn("JSON", result)
            result = await call_tool(unreachable, "unknown", "{}")
            self.assertIn("не разрешён", result)
            unreachable.call_tool.assert_not_called()

            class ClosedClient:
                async def call_tool(self, *args):
                    raise anyio.ClosedResourceError

            result = await call_tool(ClosedClient(), "search_docs", '{"query":"задачи"}')
            self.assertIn("не удалось выполнить", result)
        anyio.run(check)

    def test_agent_mcp_tools_reach_completion_and_session_checkpoint(self):
        def response(msg, reason):
            return ChatCompletion.model_validate({
                "id": "fixture", "model": "fixture-model", "object": "chat.completion", "created": 0,
                "choices": [{"index": 0, "message": msg, "finish_reason": reason}],
            })

        async def check():
            cases = [
                ("Какой приоритет новой задачи?", "приоритет", "tasks.md", "mid"),
                ("Как продолжить прежний диалог?", "прежнее идентификаторы", "sessions.md", "--session"),
                ("Где посмотреть бюджет контекста?", "бюджет стратегии", "context.md", "CONTEXT_BUDGET"),
            ]
            async with Client(SERVER, read_timeout_seconds=5) as mcp:
                tools = await discover(mcp)
                for question, query, file, expected in cases:
                    print(f"Вопрос (имитация модели): {question}")
                    await check_one(mcp, tools, question, query, file, expected)

        async def check_one(mcp, tools, question, query, file, expected):
            client = Mock()
            create = client.chat.completions.create
            create.side_effect = [
                response({"role": "assistant", "tool_calls": [
                    {"id": "mcp-1", "type": "function", "function": {
                        "name": "search_docs", "arguments": json.dumps({"query": query})}}]}, "tool_calls"),
                response({"role": "assistant", "content": f"{expected} [{file}]"}, "stop"),
            ]
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": question}]
            saved = []
            answer = await run_agent(client, "fixture-model", mcp, tools, messages,
                                     lambda rows: saved.append(list(rows)))
            self.assertEqual(answer, f"{expected} [{file}]")
            self.assertIn(f"docs/{file}", messages[-2]["content"])
            self.assertIn(expected, messages[-2]["content"])
            print(f"Ответ тестовой модели: {answer}")
            self.assertEqual(messages[-2]["tool_call_id"], "mcp-1")
            self.assertEqual(len(saved), 2)
            self.assertEqual(create.call_count, 2)
            self.assertIs(create.call_args.kwargs["tools"], tools)
        anyio.run(check)
