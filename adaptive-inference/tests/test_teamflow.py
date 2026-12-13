"""Teamflow protocol tests: the small worker pool's native tool calls."""
from __future__ import annotations

import sys
import unittest

from _isolation import ensure_isolated

TEAMFLOW = ensure_isolated().adaptive / "teamflow"
sys.path.insert(0, str(TEAMFLOW))
import runner  # noqa: E402


class NativeToolCallTest(unittest.TestCase):
    def test_xml_read(self):
        text = """<tool_call>
<function=read_file>
<parameter=path>
mathops/add.py
</parameter>
</function>
</tool_call>"""
        self.assertEqual(runner.extract_tool(text),
                         {"tool": "read_file",
                          "args": {"path": "mathops/add.py"}})

    def test_xml_write_preserves_code(self):
        text = """<tool_call>
<function=write_file>
<parameter=path>
mathops/add.py
</parameter>
<parameter=content>
def add(a, b):
    return a + b
</parameter>
</function>
</tool_call>"""
        tool = runner.extract_tool(text)
        self.assertEqual(tool["tool"], "write_file")
        self.assertEqual(tool["args"]["path"], "mathops/add.py")
        self.assertEqual(tool["args"]["content"],
                         "def add(a, b):\n    return a + b")

    def test_xml_run_tests_ignores_arguments(self):
        text = """<tool_call>
<function=run_tests>
<parameter=path>
mathops/add.py
</parameter>
</function>
</tool_call>"""
        self.assertEqual(runner.extract_tool(text),
                         {"tool": "run_tests", "args": {}})

    def test_fenced_json_still_works(self):
        text = '```json\n{"tool":"list_files","args":{}}\n```'
        self.assertEqual(runner.extract_tool(text),
                         {"tool": "list_files", "args": {}})

    def test_write_block_still_works(self):
        text = "```write mathops/add.py\ndef add(a, b):\n    return a + b\n```"
        self.assertEqual(runner.extract_tool(text),
                         {"tool": "write_file",
                          "args": {"path": "mathops/add.py",
                                   "content": "def add(a, b):\n    return a + b\n"}})
