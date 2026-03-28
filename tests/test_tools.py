
import pytest


class TestToolParsing:
    def test_extract_tool_call_valid(self):
        from dai.inference.tools import extract_tool_call

        text = 'Let me search for that. <tool_call> {"name": "search_memory", "arguments": {"query": "user name"}} </tool_call>'
        result = extract_tool_call(text)
        assert result is not None
        name, args = result
        assert name == "search_memory"
        assert args["query"] == "user name"

    def test_extract_tool_call_no_tool(self):
        from dai.inference.tools import extract_tool_call

        text = "I don't need to search for that. Your name is Alex."
        result = extract_tool_call(text)
        assert result is None

    def test_extract_tool_call_invalid_json(self):
        from dai.inference.tools import extract_tool_call

        text = "<tool_call> {broken json </tool_call>"
        result = extract_tool_call(text)
        assert result is None

    def test_extract_tool_call_unknown_tool(self):
        from dai.inference.tools import extract_tool_call

        text = '<tool_call> {"name": "unknown_tool", "arguments": {}} </tool_call>'
        result = extract_tool_call(text)
        assert result is None

    def test_execute_tool_unknown(self):
        from dai.inference.tools import execute_tool

        result = execute_tool("nonexistent", {})
        assert "Unknown tool" in result

    def test_format_tool_result_message(self):
        from dai.inference.tools import format_tool_result_message

        msg = format_tool_result_message("search_memory", "Found: name is Alex")
        assert msg["role"] == "tool"
        assert msg["name"] == "search_memory"
        assert "Alex" in msg["content"]
