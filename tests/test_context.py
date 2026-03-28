
from datetime import datetime

import pytest


class TestContext:
    def test_build_system_prompt_with_tools(self, tmp_memory):
        from dai.inference.context import build_system_prompt

        prompt = build_system_prompt(include_tools=True)
        assert "search_memory" in prompt
        assert "check_feelings" in prompt

    def test_build_system_prompt_without_tools(self, tmp_memory):
        from dai.inference.context import build_system_prompt

        prompt = build_system_prompt(include_tools=False)
        assert "search_memory" not in prompt

    def test_prompt_includes_thoughts(self, tmp_memory):
        from dai.inference.context import build_system_prompt

        daily_dir = tmp_memory / "daily"
        daily_dir.mkdir(parents=True)
        today = datetime.now().strftime("%Y-%m-%d")
        (daily_dir / f"{today}.md").write_text(
            "# Today\n\n"
            "### 14:00\n*Thought: Alex seems to like Python a lot.*\n\n---\n\n"
        )

        prompt = build_system_prompt()
        assert "Alex seems to like Python" in prompt
