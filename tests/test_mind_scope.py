
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest


class TestPickMindScope:
    def test_returns_valid_scope(self, tmp_memory):
        from dai.mind import pick_mind_scope

        result = pick_mind_scope()
        assert result in ("today", "week", "month")

    def test_no_week_sources_falls_back_to_today(self, tmp_memory):
        from dai.mind import pick_mind_scope

        with patch("dai.mind.random.choices", return_value=["week"]):
            assert pick_mind_scope() == "today"

    def test_no_month_sources_falls_back_to_week(self, tmp_memory):
        from dai.mind import pick_mind_scope


        daily = tmp_memory / "daily"
        daily.mkdir(parents=True, exist_ok=True)
        yesterday = (datetime.now().date() - timedelta(days=1)).isoformat()
        (daily / f"{yesterday}.md").write_text("some content")

        with patch("dai.mind.random.choices", return_value=["month"]):
            assert pick_mind_scope() == "week"

    def test_no_month_no_week_falls_back_to_today(self, tmp_memory):
        from dai.mind import pick_mind_scope

        with patch("dai.mind.random.choices", return_value=["month"]):
            assert pick_mind_scope() == "today"

    def test_week_scope_when_sources_exist(self, tmp_memory):
        from dai.mind import pick_mind_scope

        daily = tmp_memory / "daily"
        daily.mkdir(parents=True, exist_ok=True)
        yesterday = (datetime.now().date() - timedelta(days=1)).isoformat()
        (daily / f"{yesterday}.md").write_text("content")

        with patch("dai.mind.random.choices", return_value=["week"]):
            assert pick_mind_scope() == "week"

    def test_month_scope_when_sources_exist(self, tmp_memory):
        from dai.mind import pick_mind_scope

        weekly = tmp_memory / "weekly"
        weekly.mkdir(parents=True, exist_ok=True)
        (weekly / "2026-W05.md").write_text("weekly summary")

        with patch("dai.mind.random.choices", return_value=["month"]):
            assert pick_mind_scope() == "month"


class TestScopeFilter:
    def test_today_scope(self):
        from dai.memory.retriever import _scope_filter

        clause, params = _scope_filter("today")
        assert "source = ?" in clause
        assert len(params) == 1
        assert params[0] == datetime.now().date().isoformat()

    def test_week_scope(self):
        from dai.memory.retriever import _scope_filter

        clause, params = _scope_filter("week")
        assert "source IN" in clause
        assert len(params) == 7
        today = datetime.now().date()
        expected = [(today - timedelta(days=i)).isoformat() for i in range(1, 8)]
        assert params == expected

    def test_month_scope(self):
        from dai.memory.retriever import _scope_filter

        clause, params = _scope_filter("month")
        assert "source NOT IN" in clause

        assert len(params) == 9
        assert "identity" in params

    def test_none_scope(self):
        from dai.memory.retriever import _scope_filter

        clause, params = _scope_filter(None)
        assert clause == ""
        assert params == []


class TestGetRandomChunksScoped:
    @pytest.fixture(autouse=True)
    def reset_retriever(self):
        import dai.memory.retriever as ret
        ret._db = None
        ret._file_mtimes = {}
        ret._embedder = None
        yield
        ret._db = None
        ret._file_mtimes = {}

    def test_today_scope_returns_only_today(self, tmp_memory):
        from dai.memory.retriever import get_random_chunks

        daily = tmp_memory / "daily"
        daily.mkdir(parents=True, exist_ok=True)

        today = datetime.now().date().isoformat()
        (daily / f"{today}.md").write_text(
            "### 10:00\n**You:** Today's chat\n\n**Dai:** Today's reply\n\n---\n"
        )
        yesterday = (datetime.now().date() - timedelta(days=1)).isoformat()
        (daily / f"{yesterday}.md").write_text(
            "### 10:00\n**You:** Yesterday's chat\n\n**Dai:** Yesterday's reply\n\n---\n"
        )

        chunks = get_random_chunks(10, scope="today")
        for c in chunks:
            assert "Today" in c
            assert "Yesterday" not in c

    def test_week_scope_excludes_today(self, tmp_memory):
        from dai.memory.retriever import get_random_chunks

        daily = tmp_memory / "daily"
        daily.mkdir(parents=True, exist_ok=True)

        today = datetime.now().date().isoformat()
        (daily / f"{today}.md").write_text(
            "### 10:00\n**You:** Today only\n\n**Dai:** reply\n\n---\n"
        )
        yesterday = (datetime.now().date() - timedelta(days=1)).isoformat()
        (daily / f"{yesterday}.md").write_text(
            "### 10:00\n**You:** From yesterday\n\n**Dai:** reply\n\n---\n"
        )

        chunks = get_random_chunks(10, scope="week")
        for c in chunks:
            assert "Today only" not in c
        assert any("yesterday" in c.lower() for c in chunks)

    def test_month_scope_gets_weekly(self, tmp_memory):
        from dai.memory.retriever import get_random_chunks

        daily = tmp_memory / "daily"
        daily.mkdir(parents=True, exist_ok=True)
        today = datetime.now().date().isoformat()
        (daily / f"{today}.md").write_text(
            "### 10:00\n**You:** Today stuff\n\n**Dai:** reply\n\n---\n"
        )

        weekly = tmp_memory / "weekly"
        weekly.mkdir(parents=True, exist_ok=True)
        (weekly / "2026-W05.md").write_text("Weekly summary about projects and goals")

        chunks = get_random_chunks(10, scope="month")
        assert any("Weekly summary" in c for c in chunks)
        for c in chunks:
            assert "Today stuff" not in c

    def test_unscoped_returns_all(self, tmp_memory):
        from dai.memory.retriever import get_random_chunks

        daily = tmp_memory / "daily"
        daily.mkdir(parents=True, exist_ok=True)
        today = datetime.now().date().isoformat()
        (daily / f"{today}.md").write_text(
            "### 10:00\n**You:** Today content\n\n**Dai:** reply\n\n---\n"
        )

        weekly = tmp_memory / "weekly"
        weekly.mkdir(parents=True, exist_ok=True)
        (weekly / "2026-W05.md").write_text("Weekly content here")

        chunks = get_random_chunks(10)
        texts = " ".join(chunks)
        assert "Today content" in texts
        assert "Weekly content" in texts


class TestRuminateScope:
    class _FakeEngine:
        def __init__(self):
            self.last_system = None

        def generate(self, messages, max_tokens=150):
            self.last_system = messages[0]["content"]
            return "A thought."

    def test_today_scope_uses_default_prompt(self):
        from dai.mind.ruminate import ruminate, RUMINATION_PROMPT

        engine = self._FakeEngine()
        ruminate(engine, "some daily text", scope="today")
        assert engine.last_system == RUMINATION_PROMPT

    def test_week_scope_uses_week_prompt(self):
        from dai.mind.ruminate import ruminate, RUMINATION_PROMPT_WEEK

        engine = self._FakeEngine()
        ruminate(engine, "some weekly text", scope="week")
        assert engine.last_system == RUMINATION_PROMPT_WEEK

    def test_month_scope_uses_month_prompt(self):
        from dai.mind.ruminate import ruminate, RUMINATION_PROMPT_MONTH

        engine = self._FakeEngine()
        ruminate(engine, "some old text", scope="month")
        assert engine.last_system == RUMINATION_PROMPT_MONTH

    def test_stress_overrides_scope(self):
        from dai.mind.ruminate import ruminate, RUMINATION_PROMPT_STRESSED

        engine = self._FakeEngine()
        ruminate(engine, "some text", cortisol=0.5, scope="week")
        assert engine.last_system == RUMINATION_PROMPT_STRESSED
