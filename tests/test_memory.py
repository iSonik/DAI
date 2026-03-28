
from datetime import datetime

import pytest


class TestSchema:
    def test_format_exchange(self):
        from dai.memory.schema import format_exchange

        ts = datetime(2024, 6, 15, 14, 30)
        result = format_exchange("Hello", "Hi there!", ts)
        assert "### 14:30" in result
        assert "**You:** Hello" in result
        assert "**Dai:** Hi there!" in result
        assert "---" in result

    def test_format_daily_header(self):
        from dai.memory.schema import format_daily_header

        ts = datetime(2024, 6, 15)
        result = format_daily_header(ts)
        assert "Saturday, June 15, 2024" in result


class TestLogger:
    def test_log_exchange_creates_file(self, tmp_memory):
        from dai.memory.logger import log_exchange

        log_exchange("test question", "test answer")

        daily_dir = tmp_memory / "daily"
        files = list(daily_dir.glob("*.md"))
        assert len(files) == 1

        content = files[0].read_text()
        assert "test question" in content
        assert "test answer" in content

    def test_log_exchange_appends(self, tmp_memory):
        from dai.memory.logger import log_exchange

        log_exchange("first", "one")
        log_exchange("second", "two")

        daily_dir = tmp_memory / "daily"
        files = list(daily_dir.glob("*.md"))
        assert len(files) == 1

        content = files[0].read_text()
        assert "first" in content
        assert "second" in content


class TestIdentity:
    def test_default_identity(self, tmp_memory):
        from dai.memory.identity import read_identity

        result = read_identity()
        assert "Identity" in result
        assert "Nothing is known yet" in result

    def test_write_and_read(self, tmp_memory):
        from dai.memory.identity import read_identity, write_identity

        write_identity("# My Identity\n- Name: Alex\n")
        result = read_identity()
        assert "Alex" in result

    def test_ensure_identity(self, tmp_memory):
        from dai.memory.identity import ensure_identity

        ensure_identity()
        assert (tmp_memory / "identity.md").exists()


class TestRetriever:
    @pytest.fixture(autouse=True)
    def reset_retriever(self):
        import dai.memory.retriever as ret
        ret._db = None
        ret._file_mtimes = {}
        yield
        ret._db = None
        ret._file_mtimes = {}

    def test_search_empty(self, tmp_memory):
        from dai.memory.retriever import search_memory

        result = search_memory("anything")
        assert "No relevant memories" in result

    def test_search_finds_content(self, tmp_memory):
        from dai.memory.retriever import search_memory

        daily_dir = tmp_memory / "daily"
        daily_dir.mkdir(parents=True)
        today = datetime.now().strftime("%Y-%m-%d")
        (daily_dir / f"{today}.md").write_text(
            "# Today\n\n---\n\n"
            "### 14:00\n"
            "**You:** My favorite color is blue\n\n"
            "**Dai:** I'll remember that!\n\n"
            "---\n\n"
        )

        result = search_memory("favorite color")
        assert "blue" in result

    def test_search_ranking(self, tmp_memory):
        from dai.memory.retriever import search_memory

        daily_dir = tmp_memory / "daily"
        daily_dir.mkdir(parents=True)
        today = datetime.now().strftime("%Y-%m-%d")

        (daily_dir / f"{today}.md").write_text(
            "**You:** I work at Acme Corp as a software engineer\n\n"
            "**Dai:** Got it!\n"
        )
        (daily_dir / "2020-01-01.md").write_text(
            "**You:** Hello there\n\n**Dai:** Hi!\n"
        )

        result = search_memory("work software engineer")
        assert "Acme" in result
