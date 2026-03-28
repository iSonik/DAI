
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from dai.sleep.runner import allocate_rem_scopes, gather_curated_files


class TestAllocateRemScopes:
    def test_3_cycles(self):
        result = allocate_rem_scopes(3)
        assert result == [("today", 1), ("week", 1), ("month", 1)]

    def test_4_cycles(self):
        result = allocate_rem_scopes(4)
        assert result == [("today", 2), ("week", 1), ("month", 1)]

    def test_6_cycles(self):
        result = allocate_rem_scopes(6)
        assert result == [("today", 4), ("week", 1), ("month", 1)]

    def test_8_cycles(self):
        result = allocate_rem_scopes(8)
        assert result == [("today", 6), ("week", 1), ("month", 1)]

    def test_9_cycles(self):
        result = allocate_rem_scopes(9)
        assert result == [("today", 6), ("week", 2), ("month", 1)]


class TestGatherCuratedFiles:
    def _make_curated(self, directory: Path, days_ago: int, suffix: str = "120000") -> Path:
        dt = datetime.now() - timedelta(days=days_ago)
        name = f"curated_{dt.strftime('%Y%m%d')}_{suffix}.jsonl"
        path = directory / name
        path.write_text(json.dumps({"messages": []}) + "\n")
        return path

    @pytest.fixture(autouse=True)
    def curated_dir(self, tmp_memory):
        d = tmp_memory / "training" / "curated"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def test_today_scope_returns_fresh_file(self, curated_dir):
        today_file = self._make_curated(curated_dir, 0)
        result = gather_curated_files("today", today_file)
        assert result == [today_file]

    def test_today_scope_missing_file(self):
        result = gather_curated_files("today", None)
        assert result == []

    def test_week_scope_excludes_today_fresh(self, curated_dir):
        today_file = self._make_curated(curated_dir, 0, "143000")
        old_today = self._make_curated(curated_dir, 0, "080000")
        day2 = self._make_curated(curated_dir, 2)
        day7 = self._make_curated(curated_dir, 7)
        _day8 = self._make_curated(curated_dir, 8)

        result = gather_curated_files("week", today_file)
        assert today_file not in result
        assert old_today in result
        assert day2 in result
        assert day7 in result
        assert _day8 not in result

    def test_month_scope(self, curated_dir):
        _day5 = self._make_curated(curated_dir, 5)
        day8 = self._make_curated(curated_dir, 8)
        day15 = self._make_curated(curated_dir, 15)
        day30 = self._make_curated(curated_dir, 30)
        _day31 = self._make_curated(curated_dir, 31)

        result = gather_curated_files("month", None)
        assert _day5 not in result
        assert day8 in result
        assert day15 in result
        assert day30 in result
        assert _day31 not in result

    def test_gather_curated_files_empty(self, curated_dir):
        result = gather_curated_files("week", None)
        assert result == []

        result = gather_curated_files("month", None)
        assert result == []
