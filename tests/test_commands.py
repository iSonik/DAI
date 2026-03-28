
import pytest


class TestCommands:
    def test_is_command(self):
        from dai.cli.commands import is_command

        assert is_command("/help")
        assert is_command("/status")
        assert not is_command("hello")
        assert not is_command("")
