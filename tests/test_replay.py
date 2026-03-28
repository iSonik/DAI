
import pytest


@pytest.fixture(autouse=True)
def small_buffer(tmp_memory, monkeypatch):
    import dai.config as cfg
    monkeypatch.setattr(cfg, "REPLAY_MAX_SIZE", 5)
    return tmp_memory


class TestReplayBuffer:
    def test_append_and_load(self, tmp_memory):
        from dai.replay.buffer import append_to_buffer, load_buffer

        examples = [
            {"messages": [{"role": "user", "content": "hi"}]},
            {"messages": [{"role": "user", "content": "bye"}]},
        ]
        append_to_buffer(examples)

        loaded = load_buffer()
        assert len(loaded) == 2
        assert loaded[0]["messages"][0]["content"] == "hi"

    def test_fifo_eviction(self, tmp_memory):
        from dai.replay.buffer import append_to_buffer, load_buffer


        for i in range(7):
            append_to_buffer([{"messages": [{"role": "user", "content": f"msg{i}"}]}])

        loaded = load_buffer()
        assert len(loaded) == 5

        assert loaded[0]["messages"][0]["content"] == "msg2"
        assert loaded[-1]["messages"][0]["content"] == "msg6"

    def test_sample_replay(self, tmp_memory):
        from dai.replay.buffer import append_to_buffer, sample_replay

        examples = [{"messages": [{"role": "user", "content": f"msg{i}"}]} for i in range(5)]
        append_to_buffer(examples)

        sample = sample_replay(3)
        assert len(sample) == 3

    def test_sample_empty(self, tmp_memory):
        from dai.replay.buffer import sample_replay

        sample = sample_replay(5)
        assert sample == []
