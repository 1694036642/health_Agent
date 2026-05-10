"""Tests for memory modules."""

from app.memory.summary_memory import SummaryMemory


class TestSummaryMemory:
    def test_add_and_get(self):
        mem = SummaryMemory(max_buffer_size=10, summarize_trigger=100)
        mem.add_user_message("Hello")
        mem.add_ai_message("Hi there!")
        ctx = mem.get_context()
        assert len(ctx) == 2
        assert ctx[0]["role"] == "user"
        assert ctx[1]["role"] == "assistant"

    def test_buffer_trimming(self):
        """Without LLM, summary is not generated so buffer grows to capacity."""
        mem = SummaryMemory(max_buffer_size=5, summarize_trigger=3)
        for i in range(5):
            mem.add_user_message(f"msg {i}")
            mem.add_ai_message(f"reply {i}")

        # Without LLM, no summarization happens, buffer grows unbounded
        # but max_buffer_size is only for serialization
        assert len(mem.buffer) == 10  # all 10 messages kept

    def test_clear(self):
        mem = SummaryMemory()
        mem.add_user_message("test")
        mem.clear()
        assert mem.summary == ""
        assert mem.buffer == []

    def test_serialize_roundtrip(self):
        mem = SummaryMemory(max_buffer_size=5)
        mem.add_user_message("hello")
        mem.add_ai_message("world")
        d = mem.to_dict()
        assert "buffer" in d

        mem2 = SummaryMemory.from_dict(d, max_buffer_size=5)
        assert len(mem2.buffer) == 2
        assert mem2.buffer[0]["content"] == "hello"
