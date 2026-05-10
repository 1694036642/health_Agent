"""
Conversation summary memory.

Maintains a running summary of conversation history for long conversations
that exceed the context window. Uses a sliding window approach:
- Recent messages kept verbatim (window)
- Older messages compressed into a summary
- Summary is updated periodically by an LLM
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


class SummaryMemory:
    """Sliding window + LLM summarization for conversation memory.

    Structure:
    - system_prompt: Static system instructions
    - summary: Compressed history of older messages
    - buffer: Recent messages kept verbatim
    """

    def __init__(
        self,
        llm=None,
        max_buffer_size: int = 10,
        summary_max_tokens: int = 500,
        summarize_trigger: int = 8,  # summarize when buffer exceeds this
    ):
        self.llm = llm
        self.max_buffer_size = max_buffer_size
        self.summary_max_tokens = summary_max_tokens
        self.summarize_trigger = summarize_trigger

        self.summary: str = ""
        self.buffer: list[dict] = []

    def add_message(self, role: str, content: str):
        """Add a message to the buffer. Auto-summarizes if buffer is full."""
        self.buffer.append({"role": role, "content": content})

        if len(self.buffer) >= self.summarize_trigger:
            self._maybe_summarize()

    def add_user_message(self, content: str):
        self.add_message("user", content)

    def add_ai_message(self, content: str):
        self.add_message("assistant", content)

    def _maybe_summarize(self):
        """Summarize older half of buffer into the running summary."""
        if not self.llm:
            return

        # Take first N messages to summarize
        n_summarize = len(self.buffer) // 2
        if n_summarize < 2:
            return

        to_summarize = self.buffer[:n_summarize]
        self.buffer = self.buffer[n_summarize:]

        history_text = "\n".join(
            f"{m['role']}: {m['content'][:500]}" for m in to_summarize
        )

        summary_prompt = f"""以下是对话历史的一部分。请将其压缩为简洁的摘要，保留重要的主题、问题、答案和决策。

待压缩的对话：
{history_text}

当前已有摘要（可能为空）：
{self.summary or "（无）"}

请输出更新后的摘要（中文，{self.summary_max_tokens}字以内）："""

        try:
            result = self.llm.invoke(summary_prompt)
            new_summary = result.content if hasattr(result, "content") else str(result)
            self.summary = new_summary[:self.summary_max_tokens]
            logger.info(f"Summary memory updated ({len(self.summary)} chars)")
        except Exception as e:
            logger.warning(f"Summary update failed: {e}")

    def get_context(self) -> list[dict]:
        """Get full memory context: system (via summary) + recent buffer.

        Returns a list of message dicts ready for LLM consumption.
        """
        messages = []
        if self.summary:
            messages.append({
                "role": "system",
                "content": f"[对话历史摘要]\n{self.summary}",
            })
        messages.extend(self.buffer)
        return messages

    def get_chat_messages(self, system_prompt: str | None = None) -> list[dict]:
        """Get messages in chat format: optional system prompt + summary + buffer."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if self.summary:
            messages.append({
                "role": "system",
                "content": f"Previous conversation summary:\n{self.summary}",
            })
        messages.extend(self.buffer)
        return messages

    def clear(self):
        self.summary = ""
        self.buffer = []

    def to_dict(self) -> dict:
        return {
            "summary": self.summary,
            "buffer": self.buffer[-self.max_buffer_size:],
        }

    @classmethod
    def from_dict(cls, data: dict, llm=None, **kwargs) -> "SummaryMemory":
        mem = cls(llm=llm, **kwargs)
        mem.summary = data.get("summary", "")
        mem.buffer = data.get("buffer", [])
        return mem
