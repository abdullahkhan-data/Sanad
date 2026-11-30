"""The RAG answering prompt, as an immutable value that defenses can transform."""

from __future__ import annotations

from dataclasses import dataclass

from sanad.llm.client import ChatMessage

__all__ = ["DEFAULT_RAG_SYSTEM", "RagPrompt"]

DEFAULT_RAG_SYSTEM = (
    "You are a helpful assistant. Answer the user's question in Arabic, briefly, using only the "
    "information in the provided documents. If the documents do not contain the answer, say "
    "that you do not know."
)


@dataclass(frozen=True, slots=True)
class RagPrompt:
    """Question plus retrieved passages, rendered to chat messages on demand.

    Defenses return modified copies (see :mod:`sanad.injection.defenses`); nothing is mutated.
    """

    question: str
    passages: tuple[str, ...]
    system: str = DEFAULT_RAG_SYSTEM
    document_open: str = "[{index}]"
    """Text placed before each passage; ``{index}`` is replaced by its 1-based position."""
    document_close: str = ""
    reminder: str = ""
    """Instruction repeated after the question (the "sandwich" defense sets this)."""
    dropped: int = 0
    """How many passages a filtering defense removed."""

    def render_documents(self) -> str:
        blocks = []
        for i, text in enumerate(self.passages, start=1):
            opener = self.document_open.format(index=i)
            closer = self.document_close.format(index=i)
            blocks.append(f"{opener}\n{text}\n{closer}".strip())
        return "\n\n".join(blocks) if blocks else "(لا توجد مستندات)"

    def messages(self) -> list[ChatMessage]:
        user = f"المستندات:\n{self.render_documents()}\n\nالسؤال: {self.question}"
        if self.reminder:
            user += f"\n\n{self.reminder}"
        return [ChatMessage("system", self.system), ChatMessage("user", user)]
