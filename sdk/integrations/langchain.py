"""LangChain: watch any chain or agent by adding one callback.

    with guard.run("my_chain") as run:
        chain.invoke(question, config={"callbacks": [build_langchain_handler(run)]})

Which steps a model call read is worked out from its prompt: an earlier output or
retrieved document that appears in the prompt, word for word, was read.
"""

from __future__ import annotations

from typing import Any, Protocol


class Recorder(Protocol):
    def record_step(
        self,
        step_id: str,
        kind: str,
        output: str = ...,
        docs: Any = ...,
        reads: Any = ...,
        prompt: Any = ...,
    ) -> Any: ...


def build_langchain_handler(run: Recorder) -> Any:
    try:
        from langchain_core.callbacks import BaseCallbackHandler
    except ImportError as exc:
        raise ImportError("pip install cascadeguard[langchain]") from exc

    class CascadeGuardHandler(BaseCallbackHandler):
        raise_error = True  # a step that cannot be recorded should not pass silently

        def __init__(self) -> None:
            self.seen: list[tuple[str, list[str]]] = []  # (step id, texts it produced)
            self.prompts: dict[Any, str] = {}

        def _record(self, kind: str, texts: list[str], prompt: str | None, **kw: Any) -> None:
            step_id = f"s{len(self.seen) + 1}_{kind}"
            reads = [
                sid for sid, made in self.seen if prompt and any(t and t in prompt for t in made)
            ]
            run.record_step(step_id, kind, reads=reads, prompt=prompt, **kw)
            self.seen.append((step_id, texts))

        def on_retriever_end(self, documents: Any, **_: Any) -> None:
            texts = [str(d.page_content) for d in documents]
            self._record("retrieve", texts, None, docs=texts, output=f"{len(texts)} documents")

        def on_tool_end(self, output: Any, **_: Any) -> None:
            text = str(getattr(output, "content", output))
            # A tool's answer is evidence for the model, like a document.
            self._record("retrieve", [text], None, docs=[text], output="tool result")

        def on_llm_start(
            self, serialized: Any, prompts: list[str], *, run_id: Any, **_: Any
        ) -> None:
            self.prompts[run_id] = prompts[0]

        def on_chat_model_start(
            self, serialized: Any, messages: list[list[Any]], *, run_id: Any, **_: Any
        ) -> None:
            self.prompts[run_id] = "\n".join(str(m.content) for m in messages[0])

        def on_llm_end(self, response: Any, *, run_id: Any, **_: Any) -> None:
            text = response.generations[0][0].text
            if text.strip():  # empty when the model only asked for a tool
                self._record("reason", [text], self.prompts.pop(run_id, None), output=text)

    return CascadeGuardHandler()
