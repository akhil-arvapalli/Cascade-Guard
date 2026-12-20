"""The client and the LangChain callback, against the real API with a fake model."""

import pytest

from sdk.client import CascadeGuardClient
from sdk.integrations.langchain import build_langchain_handler
from tests.test_api import make_client
from tests.test_engine import DOC, LIE


def make_guard(**config):
    http, _ = make_client(**config)
    return CascadeGuardClient(http=http), http


def test_client_reports_a_lie_and_where_it_started():
    guard, _ = make_guard(blocking={"mode": "block"})
    with guard.run("t") as run:
        run.record_step("find", "retrieve", docs=[DOC])
        assert run.check_step("say", LIE, reads=["find"])["block"] is True
        assert run.record_step("say", "reason", LIE, reads=["find"])["H"] == 1.0
        last = run.record_step("answer", "synthesize", LIE, reads=["say"])
    assert last["alert"]["root_causes"][0]["step_id"] == "say"
    assert run.result["alerted"] is True


def test_client_raises_on_errors():
    guard, _ = make_guard()
    run = guard.run("t")
    with pytest.raises(RuntimeError, match="reads unknown steps"):
        run.record_step("a", "reason", "x", reads=["ghost"])


def test_langchain_handler_finds_what_each_call_read():
    pytest.importorskip("langchain_core")
    from langchain_core.documents import Document
    from langchain_core.language_models import FakeListChatModel
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.retrievers import BaseRetriever

    class OneDoc(BaseRetriever):
        def _get_relevant_documents(self, query, *, run_manager):
            return [Document(page_content=DOC)]

    guard, http = make_guard()
    model = FakeListChatModel(responses=[LIE, LIE])
    first = ChatPromptTemplate.from_template("Context: {context}\nWhere is it?") | model
    second = ChatPromptTemplate.from_template("Notes: {notes}\nWrite the answer.") | model
    with guard.run("chain") as run:
        config = {"callbacks": [build_langchain_handler(run)]}
        docs = OneDoc().invoke("tower", config=config)
        said = first.invoke({"context": docs[0].page_content}, config=config)
        second.invoke({"notes": said.content}, config=config)

    nodes = {n["id"]: n for n in http.get(f"/v1/runs/{run.run_id}").json()["nodes"]}
    assert nodes["s2_reason"]["predecessors"] == ["s1_retrieve"]
    assert nodes["s3_reason"]["predecessors"] == ["s2_reason"]
    assert nodes["s2_reason"]["H"] == 1.0 and nodes["s3_reason"]["inherited"] == 1.0
