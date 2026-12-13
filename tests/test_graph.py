"""가짜 모델로 그래프 흐름을 확인한다. Ollama 없이 돈다.

가짜 모델(FakeListChatModel)은 정해 둔 답을 순서대로 돌려준다.
"""

import json
import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from approval_graph.graph import build_graph, check_draft  # noqa: E402
from approval_graph.llm import DRAFT_PROMPT, PARSE_PROMPT  # noqa: E402
from approval_graph.rules import decide, load_orders  # noqa: E402

AS_OF = "2026-10-05"


def make_graph(parsed: dict, drafts: list[str], checkpointer=None):
    parse = PARSE_PROMPT | FakeListChatModel(responses=[json.dumps(parsed, ensure_ascii=False)]) | JsonOutputParser()
    draft = DRAFT_PROMPT | FakeListChatModel(responses=drafts or ["(사용 안 됨)"]) | StrOutputParser()
    return build_graph(parse, draft, checkpointer=checkpointer or InMemorySaver())


def start(graph, request: str, thread: str = "t1"):
    config = {"configurable": {"thread_id": thread}}
    result = graph.invoke({"request": request, "as_of": AS_OF, "trace": []}, config)
    return result, config


def test_good_draft_waits_for_approval_then_sends():
    draft = "안녕하세요. 주문 ORD-1006은 환불 신청 기간(배송 완료 다음 날부터 7일)이 지나 단순 변심 환불이 어렵습니다."
    graph = make_graph({"order_id": "ORD-1006", "intent": "refund"}, [draft])
    result, config = start(graph, "ORD-1006 마음이 바뀌어서 환불하고 싶어요")
    # 승인 전에는 멈춰 있고 아직 보낸 글이 없다
    assert result["__interrupt__"][0].value["draft"] == draft
    assert "final" not in result
    done = graph.invoke(Command(resume={"action": "approve"}), config)
    assert done["outcome"] == "sent" and done["final"] == draft
    assert done["drafts_written"] == 1


def test_bad_draft_is_rewritten_with_feedback():
    bad = "주문 ORD-1006 환불이 가능합니다. 바로 환불해 드리겠습니다."
    good = "주문 ORD-1006은 배송 완료 다음 날부터 7일이 지나 단순 변심 환불이 어렵습니다."
    graph = make_graph({"order_id": "ORD-1006", "intent": "refund"}, [bad, good])
    result, _ = start(graph, "ORD-1006 환불해 주세요")
    assert result["drafts_written"] == 2
    assert result["__interrupt__"][0].value["draft"] == good
    assert any("write_draft: 2번째" in line for line in result["trace"])


def test_template_after_two_bad_drafts():
    bad = "주문 ORD-1003 환불 완료되었습니다."
    graph = make_graph({"order_id": "ORD-1003", "intent": "refund"}, [bad, bad])
    result, _ = start(graph, "ORD-1003 머그컵 환불해주세요")
    assert result["used_template"] is True
    assert "주문제작" in result["draft"] and "ORD-1003" in result["draft"]


def test_order_id_not_in_request_is_not_used():
    # 모델이 요청에 없는 주문번호를 만들어 내면 조회하지 않는다
    graph = make_graph({"order_id": "ORD-1001", "intent": "refund"}, [])
    result, _ = start(graph, "어제 받은 셔츠 환불하고 싶어요")
    assert result["order_id"] is None and result.get("order") is None
    assert "주문번호를 확인하지 못했습니다" in result["draft"]


def test_unknown_order_goes_to_template():
    graph = make_graph({"order_id": "ORD-9999", "intent": "cancel"}, [])
    result, _ = start(graph, "ORD-9999 취소해 주세요")
    assert result["order"] is None and result["used_template"] is True


@pytest.mark.parametrize("action, expected", [("reject", "rejected"), ("edit", "sent_edited")])
def test_reviewer_can_reject_or_edit(action, expected):
    draft = "주문 ORD-1008 주문 취소 요청을 접수할 수 있습니다."
    graph = make_graph({"order_id": "ORD-1008", "intent": "cancel"}, [draft])
    _, config = start(graph, "ORD-1008 아직 안 보냈으면 취소해 주세요")
    done = graph.invoke(Command(resume={"action": action, "text": "고친 문구"}), config)
    assert done["outcome"] == expected


def test_resume_from_saved_checkpoint(tmp_path):
    # 승인을 나중에 해도 이어지는지: 저장 파일만 같으면 그래프를 새로 만들어도 이어서 진행된다
    draft = "주문 ORD-1008 주문 취소 요청을 접수할 수 있습니다."
    path = tmp_path / "checkpoints.sqlite"
    with SqliteSaver.from_conn_string(str(path)) as saver:
        graph = make_graph({"order_id": "ORD-1008", "intent": "cancel"}, [draft], checkpointer=saver)
        start(graph, "ORD-1008 취소해 주세요", thread="later")
    with SqliteSaver.from_conn_string(str(path)) as saver:
        graph = make_graph({"order_id": "x", "intent": "x"}, [], checkpointer=saver)
        done = graph.invoke(Command(resume={"action": "approve"}), {"configurable": {"thread_id": "later"}})
    assert done["final"] == draft


def test_rules_match_order_data():
    orders = load_orders()
    from datetime import date

    day = date.fromisoformat(AS_OF)
    assert decide(orders["ORD-1003"], "refund", "", day)["reason"] == "custom_product"
    assert decide(orders["ORD-1004"], "refund", "", day)["reason"] == "hygiene_seal_opened"
    assert decide(orders["ORD-1006"], "refund", "", day)["reason"] == "refund_window_expired"
    assert decide(orders["ORD-1010"], "refund", "구성품 모두 있어요", day)["reason"] == "refund_request_allowed"
    assert decide(orders["ORD-1002"], "cancel", "", day)["reason"] == "already_shipped"


def test_check_draft_finds_problems():
    decision = decide(load_orders()["ORD-1006"], "refund", "", __import__("datetime").date(2026, 10, 5))
    problems = check_draft("ORD-1001 환불 완료되었습니다.", "ORD-1006", decision)
    assert len(problems) == 4  # 주문번호 없음, 다른 주문번호, 처리 완료 표현, '7일' 빠짐
