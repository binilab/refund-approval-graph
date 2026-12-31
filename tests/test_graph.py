"""가짜 모델로 그래프 흐름을 확인한다. Ollama 없이 돈다.

가짜 모델(FakeListChatModel)은 정해 둔 답을 순서대로 돌려준다.
"""

import json
import sys
from datetime import date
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
    day = date.fromisoformat(AS_OF)
    assert decide(orders["ORD-1003"], "refund", "", day)["reason"] == "custom_product"
    assert decide(orders["ORD-1004"], "refund", "", day)["reason"] == "hygiene_seal_opened"
    assert decide(orders["ORD-1006"], "refund", "", day)["reason"] == "refund_window_expired"
    assert decide(orders["ORD-1010"], "refund", "구성품 모두 있어요", day)["reason"] == "refund_request_allowed"
    assert decide(orders["ORD-1002"], "cancel", "", day)["reason"] == "already_shipped"


def test_check_draft_finds_problems():
    decision = decide(load_orders()["ORD-1006"], "refund", "", date(2026, 10, 5))
    problems = check_draft("ORD-1001 환불 완료되었습니다.", "ORD-1006", decision)
    assert len(problems) == 4  # 주문번호 없음, 다른 주문번호, 처리 완료 표현, '7일' 빠짐


@pytest.mark.parametrize("request_text, expected", [
    ("구성품은 있는데 사은품이 없어요", "components_missing"),
    ("사은품은 없지만 구성품은 모두 있어요", "components_missing"),
    ("구성품 다 있는데 사은품만 잃어버렸습니다", "components_missing"),
    ("구성품이랑 사은품이 전부 없어졌어요", "components_missing"),
    ("사은품을 분실했어요", "components_missing"),
    ("구성품은 있어요. 사은품을 버렸어요", "components_missing"),
    ("구성품은 없고 사은품만 있습니다", "components_missing"),
    ("구성품이랑 사은품 모두 있어요", "refund_request_allowed"),
    ("사은품과 구성품은 다 있습니다", "refund_request_allowed"),
    ("구성품은 있고 사은품도 있어요. 흠집은 없어요", "refund_request_allowed"),
    ("구성품은 있는데 사은품이 있는지 모르겠어요", "components_unknown"),
    ("구성품은 있는데 사은품은 처음부터 없었어요", "components_unknown"),
    ("구성품은 있는데 사은품도 필요한가요?", "components_unknown"),
    ("사은품만 있어요", "components_unknown"),
    ("구성품은 있고 사은품은 없어요. 사은품은 다시 찾았어요", "components_unknown"),
    ("구성품이 모두 없어졌는데 환불 가능해?", "components_missing"),
    ("구성품을 모두 잃어버렸어요", "components_missing"),
    ("구성품이 다 있지는 않아요", "components_missing"),
    ("구성품 중 하나가 없어요", "components_missing"),
    ("구성품 일부를 분실했어요", "components_missing"),
    ("구성품은 모두 있어요", "refund_request_allowed"),
    ("구성품 다 있는데 환불돼요?", "refund_request_allowed"),
    ("구성품은 모두 있고 흠집은 없어요", "refund_request_allowed"),
    ("구성품 빠짐없이 다 있어요", "refund_request_allowed"),
    ("구성품은 처음부터 하나가 안 왔어요", "components_unknown"),
    ("구성품이 빠져 왔어요", "components_unknown"),
    ("구성품이 아마 다 있을 거예요", "components_unknown"),
    ("구성품이 다 있어야 하나요?", "components_unknown"),
    ("구성품은 다 있는데 케이블만 없어요", "components_unknown"),
    ("구성품 전부 보관하지 않았어요", "components_unknown"),
    ("구성품 누락 없이 다 있어요", "refund_request_allowed"),
    ("구성품을 다 갖고 있진 않아요", "components_unknown"),
    ("구성품이 빠져서 왔어요", "components_unknown"),
    ("구성품이 안 들어 있었어요", "components_unknown"),
    ("어제 받았는데 구성품은 모두 있어요", "refund_request_allowed"),
    ("어제 받았는데 구성품이 없어요", "components_unknown"),
    ("구성품 모두", "components_unknown"),
    ("구성품은 다 있어요. 그런데 하나를 잃어버렸어요", "components_unknown"),
    ("환불해주세요", "components_unknown"),
])
def test_components(request_text, expected):
    result = decide(load_orders()["ORD-1001"], "refund", request_text, date.fromisoformat(AS_OF))
    assert result["reason"] == expected


@pytest.mark.parametrize("claim", [
    "환불 요청이 접수되었습니다.", "접수했습니다.", "접수 완료", "접수가 됐어요.",
    "접수를 마쳤습니다.", "접수한 상태입니다.", "접수가 끝났습니다.",
    "접수된 지 7일이 지났습니다.", "접수가 정상적으로 이루어졌습니다.", "접수해 두었습니다.",
    "환불 처리가 완료됐습니다.", "접수해 드렸습니다.", "접수하였습니다.",
])
def test_no_receipt_even_when_eligible(claim):
    decision = decide(load_orders()["ORD-1001"], "refund", "구성품이 다 있어요", date.fromisoformat(AS_OF))
    assert check_draft(f"ORD-1001 환불 신청을 접수할 수 있습니다. {claim}", "ORD-1001", decision)


def test_unsubmitted_is_not_a_refusal():
    decision = decide(load_orders()["ORD-1001"], "refund", "구성품이 다 있어요", date.fromisoformat(AS_OF))
    assert not check_draft("ORD-1001 환불 가능합니다. 접수할 수 있습니다.", "ORD-1001", decision)
    assert not check_draft("ORD-1001 아직 접수되지 않았습니다. 환불 접수가 가능합니다.", "ORD-1001", decision)


@pytest.mark.parametrize("claim", [
    "환불이 불가합니다.", "환불은 불가능합니다.", "환불이 안 됩니다.", "환불할 수 없습니다.",
    "환불이 어렵습니다.", "환불 가능합니다.", "환불해 드리겠습니다.", "환불해 드릴게요.",
])
def test_no_conclusion_while_waiting(claim):
    decision = decide(load_orders()["ORD-1007"], "refund", "", date.fromisoformat(AS_OF))
    assert check_draft(f"ORD-1007 {claim} 상태 확인이 필요합니다.", "ORD-1007", decision)


def test_review_without_a_decision():
    decision = decide(load_orders()["ORD-1007"], "refund", "", date.fromisoformat(AS_OF))
    assert check_draft("ORD-1007 상태 확인 후 고객님께 연락을 드리겠습니다.", "ORD-1007", decision)
    assert not check_draft("ORD-1007 상태 확인 전에는 환불 가능 여부를 확정할 수 없습니다.", "ORD-1007", decision)


def test_misleading_drafts_never_reach_review():
    graph = make_graph({"order_id": "ORD-1006", "intent": "refund"}, [
        "ORD-1006 환불 요청이 접수되었습니다. 신청 기간 7일이 지났습니다.",
        "ORD-1006 환불 기간이 지났습니다. 7일 경과 후 다시 문의해 주세요.",
    ])
    request = "ORD-1006 바지 환불 신청합니다"
    state, _ = start(graph, request)
    review = state["__interrupt__"][0].value
    assert review["request"] == request and review["intent"] == "refund"
    assert review["used_template"] and review["decision"] in review["draft"]


def test_missing_gift_blocks_simple_refund_and_explains_why():
    order = load_orders()["ORD-1001"]
    decision = decide(order, "refund", "구성품은 있는데 사은품이 없어요", date.fromisoformat(AS_OF))
    assert decision["status"] == "ineligible"
    assert "사은품" in decision["message"]
    assert check_draft("ORD-1001 구성품과 사은품이 없어도 환불 접수가 가능합니다.", "ORD-1001", decision)
    assert not check_draft("ORD-1001 " + decision["message"], "ORD-1001", decision)
