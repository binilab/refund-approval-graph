"""환불·취소 요청 → 답변 초안 → 상담원 승인까지의 흐름을 LangGraph로 만든다.

SupportOps에서는 검색 1회·생성 1회로 끝나서 LangGraph를 쓰지 않았다. 이 흐름은 다르다.
- 초안이 규칙 검사에 걸리면 이유를 붙여 다시 쓰게 해야 하고 (되돌아가는 간선)
- 고객에게 나가기 전에 상담원 승인을 기다려야 하고 (interrupt)
- 상담원이 나중에 승인해도 이어서 진행돼야 한다 (체크포인트 저장)

LLM은 두 군데만 쓴다. 요청에서 주문번호·요청 종류 뽑기, 답변 초안 쓰기.
판단(환불 가능 여부)과 초안 검사는 코드가 한다.
"""

from __future__ import annotations

import operator
import re
from datetime import date
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from approval_graph.rules import decide, load_orders

ORDER_ID_RE = re.compile(r"ORD-\d{4}")
INTENTS = {"refund", "cancel", "exchange", "other"}
MAX_DRAFTS = 2  # LLM 초안은 최대 두 번. 그래도 검사에 걸리면 정해 둔 문구를 쓴다.
# 실제로 처리한 것처럼 말하는 표현. 이 흐름은 요청 접수 안내까지만 한다.
DONE_RE = re.compile(r"(환불|취소|교환)\S{0,3}\s?(완료|처리했|처리해 드렸|해 드렸|되었습니다|됐습니다)")
PROMISE_RE = re.compile(r"(환불|취소)\S{0,3}\s?(가능합니다|가능해요|해 드리겠|진행하겠|진행해 드리)")


class State(TypedDict, total=False):
    request: str
    as_of: str
    order_id: str | None
    intent: str | None
    order: dict | None
    decision: dict | None
    draft: str
    problems: list[str]
    drafts_written: int
    used_template: bool
    review: dict | None
    history: Annotated[list[dict], operator.add]  # 초안마다 (초안, 검사 결과) 기록
    final: str
    outcome: str
    trace: Annotated[list[str], operator.add]


def check_draft(draft: str, order_id: str | None, decision: dict) -> list[str]:
    """초안이 고객에게 나가도 되는지 규칙으로 검사해서 문제 목록을 돌려준다."""
    problems = []
    if order_id and order_id not in draft:
        problems.append(f"주문번호 {order_id}가 없습니다.")
    others = set(ORDER_ID_RE.findall(draft)) - {order_id}
    if others:
        problems.append(f"다른 주문번호({', '.join(sorted(others))})가 들어 있습니다.")
    if DONE_RE.search(draft):
        problems.append("실제로 처리한 것처럼 말하면 안 됩니다. 요청 접수 안내까지만 합니다.")
    if decision["status"] != "eligible" and PROMISE_RE.search(draft):
        problems.append("판단 결과가 '가능'이 아닌데 가능하다고 말했습니다.")
    for word in decision["must_mention"]:
        if word not in draft:
            problems.append(f"'{word}' 내용이 빠졌습니다. ({decision['message']})")
    if len(draft) > 400:
        problems.append("400자를 넘습니다.")
    return problems


def template_reply(order_id: str | None, decision: dict | None) -> str:
    if order_id is None or decision is None:
        return "주문번호를 확인하지 못했습니다. ORD-0000 형식의 주문번호를 알려 주시면 다시 확인하겠습니다."
    return f"안녕하세요, MoaShop 고객센터입니다. 주문 {order_id} 확인 결과 {decision['message']} 추가로 궁금한 점이 있으면 말씀해 주세요."


def build_graph(parse_chain: Any, draft_chain: Any, checkpointer: Any = None, orders: dict | None = None):
    """parse_chain: 요청 → {order_id, intent} dict, draft_chain: 프롬프트 변수 → 초안 문자열."""
    orders = orders if orders is not None else load_orders()

    def read_request(state: State) -> State:
        try:
            parsed = parse_chain.invoke({"request": state["request"]})
        except Exception as error:  # 모델이 JSON을 안 지키는 경우
            return {"order_id": None, "intent": None, "trace": [f"read_request: 읽기 실패 ({type(error).__name__})"]}
        order_id = parsed.get("order_id") if isinstance(parsed, dict) else None
        intent = parsed.get("intent") if isinstance(parsed, dict) else None
        # 모델이 뽑은 주문번호는 요청 글에 실제로 있을 때만 쓴다. (다른 주문을 조회하지 않게)
        if not order_id or order_id not in ORDER_ID_RE.findall(state["request"]):
            return {"order_id": None, "intent": intent, "trace": [f"read_request: 주문번호 검증 실패 ({order_id})"]}
        if intent not in INTENTS:
            intent = "other"
        return {"order_id": order_id, "intent": intent, "trace": [f"read_request: {order_id}, {intent}"]}

    def find_order(state: State) -> State:
        order = orders.get(state["order_id"])
        return {"order": order, "trace": [f"find_order: {'찾음' if order else '없음'}"]}

    def judge(state: State) -> State:
        decision = decide(state["order"], state["intent"], state["request"], date.fromisoformat(state["as_of"]))
        return {"decision": decision, "trace": [f"judge: {decision['status']} / {decision['reason']}"]}

    def write_draft(state: State) -> State:
        order = state["order"]
        feedback = "\n".join(f"- {p}" for p in state.get("problems", [])) or "없음"
        draft = draft_chain.invoke({
            "request": state["request"],
            "order_id": state["order_id"],
            "product": (order["product"] or {}).get("name", "알 수 없음"),
            "decision": state["decision"]["message"],
            "must_mention": ", ".join(state["decision"]["must_mention"]),
            "feedback": feedback,
        }).strip()
        count = state.get("drafts_written", 0) + 1
        return {"draft": draft, "drafts_written": count, "trace": [f"write_draft: {count}번째 초안"]}

    def inspect_draft(state: State) -> State:
        problems = check_draft(state["draft"], state["order_id"], state["decision"])
        return {
            "problems": problems,
            "history": [{"draft": state["draft"], "problems": problems}],
            "trace": [f"inspect_draft: 문제 {len(problems)}개"],
        }

    def use_template(state: State) -> State:
        reason = "주문번호 확인 필요" if state.get("order") is None else "초안이 계속 검사에 걸림"
        return {
            "draft": template_reply(state.get("order_id"), state.get("decision")),
            "used_template": True,
            "problems": [],
            "trace": [f"use_template: {reason}"],
        }

    def human_review(state: State) -> State:
        # 여기서 그래프가 멈추고, 상담원 결정이 들어오면 이어서 진행한다.
        review = interrupt({
            "order_id": state.get("order_id"),
            "decision": (state.get("decision") or {}).get("message"),
            "draft": state["draft"],
            "used_template": state.get("used_template", False),
        })
        return {"review": review, "trace": [f"human_review: {review.get('action')}"]}

    def finish(state: State) -> State:
        review = state["review"]
        if review["action"] == "approve":
            return {"final": state["draft"], "outcome": "sent", "trace": ["finish: 승인한 초안 전송"]}
        if review["action"] == "edit":
            return {"final": review["text"], "outcome": "sent_edited", "trace": ["finish: 상담원이 고친 문구 전송"]}
        return {"final": "", "outcome": "rejected", "trace": ["finish: 전송 안 함"]}

    def after_read(state: State) -> str:
        return "find_order" if state.get("order_id") else "use_template"

    def after_find(state: State) -> str:
        return "judge" if state.get("order") else "use_template"

    def after_inspect(state: State) -> str:
        if not state["problems"]:
            return "human_review"
        return "write_draft" if state["drafts_written"] < MAX_DRAFTS else "use_template"

    builder = StateGraph(State)
    for name, node in [
        ("read_request", read_request), ("find_order", find_order), ("judge", judge),
        ("write_draft", write_draft), ("inspect_draft", inspect_draft), ("use_template", use_template),
        ("human_review", human_review), ("finish", finish),
    ]:
        builder.add_node(name, node)
    builder.add_edge(START, "read_request")
    builder.add_conditional_edges("read_request", after_read, ["find_order", "use_template"])
    builder.add_conditional_edges("find_order", after_find, ["judge", "use_template"])
    builder.add_edge("judge", "write_draft")
    builder.add_edge("write_draft", "inspect_draft")
    builder.add_conditional_edges("inspect_draft", after_inspect, ["human_review", "write_draft", "use_template"])
    builder.add_edge("use_template", "human_review")
    builder.add_edge("human_review", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer)
