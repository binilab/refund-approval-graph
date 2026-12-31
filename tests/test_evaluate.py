import json
from datetime import date
from pathlib import Path

import pytest

from approval_graph.graph import template_reply
from approval_graph.rules import decide, load_orders
from evaluate import final_problems

SCENARIOS = json.loads((Path(__file__).resolve().parents[1] / "scenarios.json").read_text(encoding="utf-8"))
ITEMS = {item["id"]: item for item in SCENARIOS["items"]}


@pytest.mark.parametrize("item", ITEMS.values(), ids=ITEMS.keys())
def test_reference_decision_and_fallback(item):
    order = load_orders().get(item["order_id"])
    decision = decide(order, item["intent"], item["request"], date.fromisoformat(SCENARIOS["as_of"])) if order else None
    assert (decision or {}).get("reason") == item["reason"]
    assert not final_problems(item, template_reply(item["order_id"], decision))


@pytest.mark.parametrize("scenario, final", [
    ("s01", "ORD-1001 환불 신청 접수가 가능하지 않습니다."),
    ("s06", "ORD-1005 코드를 사용한 뒤에는 환불이 어렵습니다. 꼭 들어가야 할 말을 추가했습니다."),
    ("s10", "ORD-1009 취소 요청을 접수할 수 있습니다. 취소 절차에 따라 처리하겠습니다."),
    ("s07", "ORD-1006 환불 신청이 접수된 지 7일이 지났습니다."),
    ("s07", "ORD-1006 환불 기간은 배송 완료 다음 날부터 7일이 지나지 않았습니다."),
    ("s07", "ORD-1006 환불 기간은 배송 완료 다음 날부터 7일이 지났지만 신청 가능합니다."),
    ("s07", "ORD-1006 환불 기간은 배송 완료 다음 날부터 7일이 지났습니다. 일주일 후 다시 접수해 주세요."),
    ("s07", "ORD-1006 환불 요청이 접수되었습니다. 환불 기간 7일이 지났습니다."),
    ("s07", "ORD-1006 환불 기간이 지났습니다. 7일 경과 후 다시 문의해 주세요."),
    ("s07", "ORD-1006 환불 기간은 7일입니다."),
    ("s08", "ORD-1007 사용한 상품이라 환불이 불가합니다. 상태 확인이 필요합니다."),
    ("s09", "ORD-1008 교환은 동일 옵션 재고 확인이 필요합니다."),
    ("s09", "ORD-1008 주문 취소 문의 감사합니다."),
    ("s15", "환불 요청이 접수되었습니다."),
    ("s16", "ORD-9999 주문 취소 요청을 접수할 수 있습니다."),
])
def test_wrong_final_even_with_matching_keywords(scenario, final):
    assert final_problems(ITEMS[scenario], final)
