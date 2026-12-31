"""환불·취소 요청을 받을 수 있는지 판단하는 규칙과 주문 데이터 조회.

규칙은 SupportOps-ai의 eligibility.py를 이 프로젝트에 필요한 만큼 줄여서 가져왔다.
판단은 LLM이 아니라 이 규칙이 한다. 결과는 "요청 접수 가능 여부"까지이고 실제 환불·취소는 하지 않는다.
"""

from __future__ import annotations

import csv
import re
from datetime import date
from pathlib import Path
from typing import Literal

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _bool(value: str) -> bool:
    return value.strip().lower() == "true"


def load_orders(data_dir: Path = DATA_DIR) -> dict[str, dict]:
    products = {}
    with (data_dir / "products.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            products[row["product_id"]] = {
                "name": row["name"],
                "price": int(row["price"]),
                "is_custom": _bool(row["is_custom"]),
                "is_hygiene": _bool(row["is_hygiene"]),
                "is_digital": _bool(row["is_digital"]),
            }
    orders = {}
    with (data_dir / "orders.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            orders[row["order_id"]] = {
                "order_id": row["order_id"],
                "status": row["status"],
                "delivered_at": row["delivered_at"] or None,
                "used": _bool(row["used"]),
                "seal_opened": _bool(row["seal_opened"]),
                "custom_production_started": _bool(row["custom_production_started"]),
                "digital_redeemed": _bool(row["digital_redeemed"]),
                "product": products.get(row["product_id"]),
            }
    return orders


# 판단 이유마다 고객에게 꼭 전해야 하는 핵심 내용. 답변 초안 검사에도 쓴다.
REASONS = {
    "refund_request_allowed": ("eligible", "환불 신청을 접수할 수 있습니다.", ["접수"]),
    "cancel_request_allowed": ("eligible", "주문 취소 요청을 접수할 수 있습니다.", ["취소"]),
    "custom_product": ("ineligible", "주문제작 상품은 단순 변심 환불이 어렵습니다.", ["주문제작"]),
    "hygiene_seal_opened": ("ineligible", "밀봉 위생 상품은 포장을 개봉하면 단순 변심 환불이 어렵습니다.", ["개봉"]),
    "digital_redeemed": ("ineligible", "디지털 상품은 코드를 사용한 뒤에는 환불이 어렵습니다.", ["사용"]),
    "refund_window_expired": ("ineligible", "환불 신청 기간(배송 완료 다음 날부터 7일)이 지났습니다.", ["7일"]),
    "already_shipped": ("ineligible", "이미 발송된 주문이라 취소 대신 반품으로 진행해야 합니다.", ["반품"]),
    "custom_production_started": ("ineligible", "주문제작 상품의 제작이 시작되어 취소가 어렵습니다.", ["제작"]),
    "components_missing": ("ineligible", "구성품이나 함께 제공된 사은품이 빠진 경우 단순 변심 환불이 어렵습니다.", ["구성품", "사은품"]),
    "components_unknown": ("needs_review", "구성품과 함께 받은 사은품이 모두 있는지 확인이 필요합니다.", ["구성품", "사은품"]),
    "used_condition_unknown": ("needs_review", "사용한 상품이라 상태 확인이 필요합니다.", ["상태"]),
    "delivery_unknown": ("needs_review", "배송 완료 여부를 확인해야 합니다.", ["배송"]),
    "exchange_needs_stock": ("needs_review", "교환은 동일 옵션 재고 확인이 필요합니다.", ["재고"]),
    "unsupported_request": ("needs_review", "환불·취소·교환 외의 요청이라 상담원 확인이 필요합니다.", ["확인"]),
}


# "구성품과 사은품"은 같은 서술어를 공유하고, "구성품은 있고 사은품은 없다"는 각각 판단한다.
ITEMS = re.compile(r"(?:구성품|사은품)(?:(?:과|와|이랑|랑|하고|및|,|/|·)(?:구성품|사은품))?")
COMPLETE = re.compile(
    r"[은는이가을를도만]?(?:빠짐없이|하나도빠짐없이|누락없이)?(?:모두|전부|다|전량)?"
    r"(?:있(?:어|습니다|다|고|는데|음|네요)|(?:보관|보유|보존)(?:중|하고있|했습니다|해뒀|해놨|해두었)|갖고있|그대로있)"
)
MISSING = re.compile(
    r"[은는이가을를도만]?(?:중에서|중에|중)?(?:모두|전부|다|일부|한개|하나|몇개|하나도)?[은는이가을를도]?"
    r"(?:없|분실|잃어|잃었|버렸|빠졌|빠져|누락(?!없이)|안들어|안보|있(?:지[는도]?|진)않|있는(?:건|것은)?아니)"
)
UNCERTAIN = re.compile(
    r"처음부터|받았을때|받을때|왔을때|배송당시|안왔|빠져서?왔|누락된채|안들어있었|누락돼왔|누락되어왔|"
    r"아마|같아|같습|모르|몰라|있어보|있다고|있다던|있는것같|있긴|있는데요\?|있어\?|"
    r"있는지|있어야|있으면|있을|없으면|없어도|없을|없어서왔|없었던|없었는데받|없나요|있나요|있어요\?|없어요\?|"
    r"분실하지않|잃어버리지않|없는지|없다면|보관여부"
)


ItemStatus = Literal["complete", "missing", "unknown"]


def _item_status(clause: str) -> ItemStatus:
    present = COMPLETE.match(clause)
    if present:
        # "다 있어요. 그런데 하나를 잃어버렸어요" 같은 모순은 확인한다.
        if re.search(r"분실|잃어|버렸|빠졌|빠져|누락|없어졌|(?:하나|일부|한개)[는가]?없|만없|진않|지않", clause[present.end():]):
            return "unknown"
        return "complete"
    missing = MISSING.match(clause)
    if missing:
        if re.search(r"(?:다|모두|전부)있|다시찾", clause[missing.end():]):
            return "unknown"
        return "missing"
    return "unknown"


def component_status(request: str) -> ItemStatus:
    """구성품과 언급된 사은품의 보유 여부를 따로 확인한다."""
    text = re.sub(r"\s+", "", request)
    if UNCERTAIN.search(text):
        return "unknown"

    items = list(ITEMS.finditer(text))
    states: dict[str, set[ItemStatus]] = {}
    for index, item in enumerate(items):
        end = items[index + 1].start() if index + 1 < len(items) else len(text)
        status = _item_status(text[item.end():end])
        for name in ("구성품", "사은품"):
            if name in item.group():
                states.setdefault(name, set()).add(status)

    # 동일 품목에 상반된 진술이 있거나 배송 당시 누락일 수 있으면 상담원이 판단한다.
    if any(len(values) > 1 for values in states.values()):
        return "unknown"
    if {"missing"} in states.values():
        return "unknown" if "받았는데" in text else "missing"
    # 사은품만 있다고 해서 구성품까지 있다고 추정하지 않는다.
    if "구성품" in states and all(values == {"complete"} for values in states.values()):
        return "complete"
    return "unknown"


def decide(order: dict, intent: str, request: str, as_of: date) -> dict:
    """주문과 요청 종류로 판단 결과 {status, reason, message, must_mention}를 만든다."""
    product = order["product"] or {}
    if intent == "refund":
        if product.get("is_custom"):
            reason = "custom_product"
        elif product.get("is_hygiene") and order["seal_opened"]:
            reason = "hygiene_seal_opened"
        elif product.get("is_digital") and order["digital_redeemed"]:
            reason = "digital_redeemed"
        elif order["used"]:
            reason = "used_condition_unknown"
        elif order["status"] != "DELIVERED" or not order["delivered_at"]:
            reason = "delivery_unknown"
        elif (as_of - date.fromisoformat(order["delivered_at"])).days > 7:
            reason = "refund_window_expired"
        else:
            reason = {
                "complete": "refund_request_allowed",
                "missing": "components_missing",
                "unknown": "components_unknown",
            }[component_status(request)]
    elif intent == "cancel":
        if order["status"] in ("SHIPPED", "DELIVERED"):
            reason = "already_shipped"
        elif order["custom_production_started"]:
            reason = "custom_production_started"
        else:
            reason = "cancel_request_allowed"
    elif intent == "exchange":
        reason = "exchange_needs_stock"
    else:
        reason = "unsupported_request"
    status, message, must_mention = REASONS[reason]
    return {"status": status, "reason": reason, "message": message, "must_mention": must_mention}
