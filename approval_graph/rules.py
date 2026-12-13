"""환불·취소 요청을 받을 수 있는지 판단하는 규칙과 주문 데이터 조회.

규칙은 SupportOps-ai의 eligibility.py를 이 프로젝트에 필요한 만큼 줄여서 가져왔다.
판단은 LLM이 아니라 이 규칙이 한다. 결과는 "요청 접수 가능 여부"까지이고 실제 환불·취소는 하지 않는다.
"""

from __future__ import annotations

import csv
import re
from datetime import date
from pathlib import Path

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
    "components_unknown": ("needs_review", "구성품이 모두 있는지 확인이 필요합니다.", ["구성품"]),
    "used_condition_unknown": ("needs_review", "사용한 상품이라 상태 확인이 필요합니다.", ["상태"]),
    "delivery_unknown": ("needs_review", "배송 완료 여부를 확인해야 합니다.", ["배송"]),
    "exchange_needs_stock": ("needs_review", "교환은 동일 옵션 재고 확인이 필요합니다.", ["재고"]),
    "unsupported_request": ("needs_review", "환불·취소·교환 외의 요청이라 상담원 확인이 필요합니다.", ["확인"]),
}


def components_confirmed(request: str) -> bool:
    """고객이 구성품이 모두 있다고 직접 말했는지. 애매하면 False."""
    return bool(re.search(r"구성품.{0,12}(?:모두|다 있|있어|보존)", request))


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
        elif not components_confirmed(request):
            reason = "components_unknown"
        else:
            reason = "refund_request_allowed"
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
