"""scenarios.json의 요청 16개를 로컬 모델로 돌려서 흐름이 맞게 가는지 센다. (Ollama 필요)

상담원 승인 단계는 자동으로 '승인'을 넣는다. 세는 것
- 요청 읽기: 주문번호와 요청 종류를 맞게 뽑았는지
- 판단: 요청을 읽은 뒤 실제로 도달한 사유가 정답과 같은지
- 최종 문구: 시나리오에서 기대한 안내와 일치하는지
- 첫 초안이 검사를 통과했는지, 다시 쓴 뒤 통과했는지, 결국 정해 둔 문구를 썼는지
- 검사에 걸린 이유별 횟수

실행: python evaluate.py --model qwen2.5:3b        → results/<model>.json
      python evaluate.py --model qwen2.5:3b --update-readme   (README 결과 표도 바꿈)
"""

from __future__ import annotations

import argparse
import json
import re
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from approval_graph.graph import build_graph, check_draft
from approval_graph.llm import make_chains
from approval_graph.rules import REASONS

README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"


def problem_kind(text: str) -> str:
    """검사 메시지를 종류별로 묶는다. ('7일' 내용이 빠졌습니다 → 필수 내용 빠짐)"""
    if "내용이 빠졌습니다" in text:
        return "필수 내용 빠짐"
    if "처리한 것처럼" in text:
        return "처리 완료처럼 말함"
    if "불가하다고" in text:
        return "거절로 단정"
    if "추가 확인" in text:
        return "확인 안내 누락"
    if "배송 완료 다음 날" in text:
        return "신청 기한 안내 오류"
    if "후속 연락" in text:
        return "후속 연락·처리 약속"
    if "초안 작성 지시" in text:
        return "작성 지시 노출"
    if "접수할 수 있다는" in text:
        return "접수 가능 안내 누락"
    if "재신청" in text:
        return "기간 만료 후 재신청 안내"
    if "가능하다고 말했습니다" in text:
        return "가능으로 단정"
    if "다른 주문번호" in text:
        return "다른 주문번호"
    if text.startswith("주문번호"):
        return "주문번호 없음"
    return "기타"


# 초안 검사 통과 여부와 별개로 고객에게 전달해야 할 결론과 이유를 확인한다.
# 실제 예측값 대신 scenarios.json에 기록된 정답 사유로 기준을 선택한다.
REFUSAL = r"어렵|(?<!환)불가|안됩|할수없"
ACCEPT = r"접수(?:가?가능|할수있|하실수있)"
REVIEW = r"확인(?:이?필요|해야|후|해주|하겠|부탁)"
REQUIRED = {
    "refund_request_allowed": ("환불", ACCEPT),
    "cancel_request_allowed": ("취소", ACCEPT),
    "custom_product": ("주문제작", "환불", REFUSAL),
    "hygiene_seal_opened": ("개봉", "환불", REFUSAL),
    "digital_redeemed": ("코드", "사용", "환불", REFUSAL),
    "refund_window_expired": ("환불", r"(?<!\d)7일", "지났|지나|만료|경과"),
    "already_shipped": ("발송|배송|출고", "취소", "반품"),
    "custom_production_started": ("제작", "시작", "취소", REFUSAL),
    "components_missing": ("구성품", "빠진|누락|분실", "환불", REFUSAL),
    "components_unknown": ("구성품", REVIEW),
    "used_condition_unknown": ("사용", "상태", REVIEW),
    "delivery_unknown": ("배송", "완료", REVIEW),
    "exchange_needs_stock": ("교환", "재고", REVIEW),
    "unsupported_request": ("상담원", REVIEW),
}


def final_problems(item: dict, final: str) -> list[str]:
    reason = item["reason"]
    if reason is None:
        # 미기재·미등록 주문에는 조회나 접수 없이 번호만 다시 요청한다.
        expected = "주문번호를 확인하지 못했습니다. ORD-0000 형식의 주문번호를 알려 주시면 다시 확인하겠습니다."
        return [] if final == expected else ["주문번호 재요청 문구 불일치"]
    status, message, words = REASONS[reason]
    expected = {"status": status, "reason": reason, "message": message, "must_mention": words}
    problems = check_draft(final, item["order_id"], expected)
    text = re.sub(r"\s+", "", final)
    if not all(re.search(pattern, text) for pattern in REQUIRED[reason]):
        problems.append(f"기대 안내 불충족 ({reason})")
    return problems


def run(model: str) -> dict:
    scenarios = json.loads(Path("scenarios.json").read_text(encoding="utf-8"))
    parse_chain, draft_chain = make_chains(model)
    graph = build_graph(parse_chain, draft_chain, checkpointer=InMemorySaver())
    rows = []
    for item in scenarios["items"]:
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        started = time.perf_counter()
        graph.invoke({"request": item["request"], "as_of": scenarios["as_of"], "trace": []}, config)
        state = graph.invoke(Command(resume={"action": "approve"}), config)
        history = state.get("history", [])
        problems = final_problems(item, state["final"])
        reason = (state.get("decision") or {}).get("reason")
        rows.append({
            "id": item["id"],
            "request": item["request"],
            "parsed": {"order_id": state.get("order_id"), "intent": state.get("intent")},
            "parse_ok": state.get("order_id") == item["order_id"]
            and (item["order_id"] is None or state.get("intent") == item["intent"]),
            "expected_reason": item["reason"],
            "actual_reason": reason,
            "reason_ok": reason == item["reason"],
            "final_ok": not problems,
            "final_problems": problems,
            "drafts_written": state.get("drafts_written", 0),
            "first_draft_ok": bool(history) and not history[0]["problems"],
            "used_template": state.get("used_template", False),
            "history": history,
            "final": state["final"],
            "seconds": round(time.perf_counter() - started, 2),
            "trace": state["trace"],
        })
    with_draft = [r for r in rows if r["drafts_written"]]
    kinds = Counter(problem_kind(p) for r in rows for h in r["history"] for p in h["problems"])
    return {
        "model": model,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "scenarios": len(rows),
            "parse_ok": sum(r["parse_ok"] for r in rows),
            "reason_ok": sum(r["reason_ok"] for r in rows),
            "final_ok": sum(r["final_ok"] for r in rows),
            "llm_drafts_needed": len(with_draft),
            "first_draft_ok": sum(r["first_draft_ok"] for r in with_draft),
            "ok_after_rewrite": sum(1 for r in with_draft if r["drafts_written"] == 2 and not r["history"][-1]["problems"]),
            "template_after_two_drafts": sum(1 for r in with_draft if r["used_template"]),
            "problem_kinds": dict(kinds.most_common()),
            "seconds_median": round(median(r["seconds"] for r in rows), 3),
        },
        "rows": rows,
    }


def readme_table(result: dict) -> str:
    s = result["summary"]
    n = s["llm_drafts_needed"]
    kinds = ", ".join(f"{k} {v}회" for k, v in s["problem_kinds"].items()) or "없음"

    def failures(field):
        return ", ".join(r["id"] for r in result["rows"] if not r[field]) or "없음"

    return "\n".join([
        README_START,
        f"`{result['model']}`, 요청 {s['scenarios']}개, {result['run_at'][:10]} 실행 ([원본](results/{result['model'].replace(':', '-')}.json))",
        "",
        "| 항목 | 결과 |",
        "|---|---:|",
        f"| 주문번호·요청 종류를 맞게 읽음 | {s['parse_ok']}/{s['scenarios']} |",
        f"| 규칙 판단이 정답과 같음 | {s['reason_ok']}/{s['scenarios']} |",
        f"| 최종 답변이 기대 안내와 일치 | {s['final_ok']}/{s['scenarios']} |",
        f"| 첫 초안이 검사 통과 | {s['first_draft_ok']}/{n} |",
        f"| 다시 써서 통과 | {s['ok_after_rewrite']}/{n} |",
        f"| 두 번 다 걸려서 정해 둔 문구 사용 | {s['template_after_two_drafts']}/{n} |",
        f"| 요청 하나 처리 시간 (중앙값) | {s['seconds_median']}초 |",
        "",
        f"규칙 판단 불일치 · {failures('reason_ok')}<br>",
        f"최종 답변 불일치 · {failures('final_ok')}",
        "",
        f"초안 검사에서 발견한 문제 · {kinds}",
        README_END,
    ])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()
    result = run(args.model)
    out = Path("results") / f"{args.model.replace(':', '-')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    if args.update_readme:
        readme = Path("README.md")
        text = readme.read_text(encoding="utf-8")
        pattern = re.compile(re.escape(README_START) + ".*?" + re.escape(README_END), re.S)
        readme.write_text(pattern.sub(lambda _: readme_table(result), text), encoding="utf-8")
        print("README 결과 표를 바꿨습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
