"""scenarios.json의 요청 16개를 로컬 모델로 돌려서 흐름이 맞게 가는지 센다. (Ollama 필요)

상담원 승인 단계는 자동으로 '승인'을 넣는다. 세는 것
- 요청 읽기: 주문번호와 요청 종류를 맞게 뽑았는지
- 판단: 규칙 판단 결과가 정답과 같은지 (요청 읽기가 맞으면 규칙이라 항상 같아야 함)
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

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from approval_graph.graph import build_graph
from approval_graph.llm import make_chains

README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"


def problem_kind(text: str) -> str:
    """검사 메시지를 종류별로 묶는다. ('7일' 내용이 빠졌습니다 → 필수 내용 빠짐)"""
    if "내용이 빠졌습니다" in text:
        return "필수 내용 빠짐"
    if "처리한 것처럼" in text:
        return "처리 완료처럼 말함"
    if "가능하다고 말했습니다" in text:
        return "불가인데 가능하다고 함"
    if "다른 주문번호" in text:
        return "다른 주문번호"
    if text.startswith("주문번호"):
        return "주문번호 없음"
    return "기타"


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
        rows.append({
            "id": item["id"],
            "request": item["request"],
            "parsed": {"order_id": state.get("order_id"), "intent": state.get("intent")},
            "parse_ok": state.get("order_id") == item["order_id"]
            and (item["order_id"] is None or state.get("intent") == item["intent"]),
            "reason_ok": (state.get("decision") or {}).get("reason") == item["reason"],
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
            "llm_drafts_needed": len(with_draft),
            "first_draft_ok": sum(r["first_draft_ok"] for r in with_draft),
            "ok_after_rewrite": sum(1 for r in with_draft if r["drafts_written"] == 2 and not r["history"][-1]["problems"]),
            "template_after_two_drafts": sum(1 for r in with_draft if r["used_template"]),
            "problem_kinds": dict(kinds.most_common()),
            "seconds_median": sorted(r["seconds"] for r in rows)[len(rows) // 2],
        },
        "rows": rows,
    }


def readme_table(result: dict) -> str:
    s = result["summary"]
    n = s["llm_drafts_needed"]
    kinds = ", ".join(f"{k} {v}회" for k, v in s["problem_kinds"].items()) or "없음"
    return "\n".join([
        README_START,
        f"`{result['model']}`, 요청 {s['scenarios']}개, {result['run_at'][:10]} 실행 ([원본](results/{result['model'].replace(':', '-')}.json))",
        "",
        "| 항목 | 결과 |",
        "|---|---:|",
        f"| 주문번호·요청 종류를 맞게 읽음 | {s['parse_ok']}/{s['scenarios']} |",
        f"| 규칙 판단이 정답과 같음 | {s['reason_ok']}/{s['scenarios']} |",
        f"| 첫 초안이 검사 통과 | {s['first_draft_ok']}/{n} |",
        f"| 다시 써서 통과 | {s['ok_after_rewrite']}/{n} |",
        f"| 두 번 다 걸려서 정해 둔 문구 사용 | {s['template_after_two_drafts']}/{n} |",
        f"| 요청 하나 처리 시간 (중앙값) | {s['seconds_median']}초 |",
        "",
        f"검사에 걸린 이유: {kinds}",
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
