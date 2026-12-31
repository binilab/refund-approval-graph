"""터미널에서 써 보는 상담원 화면 대신 CLI. 승인 대기 상태는 checkpoints.sqlite에 저장된다.

python run.py ask "ORD-1006 바지 환불 신청합니다"   요청을 넣으면 초안을 만들고 승인 대기
python run.py list                                승인 대기 중인 요청 보기
python run.py approve <번호>                       초안 그대로 확정
python run.py edit <번호> "고친 문구"               고쳐서 확정
python run.py reject <번호>                        반려
python run.py graph                               그래프 구조(Mermaid) 출력
"""

from __future__ import annotations

import argparse
import uuid

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from approval_graph.graph import build_graph

DB = "checkpoints.sqlite"
AS_OF = "2026-10-05"  # 주문 데이터에 맞춘 기준일


class _Unused:
    """graph 명령처럼 모델이 필요 없을 때 넣는 자리."""

    def invoke(self, _):
        raise RuntimeError("모델 없이 실행 중입니다")


def show(state: dict) -> None:
    for line in state.get("trace", []):
        print("  ·", line)
    for number, item in enumerate(state.get("history", []), start=1):
        if item["problems"]:
            print(f"\n{number}번째 초안이 걸린 이유:", " ".join(item["problems"]))
    pending = state.get("__interrupt__")
    if pending:
        value = pending[0].value
        print("\n[승인 대기] 원문:", value.get("request"))
        print("요청 종류:", value.get("intent"))
        print("판단:", value["decision"] or "주문을 찾지 못함")
        print("초안:", value["draft"])
        if value["used_template"]:
            print("(모델 초안 대신 정해 둔 문구를 썼습니다)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["ask", "list", "approve", "edit", "reject", "graph"])
    parser.add_argument("args", nargs="*")
    parser.add_argument("--model", default="qwen2.5:3b")
    args = parser.parse_args()

    with SqliteSaver.from_conn_string(DB) as saver:
        if args.command in ("ask",):
            from approval_graph.llm import make_chains

            graph = build_graph(*make_chains(args.model), checkpointer=saver)
        else:
            graph = build_graph(_Unused(), _Unused(), checkpointer=saver)

        if args.command == "graph":
            print(graph.get_graph().draw_mermaid())
        elif args.command == "ask":
            thread = uuid.uuid4().hex[:6]
            config = {"configurable": {"thread_id": thread}}
            state = graph.invoke({"request": " ".join(args.args), "as_of": AS_OF, "trace": []}, config)
            print(f"요청 번호: {thread}")
            show(state)
        elif args.command == "list":
            seen = set()
            # saver.list()는 다 읽을 때까지 DB를 잠근다. 도중에 get_state()를 부르면 서로 기다리다 멈춘다.
            for checkpoint in list(saver.list(None)):
                thread = checkpoint.config["configurable"]["thread_id"]
                if thread in seen:
                    continue
                seen.add(thread)
                snapshot = graph.get_state({"configurable": {"thread_id": thread}})
                if "human_review" in snapshot.next:
                    print(thread, "|", snapshot.values["request"], "|", snapshot.values["draft"][:60])
        else:
            thread = args.args[0]
            resume = {"action": args.command}
            if args.command == "edit":
                resume["text"] = " ".join(args.args[1:])
            state = graph.invoke(Command(resume=resume), {"configurable": {"thread_id": thread}})
            print("결과:", state["outcome"])
            print("확정한 문구:", state["final"] or "(없음)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
