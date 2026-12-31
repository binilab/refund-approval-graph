"""run.py 명령을 차례로 실행해 본다. 모델 자리에는 정해 둔 답을 넣는다."""

import run
from langchain_core.runnables import RunnableLambda

BAD = "주문하신 바지는 환불이 어렵습니다."
GOOD = "주문 ORD-1006은 배송 완료 다음 날부터 7일이 지나 단순 변심 환불이 어렵습니다."


def command(monkeypatch, capsys, *args):
    monkeypatch.setattr("sys.argv", ["run.py", *args])
    run.main()
    return capsys.readouterr().out


def test_ask_list_edit(monkeypatch, capsys, tmp_path):
    drafts = iter([BAD, GOOD])
    chains = (
        RunnableLambda(lambda _: {"order_id": "ORD-1006", "intent": "refund"}),
        RunnableLambda(lambda _: next(drafts)),
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("approval_graph.llm.make_chains", lambda model: chains)

    asked = command(monkeypatch, capsys, "ask", "ORD-1006 바지 환불 신청합니다")
    thread = asked.splitlines()[0].removeprefix("요청 번호: ")
    assert "1번째 초안이 걸린 이유: 주문번호 ORD-1006가 없습니다." in asked

    assert thread in command(monkeypatch, capsys, "list")
    assert "확정한 문구: 고친 문구" in command(monkeypatch, capsys, "edit", thread, "고친 문구")
    assert thread not in command(monkeypatch, capsys, "list")
