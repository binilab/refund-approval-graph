# 환불·취소 승인 흐름

고객이 환불이나 취소를 요청하면 LLM이 답변 초안을 쓰고, 상담원이 승인해야 나가도록 LangGraph로 만들었습니다.

먼저 만든 [SupportOps AI](https://github.com/binilab/SupportOps-ai)는 검색 한 번, 답변 한 번이면 끝나서 LangGraph를 쓰지 않았습니다. 이번에는 초안을 다시 쓰거나 사람 승인을 기다리는 단계가 필요해서 써 봤습니다. 주문과 환불 규칙은 SupportOps의 가상 쇼핑몰 데이터를 줄여서 가져왔고, 실제 환불은 하지 않습니다.

```mermaid
flowchart LR
    A[요청 읽기] --> B[주문 조회] --> C[규칙으로 판단] --> D[초안 쓰기] --> E{초안 검사}
    E -->|통과| F[상담원 승인]
    E -->|걸리면 한 번 더| D
```

환불이 되는지는 LLM이 아니라 코드가 판단합니다. 초안에 주문번호나 판단 이유가 빠졌거나, 하지도 않은 환불을 "완료"라고 쓰면 걸러서 다시 쓰게 합니다. 두 번 다 걸리면 정해 둔 문구를 씁니다. 승인을 기다리는 요청은 SQLite에 저장돼서 프로그램을 껐다 켜도 이어집니다.

## 돌려 본 결과

<!-- results:start -->
`qwen2.5:3b`, 요청 16개, 2026-12-14 실행 ([원본](results/qwen2.5-3b.json))

| 항목 | 결과 |
|---|---:|
| 주문번호·요청 종류를 맞게 읽음 | 15/16 |
| 규칙 판단이 정답과 같음 | 15/16 |
| 첫 초안이 검사 통과 | 13/14 |
| 다시 써서 통과 | 1/14 |
| 두 번 다 걸려서 정해 둔 문구 사용 | 0/14 |
| 요청 하나 처리 시간 (중앙값) | 1.79초 |

검사에 걸린 이유: 필수 내용 빠짐 1회
<!-- results:end -->

틀린 하나는 "ORD-1008 램프 주문 없던 걸로 해주세요"였습니다. 취소 요청인데 모델이 교환으로 읽었고, 초안도 이상했는데 검사까지 통과했습니다. 검사는 정해 둔 단어만 보기 때문에 요청을 잘못 읽은 건 못 잡습니다. 그래서 상담원 승인은 빼지 않았습니다.

요청 16개는 직접 만든 문장이라 실제 문의보다 단순합니다.

## 실행

[Ollama](https://ollama.com/download)가 필요합니다. 테스트는 가짜 모델을 써서 없어도 됩니다.

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:3b

python run.py ask "ORD-1006 바지 환불 신청합니다"   # 초안을 만들고 승인 대기
python run.py list                                # 승인 대기 목록
python run.py approve <요청 번호>                   # edit, reject도 있음

python -m pytest -q
```

그래프는 `approval_graph/graph.py`, 환불 규칙은 `approval_graph/rules.py`에 있습니다.
