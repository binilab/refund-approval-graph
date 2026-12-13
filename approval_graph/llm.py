"""Ollama 로컬 모델로 '요청 읽기'와 '답변 초안 쓰기' 체인을 만든다 (LangChain).

API 키 없이 돌리려고 로컬 모델을 썼다. 테스트에서는 같은 자리에 가짜 모델을 넣는다.
"""

from __future__ import annotations

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

PARSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "쇼핑몰 상담원이 받은 고객 요청에서 주문번호와 요청 종류를 뽑는다.\n"
     "JSON으로만 답한다: {{\"order_id\": \"ORD-0000 형식, 없으면 null\", \"intent\": \"refund|cancel|exchange|other\"}}\n"
     "- refund: 환불, 반품 후 돈을 돌려받고 싶음\n- cancel: 아직 받기 전 주문 취소\n"
     "- exchange: 다른 옵션이나 같은 상품으로 교환\n- other: 그 밖의 문의\n"
     "주문번호는 요청에 적힌 그대로 옮기고, 없으면 지어내지 않는다."),
    ("human", "{request}"),
])

DRAFT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "너는 MoaShop 고객센터 상담원의 답변 초안을 쓴다. 상담원이 검토한 뒤 고객에게 보낸다.\n"
     "규칙\n"
     "- 판단 결과를 바꾸지 말고 그대로 전한다. 판단은 이미 규칙으로 끝났다.\n"
     "- 실제 환불·취소를 처리했다고 말하지 않는다. 요청 접수나 안내까지만 한다.\n"
     "- 주문번호를 꼭 적는다. 다른 주문번호는 쓰지 않는다.\n"
     "- 존댓말, 3문장 이내, 400자 이내.\n"
     "- 답변 문장만 쓴다."),
    ("human",
     "고객 요청: {request}\n주문번호: {order_id}\n상품: {product}\n판단 결과: {decision}\n"
     "꼭 들어가야 할 말: {must_mention}\n이전 초안에서 고칠 점: {feedback}"),
])


def supports_thinking(model: str) -> bool:
    """생각 과정을 먼저 출력하는 모델인지 Ollama에 물어본다."""
    import ollama

    try:
        return "thinking" in (ollama.show(model).capabilities or [])
    except Exception:
        return False


def make_chains(model: str = "qwen2.5:3b"):
    from langchain_ollama import ChatOllama

    # 생각 과정을 먼저 내는 모델(gemma4 등)은 출력 한도 안에서 답이 비는 일이 있어서 끈다.
    # 그런 기능이 없는 모델에 끄라고 보내면 오류가 날 수 있어서, 지원할 때만 넣는다.
    extra = {"reasoning": False} if supports_thinking(model) else {}
    parse_llm = ChatOllama(model=model, temperature=0, seed=0, format="json", **extra)
    draft_llm = ChatOllama(model=model, temperature=0, seed=0, **extra)
    return PARSE_PROMPT | parse_llm | JsonOutputParser(), DRAFT_PROMPT | draft_llm | StrOutputParser()
