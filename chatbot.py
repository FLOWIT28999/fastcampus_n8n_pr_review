"""
LangGraph 기반 대화형 챗봇
- 대화 기록(메모리) 유지
- 시스템 프롬프트로 AI 역할 정의
- Claude claude-sonnet-4-6 모델 사용
"""

import os
from typing import Annotated
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


# ── 상태 정의 ──────────────────────────────────────────────────
class State(TypedDict):
    messages: Annotated[list, add_messages]


# ── LLM 설정 ──────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    raise ValueError("ANTHROPIC_API_KEY 환경 변수를 설정해주세요.")

llm = ChatAnthropic(
    model="claude-sonnet-4-6",
    api_key=ANTHROPIC_API_KEY,
    max_tokens=1024,
)

SYSTEM_PROMPT = SystemMessage(content="""당신은 친절하고 유능한 AI 어시스턴트입니다.
사용자의 질문에 명확하고 도움이 되는 답변을 제공합니다.
한국어로 대화하며, 필요시 코드나 예시도 제공합니다.
'종료' 또는 'quit'를 입력하면 대화가 종료됩니다.""")


# ── 챗봇 노드 ──────────────────────────────────────────────────
def chatbot_node(state: State) -> State:
    """LLM을 호출하여 응답을 생성하는 노드"""
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# ── 그래프 구성 ──────────────────────────────────────────────────
def build_graph() -> StateGraph:
    graph_builder = StateGraph(State)
    graph_builder.add_node("chatbot", chatbot_node)
    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_edge("chatbot", END)
    return graph_builder.compile()


# ── 메인 루프 ──────────────────────────────────────────────────
def main():
    print("=" * 50)
    print("  LangGraph 챗봇에 오신 것을 환영합니다!")
    print("  '종료' 또는 'quit' 입력 시 대화 종료")
    print("=" * 50)

    graph = build_graph()
    conversation_history = []

    while True:
        user_input = input("\n사용자: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ("종료", "quit", "exit"):
            print("\n챗봇: 대화를 종료합니다. 좋은 하루 되세요!")
            break

        # 사용자 메시지를 히스토리에 추가
        conversation_history.append(HumanMessage(content=user_input))

        # 그래프 실행
        result = graph.invoke({"messages": conversation_history})

        # AI 응답 추출 및 출력
        ai_message = result["messages"][-1]
        print(f"\n챗봇: {ai_message.content}")

        # 히스토리에 AI 응답 추가 (다음 턴에서 맥락 유지)
        conversation_history.append(ai_message)


if __name__ == "__main__":
    main()
