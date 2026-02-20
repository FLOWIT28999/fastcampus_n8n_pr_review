"""
LangGraph 기반 대화형 챗봇 (ReAct Agent)

기능:
- Tool Calling: 계산기, 날짜/시간 조회, 단위 변환
- MemorySaver: thread_id 기반 대화 세션 영속성
- 조건부 라우팅: tool 필요 시 tool_node → chatbot 순환
- 스트리밍 출력: 실시간 토큰 출력
"""

import os
import math
import datetime
from typing import Annotated

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from typing_extensions import TypedDict


# ── 도구 정의 ──────────────────────────────────────────────────

@tool
def calculator(expression: str) -> str:
    """수학 계산을 수행합니다. 예: '2 + 3 * 4', 'sqrt(16)', 'sin(3.14)'

    Args:
        expression: 계산할 수식 문자열
    """
    try:
        # 안전한 수식만 허용
        allowed_names = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
        allowed_names.update({"abs": abs, "round": round, "pow": pow})
        result = eval(expression, {"__builtins__": {}}, allowed_names)  # noqa: S307
        return f"계산 결과: {expression} = {result}"
    except Exception as e:
        return f"계산 오류: {e}"


@tool
def get_current_datetime(timezone: str = "Asia/Seoul") -> str:
    """현재 날짜와 시간을 반환합니다.

    Args:
        timezone: 타임존 (기본값: Asia/Seoul). 예: 'UTC', 'US/Eastern'
    """
    now = datetime.datetime.now()
    return (
        f"현재 날짜/시간 ({timezone}): "
        f"{now.strftime('%Y년 %m월 %d일 %H시 %M분 %S초')} "
        f"({now.strftime('%A')})"
    )


@tool
def unit_converter(value: float, from_unit: str, to_unit: str) -> str:
    """단위를 변환합니다.

    지원 변환:
    - 길이: km↔mile, m↔ft, cm↔inch
    - 온도: celsius↔fahrenheit, celsius↔kelvin
    - 무게: kg↔lb, g↔oz

    Args:
        value: 변환할 값
        from_unit: 원래 단위
        to_unit: 변환할 단위
    """
    conversions = {
        ("km", "mile"): lambda v: v * 0.621371,
        ("mile", "km"): lambda v: v * 1.60934,
        ("m", "ft"): lambda v: v * 3.28084,
        ("ft", "m"): lambda v: v * 0.3048,
        ("cm", "inch"): lambda v: v * 0.393701,
        ("inch", "cm"): lambda v: v * 2.54,
        ("kg", "lb"): lambda v: v * 2.20462,
        ("lb", "kg"): lambda v: v * 0.453592,
        ("g", "oz"): lambda v: v * 0.035274,
        ("oz", "g"): lambda v: v * 28.3495,
        ("celsius", "fahrenheit"): lambda v: v * 9 / 5 + 32,
        ("fahrenheit", "celsius"): lambda v: (v - 32) * 5 / 9,
        ("celsius", "kelvin"): lambda v: v + 273.15,
        ("kelvin", "celsius"): lambda v: v - 273.15,
    }

    key = (from_unit.lower(), to_unit.lower())
    if key in conversions:
        result = conversions[key](value)
        return f"{value} {from_unit} = {result:.4f} {to_unit}"
    return f"지원하지 않는 단위 변환입니다: {from_unit} → {to_unit}"


TOOLS = [calculator, get_current_datetime, unit_converter]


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
    max_tokens=2048,
)
llm_with_tools = llm.bind_tools(TOOLS)

SYSTEM_PROMPT = SystemMessage(content="""당신은 친절하고 유능한 AI 어시스턴트입니다.

사용 가능한 도구:
- calculator: 수학 계산 (사칙연산, 삼각함수, 제곱근 등)
- get_current_datetime: 현재 날짜/시간 조회
- unit_converter: 단위 변환 (길이, 온도, 무게)

규칙:
- 계산이 필요하면 반드시 calculator 도구를 사용하세요
- 날짜/시간 질문에는 get_current_datetime을 사용하세요
- 단위 변환은 unit_converter를 사용하세요
- 도구 결과를 바탕으로 자연스러운 한국어로 답변하세요
- '종료' 또는 'quit' 입력 시 대화가 종료됩니다""")


# ── 노드 정의 ──────────────────────────────────────────────────

def chatbot_node(state: State) -> State:
    """LLM(도구 포함)을 호출하는 노드"""
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


# ── 그래프 구성 ──────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """ReAct 패턴 그래프: chatbot ↔ tools 순환"""
    memory = MemorySaver()
    graph_builder = StateGraph(State)

    # 노드 등록
    graph_builder.add_node("chatbot", chatbot_node)
    graph_builder.add_node("tools", ToolNode(tools=TOOLS))

    # 엣지 연결
    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_conditional_edges(
        "chatbot",
        tools_condition,  # tool_call 있으면 → tools, 없으면 → END
    )
    graph_builder.add_edge("tools", "chatbot")  # tool 결과 → 다시 chatbot

    return graph_builder.compile(checkpointer=memory)


# ── 스트리밍 출력 ──────────────────────────────────────────────────

def stream_response(graph, messages: list, config: dict) -> str:
    """그래프를 스트리밍 모드로 실행하고 최종 AI 응답을 반환"""
    final_content = ""
    tool_used = False

    for event in graph.stream({"messages": messages}, config, stream_mode="values"):
        last_msg = event["messages"][-1]

        # 도구 호출 알림
        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls and not tool_used:
            for tc in last_msg.tool_calls:
                print(f"\n  [도구 사용: {tc['name']}]", flush=True)
            tool_used = True

        # 최종 AI 텍스트 응답 캡처
        if hasattr(last_msg, "content") and isinstance(last_msg.content, str):
            final_content = last_msg.content

    return final_content


# ── 메인 루프 ──────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  LangGraph ReAct 챗봇에 오신 것을 환영합니다!")
    print("  사용 가능 도구: 계산기 | 날짜/시간 | 단위변환")
    print("  '종료' 또는 'quit' 입력 시 대화 종료")
    print("=" * 55)

    graph = build_graph()
    thread_id = "session-001"
    config = {"configurable": {"thread_id": thread_id}}

    while True:
        user_input = input("\n사용자: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ("종료", "quit", "exit"):
            print("\n챗봇: 대화를 종료합니다. 좋은 하루 되세요!")
            break

        print("\n챗봇: ", end="", flush=True)
        response = stream_response(
            graph,
            [HumanMessage(content=user_input)],
            config,
        )
        print(response)


if __name__ == "__main__":
    main()
