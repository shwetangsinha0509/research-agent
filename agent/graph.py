import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
import sqlite3
from typing import Annotated
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver
from typing_extensions import TypedDict
from agent.tools import TOOLS
from dotenv import load_dotenv

load_dotenv()


# ─── State ────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    """
    The state that flows through every node in the graph.
    messages is the full conversation history — every turn appends to it.
    add_messages is a LangGraph reducer that merges new messages into the list
    instead of replacing it, which is how memory works across turns.
    """
    messages: Annotated[list, add_messages]


# ─── LLM ──────────────────────────────────────────────────────────────────────

_llm = None

def get_llm():
    global _llm
    if _llm is None:
        base_llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.2
        )
        _llm = base_llm.bind_tools(TOOLS)
    return _llm


# ─── System prompt ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful research assistant with access to two tools:

1. web_search(query) — search the web for current or recent information
2. search_document(query) — search the uploaded PDF document

CRITICAL TOOL CALLING RULES:
- When calling search_document, query must ALWAYS be meaningful keywords or a question
  CORRECT: search_document(query="work experience and technical skills")
  CORRECT: search_document(query="what projects has the candidate worked on")
  WRONG: search_document(query="Shwetang Sinha AI ML Resume.pdf")
  WRONG: search_document(query="the document") 
  WRONG: search_document(query="tell me about")

- Use search_document when user asks about the uploaded document
- Use web_search when user needs current or recent information
- Answer directly from your own knowledge for general questions
- You may call both tools sequentially if the question needs both sources

RESPONSE FORMAT:
- When answering from document, mention page numbers if available
- When answering from web search, mention the sources
- Be concise and direct
"""


# ─── Nodes ────────────────────────────────────────────────────────────────────

def agent_node(state: AgentState) -> AgentState:
    """
    The thinking node. Reads the full conversation history,
    decides what to do next — call a tool or answer directly.
    Returns either a tool call request or a final answer.
    """
    messages = state["messages"]

    # Prepend system prompt if this is the first turn
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = get_llm().invoke(messages)
    return {"messages": [response]}


# ─── Graph ────────────────────────────────────────────────────────────────────

def build_graph():
    """
    Constructs the LangGraph state machine.

    Nodes:
      agent  → LLM thinks and decides
      tools  → executes whichever tool the LLM picked

    Edges:
      START → agent
      agent → tools     (if LLM made a tool call)
      agent → END       (if LLM answered directly)
      tools → agent     (always loops back after tool runs)
    """

    builder = StateGraph(AgentState)

    # Add nodes
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(TOOLS))

    # Add edges
    builder.add_edge(START, "agent")

    builder.add_conditional_edges("agent", tools_condition)

    builder.add_edge("tools", "agent")

    conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
    memory = SqliteSaver(conn)
    return builder.compile(checkpointer=memory)


graph = build_graph()