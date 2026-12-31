import logging
from typing import Literal, cast
from langchain_google_genai import GoogleGenerativeAI, ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END
from app.core.config import get_settings
from app.rag.state import AgentState, Evidence_grade, Route_decision
from app.rag.vectorstore import get_retriever
from app.services.audit import write_audit
import time


logger = logging.getLogger(__name__)
settings = get_settings()
_llm = None
_websearch = None


def llm():
    global _llm

    if _llm is None:
        if not settings.GEMINI_API_KEY.get_secret_value():
            raise RuntimeError("Gemini API Key is missing")
        _llm = ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            temperature=0,
            api_key=settings.GEMINI_API_KEY.get_secret_value(),
        )
    return _llm


def web_searchtool():
    global _websearch

    if _websearch is None:
        if not settings.TAVILY_API:
            raise RuntimeError("tavily APi is missing")

        _websearch = TavilySearch(
            tavily_api_key=settings.TAVILY_API,
            max_results=5,
            topic="general",
            include_answer=True,
            include_raw_content=False,
        )
    return _websearch


def add_trace(state: AgentState, message: str):
    return [*state.get("trace", []), message]


def route_question(state: AgentState):
    router = llm().with_structured_output(Route_decision, method="json_mode")
    decision = router.invoke(f"""
    you route message for an enterprise IT support.
    use kb for questions about IT policies, VPN, password reset, MFA, laptop setup,
    software access, security, email, devices, troubleshooting, or technology support.
    use direct only for greetings,thanks or casual chat that needs no company knowledge.
    Question:{state["question"]}
    return valid json response like {{"route":"kb"}}
    """)
    decision = cast(Route_decision, decision)
    return {
        "source_used": decision.route,
        "trace": add_trace(state, f"Router->{decision.route.upper()}"),
    }


def route_after_router(state: AgentState) -> Literal["retrieve_kb", "direct_answer"]:
    return "retrieve_kb" if state["source_used"] == "kb" else "direct_answer"


def retrieve_kb(state: AgentState):
    docs = get_retriever().invoke(state["current_query"])
    return {
        "kb_docs": docs,
        "trace": add_trace(state, f"private kb retrieval->{len(docs)} chunks"),
    }


def grade_kb(state: AgentState):
    grader = llm().with_structured_output(Evidence_grade, method="json_mode")
    context = "\n\n".join(
        f"source:{d.metadata.get('source','unknown')}\n{d.page_content}"
        for d in state["kb_docs"]
    )
    grade = grader.invoke(f"""
    you grade evidence for a enterprise IT solution.
    Question:{state['question']}
    private company kn evidence:\n{context}
    Return Good only if the evidence is enough to answer confidently and specifically.
    otherwise return Weak.JSON:{{"grade":"good"}} or {{"grade":"weak"}}

    """)
    grade = cast(Evidence_grade, grade)
    return {
        "kb_grade": grade.grade,
        "trace": add_trace(state, f"kb evidence grade:{grade.grade.upper()}"),
    }


def after_kb(state: AgentState) -> Literal["generate_from_kb", "search_web"]:
    return "generate_from_kb" if state["kb_grade"] == "good" else "search_web"


def search_web(state: AgentState):
    result = web_searchtool().invoke({"query": state["question"]})
    lines, citation = [], []
    if isinstance(result, dict):
        if result.get("answer"):
            lines.append("search_answer:" + result["answer"])
        for item in result.get("results", []):
            title, url, content = (
                item.get("title", ""),
                item.get("url", ""),
                item.get("content", ""),
            )
            lines.append(f"title:{title}\nURL:{url}\ncontent:{content}")
            citation.append({"title":title,"url":url,"content":content})
    else:
        lines.append(str(result))

    return {
        "web_results": "\n\n".join(lines),
        "citations": citation,
        "source_used": "web",
        "trace": add_trace(state, "web fallback-tavily search"),
    }


def grade_web(state: AgentState):
    grader = llm().with_structured_output(Evidence_grade, method="json_mode")
    grade = grader.invoke(f"""
    question:{state["question"]}
    web_evidence:\n{state["web_results"]}
    Return Good if the evidence is Sufficient and directly relevant.Other wise Weak
    Return Vaild JSON like{{"grade":"good"}}


    """)
    grade = cast(Evidence_grade, grade)
    return {
        "web_grade": grade.grade,
        "trace": add_trace(state, f"web evidence grade->{grade.grade.upper()}"),
    }


def after_web(
    state: AgentState,
) -> Literal["generate_from_web", "rewrite_query", "insufficient"]:

    if state["web_grade"] == "good":
        return "generate_from_web"
    if state["retry_count"] < settings.max_retries:

        return "rewrite_query"
    return "insufficient"


def rewrite_query(state: AgentState):
    rewritten = llm().invoke(f"""
    question:{state["question"]}

    rewrite this Rewrite this IT support question for better private knowledge retrieval and vendor web search.
    Preserve intent, add useful technical keywords, do not answer, return only the query.

    """)
    if not isinstance(rewritten.content, str) or not rewritten.content.strip() :
        
        raise ValueError("LLm generated query in incorrenct format")
    rewritten = rewritten.content.strip()
    return {
        "current_query": rewritten,
        "retry_count": state["retry_count"] + 1,
        "trace": add_trace(state, f"query rewritten-{rewritten}"),
    }

def generate_from_kb(state:AgentState):
    """generate answer using llm and docs retrived """
    context="\n\n".join(f"[source:{doc.metadata.get('source','unknown')}]\n content:{doc.page_content}" for doc in state["kb_docs"])

    answer = llm().invoke(f"""
    You are an enterprise IT support copilot. Answer ONLY from the private company KB below.
    Be concise, actionable, and safe. If steps are present, present them clearly.
    Do not invent policy details. Mention that the answer is based on the company's private knowledge base.
    question:{state["question"]}\n\n
    Private kb:{context}
    """).content
    citation=[]
    seen=set()
    for doc in state["kb_docs"]:
        src=doc.metadata.get("source","private_kb")
        if src not in seen:
            seen.add(src)
            citation.append({"title":src.split("/")[-1],"url":"","type":"private_kb"})

    return {"answer":answer,"trace":add_trace(state,"answer generated by kb->{answer}"),"source_used":"private_kb","citations":citation}

def generate_from_web(state:AgentState):
    answer = llm().invoke(f"""

    You are an enterprise IT support copilot. The private company KB was insufficient.
    Answer ONLY from the web evidence below. Clearly say this is external web information and may need IT validation before changing company-managed systems.
    question:{state["question"]}\n\n
    web_evidence:{state["web_results"]}
    """).content
    return {"answer":answer,"source_used":"web_search","trace":add_trace(state,f"Answer generated from web{answer}")}

def direct_answer(state:AgentState):
    answer = llm().invoke(f"""
    Respond briefly and naturally to: question:{state['question']}
    """).content

    return{"answer":answer,"trace":add_trace(state,"direct response-no retreval"),"source_used":"direct"}

def insufficient(state:AgentState):
    return {
        "answer": "I couldn't find enough reliable evidence in the company knowledge base or external search to answer confidently. Please contact the IT help desk or provide more details.",
        "source_used": "insufficient_evidence",
        "trace": add_trace(state, "Stopped → insufficient reliable evidence"),
    }


def build_graph():
    graph=StateGraph(AgentState)
    for name,fn in {
        "route_question":route_question,
        "retrieve_kb":retrieve_kb,
        "grade_kb":grade_kb,
        "search_web":search_web,
        "grade_web":grade_web,
        "rewrite_query":rewrite_query,
        "generate_from_kb":generate_from_kb,
        "generate_from_web":generate_from_web,
        "direct_answer":direct_answer,
        "insufficient":insufficient,


    }.items():
        graph.add_node(name,fn)

    graph.add_edge(START, "route_question")
    graph.add_conditional_edges(
        "route_question",
        route_after_router,
        {"retrieve_kb": "retrieve_kb", "direct_answer": "direct_answer"}
    )
    graph.add_edge("retrieve_kb","grade_kb")
    graph.add_conditional_edges(
        "grade_kb",
        after_kb,
        {"generate_from_kb": "generate_from_kb", "search_web": "search_web"}
    )
    graph.add_edge("generate_from_kb",END)
    graph.add_edge("search_web", "grade_web")
    graph.add_conditional_edges(
        "grade_web",
        after_web,
        {
            "generate_from_web": "generate_from_web",
            "rewrite_query": "rewrite_query",
            "insufficient": "insufficient",
        },
    )
    graph.add_edge( "generate_from_web",END)
    graph.add_edge("rewrite_query", "retrieve_kb")
    graph.add_edge("insufficient",END)
    graph.add_edge("direct_answer",END)
    return graph.compile()

agent_graph=build_graph()

def ask(question:str):
    # Step 1: Prepare the initial state
    initial: AgentState = {
        "question": question,
        "current_query": question,
        "kb_docs": [],
        "web_results": "",
        "kb_grade": "",
        "web_grade": "",
        "answer": "",
        "source_used": "",
        "retry_count": 0,
        "trace": [],
        "citations": [],
    }

    # start measuring execution time

    start_time=time.perf_counter()
    # execute the langraph workflow
    result = agent_graph.invoke(initial)

    #calculate total execution time in ms
    latency_ms=(time.perf_counter()-start_time)*1000
    #store the final execution result in bigquery

    try:
        write_audit(question=question,
                    source_used=result["source_used"],
                    trace=result["trace"],
                    latency_ms=latency_ms)
    except Exception:
        logger.exception("failed to write audit record to bigquery")

    return result