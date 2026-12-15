"""v3.0: Stateful Agentic Workflow using LangGraph with conditional relevance-evaluation loop."""

import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from llm_models import get_llm
from prompts import (
    ASSISTANT_SELECTION_PROMPT_TEMPLATE,
    RELEVANCE_EVALUATION_PROMPT_TEMPLATE,
    RESEARCH_REPORT_PROMPT_TEMPLATE,
    SUMMARY_PROMPT_TEMPLATE,
    WEB_SEARCH_PROMPT_TEMPLATE,
)
from utilities import to_obj
from web_scraping import web_scrape
from web_searching import web_search

NUM_SEARCH_QUERIES = 2
NUM_SEARCH_RESULTS_PER_QUERY = 3
RESULT_TEXT_MAX_CHARACTERS = 10000
RELEVANCE_THRESHOLD = 0.5
MAX_ITERATIONS = 3


class AssistantInfo(TypedDict):
    assistant_type: str
    assistant_instructions: str
    user_question: str


class SearchQuery(TypedDict):
    search_query: str
    user_question: str


class SearchResult(TypedDict):
    result_url: str
    search_query: str
    user_question: str


class SearchSummary(TypedDict):
    summary: str
    result_url: str
    user_question: str


class ResearchState(TypedDict):
    user_question: str
    assistant_info: Optional[AssistantInfo]
    search_queries: Optional[List[SearchQuery]]
    search_results: Optional[List[SearchResult]]
    search_summaries: Optional[List[SearchSummary]]
    research_summary: Optional[str]
    final_report: Optional[str]
    relevance_evaluation: Optional[Dict[str, Any]]
    should_regenerate_queries: Optional[bool]
    iteration_count: Optional[int]


def select_assistant(state: ResearchState) -> Dict[str, Any]:
    """Node 1: Select the specialized research assistant persona."""
    user_question = state["user_question"]
    prompt = ASSISTANT_SELECTION_PROMPT_TEMPLATE.format(user_question=user_question)
    response = get_llm().invoke(prompt)
    assistant_info = to_obj(response.content)
    if not assistant_info:
        assistant_info = {
            "assistant_type": "General research assistant",
            "assistant_instructions": (
                "You are an experienced research assistant. Write clear, "
                "factual, and well-structured reports."
            ),
            "user_question": user_question,
        }
    print(f"[Node: select_assistant] {assistant_info.get('assistant_type')}")
    return {"assistant_info": assistant_info}


def generate_search_queries(state: ResearchState) -> Dict[str, Any]:
    """Node 2: Rewrite the user question into targeted web search queries."""
    assistant_info = state["assistant_info"]
    user_question = state["user_question"]
    iteration = state.get("iteration_count", 0) or 0

    instructions = assistant_info["assistant_instructions"]
    if iteration > 0:
        instructions += (
            f" Previous search queries yielded low relevance (attempt {iteration + 1}). "
            "Generate distinct, more specific search queries."
        )

    prompt = WEB_SEARCH_PROMPT_TEMPLATE.format(
        assistant_instructions=instructions,
        user_question=user_question,
        num_search_queries=NUM_SEARCH_QUERIES,
    )
    response = get_llm().invoke(prompt)
    search_queries = to_obj(response.content)
    if not isinstance(search_queries, list):
        search_queries = [{"search_query": user_question, "user_question": user_question}]

    print(
        f"[Node: generate_search_queries] Attempt {iteration + 1}: "
        f"{[q.get('search_query') for q in search_queries]}"
    )
    return {"search_queries": search_queries}


def perform_web_searches(state: ResearchState) -> Dict[str, Any]:
    """Node 3: Execute DuckDuckGo searches for each generated query."""
    search_queries = state.get("search_queries") or []
    search_results: List[SearchResult] = []
    for q in search_queries:
        urls = web_search(
            web_query=q["search_query"],
            num_results=NUM_SEARCH_RESULTS_PER_QUERY,
        )
        for url in urls:
            search_results.append(
                {
                    "result_url": url,
                    "search_query": q["search_query"],
                    "user_question": q["user_question"],
                }
            )
    print(f"[Node: perform_web_searches] Collected {len(search_results)} URLs")
    return {"search_results": search_results}


def _scrape_and_summarize_one(item: SearchResult) -> SearchSummary:
    text = web_scrape(item["result_url"])[:RESULT_TEXT_MAX_CHARACTERS]
    prompt = SUMMARY_PROMPT_TEMPLATE.format(
        search_result_text=text,
        search_query=item["search_query"],
    )
    summary_text = get_llm().invoke(prompt).content
    return {
        "summary": f"Source URL: {item['result_url']}\nSummary: {summary_text}",
        "result_url": item["result_url"],
        "user_question": item["user_question"],
    }


def summarize_search_results(state: ResearchState) -> Dict[str, Any]:
    """Node 4: Scrape and summarize each URL in parallel."""
    search_results = state.get("search_results") or []
    with ThreadPoolExecutor(max_workers=3) as pool:
        search_summaries = list(pool.map(_scrape_and_summarize_one, search_results))
    research_summary = "\n\n".join(s["summary"] for s in search_summaries)
    print(f"[Node: summarize_search_results] Summarized {len(search_summaries)} pages")
    return {
        "search_summaries": search_summaries,
        "research_summary": research_summary,
    }


def evaluate_search_relevance(state: ResearchState) -> Dict[str, Any]:
    """Node 5: Evaluate whether >= 50% of summaries are relevant to the question."""
    iteration_count = (state.get("iteration_count") or 0) + 1
    summaries_text = state.get("research_summary") or ""
    if not summaries_text.strip():
        return {
            "relevance_evaluation": {"relevance_ratio": 0.0, "reasoning": "No summaries."},
            "should_regenerate_queries": True,
            "iteration_count": iteration_count,
        }

    prompt = RELEVANCE_EVALUATION_PROMPT_TEMPLATE.format(
        user_question=state["user_question"],
        summaries_text=summaries_text[:15000],
    )
    eval_dict = to_obj(get_llm().invoke(prompt).content)
    ratio = float(eval_dict.get("relevance_ratio", 1.0)) if eval_dict else 1.0
    should_regen = ratio < RELEVANCE_THRESHOLD

    print(
        f"[Node: evaluate_search_relevance] ratio={ratio:.2f}, "
        f"regenerate={should_regen}, iteration={iteration_count}/{MAX_ITERATIONS}"
    )
    return {
        "relevance_evaluation": eval_dict,
        "should_regenerate_queries": should_regen,
        "iteration_count": iteration_count,
    }


def write_research_report(state: ResearchState) -> Dict[str, Any]:
    """Node 6: Synthesize the final APA-formatted Markdown research report."""
    prompt = RESEARCH_REPORT_PROMPT_TEMPLATE.format(
        research_summary=state.get("research_summary") or "",
        user_question=state["user_question"],
    )
    report = get_llm().invoke(prompt).content
    print("[Node: write_research_report] Report complete")
    return {"final_report": report}


def route_based_on_relevance(state: ResearchState) -> str:
    """Conditional edge: retry query generation if relevance < 50% (up to MAX_ITERATIONS)."""
    if (state.get("iteration_count") or 0) >= MAX_ITERATIONS:
        return "write_research_report"
    if state.get("should_regenerate_queries", False):
        return "generate_search_queries"
    return "write_research_report"


def build_research_graph():
    """Compile and return the LangGraph StateGraph application."""
    graph = StateGraph(ResearchState)
    graph.add_node("select_assistant", select_assistant)
    graph.add_node("generate_search_queries", generate_search_queries)
    graph.add_node("perform_web_searches", perform_web_searches)
    graph.add_node("summarize_search_results", summarize_search_results)
    graph.add_node("evaluate_search_relevance", evaluate_search_relevance)
    graph.add_node("write_research_report", write_research_report)

    graph.set_entry_point("select_assistant")
    graph.add_edge("select_assistant", "generate_search_queries")
    graph.add_edge("generate_search_queries", "perform_web_searches")
    graph.add_edge("perform_web_searches", "summarize_search_results")
    graph.add_edge("summarize_search_results", "evaluate_search_relevance")
    graph.add_conditional_edges(
        "evaluate_search_relevance",
        route_based_on_relevance,
        {
            "generate_search_queries": "generate_search_queries",
            "write_research_report": "write_research_report",
        },
    )
    graph.add_edge("write_research_report", END)
    return graph.compile()


def run_langgraph_research(question: str) -> str:
    """Execute the stateful LangGraph agentic workflow for a user question."""
    app = build_research_graph()
    initial_state: ResearchState = {
        "user_question": question,
        "assistant_info": None,
        "search_queries": None,
        "search_results": None,
        "search_summaries": None,
        "research_summary": None,
        "final_report": None,
        "relevance_evaluation": None,
        "should_regenerate_queries": None,
        "iteration_count": 0,
    }
    result = app.invoke(initial_state)
    return result["final_report"] or ""


if __name__ == "__main__":
    user_q = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "What can you tell me about Astorga's Roman spas?"
    )
    print(run_langgraph_research(user_q))
