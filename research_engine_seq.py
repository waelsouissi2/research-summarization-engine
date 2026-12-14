"""v1: Sequential Research Summarization Engine."""

import sys
from web_searching import web_search
from web_scraping import web_scrape
from llm_models import get_llm
from utilities import to_obj
from prompts import (
    ASSISTANT_SELECTION_PROMPT_TEMPLATE,
    WEB_SEARCH_PROMPT_TEMPLATE,
    SUMMARY_PROMPT_TEMPLATE,
    RESEARCH_REPORT_PROMPT_TEMPLATE,
)

NUM_SEARCH_QUERIES = 2
NUM_SEARCH_RESULTS_PER_QUERY = 3
RESULT_TEXT_MAX_CHARACTERS = 10000


def run_sequential_research(question: str) -> str:
    """Run the full research pipeline sequentially (v1)."""
    llm = get_llm()

    # Step 1: Select specialized assistant persona & instructions
    assistant_selection_prompt = ASSISTANT_SELECTION_PROMPT_TEMPLATE.format(
        user_question=question
    )
    assistant_instructions = llm.invoke(assistant_selection_prompt)
    assistant_instructions_dict = to_obj(assistant_instructions.content)
    print(f"[1/5] Selected assistant: {assistant_instructions_dict.get('assistant_type')}")

    # Step 2: Query rewriting — generate multiple targeted search queries
    web_search_prompt = WEB_SEARCH_PROMPT_TEMPLATE.format(
        assistant_instructions=assistant_instructions_dict["assistant_instructions"],
        num_search_queries=NUM_SEARCH_QUERIES,
        user_question=assistant_instructions_dict["user_question"],
    )
    web_search_queries = llm.invoke(web_search_prompt)
    web_search_queries_list = to_obj(web_search_queries.content.replace("\n", ""))
    print(f"[2/5] Generated {len(web_search_queries_list)} search queries")

    # Step 3: Execute web searches & flatten query+URL pairs
    searches_and_result_urls = [
        {
            "result_urls": web_search(
                web_query=wq["search_query"],
                num_results=NUM_SEARCH_RESULTS_PER_QUERY,
            ),
            "search_query": wq["search_query"],
        }
        for wq in web_search_queries_list
    ]

    search_query_and_result_url_list = []
    for qr in searches_and_result_urls:
        search_query_and_result_url_list.extend(
            [
                {"search_query": qr["search_query"], "result_url": r}
                for r in qr["result_urls"]
            ]
        )
    print(f"[3/5] Collected {len(search_query_and_result_url_list)} URLs")

    # Step 4: Scrape each web page sequentially
    result_text_list = [
        {
            "result_text": web_scrape(url=item["result_url"])[:RESULT_TEXT_MAX_CHARACTERS],
            "result_url": item["result_url"],
            "search_query": item["search_query"],
        }
        for item in search_query_and_result_url_list
    ]

    # Step 5: Summarize each scraped page sequentially
    result_text_summary_list = []
    for rt in result_text_list:
        summary_prompt = SUMMARY_PROMPT_TEMPLATE.format(
            search_result_text=rt["result_text"],
            search_query=rt["search_query"],
        )
        text_summary = llm.invoke(summary_prompt)
        result_text_summary_list.append(
            {
                "text_summary": text_summary.content,
                "result_url": rt["result_url"],
                "search_query": rt["search_query"],
            }
        )
    print(f"[4/5] Summarized {len(result_text_summary_list)} pages")

    # Step 6: Combine summaries and generate final APA Markdown report
    stringified_summary_list = [
        f"Source URL: {sr['result_url']}\nSummary: {sr['text_summary']}"
        for sr in result_text_summary_list
    ]
    appended_result_summaries = "\n".join(stringified_summary_list)

    research_report_prompt = RESEARCH_REPORT_PROMPT_TEMPLATE.format(
        research_summary=appended_result_summaries,
        user_question=question,
    )
    research_report = llm.invoke(research_report_prompt)
    print("[5/5] Research report generated!")
    return research_report.content


if __name__ == "__main__":
    user_q = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "What can I see and do in the Spanish town of Astorga?"
    )
    print(run_sequential_research(user_q))
