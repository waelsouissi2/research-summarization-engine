"""v2 Step 3: Search Result URLs chain."""

from langchain_core.runnables import RunnableLambda
from web_searching import web_search

NUM_SEARCH_RESULTS_PER_QUERY = 3

search_result_urls_chain = RunnableLambda(
    lambda x: [
        {
            "result_url": url,
            "search_query": x["search_query"],
            "user_question": x["user_question"],
        }
        for url in web_search(
            web_query=x["search_query"],
            num_results=NUM_SEARCH_RESULTS_PER_QUERY,
        )
    ]
)
