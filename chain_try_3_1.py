"""Test script for chain_3_1.py."""

from chain_3_1 import search_result_urls_chain
from utilities import to_obj

if __name__ == "__main__":
    web_search_str = (
        '{"search_query": "Astorga Spain attractions", '
        '"user_question": "What can I see and do in the Spanish town of Astorga?"}'
    )
    web_search_dict = to_obj(web_search_str)
    result_urls_list = search_result_urls_chain.invoke(web_search_dict)
    print(result_urls_list)
