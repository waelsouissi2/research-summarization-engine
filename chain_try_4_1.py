"""Test script for chain_4_1.py."""

from chain_4_1 import search_result_text_and_summary_chain
from utilities import to_obj

if __name__ == "__main__":
    result_url_str = (
        '{"result_url": "https://en.wikipedia.org/wiki/Astorga,_Spain", '
        '"search_query": "Astorga Spain attractions", '
        '"user_question": "What can I see and do in the Spanish town of Astorga?"}'
    )
    result_url_dict = to_obj(result_url_str)
    search_text_summary = search_result_text_and_summary_chain.invoke(result_url_dict)
    print(search_text_summary)
