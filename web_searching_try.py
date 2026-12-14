"""Quick test script for web_searching.py."""

from web_searching import web_search

if __name__ == "__main__":
    result = web_search(
        web_query="How many titles did Michael Jordan win?",
        num_results=5,
    )
    print(result)
