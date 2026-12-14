"""Quick test script for web_scraping.py."""

from web_scraping import web_scrape

if __name__ == "__main__":
    result = web_scrape(
        "https://en.wikipedia.org/wiki/List_of_career_achievements_by_Michael_Jordan"
    )
    print(result[:1000])
