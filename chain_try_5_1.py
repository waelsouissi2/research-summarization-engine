"""Run the full v2 LCEL Web Research chain."""

import sys
from chain_5_1 import web_research_chain

if __name__ == "__main__":
    question = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "What can I see and do in the Spanish town of Astorga?"
    )
    web_research_report = web_research_chain.invoke(
        question, config={"max_concurrency": 3}
    )
    print(web_research_report)
