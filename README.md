# Research Summarization Engine (LangChain + LCEL + Gemini)

An automated multi-step **AI Research Summarization Engine** that takes a natural-language question, selects a domain-specific research persona, rewrites the query into multiple targeted web searches, scrapes and summarizes the resulting web pages in parallel, and synthesizes a structured, citation-backed **APA Markdown report**.

Built in three incremental stages—**v1 (Sequential Pipeline)**, **v2 (Modular LCEL with 2-Level Parallelization)**, and **v3 (Stateful Agentic Workflow with LangGraph)**—powered by **Google Gemini** (`gemini-3.8-flash`).

---

## Architecture & Engineering Decisions

### 1. Core Building Blocks & Why Each Choice Was Made
| Component | Choice | Why |
| :--- | :--- | :--- |
| **Web Search** (`web_searching.py`) | `DuckDuckGoSearchAPIWrapper` | Requires **zero API keys** or billing (unlike Tavily or Google Custom Search), keeping the pipeline free and frictionless. |
| **Web Scraping** (`web_scraping.py`) | `requests` + `BeautifulSoup` with browser `User-Agent` | Wikipedia and many sites block default `python-requests` User-Agents. Spoofing standard browser headers ensures reliable HTML retrieval. |
| **Context Guard** (`RESULT_TEXT_MAX_CHARACTERS = 10000`) | Truncate scraped text | Prevents huge web pages from blowing up token budgets or hitting free-tier rate limits. |
| **JSON Parsing** (`utilities.py`) | `to_obj()` with code-fence stripping | LLMs occasionally wrap JSON in ````json ... ```` fences; stripping fences before `json.loads()` prevents silent pipeline failures. |
| **Dynamic Persona + Query Rewriting** (`prompts.py`) | Few-shot JSON prompts | Instead of searching the raw user question, the LLM picks a specialist persona (e.g., Finance, Travel, Sports) and generates multiple targeted search queries—fixing ambiguity and improving recall. |

---

### 2. Incremental Evolution: `v1` (Sequential) → `v2` (LCEL Parallel)

#### `v1.0` — Sequential Pipeline (`research_engine_seq.py`)
- **Design:** Straightforward imperative Python loops (`for` over queries, `for` over URLs, `for` over pages).
- **Why start here?** Easy to read, set breakpoints, and debug every intermediate dictionary in isolation.
- **Limitation:** Linear latency—if you run `4` search queries × `5` results = `20` scrapes + `20` LLM calls, every step waits for the previous one to finish.

#### `v2.0` — Modular LCEL Pipeline (`chain_1_1.py` → `chain_5_1.py`)
Reimplemented using **LangChain Expression Language (LCEL)** and the `Runnable` protocol (`|`):

1. **`chain_1_1.py` → `chain_1_2.py` (Assistant Instructions Chain):**
   - Evolves from `PROMPT | llm` to `{"user_question": RunnablePassthrough()} | PROMPT | llm | StrOutputParser() | to_obj`.
   - *Why:* `RunnablePassthrough()` binds the raw string input into a named dict key while `StrOutputParser()` + `to_obj` automatically return a clean Python `dict`.
2. **`chain_2_1.py` (Web Searches Chain):**
   - Uses `RunnableLambda` to reshape the dict from Step 1 and rewrite the question into `NUM_SEARCH_QUERIES` targeted queries.
3. **`chain_3_1.py` (Search Result URLs Chain):**
   - Runs DuckDuckGo for each rewritten query and attaches `search_query` + `user_question` metadata to every URL dict so downstream chains retain full context.
4. **`chain_4_1.py` (Search Result Text & Summary Chain):**
   - Uses **`RunnableParallel`** to run `SUMMARY_PROMPT_TEMPLATE | get_llm() | StrOutputParser()` alongside passthrough lambdas for `result_url` and `user_question`.
5. **`chain_5_1.py` (Master `web_research_chain`):**
   - Applies **2-level `.map()` parallelization**:
     - Level 1: `search_and_summarization_chain.map()` runs all rewritten search queries concurrently.
     - Level 2: `search_result_text_and_summary_chain.map()` scrapes and summarizes all URLs per query concurrently.
   - Joins all summaries and synthesizes the final APA-formatted Markdown report.

#### `v3.0` — Stateful Agentic Workflow (`langgraph_research_engine.py`)
Upgrades the rigid LCEL DAG into a **LangGraph `StateGraph`** with explicit typed state (`ResearchState`) and a self-correcting quality loop:
- **6 Discrete Nodes:** `select_assistant` → `generate_search_queries` → `perform_web_searches` → `summarize_search_results` → `evaluate_search_relevance` → `write_research_report`.
- **Conditional Edge (`route_based_on_relevance`):** Evaluates whether ≥ 50% of the scraped summaries are relevant. If not, it loops back to `generate_search_queries` (capped at 3 iterations) to refine the search before writing the final report.

---

## Quick Start

```bash
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your free Gemini API key
copy .env.example .env
# Edit .env and set GEMINI_API_KEY=...

# 4. Run v1 (Sequential)
python research_engine_seq.py "What can I see and do in the Spanish town of Astorga?"

# 5. Run v2 (LCEL Parallel)
python chain_try_5_1.py "What can I see and do in the Spanish town of Astorga?"

# 6. Run v3 (LangGraph Agentic Workflow)
python langgraph_research_engine.py "What can you tell me about Astorga's Roman spas?"
```

## Documentation
- See [Research_Summarization_Engine_Architecture.pdf](docs/Research_Summarization_Engine_Architecture.pdf) for a visual architectural walkthrough (ready for sharing on LinkedIn).
