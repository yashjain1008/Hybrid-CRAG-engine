"""
Lightweight Automated RAG Evaluation Harness (LLM-as-a-Judge).

AI Engineering Concept — Evals Before Intuition:
Changing chunk sizes, RRF weights, or models without automated evals is flying blind.
This script tests 3 core intermediate RAG behaviors against your running FastAPI server:
  1. Exact Error-Code Lookup (verifies BM25 + Dense Hybrid Search)
  2. Multi-Turn Pronoun Follow-Up (verifies SQLite Checkpointing + Query Condensation)
  3. Out-of-Scope Hallucination Trap (verifies Corrective RAG Grader + Rewrite + Fallback)

Then it grades Faithfulness and Relevance (1-5) using Gemini structured output!
"""

# asyncio: Runs asynchronous HTTP calls and Gemini judge evaluations cleanly.
import asyncio

# pathlib.Path: Locates the sample document relative to this script's directory.
from pathlib import Path

# sys: Exits with non-zero status code if any evaluation gate fails (CI/CD ready!).
import sys

# httpx: Modern async HTTP client to call `/ingest` and `/query` on our local FastAPI server.
import httpx

# langchain_core.messages: Constructs system + human prompts for our LLM judge.
from langchain_core.messages import HumanMessage, SystemMessage

# langchain_google_genai.ChatGoogleGenerativeAI: Uses Gemini as an objective evaluation judge.
from langchain_google_genai import ChatGoogleGenerativeAI

# pydantic.BaseModel & Field: Defines the structured rubric returned by the LLM judge.
from pydantic import BaseModel, Field

# app.config.get_settings: Reuses your validated `.env` GEMINI_API_KEY and model settings.
from app.config import get_settings


BASE_URL = "http://127.0.0.1:8000"
SAMPLE_DOC = Path(__file__).parent / "sample_docs" / "nova_engineering_handbook.md"


class EvalScore(BaseModel):
    """Structured rubric produced by Gemini LLM-as-a-Judge."""

    faithfulness: int = Field(
        ..., ge=1, le=5, description="5 = every claim strictly supported by cited context; 1 = hallucinated."
    )
    answer_relevance: int = Field(
        ..., ge=1, le=5, description="5 = directly and accurately answers the question; 1 = off-topic."
    )
    verdict: str = Field(..., max_length=180, description="One-sentence justification.")


async def run_evaluations() -> None:
    settings = get_settings()
    headers = {}
    if settings.app_api_key:
        headers["X-API-Key"] = settings.app_api_key.get_secret_value()

    judge_llm = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        api_key=settings.gemini_api_key.get_secret_value(),
        temperature=0.0,
        thinking_level=settings.llm_thinking_level,
    ).with_structured_output(EvalScore, method="json_schema")

    async with httpx.AsyncClient(base_url=BASE_URL, headers=headers, timeout=60.0) as client:
        # Step 1: Ingest the sample handbook so tests are reproducible.
        print(f"1) Ingesting {SAMPLE_DOC.name}...")
        with SAMPLE_DOC.open("rb") as f:
            resp = await client.post("/ingest", files={"file": (SAMPLE_DOC.name, f, "text/markdown")})
        resp.raise_for_status()
        print("   Ingest result:", resp.json())

        eval_thread = "eval_suite_thread_01"
        await client.delete(f"/sessions/{eval_thread}")

        test_cases = [
            {
                "name": "Hybrid Exact Code Lookup (BM25 + Dense)",
                "question": "What causes ERR_429_QUOTA_BURST and how do we fix it?",
                "expect_grounded": True,
                "expected_keyword": "exponential backoff",
            },
            {
                "name": "Multi-Turn Setup (Turn 1)",
                "question": "How much is the annual learning stipend?",
                "expect_grounded": True,
                "expected_keyword": "40,000",
            },
            {
                "name": "Multi-Turn Pronoun Follow-Up (Turn 2 — tests SQLite Memory + Condensation)",
                "question": "Does it roll over if I don't spend all of it?",
                "expect_grounded": True,
                "expected_keyword": "March 31",
            },
            {
                "name": "Out-of-Scope Hallucination Guard (tests CRAG Grader + Rewrite + Fallback)",
                "question": "What is the best recipe for Hyderabadi biryani?",
                "expect_grounded": False,
                "expected_keyword": None,
            },
        ]

        all_passed = True
        print("\n2) Running RAG evaluation suite...\n")

        for tc in test_cases:
            r = await client.post(
                "/query",
                json={"question": tc["question"], "thread_id": eval_thread},
            )
            r.raise_for_status()
            data = r.json()

            grounded_ok = data["grounded"] == tc["expect_grounded"]
            kw = tc["expected_keyword"]
            kw_ok = True if kw is None else (kw.lower() in data["answer"].lower())

            print(f"=== {tc['name']} ===")
            print(f"  Question         : {tc['question']}")
            print(f"  Standalone Query : {data['standalone_query']}")
            print(f"  Final Search     : {data['final_search_query']} (rewrites={data['rewrite_attempts']})")
            print(f"  Trace            : {' -> '.join(data['trace'])}")
            print(f"  Grounded         : {data['grounded']} (expected={tc['expect_grounded']})")
            print(f"  Latency          : {data['latency_ms']} ms")
            print(f"  Answer           : {data['answer'][:220]}...")

            # Run LLM-as-a-Judge on grounded test cases.
            judge_ok = True
            if tc["expect_grounded"]:
                snippets = "\n".join(c["snippet"] for c in data["citations"])
                score: EvalScore = await judge_llm.ainvoke(
                    [
                        SystemMessage(
                            content=(
                                "Grade this RAG answer strictly against the retrieved snippets "
                                "for Faithfulness (1-5) and Answer Relevance (1-5)."
                            )
                        ),
                        HumanMessage(
                            content=(
                                f"Question: {data['standalone_query']}\n"
                                f"Retrieved Snippets:\n{snippets}\n\n"
                                f"RAG Answer:\n{data['answer']}"
                            )
                        ),
                    ]
                )
                print(
                    f"  Judge Score      : Faithfulness={score.faithfulness}/5 | "
                    f"Relevance={score.answer_relevance}/5 | {score.verdict}"
                )
                judge_ok = score.faithfulness >= 4 and score.answer_relevance >= 4

            passed = grounded_ok and kw_ok and judge_ok
            print(f"  STATUS           : {'PASS' if passed else 'FAIL'}\n")
            if not passed:
                all_passed = False

        if not all_passed:
            print("One or more RAG evaluation checks FAILED.")
            sys.exit(1)
        print("All RAG evaluation checks PASSED!")


if __name__ == "__main__":
    asyncio.run(run_evaluations())