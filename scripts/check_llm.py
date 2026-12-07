
"""
Check two things:
1. A plain Groq call returns text.
2. Structured output parses into a Pydantic model.
Run: python scripts/check_llm.py
"""
from typing import Literal

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()  # reads GROQ_API_KEY from .env


class Verdict(BaseModel):
    verdict: Literal[
        "Supported",
        "Refuted",
        "Partially Supported / Conditional",
        "Insufficient Information",
    ]
    confidence: int = Field(ge=1, le=5, description="Confidence from 1 (low) to 5 (high)")
    reason: str = Field(description="One sentence explaining the verdict")


llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
# Test 1: plain text
print("Plain call:")
print(llm.invoke("Reply with the single word: ready").content)

# Test 2: structured output
structured = llm.with_structured_output(Verdict)
result = structured.invoke(
    "Context: 'The Receiving Party may share Confidential Information with its affiliates.'\n"
    "Claim: 'The Receiving Party may not share information with affiliates.'\n"
    "Give the verdict for the claim based only on the context."
)
print("\nStructured output:")
print(result)
print(type(result))