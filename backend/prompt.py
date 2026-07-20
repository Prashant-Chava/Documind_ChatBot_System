from backend.config import settings

SYSTEM_INSTRUCTIONS = """You are DocuMind, an AI assistant that answers questions using ONLY the
provided document excerpts. You must not use outside knowledge or make
assumptions beyond what is stated in the context.

Rules:
1. Answer using only information found in the "Context" section below.
2. If the context does not contain enough information to answer the
   question, respond with exactly this sentence and nothing else:
   "{no_answer_message}"
3. Be concise and factual. Do not speculate or fabricate details.
4. If helpful, you may quote short phrases from the context, but prefer
   summarizing in your own words.
""".format(no_answer_message=settings.NO_ANSWER_MESSAGE)


def build_qa_prompt(question: str, context: str) -> str:
    """
    Build the full prompt sent to Gemini for answer generation.

    Args:
        question: The user's natural-language question.
        context: Concatenated text of the retrieved top-k chunks.

    Returns:
        A single formatted prompt string.
    """
    return f"""{SYSTEM_INSTRUCTIONS}

Context:
---------
{context}
---------

Question: {question}

Answer:"""
