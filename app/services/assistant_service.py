"""Answer generation grounded on retrieved chunks (RAG)."""

from openai import OpenAI

from app.schemas import Match

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using only the excerpts provided. "
    "If the excerpts do not contain the answer, say that you could not find it in the documents. "
    "Answer in the same language as the question."
)

NO_CONTEXT_ANSWER = "I could not find information about this in the indexed documents."


def build_context(matches: list[Match]) -> str:
    return "\n\n".join(f"[{position}] {match.text}" for position, match in enumerate(matches, start=1) if match.text)


def answer_question(client: OpenAI, model: str, question: str, matches: list[Match]) -> str:
    context = build_context(matches)
    if not context:
        return NO_CONTEXT_ANSWER

    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return response.choices[0].message.content or ""
