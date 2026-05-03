import os
import json
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()
client = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE")
)
MODEL = os.getenv("MODEL_NAME")

async def critique_draft(question: str, draft: str):
    system_prompt = """You are a strict reviewer, score the following research brief (0-10 points) and give revision suggestions.
    Scoring dimensions: factual accuracy, completeness, logical consistency, tone appropriateness.
    Output ONLY strict JSON format, no extra text:
    {
      "average_score": 0-10,
      "feedback": ["revision suggestion 1", "revision suggestion 2"],
      "revision_instructions": "revision instructions for the producer"
    }
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"User question: {question}\nResearch brief: {draft}"}
    ]
    response = await client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.0,
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)

async def revise_draft(question: str, draft: str, feedback: str):
    prompt = f"""Optimize the research brief based on the following revision suggestions to answer the user's question: {question}
    Original draft: {draft}
    Revision suggestions: {feedback}
    """
    response = await client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

async def reflection_loop(question: str, initial_draft: str, max_iter: int = 3, score_threshold: float = 8.0):
    current_draft = initial_draft
    history = []
    for i in range(max_iter):
        print(f"\n===== Iteration {i+1} =====")
        critique = await critique_draft(question, current_draft)
        avg_score = critique["average_score"]
        print(f"Current average score: {avg_score:.1f}")
        history.append({
            "iteration": i+1,
            "score": avg_score,
            "draft": current_draft
        })
        # Stop if score meets threshold
        if avg_score >= score_threshold:
            print("✅ Score meets threshold, stopping reflection optimization.")
            break
        # Stop if score plateaus (no improvement)
        if len(history) >= 2 and history[-2]["score"] == avg_score:
            print("⚠️ Score not improving, stopping reflection optimization.")
            break
        # Revise draft based on feedback
        current_draft = await revise_draft(question, current_draft, critique["revision_instructions"])
    return current_draft, history