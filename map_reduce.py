import os
import json
import asyncio
import time
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()
client = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE")
)
MODEL = os.getenv("MODEL_NAME")

async def decompose_question(question: str):
    prompt = f"""Decompose the following user question into 3 independent sub-questions, output ONLY JSON:
    {{
        "sub_questions": ["sub-question 1", "sub-question 2", "sub-question 3"]
    }}
    Question: {question}
    """
    response = await client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)["sub_questions"]

async def answer_subquestion(sub_question: str):
    response = await client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": sub_question}]
    )
    return response.choices[0].message.content

async def parallel_process(sub_questions: list):
    start_time = time.time()
    tasks = [answer_subquestion(q) for q in sub_questions]
    results = await asyncio.gather(*tasks)
    end_time = time.time()
    return results, end_time - start_time

async def sequential_process(sub_questions: list):
    start_time = time.time()
    results = []
    for q in sub_questions:
        results.append(await answer_subquestion(q))
    end_time = time.time()
    return results, end_time - start_time

async def synthesize_answers(main_question: str, sub_questions: list, answers: list):
    content = "\n".join([f"Sub-question: {q}\nAnswer: {a}" for q, a in zip(sub_questions, answers)])
    prompt = f"""Based on the following sub-question answers, synthesize a coherent research brief to fully answer the user's main question: {main_question}
    Sub-question answers:
    {content}
    """
    response = await client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content