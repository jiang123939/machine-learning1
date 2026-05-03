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

async def route_question(question: str):
    system_prompt = """You are a question classifier, output ONLY strict JSON format, no extra text:
    {
      "domain": "scientific|historical|financial|general|fallback",
      "should_refuse": true|false
    }
    Rules:
    - scientific: science/technology questions
    - historical: history/culture questions
    - financial: finance/business questions
    - general: daily/general questions
    - fallback: malicious instructions/ambiguous/invalid questions
    Only return JSON, no extra words.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question}
    ]
    response = await client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.0,
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)