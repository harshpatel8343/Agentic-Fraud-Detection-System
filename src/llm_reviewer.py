import os
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


def call_llm(prompt: str, model: str = "gpt-4o-mini", max_retries: int = 3) -> str:
    client = OpenAI(api_key=os.getenv("OPENAI_KEY"))
    last_error = None

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a senior fraud analyst. Use ONLY the provided "
                            "evidence and retrieved research context. Do not invent "
                            "facts or cite papers not present in the context. "
                            "Be precise with numbers from the case evidence."
                        )
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2
            )
            result = response.choices[0].message.content
            print(f"[LLM] Successfully generated summary (attempt {attempt + 1})")
            return result

        except Exception as e:
            last_error = e
            wait_time = 0.6 * (attempt + 1)
            print(f"[LLM] Attempt {attempt + 1} failed: {e}")
            print(f"[LLM] Retrying in {wait_time}s...")
            time.sleep(wait_time)

    raise RuntimeError(f"[LLM] All {max_retries} attempts failed. Last error: {last_error}")


if __name__ == "__main__":
    test_prompt = "Summarize why a $1000 transaction at 11pm with z-score 8.9 is suspicious."
    try:
        result = call_llm(test_prompt)
        print(result)
    except RuntimeError as e:
        print(f"Error: {e}")
