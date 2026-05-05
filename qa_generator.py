"""
LLM Q&A generation module.
Generates structured Q&A pairs from text chunks using OpenAI.
"""

import json
import os
import re
import time

from openai import OpenAI


DEFAULT_MODEL = "gpt-3.5-turbo"
DEFAULT_MAX_RETRIES = 3
DEFAULT_MIN_QUESTION_WORDS = 4
DEFAULT_MIN_ANSWER_WORDS = 3


def _configure_openai(model=None):
    """
    Configure and return an OpenAI client.
    Simple, straightforward initialization for OpenAI 1.x library.
    """
    # Clear proxy environment variables to avoid client init conflicts
    for proxy_var in [
        'HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy',
        'ALL_PROXY', 'all_proxy'
    ]:
        os.environ.pop(proxy_var, None)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required to generate Q&A pairs.")

    client = OpenAI(api_key=api_key)
    return client, model or DEFAULT_MODEL





def _clean_json_text(text):
    text = text.strip()
    match = re.search(r"\[.*?\]", text, flags=re.DOTALL)
    if match:
        return match.group(0)
    return text


def _parse_qa_response(raw_text):
    cleaned = _clean_json_text(raw_text)
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    repaired = cleaned.replace("'", '"')
    try:
        data = json.loads(repaired)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    raise ValueError("Unable to parse JSON Q&A response.")


def _is_quality_qa(item):
    if not isinstance(item, dict):
        return False

    question = (item.get("question") or item.get("Question") or "").strip()
    answer = (item.get("answer") or item.get("Answer") or "").strip()

    if len(question.split()) < DEFAULT_MIN_QUESTION_WORDS:
        return False
    if len(answer.split()) < DEFAULT_MIN_ANSWER_WORDS:
        return False
    return bool(question and answer)


def _build_prompt(chunk, max_pairs, retry=False):
    prompt = (
        "You are an AI assistant that creates high-quality training data for question-answering.\n"
        "Given the following text, generate exactly "
        f"{max_pairs} question-answer pairs.\n"
        "Rules:\n"
        "- Questions should be clear and meaningful.\n"
        "- Include a mix of factual and conceptual questions when appropriate.\n"
        "- Answers must be based only on the given text.\n"
        "- Keep answers concise.\n"
        "- Avoid repetition across questions and answers.\n"
        "- Do not hallucinate or add information not in the text.\n"
        "- Return ONLY valid JSON, and DO NOT include explanations, notes, or markdown.\n"
        "- Return only a JSON array with objects that contain question and answer fields.\n\n"
        "Text:\n"
        f"{chunk}"
    )

    if retry:
        prompt += (
            "\nIf the first response is invalid or incomplete, retry and return only the JSON array.\n"
            "Be careful to produce a clean JSON array with exactly the required number of Q&A pairs.\n"
        )

    return prompt


def _extract_structured_qa(qa_list, chunk):
    structured = []
    for item in qa_list:
        if not _is_quality_qa(item):
            continue

        question = (item.get("question") or item.get("Question") or "").strip()
        answer = (item.get("answer") or item.get("Answer") or "").strip()

        structured.append({
            "question": question,
            "answer": answer,
            "context": chunk,
        })
    return structured


def generate_qa_pairs(chunk, max_pairs=3, model=None, max_retries=DEFAULT_MAX_RETRIES):
    """
    Generate Q&A pairs from a single text chunk using an LLM.

    Args:
        chunk (str): Text chunk to convert into Q&A pairs.
        max_pairs (int): Number of Q&A pairs to generate.
        model (str): OpenAI model or Azure deployment name.
        max_retries (int): Number of retries when parsing fails.

    Returns:
        list: List of dictionaries with question, answer, and context.
    """
    if not chunk:
        return []
    if max_pairs <= 0:
        return []

    client, model_name = _configure_openai(model)
    prompt = _build_prompt(chunk, max_pairs)
    max_tokens = min(800, 300 + max_pairs * 150)

    last_exception = None
    last_raw_text = None

    def _is_quota_error(exception_text: str) -> bool:
        lowered = exception_text.lower()
        return (
            'insufficient_quota' in lowered
            or 'quota exceeded' in lowered
            or 'rate limit' in lowered
            or '429' in lowered
        )

    last_exception = None
    last_raw_text = None

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You generate high-quality Q&A training data."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=max_tokens,
                top_p=1,
            )

            raw_text = None
            if hasattr(response.choices[0], 'message'):
                raw_text = response.choices[0].message.content
            elif isinstance(response.choices[0], dict) and 'message' in response.choices[0]:
                raw_text = response.choices[0]['message'].get('content')
            else:
                raw_text = str(response)

            last_raw_text = raw_text
            qa_list = _parse_qa_response(raw_text)
            structured = _extract_structured_qa(qa_list, chunk)

            if len(structured) >= max_pairs:
                return structured

            print(
                f"Attempt {attempt + 1} returned {len(structured)} valid Q&A pairs; retrying if possible."
            )

            if attempt < max_retries - 1:
                prompt = _build_prompt(chunk, max_pairs, retry=True)
                time.sleep(2 ** attempt)
                continue

            last_exception = ValueError(
                f"OpenAI returned an incomplete or invalid response. "
                f"Parsed {len(structured)} valid Q&A pairs from response."
            )
            break

        except Exception as e:
            error_text = str(e)
            print(f"Attempt {attempt + 1} failed: {error_text}")
            last_exception = e

            if _is_quota_error(error_text):
                raise ValueError(
                    "OpenAI quota error detected. Please check your OpenAI plan, billing details, "
                    "or switch to an API key with available usage.\n"
                    f"Original error: {error_text}"
                )

            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            break

    if last_exception:
        raw_info = f"\nRaw response:\n{last_raw_text}" if last_raw_text else ""
        raise ValueError(f"Q&A generation failed after {max_retries} attempts: {str(last_exception)}{raw_info}")

    raise ValueError("Q&A generation failed without additional details.")
