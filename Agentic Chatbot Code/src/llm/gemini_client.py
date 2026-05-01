from typing import Optional
import google.generativeai as genai

from src.config.settings import GEMINI_API_KEY, GEMINI_MODEL


def _get_model():
    if not GEMINI_API_KEY:
        raise ValueError("Missing GEMINI_API_KEY. Put it in your .env file.")
    genai.configure(api_key=GEMINI_API_KEY)
    return genai.GenerativeModel(GEMINI_MODEL)


def llm_generate(prompt: str, temperature: float = 0.2, max_output_tokens: int = 1500) -> str:
    """
    Minimal Gemini wrapper. Returns text.
    """
    model = _get_model()

    # google-generativeai supports generation_config dict
    resp = model.generate_content(
        prompt,
        generation_config={
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        },
    )
    return (resp.text or "").strip()
