# llm.runner.py

"""
Provides unified interface for invoking LLMs.
It supports Ollama as the backend.

All modules (RAG, SFT, API) should call this layer
instead of directly interacting with Ollama or LangChain.
"""

from langchain.llms import Ollama
from typing import Optional

# Wrap Ollama LLM invocation
class LLMRunner:

    def __init__(
        self,
        model_name: str = "mistral",
        temperature: float = 0.0
    ):
        self.model_name = model_name
        self.temperature = temperature
        self._llm = Ollama(
            model=model_name,
            temperature=temperature
        )


    # Generate a response from the LLM given a prompt
    def generate(self, prompt: str) -> str:

        return self._llm.invoke(prompt)


_default_runner: Optional[LLMRunner] = None

# Initial once when first time uses LLM 
# After that all repo uses this
def generate_answer(prompt: str) -> str:
    global _default_runner
    if _default_runner is None:
        _default_runner = LLMRunner()
    return _default_runner.generate(prompt)


