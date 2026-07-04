import os
from abc import ABC, abstractmethod
from google import genai
from google.genai import types
from google.genai.types import HttpOptions, HttpRetryOptions


class BaseLLMTranslator(ABC):
    """
    Abstract interface defining the contract for LLM translation adapters.
    """

    @abstractmethod
    def translate_chunk(self, prompt: str) -> str:
        """
        Translates a single block of XML subtitles and returns the response.

        Parameters:
            prompt (str): The complete prompt containing system rules and
                         XML block subtitles to translate.

        Returns:
            str: Raw textual output returned from the LLM.
        """
        pass


class GeminiCloudTranslator(BaseLLMTranslator):
    """
    Adapter targeting the official Google Gemini cloud endpoint.
    """

    def __init__(self, api_key: str, model_name: str = "gemma-4-31b-it"):
        custom_retry_options = HttpRetryOptions(
            initial_delay=1.0,
            attempts=3,
        )
        http_options = HttpOptions(
            retry_options=custom_retry_options,
            timeout=240000,
        )
        self.client = genai.Client(api_key=api_key, http_options=http_options)
        self.model_name = model_name

    def translate_chunk(self, prompt: str) -> str:
        config = types.GenerateContentConfig(
            temperature=0.6,
            thinking_config=types.ThinkingConfig(
                thinking_level="HIGH",
            ),
            response_mime_type="text/plain",
        )
        response = self.client.models.generate_content(
            contents=prompt,
            model=self.model_name,
            config=config,
        )
        return response.text


class LlamaLocalTranslator(BaseLLMTranslator):
    """
    Adapter targeting local llama-server OpenAI-compatible endpoints.
    """

    def __init__(self, endpoint_url: str, model_name: str):
        custom_retry_options = HttpRetryOptions(
            initial_delay=1.0,
            attempts=3,
        )
        http_options = HttpOptions(
            base_url=endpoint_url,
            headers={"Authorization": "Bearer local-dummy-key"},
            retry_options=custom_retry_options,
            timeout=240000,
        )
        self.client = genai.Client(enterprise=False, http_options=http_options)
        self.model_name = model_name

    def translate_chunk(self, prompt: str) -> str:
        config = types.GenerateContentConfig(
            temperature=0.6,
        )
        response = self.client.models.generate_content(
            contents=prompt,
            model=self.model_name,
            config=config,
        )
        return response.text


def get_translator_adapter() -> BaseLLMTranslator:
    """
    Factory function to instantiate the proper translator adapter.

    Reads environment variables to prioritize LLM_LOCAL_ENDPOINT,
    otherwise falls back to GEMINI_API_KEY.

    Returns:
        BaseLLMTranslator: An active instance of a translator subclass.
    """
    local_endpoint = os.environ.get("LLM_LOCAL_ENDPOINT")

    if local_endpoint:
        local_model = os.environ.get("LLM_MODEL_NAME")
        if not local_model:
            raise ValueError(
                "LLM_MODEL_NAME must be specified in .env for local models."
            )
        print(f"[LLM] Using Local Server: {local_endpoint} ({local_model})")
        return LlamaLocalTranslator(endpoint_url=local_endpoint, model_name=local_model)
    else:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "Neither LLM_LOCAL_ENDPOINT nor GEMINI_API_KEY is set in .env."
            )
        cloud_model = os.environ.get("LLM_MODEL_NAME", "gemma-4-31b-it")
        print(f"[LLM] Using Gemini Cloud: model {cloud_model}")
        return GeminiCloudTranslator(api_key=api_key, model_name=cloud_model)
