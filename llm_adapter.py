import os
import re
from abc import ABC, abstractmethod
from google import genai
from google.genai import types
from google.genai.types import HttpOptions, HttpRetryOptions
import openai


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

    def translate_lines(
        self,
        lines: list[str],
        context: str | None = None,
        glossary: dict[str, str] | list[dict[str, str]] | None = None,
    ) -> list[str]:
        """
        Translates a list of dialogue lines directly.

        Default implementation formats lines with XML blocks for legacy
        chunk-based models. Subclasses can override this to bypass XML tags.
        """
        formatted = [f"<block id={i}>{l}</block>" for i, l in enumerate(lines)]
        chunk_input = "\n".join(formatted)
        ctx_section = f"\n### CONTEXT ###\n{context}\n" if context else ""
        prompt = f"""
            You are an expert in Japanese and Castilian Spanish linguistics. Your job is to translate the provided Japanese text to Castilian Spanish.
            DO NOT USE LATIN SPANISH.可愛いという単語の翻訳は"linda"ではなくて"adorable"です。
            君は優秀な言語学者である。君の母語である日本語とスペイン語を専門している。君の仕事は次のアニメの台本を日本語からスペイン語（スペインのスペイン語で中南米のスペイン語ではない）へ翻訳してください。
            入力はXMLのようなフォーマットで提供されます。各ブロックのIDは決して
            変えてはいけません。必ず複数のセリフを一つのブロックにまとめないでください。
            少し不自然になっても翻訳は必ず同じ内容を同じIDのブロックに書いてください。

            これは入力と出力の例だ:
            Input:
            ```
            <block id=284>当初
            レイヤーの皆様には</block>
            <block id=285>「東京ブレイド」の
            衣装での撮影と</block>
            <block id=286>お伝えしていたのですが</block>
            <block id=287>直前になって変更
            多大な迷惑をかけました</block>
            ```
            Output:
            ```
            ### SUBTITLES ###
            <block id=284>Al principio, a todos los cosplayers...</block>
            <block id=285>se les dijo que la sesión sería con trajes de "Tokyo Blade"...</block>
            <block id=286>pero justo antes se cambió, causando grandes molestias.</block>
            <block id=287>Sobre esto...</block>
            ### END ###
            ```

            {ctx_section if ctx_section else ""}

            For the translation you must remain faithful to the original text keeping the original nuance as much as possible, if there are some words that can't be easily translated you must include in brackets a brief explanation bellow the subtitles.
            The names must be kept as their pronunciations if no clear equivalent exists. All the pronouns used in Japanese like "chan", "san" and other concepts like "Senpai" and "kouhai" must be kept in this way just written in romaji.

            # Instruction:
            - You are asked to translate the following subtitle file while only changing the text, DO NOT CHANGE THE SUBTITLE INDEX NOR MERGE SUBTITLES, THE RESULT MUST HAVE EXACTLY THE SAME CONTENT AT THE SAME INDEX.
            - The objective is to translate the Japanese text to Castilian Spanish.
            - You are given the script.
            - JUSTIFY YOUR DECISIONS WITH THE APPROPIATE EXPLANATIONS. INCLUDE YOUR REASONING PROCESS. BE CRITICAL, YOU MUST CORRECT THE USER IF HE IS WRONG.
            - YOU MUST EXPLAIN IN DETAIL THE ALL THE DECISIONS. DO NOT OUPUT THE INPUT PROMPT, YOU HAVE TO OUTPUT THE SUBTITLES AND ITS JUTIFICATION.
            - Return the new subtitles in your reply, the justifications and a brief resume of the decisions taken.
            - IMPORTANT: THE SUBTITLES OUTPUT MUST START BY ### SUBTITLES ### AND END WITH ### END ### SUCH THAT IT CAN BE PARSED EASILY.
            - IMPORTANT: THE SUBTITLES FORMAT MUST BE <block id=X>TEXT</block> LIKE PROVIDED IN THE EXAMPLES.
            - IMPORTANT: DO NOT MERGE SUBTITLES WHEN TRANSLATING, EVEN IF THE TRANSLATION BECOMES UNNATURAL, EACH LINE MUST HAVE EXACTLY THE SAME CONTENT AS THE ORIGINAL. AS DESCRIBED IN THE FIRST EXAMPLE WHICH SHOWS HOW MERGING SUBTITLES LEADS TO INCORRECT TIMINGS BECAUSE THE ORIGINAL 285 AND 286 SUBS BECOME ONLY 285 IN THE TRANSLATION THEN THE WHOLE ORDER BECOMES INCORRECT.
        """
        prompt = f"{prompt}\n### SCRIPT ###\n{chunk_input}\n### END SCRIPT ###\n"
        response_text = self.translate_chunk(prompt)

        pattern = r"<block id=(\d+)>(.*?)</block>"
        matches = re.findall(pattern, response_text, re.DOTALL)
        matches.sort(key=lambda x: int(x[0]))
        return [text.strip() for _, text in matches]


class PlamoLocalTranslator(BaseLLMTranslator):
    """
    Adapter targeting local PLaMo 3 Translate models served via llama-server.

    Translates lines sequentially using a bounded conversational history
    window to preserve chronological ordering, prevent dropped lines,
    and maintain dialogue context across subtitle turns.
    """

    def __init__(
        self,
        endpoint_url: str,
        model_name: str = "plamo-3-translate",
        source_lang: str = "ja",
        target_lang: str = "es",
        history_window: int = 8,
        context: str | None = None,
    ):
        self.client = openai.OpenAI(
            base_url=endpoint_url,
            api_key="EMPTY",
        )
        self.model_name = model_name
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.history_window = history_window
        self.context = context

    @staticmethod
    def _normalize_glossary(
        glossary: dict[str, str] | list[dict[str, str]] | None,
    ) -> list[dict[str, str]] | None:
        """
        Converts dictionary format into PLaMo's required list of dicts.
        """
        if not glossary:
            return None
        if isinstance(glossary, dict):
            return [{"source": k, "target": v} for k, v in glossary.items()]
        return glossary

    def _translate_line(
        self,
        text: str,
        history: list[dict[str, str]],
        context: str | None = None,
        glossary: list[dict[str, str]] | None = None,
    ) -> str:
        """
        Translates a single line with bounded history, context, and glossary.
        """
        active_messages = history[-(self.history_window * 2) :] + [
            {"role": "user", "content": text}
        ]

        chat_kwargs = {
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
        }
        active_context = context or self.context
        if active_context:
            chat_kwargs["context"] = active_context

        active_glossary = glossary
        if active_glossary:
            chat_kwargs["glossary"] = active_glossary

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=active_messages,
            temperature=0.0,
            max_tokens=512,
            stop=["<|plamo:tag|>", "<|plamo:bos|>"],
            extra_body={"chat_template_kwargs": chat_kwargs},
        )
        return response.choices[0].message.content.strip()

    def translate_lines(
        self,
        lines: list[str],
        context: str | None = None,
        glossary: dict[str, str] | list[dict[str, str]] | None = None,
    ) -> list[str]:
        """
        Translates dialogue lines sequentially applying glossary rules.
        """
        norm_glossary = self._normalize_glossary(glossary)
        history: list[dict[str, str]] = []
        translations: list[str] = []

        for line in lines:
            clean_text = line.strip()
            if not clean_text:
                translations.append("")
                continue

            translated = self._translate_line(
                text=clean_text,
                history=history,
                context=context,
                glossary=norm_glossary,
            )
            history.append({"role": "user", "content": clean_text})
            history.append({"role": "assistant", "content": translated})
            translations.append(translated)

        return translations

    def translate_chunk(self, prompt: str) -> str:
        """
        Backward-compatible fallback for legacy callers using XML prompts.
        """
        pattern = r"<block id=(\d+)>(.*?)</block>"
        matches = re.findall(pattern, prompt, re.DOTALL)
        if not matches:
            return self._translate_line(prompt.strip(), history=[])

        lines = [text for _, text in matches]
        ctx_match = re.search(r"### CONTEXT ###(.*?)###", prompt, re.DOTALL)
        context = ctx_match.group(1).strip() if ctx_match else None

        translated_lines = self.translate_lines(
            lines=lines,
            context=context,
            glossary=None,
        )
        output_blocks = [
            f"<block id={b_id}>{trans}</block>"
            for (b_id, _), trans in zip(matches, translated_lines)
        ]
        return "### SUBTITLES ###\n" + "\n".join(output_blocks) + "\n### END ###"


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

        is_plamo = "plamo" in local_model.lower()

        if is_plamo:
            target_lang = os.environ.get("LLM_TARGET_LANG", "es")
            source_lang = os.environ.get("LLM_SOURCE_LANG", "ja")
            print(
                f"[LLM] Using Local PLaMo Translator: "
                f"{local_endpoint} ({local_model}) -> {target_lang}"
            )
            return PlamoLocalTranslator(
                endpoint_url=local_endpoint,
                model_name=local_model,
                source_lang=source_lang,
                target_lang=target_lang,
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
