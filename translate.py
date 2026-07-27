import csv
import os
from pathlib import Path
import re
from google.genai import errors
from dotenv import load_dotenv
from validation import validate_translation
import time
from llm_adapter import get_translator_adapter
from subs_processor import get_subtitle_parser

load_dotenv()


def load_existing_progress(txt_path: str) -> dict[int, list[str]]:
    """Reads the progress from the existing .txt file if it exists.

    Args:
        txt_path (str): The path to the .txt translation state file.

    Returns:
        dict[int, list[str]]: A mapping of chunk index to its successfully
                              translated list of subtitle strings.
    """
    if not os.path.exists(txt_path):
        return {}

    with open(txt_path, "r", encoding="utf-8") as f:
        content = f.read()

    chunks_data = {}
    # Split text blocks by our designated success delimiter
    parts = re.split(r"--- CHUNK (\d+) SUCCESS ---", content)

    # re.split with capture groups returns:
    # [pre_text, chunk_idx_1, chunk_content_1, chunk_idx_2, chunk_content_2...]
    if len(parts) > 1:
        for i in range(1, len(parts), 2):
            chunk_idx = int(parts[i])
            chunk_text = parts[i + 1]

            # Parse out XML subtitle blocks within this chunk
            match = re.search(
                r"### SUBTITLES ###(.*?)### END ###",
                chunk_text,
                re.DOTALL,
            )
            if match:
                subs_content = match.group(1).strip()
            else:
                subs_content = chunk_text.strip()

            pattern = r"<block id=(\d+)>(.*?)</block>"
            matches = re.findall(pattern, subs_content, re.DOTALL)
            matches.sort(key=lambda x: int(x[0]))
            chunk_translations = [t.strip() for _, t in matches]
            chunks_data[chunk_idx] = chunk_translations

    return chunks_data


def format_time(seconds: float) -> str:
    """Helper to convert float seconds back to SRT format HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def str_2_csv(
    input_path: str = None,
    output_path: str = None,
    cropping: bool = False,
    num_characters: int = 4,
) -> str:
    """Given the path of a subtitle file, outputs the csv cleaned version.

    Parameters:
        input_path (str): Path of the subtitle file.
        output_path (str): Path to output the CSV file.
        cropping (bool): Includes character column when True.
        num_characters (int): Minimum character length filter for lines.
    """
    if not input_path:
        raise ValueError("input_path must be provided.")

    input_file = Path(input_path)

    with open(input_file, "r", encoding="utf-8") as file:
        lines = file.readlines()

    # Dynamic parsing resolution using our new processor
    parser = get_subtitle_parser(input_file.suffix)
    dialogues = parser.parse_lines(lines)

    filename = input_file.stem
    csv_filename = f"{output_path}/{filename}.csv"
    with open(csv_filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if cropping:
            writer.writerow(["character", "start_time", "end_time", "text"])

            for i in range(len(dialogues)):
                if (
                    len(dialogues[i][2]) > num_characters
                    and (dialogues[i][1] - dialogues[i][0]) > 0.5
                ):
                    blank = [""]
                    blank.extend(dialogues[i])
                    writer.writerow(blank)
        else:
            writer.writerow(["start_time", "end_time", "text"])
            for i in range(len(dialogues)):
                if (
                    len(dialogues[i][2]) > num_characters
                    and (dialogues[i][1] - dialogues[i][0]) > 0.5
                ):
                    writer.writerow(dialogues[i])

    print(f'CSVファイル "{csv_filename}" にデータを保存しました。')
    return csv_filename


def group_by_scenes(dialogues: list) -> dict:
    """Returns a dictionary with lists containing the start and end idx of
    the different scenes to translate the script in blocks for better LLM
    performance. The scenes groups are created by adding subtitles until
    the difference between the end and start time of 2 consequtive lines
    is bigger than the threshold. There is a minium of lines per scene to
    keep the group big enough.

    Args:
        dialogues (list): list containing the start, end times and the text.

    Returns:
        dict: with a idx per scene and a list of 2 elements, the start and end idx.
    """
    if not dialogues:
        return {}

    total_duration = dialogues[-1][1]
    # Target chunk size 12 minutes
    num_chunks = max(1, round(total_duration / 720))
    ideal_duration = total_duration / num_chunks

    scenes = {}
    current_chunk = 0
    start_idx = 0
    min_lines = 50

    for i in range(1, num_chunks):
        target_time = ideal_duration * i

        closest_valid_idx = -1
        min_time_diff = float("inf")

        search_start = start_idx + min_lines
        if search_start >= len(dialogues) - 1:
            break

        for j in range(search_start, len(dialogues) - 1):
            end_current = dialogues[j][1]
            start_next = dialogues[j + 1][0]
            gap = start_next - end_current

            if gap > 2.0:
                time_diff = abs(end_current - target_time)
                if time_diff < min_time_diff:
                    min_time_diff = time_diff
                    closest_valid_idx = j

        # Fallback if no gap > 2s
        if closest_valid_idx == -1:
            for j in range(search_start, len(dialogues) - 1):
                end_current = dialogues[j][1]
                time_diff = abs(end_current - target_time)
                if time_diff < min_time_diff:
                    min_time_diff = time_diff
                    closest_valid_idx = j

        if closest_valid_idx == -1:
            break

        scenes[current_chunk] = [start_idx, closest_valid_idx]
        start_idx = closest_valid_idx + 1
        current_chunk += 1

    scenes[current_chunk] = [start_idx, len(dialogues) - 1]

    return scenes


def translation_2_str(translation: list, dialogues: list, output_path: str) -> str:
    """From a list with elements containing (start_time, end_time, dialogue)
    and a list with the translated contents (dialogue), it generates the
    coresponding str by using the timings of the dialogues but the text of the
    tranlated list. The dialogues are ordered chronologically. It must
    write in disk the srt file to the output_path.

    list elements format is like this:
        start_time,end_time,text
        3.4,7.57,﻿0レイ:王立学院を舞台に0人の王子様との恋を楽しむ

    Returns:
        2
        00:01:42,930 --> 00:01:48,600
        《レイ：魔法とは　この世界における
        最先端技術である。


    Args:
        lines (list, optional): _description_. Defaults to None.

    Returns:
        str: a print of the path for the output file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for i, (start, end, _) in enumerate(dialogues):
            # Fallback to original text if translation list is shorter
            if i < len(translation):
                trans_text = translation[i]
            else:
                trans_text = dialogues[i][2]

            f.write(f"{i + 1}\n")
            f.write(f"{format_time(start)} --> {format_time(end)}\n")
            f.write(f"{trans_text}\n\n")

    print(f"SRT file saved successfully to: {output_path}")
    return output_path


def translate_llm(
    input_path: str,
    output_path: str = None,
    anime_info: str = None,
    timeout: int = 10,
    retry_attempts: int = 3,
    initial_retry_delay: int = 1,
):
    """Transforms the input str to a dialogues list using parse_lines function. Then the
    index and text of the dialogues is passed to the llm for translating the text.
    The output of the llm must be saved as a txt file on the output_path directory
    with the name of the input file (changing the extension) then the tranlation results
    must be parsed to generate an ordered lists with the texts which will be parsed to srt
    afterwards.
    """

    input_file = Path(input_path)

    with open(input_file, "r", encoding="utf-8") as file:
        lines = file.readlines()

    parser = get_subtitle_parser(input_file.suffix)
    dialogues = parser.parse_lines(lines)

    if output_path is None:
        base_name = os.path.splitext(input_path)[0]
        output_path = f"{base_name}_translated.srt"

    txt_output_path = output_path.replace(".srt", ".txt")
    dir_path = os.path.dirname(output_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)

    # Group dialogues into scenes for better LLM context handling
    scenes = group_by_scenes(dialogues)

    existing_progress = load_existing_progress(txt_output_path)

    translator = get_translator_adapter()

    all_translations = []
    full_response_text = ""

    for chunk_idx, (start_idx, end_idx) in scenes.items():
        chunk_dialogues = dialogues[start_idx : end_idx + 1]

        # Resume state
        if chunk_idx in existing_progress:
            chunk_translations = existing_progress[chunk_idx]
            if len(chunk_translations) == len(chunk_dialogues):
                print(
                    f"Chunk {chunk_idx + 1}/{len(scenes)} "
                    "already translated. Resuming..."
                )
                all_translations.extend(chunk_translations)
                continue
            else:
                print(
                    f"Chunk {chunk_idx + 1} has mismatched block count "
                    f"({len(chunk_translations)} vs {len(chunk_dialogues)}). "
                    "Re-translating..."
                )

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

        {anime_info if anime_info else ""}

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

        formatted_dialogues = []
        for i, diag in enumerate(chunk_dialogues):
            formatted_dialogues.append(f"<block id={i}>{diag[-1]}</block>")

        chunk_input = "\n".join(formatted_dialogues)
        final_prompt = f"{prompt}\n### SCRIPT ###\n{chunk_input}\n### END SCRIPT ###\n"

        valid_translation = False
        chunk_translations = []

        for attempt in range(retry_attempts):
            print(
                f"Translating chunk {chunk_idx + 1}/{len(scenes)} "
                f"(Attempt {attempt + 1}/{retry_attempts})..."
            )
            try:
                response_text = translator.translate_chunk(prompt=final_prompt)
            except errors.ServerError as e:
                wait_time = initial_retry_delay * (attempt + 1)
                print(
                    f"Google API Server Error: {e.message}. Retrying in {wait_time}s..."
                )
                time.sleep(wait_time)
                continue
            except errors.ClientError as e:
                # Catch 4xx errors, but only retry transient 429 errors
                status_code = getattr(e, "status_code", None)
                is_429 = (
                    status_code == 429
                    or "429" in str(e)
                    or "RESOURCE_EXHAUSTED" in str(e)
                )
                if is_429:
                    wait_time = initial_retry_delay * (attempt + 2)
                    print(f"Rate limit exceeded (429). Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                else:
                    raise e

            full_response_text += (
                f"\n\n--- CHUNK {chunk_idx} ATTEMPT {attempt + 1} ---\n{response_text}"
            )
            print(response_text)

            match = re.search(
                r"### SUBTITLES ###(.*?)### END ###", response_text, re.DOTALL
            )
            if match:
                subs_content = match.group(1).strip()
            else:
                subs_content = response_text.strip()

            if validate_translation(chunk_dialogues, subs_content):
                pattern = r"<block id=(\d+)>(.*?)</block>"
                matches = re.findall(pattern, subs_content, re.DOTALL)
                matches.sort(key=lambda x: int(x[0]))
                chunk_translations = [text.strip() for _, text in matches]

                # append chunk
                with open(txt_output_path, "a", encoding="utf-8") as f:
                    f.write(f"\n\n--- CHUNK {chunk_idx} SUCCESS ---\n{response_text}\n")

                valid_translation = True
                break
            else:
                print(f"Validation failed for chunk {chunk_idx}. Retrying...")
                time.sleep(initial_retry_delay)

        if not valid_translation:
            print(
                f"Warning: Chunk {chunk_idx} failed validation after "
                f"{retry_attempts} attempts. Using original text."
            )
            chunk_translations = [diag[-1] for diag in chunk_dialogues]

        all_translations.extend(chunk_translations)

    translation_2_str(all_translations, dialogues, output_path)

    return all_translations


if __name__ == "__main__":
    translate_llm(
        input_path=r"oshinoko_35.srt",
    )
