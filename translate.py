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
    glossary: dict[str, str] | list[dict[str, str]] | None = None,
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

        raw_lines = [diag[-1] for diag in chunk_dialogues]
        valid_translation = False
        chunk_translations = []

        for attempt in range(retry_attempts):
            print(
                f"Translating chunk {chunk_idx + 1}/{len(scenes)} "
                f"(Attempt {attempt + 1}/{retry_attempts})..."
            )
            try:
                # clean strings for PLaMo, blocks for Gemini
                results = translator.translate_lines(
                    lines=raw_lines,
                    context=anime_info,
                    glossary=glossary,
                )
            except Exception as e:
                print(f"Translation failed: {e}. Retrying in {initial_retry_delay}s...")
                time.sleep(initial_retry_delay)
                continue

            if len(results) == len(chunk_dialogues):
                chunk_translations = results
                # Save progress block
                saved_blocks = [
                    f"<block id={i}>{t}</block>"
                    for i, t in enumerate(chunk_translations)
                ]
                saved_text = (
                    "### SUBTITLES ###\n" + "\n".join(saved_blocks) + "\n### END ###"
                )
                with open(txt_output_path, "a", encoding="utf-8") as f:
                    f.write(f"\n\n--- CHUNK {chunk_idx} SUCCESS ---\n{saved_text}\n")

                valid_translation = True
                break
            else:
                print(
                    f"Validation failed for chunk {chunk_idx}: "
                    f"Expected {len(chunk_dialogues)} lines, got {len(results)}."
                )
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
