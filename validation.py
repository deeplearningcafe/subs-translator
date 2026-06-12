import re


def validate_translation(original_dialogues: list, translated_text: str) -> bool:
    """
    Validates if the translated text has the same number of blocks as the
    original dialogues and ensures no subtitles were merged.

    Args:
        original_dialogues (list): The original parsed dialogues.
        translated_text (str): The raw text output from the LLM.

    Returns:
        bool: True if valid, False otherwise.
    """
    pattern = r"<block id=(\d+)>(.*?)</block>"
    matches = re.findall(pattern, translated_text, re.DOTALL)

    if len(matches) != len(original_dialogues):
        print(
            f"Validation failed: Expected {len(original_dialogues)} blocks, "
            f"but found {len(matches)}."
        )
        return False

    for i, (block_id, text) in enumerate(matches):
        if int(block_id) != i:
            print(f"Validation failed: Expected block id {i}, but found {block_id}.")
            return False

        if not text.strip():
            print(f"Validation failed: Block id {i} has empty text.")
            return False

    return True
