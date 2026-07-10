import re
from abc import ABC, abstractmethod
import demoji
import neologdn


def convert_time(timestamp: str) -> float:
    """Convert SRT/VTT timestamps (HH:MM:SS,mmm or HH:MM:SS.mmm) to float seconds.

    Parameters:
        timestamp (str): Timestring from subtitle file.

    Returns:
        float: Normalized timing in seconds.
    """
    # Replace VTT separator
    timestamp = timestamp.replace(".", ",")
    parts = timestamp.split(",")
    hours_mins_secs = parts[0].split(":")
    milliseconds = parts[1]

    hours = float(hours_mins_secs[0])
    minutes = float(hours_mins_secs[1])
    seconds = float(hours_mins_secs[2])

    total_seconds = hours * 3600 + minutes * 60 + seconds + float(milliseconds) / 1000.0
    return total_seconds


def convert_ass_time(timestamp: str) -> float:
    """Convert ASS format timestamp (H:MM:SS.cs) to float seconds.

    Parameters:
        timestamp (str): Timestring from ASS event line.

    Returns:
        float: Normalized timing in seconds.
    """
    parts = timestamp.split(":")
    hours = float(parts[0])
    minutes = float(parts[1])
    seconds_parts = parts[2].split(".")
    seconds = float(seconds_parts[0])
    centiseconds = float(seconds_parts[1]) if len(seconds_parts) > 1 else 0.0

    total_seconds = hours * 3600 + minutes * 60 + seconds + (centiseconds / 100.0)
    return total_seconds


def extract_main_text(line: str, remove_brackets: bool = False) -> str:
    """Clean and normalize subtitle line contents.

    Parameters:
        line (str): Raw string slice.
        remove_brackets (bool): Removes parenthetical text if True.

    Returns:
        str: Lowercase, emoji-free normalized text.
    """
    text = line.strip()
    text = list(filter(lambda x: x != "", text))
    text = "".join(text)

    text = text.translate(
        str.maketrans({"\n": "", "\t": "", "\r": "", "\u3000": "", "《": "", "》": ""})
    )

    text = re.sub(r"https?://[\w/:%#$&\?~\.=\+\-]+", "", text)
    text = demoji.replace(string=text, repl="")
    text = neologdn.normalize(text)
    text = text.lower()

    if remove_brackets:
        pattern = r"\([^()]*\)"
        text = re.sub(pattern, "", text)

    return text


def clean_ass_formatting(text: str) -> str:
    """Strip layout tags and structural text separators from ASS files.

    Parameters:
        text (str): Raw dialogue block text.

    Returns:
        str: Cleared plain text line.
    """
    # Remove drawing and override styling instructions (e.g. {\pos(960,960)})
    text = re.sub(r"\{[^}]*\}", "", text)
    # Standardize forced layout spaces and newline flags
    text = text.replace("\\N", " ").replace("\\n", " ")
    text = text.replace("\\h", " ")
    return text


class BaseSubtitleParser(ABC):
    """Abstract interface defining the contract for subtitle parsers."""

    @abstractmethod
    def parse_lines(self, lines: list[str]) -> list[tuple[float, float, str]]:
        """Parse raw lines and return a list of dialogues.

        Parameters:
            lines (list[str]): The raw lines of the subtitle file.

        Returns:
            list[tuple[float, float, str]]: A list of tuples containing
                (start_time, end_time, dialogue_text).
        """
        pass


class SrtSubtitleParser(BaseSubtitleParser):
    """Parser targeting SRT files."""

    def parse_lines(self, lines: list[str]) -> list[tuple[float, float, str]]:
        """
        str format is like this:
            2
            00:01:42,930 --> 00:01:48,600
            《レイ：魔法とは　この世界における
            最先端技術である。
        Returns:
            start_time,end_time,text
            3.4,7.57,レイ:王立学院を舞台に0人の王子様との恋を楽しむ
        """

        dialogues = []
        start_time = None
        end_time = None
        current_dialogue = []

        for line in lines:
            line = line.strip()

            if line.isdigit():
                if start_time is not None and end_time is not None:
                    dialogues.append((start_time, end_time, "".join(current_dialogue)))
                    current_dialogue = []

            elif "-->" in line:
                start, end = line.split("-->")
                start_time = convert_time(start.strip())
                end_time = convert_time(end.strip())

            elif line:
                current_dialogue.append(extract_main_text(line))

        if start_time is not None and end_time is not None:
            dialogues.append((start_time, end_time, "".join(current_dialogue)))

        return dialogues


class VttSubtitleParser(BaseSubtitleParser):
    """Parser targeting VTT files."""

    def parse_lines(self, lines: list[str]) -> list[tuple[float, float, str]]:
        dialogues = []
        start_time = None
        end_time = None
        current_dialogue = []
        start_parsing = False

        for line in lines:
            line = line.strip()

            # Skip VTT header until the first subtitle
            if not start_parsing:
                if line == "1":
                    start_parsing = True
                else:
                    continue

            if line.isdigit():
                if start_time is not None and end_time is not None:
                    dialogue_str = "".join(current_dialogue)
                    dialogues.append((start_time, end_time, dialogue_str))
                    current_dialogue = []

            elif "-->" in line:
                start, end = line.split("-->")
                start = start.strip()
                end = end.strip().split(" ")[0]
                start_time = convert_time(start)
                end_time = convert_time(end)

            elif line:
                cleaned_line = re.sub(r"<[^>]+>", "", line)
                cleaned_line = cleaned_line.replace("&lrm;", "")
                current_dialogue.append(extract_main_text(cleaned_line))

            if start_time is not None and end_time is not None:
                dialogue_str = "".join(current_dialogue)
                dialogues.append((start_time, end_time, dialogue_str))

        return dialogues


class AssSubtitleParser(BaseSubtitleParser):
    """Parser targeting ASS (Advanced SubStation Alpha) files."""

    def parse_lines(self, lines: list[str]) -> list[tuple[float, float, str]]:
        dialogues = []

        for line in lines:
            line = line.strip()
            if line.startswith("Dialogue:"):
                _, content = line.split(":", 1)
                parts = content.split(",", 9)
                if len(parts) == 10:
                    start_str = parts[1].strip()
                    end_str = parts[2].strip()
                    raw_text = parts[9]

                    start_time = convert_ass_time(start_str)
                    end_time = convert_ass_time(end_str)

                    # Extract text content by stripping styles
                    cleaned_text = clean_ass_formatting(raw_text)
                    final_text = extract_main_text(cleaned_text)

                    dialogues.append((start_time, end_time, final_text))

        return dialogues


def get_subtitle_parser(extension: str) -> BaseSubtitleParser:
    """Factory function returning the corresponding SubtitleParser.

    Parameters:
        extension (str): The subtitle file extension (e.g. '.srt', '.vtt').

    Returns:
        BaseSubtitleParser: Concrete subtitle parser instance.
    """
    ext = extension.lower().strip()
    if ext == ".srt":
        return SrtSubtitleParser()
    elif ext == ".vtt":
        return VttSubtitleParser()
    elif ext in (".ass", ".ssa"):
        return AssSubtitleParser()
    else:
        raise ValueError(f"Unsupported subtitle extension: {extension}")
