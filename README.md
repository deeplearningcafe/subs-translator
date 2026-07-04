# LLM Subtitle Translator

Python app designed to translate subtitle files (`.srt`, `.vtt`) using Large Language Models (LLMs). This project is optimized for translating Japanese media to Spanish while maintaining strict timing integrity and context-aware translations.


## 🔄 Workflow & Integration
This script is the "translation engine" designed to work in tandem with the [Netflix Custom Subtitles Extension](https://codeberg.org/aipracticecafe/netflix-custom-subtitles).

1. **Download:** Use the Chrome Extension to extract the official `.vtt` or `.srt` subtitles from the player.
2. **Translate:** Run this Python script to generate a high-quality Spanish translation using Gemini/LLMs.
3. **Reproduce:** Upload the resulting `.srt` file back into the Chrome Extension to watch your content with custom, high-fidelity translations.

## 🚀 Features
- **Context-Aware Translation:** Instead of translating line-by-line (which loses meaning), the script groups subtitles into "scenes" (approx. 12-minute chunks) so the LLM understands the narrative flow.
- **Strict Timing Integrity:** Uses an XML-style blocking system (`<block id=X>`) to force the LLM to maintain a 1:1 ratio between original and translated lines, preventing "merged" subtitles that break sync.
- **Format Support:** Seamlessly handles both `.srt` and Netflix-style `.vtt` files.
- **Robust Validation:** Includes a validation layer that checks if the LLM hallucinated, skipped lines, or altered block IDs before saving.
- **Text Normalization:** Uses `neologdn` and `demoji` to clean Japanese text, ensuring the LLM receives the most "readable" input.

## 🛠 Installation

1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
3. Create a `.env` file and add your Gemini API Key or Local LLM:
   ```env
   # Define this to prioritize local translation
   LLM_LOCAL_ENDPOINT=http://localhost:8080/v1
   LLM_MODEL_NAME=unsloth/Devstral-Small-2-24B-Instruct-2512
   # if local llm not provided default to gemini
   GEMINI_API_KEY=your_api_key_here
   ```

## 📖 Usage
Currently, the script is executed via the command line:
```python
python translate.py
```
*Note: Ensure your input file (e.g., `oshinoko_35.srt`) is in the project root or update the path in `translate.py`.*

## 🗺 Roadmap (TODOs)
- [X] **Local Translation:** Integration with `llama-cpp` to allow 100% offline translation using local GGUF models.
- [ ] **User Interface:** To allow easy file uploads and target language selection without touching code.
- [ ] **Batch Processing:** Ability to translate entire seasons in one command.

## Disclaimer
**Educational Purposes Only:** This project was created to provide language learners a simple way to translate subtitles using LLMs. I am not responsible of the usage of the program nor I own any data related with the subtitles.

## Author

[aipracticecafe-codeberg](https://codeberg.org/aipracticecafe)
[aipracticecafe-github](https://github.com/deeplearningcafe)

## License

This project is licensed under the `MIT` license. Details are in the [LICENSE](LICENSE.txt) file. I don't own the subtitles data.
