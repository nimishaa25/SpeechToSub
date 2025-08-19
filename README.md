# AI Video Transcript Generator (Local, Offline)

This starter lets you transcribe **video or audio** files to **.txt**, **.srt**, **.vtt**, and **.json** using faster-whisper (CTranslate2) locally.
It uses your CPU or GPU (CUDA) if available and requires **ffmpeg** to extract/convert audio.

## Quick Start

1) Install Python 3.9+ (3.10 recommended).  
2) Install ffmpeg (CLI must be on PATH):
   - Windows: Chocolatey → `choco install ffmpeg` (Admin PowerShell) or download a static build and add to PATH.
   - macOS: Homebrew → `brew install ffmpeg`
   - Linux: your package manager, e.g. `sudo apt-get install ffmpeg` (Debian/Ubuntu)
3) Create & activate a virtual environment (recommended):
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```
4) Install Python deps:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

```bash
python transcribe.py "path/to/your/video_or_audio.mp4" --model medium --device auto --srt --vtt --json
```

Outputs are saved next to your input file, e.g.:
- `yourfile.transcript.txt`
- `yourfile.transcript.srt` (if `--srt`)
- `yourfile.transcript.vtt` (if `--vtt`)
- `yourfile.transcript.json` (if `--json`)

### Common Flags

- `--model`: whisper model name, e.g. `tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3`. Default: `medium`
- `--device`: `auto`, `cpu`, or `cuda`. Default: `auto`
- `--language`: ISO code like `en`, `hi`, `mr`, or leave blank to auto-detect
- `--vad`: enable voice activity detection to reduce hallucinations on silence
- `--beam-size`: decoding beams (higher = better but slower). Default: 5
- `--translate`: translate non-English speech to English (`--task translate`)
- `--num-workers`: workers for decoding; tune for performance

## Notes

- GPU: A 6–8 GB VRAM GPU comfortably runs `medium`. Use `small`/`base` for low VRAM; `large-v3` is highest quality but heavy.
- Very long videos: this script streams and chunking is handled internally by faster-whisper; ffmpeg pre-converts audio to mono 16kHz.
- Speaker labels (diarization) require extra steps (e.g., whisperX + pyannote).

## Upgrades (Optional)

- **Diarization (speaker labels)**: use whisperX. You'll need a HuggingFace token for pyannote diarization models.
- **Timestamps per word**: whisperX can align to word-level.
- **Web UI**: wrap this with Streamlit or FastAPI for uploads and history.
- **Subtitles styling**: generate `.ass` (Advanced SubStation Alpha) for rich styling.
- **Summaries**: run transcripts through a summarizer/keyword extractor.
