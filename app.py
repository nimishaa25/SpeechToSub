import streamlit as st
import tempfile
import os
from faster_whisper import WhisperModel
import subprocess

st.set_page_config(page_title="AI Transcriber", layout="centered")

st.title("🎙️ AI Video/Audio Transcriber")

uploaded_file = st.file_uploader("Upload a video/audio file", type=["mp4", "mp3", "wav", "m4a"])

def format_timestamp(seconds: float):
    """Convert float seconds to SRT/VTT timestamp format"""
    millis = int((seconds - int(seconds)) * 1000)
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"

if uploaded_file is not None:
    # Save uploaded file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(uploaded_file.read())
        temp_filename = tmp.name

    st.info("⏳ Extracting audio...")

    # Extract audio with ffmpeg
    audio_path = temp_filename + ".wav"
    subprocess.run([
        "ffmpeg", "-i", temp_filename, "-ar", "16000", "-ac", "1",
        "-c:a", "pcm_s16le", audio_path, "-y"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    st.info("⏳ Running transcription...")

    # Load Faster-Whisper model
    model = WhisperModel("medium", device="cpu", compute_type="int8")  # use "cuda" if GPU available

    segments, info = model.transcribe(audio_path, beam_size=5)

    transcript_text = ""
    srt_output = ""
    vtt_output = "WEBVTT\n\n"

    for i, seg in enumerate(segments, start=1):
        start = format_timestamp(seg.start)
        end = format_timestamp(seg.end)

        # TXT
        transcript_text += f"[{seg.start:.2f}s -> {seg.end:.2f}s] {seg.text}\n"

        # SRT
        srt_output += f"{i}\n{start} --> {end}\n{seg.text.strip()}\n\n"

        # VTT
        vtt_output += f"{start.replace(',', '.')} --> {end.replace(',', '.')}\n{seg.text.strip()}\n\n"

    # Show transcript
    st.subheader("Transcript")
    st.text_area("Transcribed Text", transcript_text, height=300)

    # Save files
    txt_path = temp_filename + ".txt"
    srt_path = temp_filename + ".srt"
    vtt_path = temp_filename + ".vtt"

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(transcript_text)

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt_output)

    with open(vtt_path, "w", encoding="utf-8") as f:
        f.write(vtt_output)

    # Download buttons
    with open(txt_path, "rb") as f:
        st.download_button("⬇️ Download Transcript (.txt)", f, file_name="transcript.txt")

    with open(srt_path, "rb") as f:
        st.download_button("⬇️ Download Subtitles (.srt)", f, file_name="subtitles.srt")

    with open(vtt_path, "rb") as f:
        st.download_button("⬇️ Download Subtitles (.vtt)", f, file_name="subtitles.vtt")

    # Cleanup
    os.remove(temp_filename)
    os.remove(audio_path)
