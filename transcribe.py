import argparse
import os
import subprocess
import faster_whisper

def extract_audio(input_file, output_file="output.wav"):
    """Extracts audio as mono 16kHz WAV for Whisper"""
    command = [
        "ffmpeg", "-y", "-i", input_file,
        "-ac", "1",          # mono
        "-ar", "16000",      # 16kHz
        output_file
    ]
    subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return output_file

def transcribe_audio(audio_file, model_name="medium", output_dir="."):
    """Runs Faster-Whisper transcription"""
    model = faster_whisper.WhisperModel(model_name, device="auto")

    segments, info = model.transcribe(audio_file, beam_size=5)

    txt_path = os.path.join(output_dir, "transcription.txt")
    srt_path = os.path.join(output_dir, "transcription.srt")
    vtt_path = os.path.join(output_dir, "transcription.vtt")

    # Write plain text transcript
    with open(txt_path, "w", encoding="utf-8") as f_txt:
        for segment in segments:
            f_txt.write(segment.text.strip() + " ")

    # Write SRT
    with open(srt_path, "w", encoding="utf-8") as f_srt:
        for i, segment in enumerate(segments, start=1):
            start = format_timestamp(segment.start)
            end = format_timestamp(segment.end)
            f_srt.write(f"{i}\n{start} --> {end}\n{segment.text.strip()}\n\n")

    # Write VTT
    with open(vtt_path, "w", encoding="utf-8") as f_vtt:
        f_vtt.write("WEBVTT\n\n")
        for segment in segments:
            start = format_timestamp(segment.start, vtt=True)
            end = format_timestamp(segment.end, vtt=True)
            f_vtt.write(f"{start} --> {end}\n{segment.text.strip()}\n\n")

    print(f"✅ Transcription complete:\nTXT: {txt_path}\nSRT: {srt_path}\nVTT: {vtt_path}")

def format_timestamp(seconds, vtt=False):
    """Formats timestamps for SRT/VTT"""
    ms = int((seconds - int(seconds)) * 1000)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if vtt:
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
    else:
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Input video/audio file")
    parser.add_argument("--model", default="medium", help="Whisper model (tiny, base, small, medium, large-v2)")
    parser.add_argument("--output_dir", default=".", help="Output directory")
    args = parser.parse_args()

    wav_file = extract_audio(args.input)
    transcribe_audio(wav_file, model_name=args.model, output_dir=args.output_dir)
