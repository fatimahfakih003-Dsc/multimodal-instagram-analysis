"""Format Arabic text and Whisper segment timestamps."""
import wave


def wrap(text, limit):
    words = text.split()
    return "\n".join(" ".join(words[i:i+limit]) for i in range(0, len(words), limit))


def timestamp(ms, separator="."):
    seconds, fraction = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{fraction:03}"


def transcribe(model, chunks, words, timed):
    lines, cues = [], []
    frames = 0
    missing = 0
    for i, chunk in enumerate(chunks, 1):
        print(f"Transcribing part {i} of {len(chunks)}", flush=True)
        with wave.open(str(chunk)) as audio:
            offset = round(frames * 1000 / 16000)
            frames += audio.getnframes()
            end = round(frames * 1000 / 16000)
        response = model.transcribe_audio(str(chunk))
        text = response.get("prediction", response)["transcription"].strip()
        if text:
            lines.append(wrap(text, words))
        if not timed:
            continue
        segments = response.get("segments") or []
        if text and not segments:
            missing += 1
        for idx, segment in enumerate(segments):
            phrase = segment["text"].strip()
            if not phrase:
                continue
            a, b = segment.get("timestamp") or (None, None)
            if a is not None and b is None and idx == len(segments)-1:
                print("Estimated the last caption end from the chunk boundary.", flush=True)
                b = (end-offset)/1000
            if a is None or b is None:
                missing += 1
                continue
            start = max(offset, offset + round(a * 1000))
            stop = min(end, offset + round(b * 1000))
            if stop <= start:
                missing += 1
                continue
            cues.append((start, stop, phrase))
    return "\n".join(lines) + "\n", cues, missing


def subtitles(cues, kind):
    sep = "," if kind == "srt" else "."
    out = [] if kind == "srt" else ["WEBVTT", ""]
    for i, (a, b, text) in enumerate(cues, 1):
        if kind == "srt":
            out.append(str(i))
        out.extend([f"{timestamp(a, sep)} --> {timestamp(b, sep)}",
                    wrap(text, 8), ""])
    return "\n".join(out) + "\n"
