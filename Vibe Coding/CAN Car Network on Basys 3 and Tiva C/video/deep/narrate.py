"""Speaks video/deep/script.json with Piper and writes one Ogg/Opus file per line plus durations.json."""
import json, pathlib, subprocess, wave
here = pathlib.Path(__file__).resolve().parent; V = next(p for p in (here.parents[1] / ".tools/piper", here.parents[2] / "motor-hil/.tools/piper") if p.exists()); out = {}
for s in json.loads((here / "script.json").read_text()):
    out[s["id"]] = []
    for k, line in enumerate(s["lines"]):
        w = here / "audio/t.wav"
        subprocess.run([str(V / "piper"), "--model", str(V / "en_US-lessac-medium.onnx"), "--length_scale", "1.08", "--sentence_silence", "0.35", "--output_file", str(w)], input=line.replace("Ömer", "Omer").encode(), check=True, capture_output=True)
        with wave.open(str(w)) as q: out[s["id"]].append(round(q.getnframes() / q.getframerate(), 3))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(w), "-c:a", "libopus", "-b:a", "48k", str(here / f"audio/{s['id']}_{k}.ogg")], check=True); w.unlink()
(here / "durations.json").write_text(json.dumps(out, indent=1)); print(sum(map(sum, out.values())) / 60, "minutes")
