"""Make waveform MP4s from real MELD utterance WAVs (one video per dialogue), with the true
speaker, text and emotion of every utterance in a JSON next to each video.

The WAVs come from the data-preparation step (meld_project/work/wav/<split>/dia{d}_utt{u}.wav).
Nothing is synthesized: each video is the dialogue's real utterances played back to back.

    python scripts/make_demo_videos.py --wav-root ../meld_project/work/wav --split test --count 5
"""
import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
import pandas as pd
import soundfile as sf


def pick(frame, count, min_emotions):
    """Dialogues with real audio for every utterance, 2-4 speakers, 20-60 s, several emotions."""
    chosen = []
    for did, d in frame.groupby("dialogue_id", sort=True):
        if (6 <= len(d) <= 16 and d.has_audio.all() and 2 <= d.speaker.nunique() <= 4
                and 20 <= d.duration.sum() <= 60 and d.emotion.nunique() >= min_emotions):
            chosen.append(int(did))
        if len(chosen) == count:
            break
    return chosen


def make(data_root, wav_root, split, count, output, min_emotions):
    frame = pd.read_csv(data_root / f"{split}_utterances.csv")
    output.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    made = []
    for did in pick(frame, count, min_emotions):
        arrays, truth, offset = [], [], 0.0
        for row in frame[frame.dialogue_id == did].sort_values("utt_id").itertuples():
            audio, sr = sf.read(wav_root / split / f"dia{did}_utt{row.utt_id}.wav", dtype="float32")
            assert sr == 16000, sr
            arrays.append(audio)
            end = offset + len(audio) / sr
            truth.append({"start": round(offset, 3), "end": round(end, 3), "speaker": row.speaker,
                          "text": row.text_clean, "emotion": row.emotion, "utt_id": int(row.utt_id)})
            offset = end
        target = output / f"{split}_dialogue_{did}"
        sf.write(target.with_suffix(".wav"), np.concatenate(arrays), 16000, subtype="PCM_16")
        subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(target.with_suffix(".wav")),
                        "-filter_complex", "[0:a]showwaves=s=960x540:mode=line:rate=10:colors=0x38bdf8,format=yuv420p[v]",
                        "-map", "[v]", "-map", "0:a", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                        "-movflags", "+faststart", str(target.with_suffix(".mp4"))],
                       check=True, capture_output=True, timeout=180)
        target.with_suffix(".wav").unlink()
        target.with_suffix(".json").write_text(json.dumps({
            "kind": f"Waveform video of the real MELD {split} utterances of one dialogue, played back to back; not the episode video",
            "split": split, "dialogue_id": did, "duration": round(offset, 3), "utterances": truth},
            ensure_ascii=False, indent=2), encoding="utf-8")
        made.append({"video": target.with_suffix(".mp4").name, "dialogue_id": did, "duration": round(offset, 1),
                     "utterances": len(truth), "speakers": len({t["speaker"] for t in truth}),
                     "emotions": sorted({t["emotion"] for t in truth})})
    assert len(made) == count, f"only {len(made)} dialogues match the filter"
    print(json.dumps(made, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path("data/meld_processed"))
    p.add_argument("--wav-root", type=Path, required=True)
    p.add_argument("--split", default="test", choices=["train", "dev", "test"])
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--min-emotions", type=int, default=3)
    p.add_argument("--output", type=Path, default=Path("outputs/demo_videos"))
    a = p.parse_args()
    make(a.data_root, a.wav_root, a.split, a.count, a.output, a.min_emotions)
