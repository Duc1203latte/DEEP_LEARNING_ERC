"""Listening check sheet: one row per demo sentence of the evaluation runs, with the true MELD utterance it overlaps
most, so a person can listen to the clip and mark whether the transcript and the speaker are right.

    python scripts/make_listening_sheet.py outputs/demo_eval/demo_videos_true.json
"""
import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    report = json.loads(a.report.read_text(encoding="utf-8"))
    out = a.out or a.report.with_name("listening_sheet.csv")
    cols = ["video", "start", "end", "demo_speaker", "demo_text", "demo_emotion", "meld_speaker", "meld_text",
            "meld_emotion", "transcript_ok (y/n)", "speaker_ok (y/n)", "note"]
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for v in report["videos"]:
            res = json.loads(Path(v["emotion_result"]).read_text(encoding="utf-8"))
            for u in res["utterances"]:
                ov = [max(0, min(u["end"], t["end"]) - max(u["start"], t["start"])) for t in v["per_utterance"]]
                t = v["per_utterance"][max(range(len(ov)), key=ov.__getitem__)] if ov and max(ov) > 0 else {}
                w.writerow({"video": v["video"], "start": round(u["start"], 2), "end": round(u["end"], 2),
                            "demo_speaker": u["speaker"], "demo_text": u["text"], "demo_emotion": u["emotion"],
                            "meld_speaker": t.get("speaker", ""), "meld_text": t.get("text", ""),
                            "meld_emotion": t.get("true", "")})
    print(out)


if __name__ == "__main__":
    main()
