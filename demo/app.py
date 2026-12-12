"""Gradio demo: video -> per-utterance emotions, per speaker, over time.

  python -m demo.app                  # http://127.0.0.1:7860
  python -m demo.app --share --auth user:pass   # temporary public link (Gradio tunnel), password-protected
  python -m demo.app --host 0.0.0.0 --auth user:pass   # other machines on the same LAN
  python -m demo.app --config configs/demo.yaml --port 7861

Tabs: transcript coloured by emotion (click a row to replay that clip), emotions over time per speaker,
emotion share per speaker, speaker renaming, downloads (emotion_result.json, emotions.csv).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from demo.pipeline import EMOTIONS, DemoPipeline, resolve  # noqa: E402

# Display order (legend, stacks) and colours. Validated with the dataviz palette checker: adjacent pairs pass the
# colour-blind separation and normal-vision floors; neutral is grey on purpose (no emotion). Yellow and orange are
# below 3:1 contrast on white, so every chart has hover labels and the transcript table repeats the emotion as text.
ORDER = ["neutral", "joy", "sadness", "surprise", "fear", "disgust", "anger"]
COLORS = {"neutral": "#8c8c8c", "joy": "#f2a600", "sadness": "#257de0", "surprise": "#f47230",
          "fear": "#6a4ce2", "disgust": "#008a17", "anger": "#ec4647"}
VI = {"neutral": "trung tính", "joy": "vui", "sadness": "buồn", "surprise": "ngạc nhiên",
      "fear": "sợ", "disgust": "ghê tởm", "anger": "giận"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# Gradio renders dataframes in a monospace font by default; use the page font for the transcript.
CSS = ".table td, .table th, .table span { font-family: var(--font) !important; }"
COLUMNS = ["#", "Thời gian", "Người nói", "Câu", "Cảm xúc", "Tin cậy", "Đổi cảm xúc?"]
assert set(ORDER) == set(EMOTIONS)


def fmt_time(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def tint(hex_color, alpha=0.22):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def names_of(result, names):
    return {s: (names or {}).get(s) or s for s in speakers_of(result)}


def speakers_of(result):
    seen = []
    for u in result["utterances"]:
        if u["speaker"] not in seen:
            seen.append(u["speaker"])
    return seen


# ---------- views ----------

def transcript_frame(result, names):
    n = names_of(result, names)
    rows = []
    for u in result["utterances"]:
        shift = "" if u["shift_prob"] is None else ("có" if u["shift_prob"] >= 0.5 else "") + f" ({u['shift_prob']:.0%})"
        rows.append({"#": u["index"] + 1, "Thời gian": f"{fmt_time(u['start'])}–{fmt_time(u['end'])}",
                     "Người nói": n[u["speaker"]], "Câu": u["text"],
                     "Cảm xúc": f"{u['emotion']} ({VI[u['emotion']]})", "Tin cậy": f"{u['confidence']:.0%}",
                     "Đổi cảm xúc?": shift.strip()})
    df = pd.DataFrame(rows, columns=COLUMNS)
    emo = [u["emotion"] for u in result["utterances"]]

    def style_row(row):
        bg = f"background-color: {tint(COLORS[emo[row.name]])}; color: {TEXT}"
        return [bg if c in ("Cảm xúc", "Câu") else "" for c in row.index]

    return df.style.apply(style_row, axis=1) if len(df) else df


def timeline_figure(result, names):
    """Swimlane: one row per speaker, one bar per utterance from start to end, coloured by emotion."""
    n = names_of(result, names)
    lanes = [n[s] for s in speakers_of(result)]
    fig = go.Figure()
    for e in ORDER:
        us = [u for u in result["utterances"] if u["emotion"] == e]
        if not us:
            continue
        fig.add_bar(
            orientation="h", y=[n[u["speaker"]] for u in us], base=[u["start"] for u in us],
            x=[max(u["end"] - u["start"], 0.15) for u in us], name=f"{e} ({VI[e]})",
            marker=dict(color=COLORS[e], line=dict(color="#ffffff", width=2), cornerradius=4),
            customdata=[[u["index"] + 1, fmt_time(u["start"]), fmt_time(u["end"]), u["confidence"], u["text"][:90]] for u in us],
            hovertemplate=(f"<b>{e}</b> %{{customdata[3]:.0%}}<br>câu %{{customdata[0]}}, %{{customdata[1]}}–%{{customdata[2]}}"
                           "<br>%{customdata[4]}<extra></extra>"))
    fig.update_layout(
        barmode="overlay", height=120 + 70 * max(1, len(lanes)), margin=dict(l=10, r=10, t=40, b=40),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font=dict(color=TEXT, size=13),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text=""), bargap=0.35,
        xaxis=dict(title=dict(text="thời gian (giây)", font=dict(color=MUTED)), gridcolor=GRID, zeroline=False,
                   tickfont=dict(color=MUTED)),
        yaxis=dict(categoryorder="array", categoryarray=lanes[::-1], tickfont=dict(color=TEXT)),
        hoverlabel=dict(bgcolor="#ffffff", font=dict(color=TEXT)))
    return fig


def share_figure(result, names):
    """100% stacked bar per speaker: share of their utterances in each emotion."""
    n = names_of(result, names)
    spk = speakers_of(result)
    counts = {s: {e: 0 for e in ORDER} for s in spk}
    for u in result["utterances"]:
        counts[u["speaker"]][u["emotion"]] += 1
    total = {s: max(1, sum(counts[s].values())) for s in spk}
    fig = go.Figure()
    for e in ORDER:
        vals = [counts[s][e] / total[s] for s in spk]
        if not any(vals):
            continue
        fig.add_bar(orientation="h", y=[n[s] for s in spk], x=vals, name=f"{e} ({VI[e]})",
                    marker=dict(color=COLORS[e], line=dict(color="#ffffff", width=2)),
                    customdata=[[counts[s][e], total[s]] for s in spk],
                    hovertemplate=f"<b>{e}</b> %{{x:.0%}} (%{{customdata[0]}}/%{{customdata[1]}} câu)<extra>%{{y}}</extra>")
    fig.update_layout(
        barmode="stack", height=120 + 60 * max(1, len(spk)), margin=dict(l=10, r=10, t=40, b=40),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font=dict(color=TEXT, size=13),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, traceorder="normal"), bargap=0.35,
        xaxis=dict(tickformat=".0%", range=[0, 1], gridcolor=GRID, tickfont=dict(color=MUTED)),
        yaxis=dict(categoryorder="array", categoryarray=[n[s] for s in spk][::-1]),
        hoverlabel=dict(bgcolor="#ffffff", font=dict(color=TEXT)))
    return fig


def summary_md(result, names):
    us = result["utterances"]
    n = names_of(result, names)
    lines = [f"**{len(us)} câu**, **{len(n)} người nói**, video dài {result['duration']:.1f} giây. "
             f"Thời gian xử lý: tách người nói + chuyển giọng nói thành chữ {result['timing'].get('steps_1_4_seconds', 0):.1f} s, "
             f"cảm xúc {result['timing']['emotion_seconds']:.1f} s.",
             f"Mô hình: `{result['model']}`."]
    if not us:
        lines.append(f"⚠️ {result.get('warning') or 'Không nhận dạng được lời thoại.'}")
        return "\n\n".join(lines)
    rows = []
    for s in speakers_of(result):
        mine = [u for u in us if u["speaker"] == s]
        top = max(ORDER, key=lambda e: sum(u["emotion"] == e for u in mine))
        shifts = sum(1 for u in mine if u["shift_prob"] is not None and u["shift_prob"] >= 0.5)
        rows.append(f"| {n[s]} | {len(mine)} | {top} ({VI[top]}) | {shifts} |")
    lines.append("| Người nói | Số câu | Cảm xúc nhiều nhất | Số lần đổi cảm xúc (dự đoán) |\n| --- | --- | --- | --- |\n" + "\n".join(rows))
    flagged = sum(1 for u in us if u.get("ambiguous_speaker") or u.get("unassigned_speaker"))
    if flagged:
        lines.append(f"{flagged} câu có người nói chưa chắc chắn (nhiều người nói chồng hoặc `UNKNOWN`): nên nghe lại.")
    return "\n\n".join(lines)


def names_frame(result, names):
    return pd.DataFrame([[s, (names or {}).get(s, "")] for s in speakers_of(result)], columns=["Mã người nói", "Tên hiển thị"])


def views(result, names):
    return (summary_md(result, names), transcript_frame(result, names), timeline_figure(result, names),
            share_figure(result, names))


def cut_clip(video, start, end, out):
    import imageio_ffmpeg

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y", "-ss", f"{max(0.0, start - 0.2):.2f}",
           "-i", str(video), "-t", f"{end - start + 0.4:.2f}", "-c:v", "libx264", "-preset", "ultrafast",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, capture_output=True, check=True, timeout=120)
    return str(out)


# ---------- app ----------

def build(pipe, examples):
    with gr.Blocks(title="SECNet: cảm xúc trong hội thoại", css=CSS) as app:
        state = gr.State(None)        # emotion result dict
        names = gr.State({})          # speaker id -> display name
        gr.Markdown("# SECNet: nhận diện cảm xúc trong hội thoại\n"
                    "Tải lên một video hội thoại tiếng Anh (tối đa 10 phút). Demo tách người nói, chuyển giọng nói "
                    "thành chữ, ghép câu, rồi SECNet dự đoán cảm xúc của từng câu. Mô hình được train trên phim "
                    "*Friends* (MELD), nên kết quả trên video khác chỉ mang tính minh họa.")
        with gr.Row():
            with gr.Column(scale=3):
                video = gr.Video(label="Video", sources=["upload"], height=320)
                if examples:
                    # waveform videos start on a black frame, so name each thumbnail
                    gr.Examples(examples=[[str(p)] for p in examples], inputs=[video], example_labels=[p.stem for p in examples],
                                label="Video mẫu (âm thanh thật của MELD dev/test, hình là sóng âm)")
            with gr.Column(scale=2):
                n_spk = gr.Dropdown(["Tự động", "1", "2", "3", "4", "5", "6"], value="Tự động", label="Số người nói",
                                    info="Biết trước số người thì chọn, tách người nói sẽ chính xác hơn.")
                run_btn = gr.Button("Phân tích cảm xúc", variant="primary")
                summary = gr.Markdown()
                files = gr.File(label="Tải kết quả", file_count="multiple", interactive=False)
        with gr.Tabs():
            with gr.Tab("Lời thoại"):
                gr.Markdown("Bấm vào một dòng để phát lại đúng đoạn đó.")
                with gr.Row():
                    table = gr.Dataframe(value=pd.DataFrame(columns=COLUMNS), interactive=False, wrap=True, scale=3,
                                         column_widths=["4%", "12%", "13%", "33%", "14%", "9%", "15%"])
                    clip = gr.Video(label="Đoạn đã chọn", autoplay=True, interactive=False, scale=1, height=260)
            with gr.Tab("Cảm xúc theo thời gian"):
                gr.Markdown("Mỗi hàng là một người nói, mỗi thanh là một câu (từ lúc bắt đầu đến lúc kết thúc), "
                            "tô màu theo cảm xúc dự đoán. Rê chuột lên thanh để xem câu và độ tin cậy.")
                timeline = gr.Plot(show_label=False)
            with gr.Tab("Tỉ lệ cảm xúc"):
                gr.Markdown("Tỉ lệ số câu theo từng cảm xúc của mỗi người nói. Rê chuột để xem số câu.")
                share = gr.Plot(show_label=False)
            with gr.Tab("Đổi tên người nói"):
                gr.Markdown("Điền tên vào cột **Tên hiển thị** (ví dụ SPEAKER_00 → Ross), rồi bấm **Áp dụng**.")
                names_df = gr.Dataframe(headers=["Mã người nói", "Tên hiển thị"], interactive=True,
                                        col_count=(2, "fixed"))
                apply_btn = gr.Button("Áp dụng tên")

        def analyse(path, n, progress=gr.Progress()):
            if not path:
                raise gr.Error("Chưa có video.")
            progress(0.1, desc="Tách âm thanh, tách người nói, chuyển giọng nói thành chữ…")
            try:
                result = pipe.run(path, None if n == "Tự động" else int(n))
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            progress(0.9, desc="Vẽ kết quả…")
            out = [result["emotion_result_path"], str(Path(result["emotion_result_path"]).with_name("emotions.csv"))]
            return (result, {}, *views(result, {}), names_frame(result, {}), out, None)

        run_btn.click(analyse, [video, n_spk], [state, names, summary, table, timeline, share, names_df, files, clip])

        def rename(result, df):
            if result is None:
                raise gr.Error("Chưa có kết quả.")
            new = {str(r["Mã người nói"]): str(r["Tên hiển thị"]).strip() for _, r in df.iterrows()
                   if str(r["Tên hiển thị"]).strip() and str(r["Tên hiển thị"]).strip().lower() != "nan"}
            return (new, *views(result, new))

        apply_btn.click(rename, [state, names_df], [names, summary, table, timeline, share])

        def play(result, evt: gr.SelectData):
            if result is None or evt is None:
                return None
            i = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            u = result["utterances"][int(i)]
            out = Path(result["emotion_result_path"]).with_name(f"clip_{u['index']:03d}.mp4")
            if not out.exists():
                cut_clip(result["video"], u["start"], u["end"], out)
            return str(out)

        table.select(play, [state], [clip])
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a temporary public Gradio link")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = reachable from other machines on the LAN")
    ap.add_argument("--auth", default=None, help="user:password required to open the app (use with --share/--host)")
    ap.add_argument("--no_warmup", action="store_true", help="load models on the first video instead of at start")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    pipe = DemoPipeline(args.config)
    if not args.no_warmup:
        print("loading emotion model:", pipe.emotion.description, flush=True)
        if pipe.emotion.featurizer is not None:
            pipe.emotion.featurizer.warm_up()
    ex_dir = resolve(pipe.cfg.get("examples_dir") or "outputs/demo_examples/examples")
    examples = sorted(ex_dir.glob("*.mp4")) if ex_dir.is_dir() else []
    app = build(pipe, examples)
    auth = tuple(args.auth.split(":", 1)) if args.auth else None
    if (args.share or args.host != "127.0.0.1") and auth is None:
        print("warning: the app is reachable by others without a password (add --auth user:password)", flush=True)
    app.queue(default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, share=args.share, auth=auth, inbrowser=False,
        allowed_paths=[pipe.cfg["output_dir"], str(ex_dir)])


if __name__ == "__main__":
    main()
