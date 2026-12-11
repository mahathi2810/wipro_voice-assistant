"""Turn results/*.json into results/summary.md (tables) and results/*.png (charts).

    python -m bench.report
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

# Categorical slots 1-3 of the reference palette (CVD-validated; orange and aqua are
# under 3:1 contrast on white, so every chart is also direct-labelled and tabled)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#c9c9c9"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1.0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight",
    "legend.frameon": False,
})


def load(name: str):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def ref_line(ax, x, label, vertical=True, bottom=False):
    if vertical:
        ax.axvline(x, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.annotate(label, (x, 0.0 if bottom else 1.0), xycoords=("data", "axes fraction"),
                    xytext=(4, 3 if bottom else -2), textcoords="offset points",
                    va="bottom" if bottom else "top", ha="left", color=INK2, fontsize=9)
    else:
        ax.axhline(x, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)


def title(fig, text, sub):
    from matplotlib.transforms import offset_copy
    fig.text(0.0, 1.0, text, fontsize=12, fontweight="bold", color=INK, ha="left", va="bottom",
             transform=offset_copy(fig.transFigure, fig=fig, y=22, units="points"))
    fig.text(0.0, 1.0, sub, fontsize=9.5, color=INK2, ha="left", va="bottom",
             transform=offset_copy(fig.transFigure, fig=fig, y=6, units="points"))


# ------------------------------------------------------------------ charts
def chart_ttfab(lat: dict, path: Path) -> None:
    turns = [t for t in lat["turns"] if t["client_ttfab_ms"] is not None]
    rows = [("General questions", lambda t: t["kind"] == "chat"),
            ("Visual, object already shown", lambda t: t["mode"] == "settled"),
            ("Visual, object shown as asked", lambda t: t["mode"] == "fresh")]
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    rng = np.random.default_rng(0)
    xmax = 3000
    for i, (name, f) in enumerate(rows):
        xs = np.array([t["client_ttfab_ms"] for t in turns if f(t)])
        if not len(xs):
            continue
        y = len(rows) - 1 - i + rng.uniform(-0.13, 0.13, len(xs))
        ax.scatter(np.minimum(xs, xmax), y, s=30, color=BLUE, edgecolors="white", linewidths=1.2, zorder=3, alpha=0.9)
        over = int((xs > xmax).sum())
        if over:
            ax.annotate(f"+{over} above {xmax / 1000:g} s (max {xs.max() / 1000:.1f} s)", (xmax, len(rows) - 1 - i),
                        xytext=(-4, -14), textcoords="offset points", ha="right", va="center", fontsize=8, color=INK2)
        med = float(np.median(xs))
        ax.plot([med, med], [len(rows) - 1 - i - 0.28, len(rows) - 1 - i + 0.28], color=INK, lw=2, zorder=4)
        ax.annotate(f"median {med:.0f} ms", (med, len(rows) - 1 - i + 0.3), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=INK)
    ref_line(ax, 500, "500 ms target", bottom=True)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_ylim(-0.75, len(rows) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("time to first audio after the user stops speaking (ms, measured at the client)")
    ax.set_xlim(0, xmax * 1.02)
    title(fig, "Time to first audio", f"{len(turns)} spoken turns, {lat['engines'].get('llm', '')}; "
          "one dot per turn, bar = median")
    fig.savefig(path)
    plt.close(fig)


def chart_breakdown(lat: dict, path: Path) -> None:
    """Median milestones of general-question turns relative to the end of speech."""
    tl = [t["timeline"] for t in lat["turns"] if t["kind"] == "chat" and t.get("timeline")]

    def med(k):
        v = [x[k] for x in tl if x.get(k) is not None]
        return float(np.median(v)) if v else None

    m = {k: med(k) for k in ("vad_stop", "asr_done", "llm_request", "llm_first_token", "first_chunk",
                             "audio_ready", "commit", "first_audio")}
    stages = [
        ("VAD hears the pause", 0, m["vad_stop"]),
        ("Speech recognition", m["vad_stop"], m["asr_done"]),
        ("LLM first token", m["llm_request"], m["llm_first_token"]),
        ("First phrase complete", m["llm_first_token"], m["first_chunk"]),
        ("Speech synthesis", m["first_chunk"], m["audio_ready"]),
        ("Turn-end confirmed (endpoint)", m["vad_stop"], m["commit"]),
        ("First audio sent", min(m["first_audio"], max(m["audio_ready"], m["commit"])), m["first_audio"]),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 3.1))
    for i, (name, a, b) in enumerate(stages):
        y = len(stages) - 1 - i
        if a is None or b is None:
            continue
        color = MUTED if name.startswith("Turn-end") else BLUE
        ax.barh(y, max(b - a, 2), left=a, height=0.5, color=color, zorder=3)
        ax.annotate(f"{b:.0f}", (b, y), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK2)
    ref_line(ax, 500, "500 ms target")
    ax.set_yticks(range(len(stages)), [s[0] for s in stages][::-1])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(560, max(b for _, _, b in stages if b is not None) * 1.12))
    ax.set_xlabel("ms after the user's last word (median of general-question turns)")
    title(fig, "Where the time goes",
          "Recognition, LLM and TTS run speculatively during the endpoint wait (grey), so they overlap it")
    fig.savefig(path)
    plt.close(fig)


def chart_bargein(b: dict, path: Path) -> None:
    rows = b["trials"]
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    series = [("Server: generation cancelled", "cancel_ms", BLUE, 1),
              ("Client: interrupt received", "client_interrupt_ms", ORANGE, 0)]
    for name, key, color, y in series:
        xs = np.array([r[key] for r in rows if r.get(key) is not None])
        if not len(xs):
            continue
        jitter = np.random.default_rng(y).uniform(-0.12, 0.12, len(xs))
        ax.scatter(xs, y + jitter, s=30, color=color, edgecolors="white", linewidths=1.2, zorder=3)
        med = float(np.median(xs))
        ax.plot([med, med], [y - 0.26, y + 0.26], color=INK, lw=2, zorder=4)
        ax.annotate(f"median {med:.0f} ms", (med, y + 0.28), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5)
    ref_line(ax, 150, "150 ms target")
    ax.set_yticks([0, 1], ["Client: interrupt received", "Server: generation cancelled"])
    ax.set_ylim(-0.55, 1.65)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(200, max((r.get("client_interrupt_ms") or 0) for r in rows) * 1.15))
    ax.set_xlabel("ms after the user starts speaking over the agent")
    title(fig, "Barge-in", f"{len(rows)} interruptions of a long answer; one dot per interruption")
    fig.savefig(path)
    plt.close(fig)


def chart_vad(v: dict, path: Path) -> None:
    rows = [r for r in v["conditions"] if r["snr_db"] is not None]
    snrs = sorted({r["snr_db"] for r in rows}, reverse=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for det, color, label in (("silero", BLUE, "Silero VAD (used)"), ("energy", ORANGE, "Energy baseline")):
        ys = [np.mean([r["f1"] for r in rows if r["detector"] == det and r["snr_db"] == s]) for s in snrs]
        if any(np.isnan(ys)):
            continue
        ax.plot(snrs, ys, color=color, lw=2, solid_capstyle="round", zorder=3)
        ax.scatter(snrs, ys, s=36, color=color, edgecolors="white", linewidths=1.5, zorder=4)
        ax.annotate(f"{label}  {ys[-1]:.2f}", (snrs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9)
    ax.set_xlim(max(snrs) + 1, min(snrs) - 9)
    ax.set_xticks(snrs, [f"{s:.0f} dB" for s in snrs])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("frame F1")
    ax.set_xlabel("signal-to-noise ratio (white, pink and cafe noise averaged)")
    title(fig, "Voice activity detection under noise", "25 utterances per condition, louder noise to the right")
    fig.savefig(path)
    plt.close(fig)


def chart_frames(fr: dict, path: Path) -> None:
    names = {"every_frame": "Every frame (5 fps)", "uniform_1fps": "Uniform 1 fps",
             "uniform_0.2fps": "Uniform 0.2 fps", "adaptive": "Adaptive keyframes (ours)"}
    rows = fr["summary"]
    fig, ax = plt.subplots(figsize=(7.5, 2.5))
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        color = BLUE if r["strategy"] == "adaptive" else MUTED
        ax.barh(y, r["images_per_min"], height=0.5, color=color, zorder=3)
        ax.annotate(f"{r['images_per_min']:g}/min   recall {r['event_recall'] * 100:.0f}%",
                    (r["images_per_min"], y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(4, 2000)
    ax.set_xticks([5, 10, 50, 100, 500, 1000], ["5", "10", "50", "100", "500", "1,000"])
    ax.minorticks_off()
    ax.set_yticks(range(len(rows)), [names[r["strategy"]] for r in rows][::-1])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("images sent to the vision model per minute (log scale)")
    title(fig, "Visual token budget", "4-minute scripted webcam sessions, 3 seeds; recall = held objects captured")
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------ tables
def fmt(x, unit=""):
    return "–" if x is None else f"{x:g}{unit}"


def md_stats(name, s):
    if not s:
        return f"| {name} | – | – | – | – | – | – |"
    return (f"| {name} | {s['n']} | {s['p50']:.0f} | {s['p90']:.0f} | {s['p95']:.0f} | {s['max']:.0f} | "
            f"{s.get('under_500ms', s.get('under_150ms', 0)) * 100:.0f}% |")


def main() -> None:
    out = ["# Benchmark results", "", "Generated by `python -m bench.report` from the JSON files in this folder.", ""]
    for name in sorted(RES.glob("latency_*.json")):
        lat = json.loads(name.read_text())
        s = lat["summary"]
        profile = lat["profile"]
        out += [f"## Latency and accuracy - profile `{profile}` ({lat['engines'].get('llm')})", "",
                f"{s['turns']} spoken turns over {lat['reps']} passes, {lat['duration_s']} s of real-time audio. "
                f"Engines: {', '.join(f'{k}={v}' for k, v in lat['engines'].items())}.", "",
                "| TTFAB (client, ms) | n | p50 | p90 | p95 | max | < 500 ms |", "|---|---|---|---|---|---|---|",
                md_stats("all turns", s["ttfab_client"]), md_stats("general questions", s["ttfab_client_chat"]),
                md_stats("visual, object already shown", s["ttfab_client_visual_settled"]),
                md_stats("visual, object shown while asking", s["ttfab_client_visual_fresh"]),
                md_stats("server-side (all)", s["ttfab_server"]), "",
                "| Accuracy | |", "|---|---|",
                f"| general questions with a known answer | {fmt(s['accuracy_chat'] and round(s['accuracy_chat'] * 100), '%')} |",
                f"| visual, object already shown | {fmt(s['accuracy_visual_settled'] and round(s['accuracy_visual_settled'] * 100), '%')} |",
                f"| visual, object shown while asking | {fmt(s['accuracy_visual_fresh'] and round(s['accuracy_visual_fresh'] * 100), '%')} |",
                f"| transcripts exactly right | {round(s['asr_exact'] * 100)}% |",
                f"| turns opened with an acknowledgement | {s['acknowledged']} |",
                f"| speculative pipeline used (hit) | {round(s['speculation_hit_rate'] * 100)}% |", "",
                "Median stage times, general questions (ms): " +
                ", ".join(f"{k.replace('_ms', '')} {fmt(v)}" for k, v in s["stage_p50_ms"].items()), ""]
        if profile == "speed":
            chart_ttfab(lat, RES / "ttfab.png")
            chart_breakdown(lat, RES / "ttfab_breakdown.png")
            out += ["![TTFAB](ttfab.png)", "", "![Breakdown](ttfab_breakdown.png)", ""]
    b = load("bargein.json")
    if b:
        s = b["summary"]
        out += ["## Barge-in", "", "| ms after the user starts talking | n | p50 | p90 | p95 | max | < 150 ms |",
                "|---|---|---|---|---|---|---|",
                md_stats("VAD detects speech (server)", s["detect_ms"]),
                md_stats("generation cancelled, interrupt queued (server)", s["cancel_ms"]),
                md_stats("LLM stream + TTS thread ended (server)", s["generation_stopped_ms"]),
                md_stats("interrupt received (client)", s["client_interrupt_ms"]),
                md_stats("client confirmed playback stopped", s["client_stop_ms"]), "",
                f"Audio packets of a cancelled answer that still reached the client: **{s['late_packets_total']}**. "
                f"Interjection transcribed as the next turn: {s['interjection_transcribed']}/{s['trials']}. "
                f"Still generating when interrupted: {s['generating_at_interrupt']}/{s['trials']}.", ""]
        if s.get("echo"):
            out += ["| speaker echo in the mic | agent speech | false barge-ins |", "|---|---|---|"]
            out += [f"| {e['echo_db']:g} dB | {e['agent_speech_s']} s | {e['false_interrupts']} |" for e in s["echo"]]
            out += [""]
        chart_bargein(b, RES / "bargein.png")
        out += ["![Barge-in](bargein.png)", ""]
    v = load("vad.json")
    if v:
        out += ["## Voice activity detection", "",
                "| detector | noise | SNR | F1 | precision | recall | detected | onset ms | endpoint ms | false starts |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for r in v["conditions"]:
            out.append(f"| {r['detector']} | {r['noise']} | {fmt(r['snr_db'])} | {r['f1']:.3f} | {r['precision']:.3f} | "
                       f"{r['recall']:.3f} | {r['detected']}/{r['utterances']} | {fmt(r['onset_ms_median'])} | "
                       f"{fmt(r['endpoint_ms_median'])} | {r['false_starts']} |")
        out += ["", "| detector | noise only (-35 dBFS) | false starts / min |", "|---|---|---|"]
        out += [f"| {r['detector']} | {r['noise']} | {r['false_starts_per_min']} |" for r in v["noise_only"]]
        chart_vad(v, RES / "vad_f1.png")
        out += ["", "![VAD](vad_f1.png)", ""]
    fr = load("frames.json")
    if fr:
        out += ["## Frame filtering", "", f"Tokens per image: {fr['tokens_per_image']} (448x336, Qwen-style patches).", "",
                "| strategy | frames analysed / min | images to VLM / min | tokens / min | event recall | "
                "latency (s, median) | blurred | redundant | hand-passes kept |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in fr["summary"]:
            out.append(f"| {r['strategy']} | {r['frames_analyzed_per_min']} | {r['images_per_min']} | "
                       f"{r['tokens_per_min']:,} | {r['event_recall'] * 100:.0f}% | {fmt(r['latency_s_median'])} | "
                       f"{r['blurred_share'] * 100:.0f}% | {r['redundant_share'] * 100:.0f}% | {r['hand_passes_kept']} |")
        chart_frames(fr, RES / "frames.png")
        out += ["", "![Frames](frames.png)", ""]
    (RES / "summary.md").write_text("\n".join(out))
    print(f"wrote {RES / 'summary.md'} and charts")


if __name__ == "__main__":
    main()
