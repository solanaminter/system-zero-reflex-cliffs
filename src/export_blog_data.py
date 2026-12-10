"""Export executed results into blog/src/data/experimentData.json.

Everything is copied or derived from results/*.json. The only extra computation is
mapping each streamed token index to the telemetry frame (and timestamp) it belongs
to, using the real Qwen2.5 tokenizer, so the Three.js replay can place the Reflex
commit on the kinematic timeline.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "blog" / "src" / "data" / "experimentData.json"
FIG_OUT = ROOT / "blog" / "public" / "figures"


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in ("values", "std")}
    return round(o, 5) if isinstance(o, float) else o


def token_frame_map(text_lines, n_tokens, tokenizer):
    """Return, for each of the first n_tokens tokens, the index of its text line."""
    text = "\n".join(text_lines)
    enc = tokenizer.encode(text, add_special_tokens=False)
    bounds, pos = [], 0
    for line in text_lines:
        pos += len(line)
        bounds.append(pos)
        pos += 1
    line_of = []
    for start, _ in enc.offsets[:n_tokens]:
        li = next((i for i, b in enumerate(bounds) if start <= b), len(bounds) - 1)
        line_of.append(li)
    return line_of


def main():
    exp = json.load(open(RES / "experiment_results.json"))
    traj = json.load(open(RES / "threejs_trajectories.json"))

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(hf_hub_download(exp["models"]["qwen2.5-3b"]["hf_id"], "tokenizer.json"))

    for t in traj["trajectories"]:
        line_of = token_frame_map(t["text_lines"], t["n_tokens"], tok)
        t["n_tokens_full"] = len(tok.encode("\n".join(t["text_lines"]), add_special_tokens=False).ids)
        # line 0 is the system header; line i>=1 is telemetry frame i-1
        token_frame = [max(-1, li - 1) for li in line_of]
        # stream clock: telemetry line i (frame i-1) finishes arriving at frame time t_{i-1};
        # tokens inside a line arrive uniformly over the preceding 0.2 s frame interval.
        dt = t["frames"][1]["t"] - t["frames"][0]["t"]
        counts = {li: line_of.count(li) for li in set(line_of)}
        seen, token_time = {}, []
        for li in line_of:
            seen[li] = seen.get(li, 0) + 1
            token_time.append(round((li - 1) * dt + (seen[li] / counts[li] - 1) * dt, 4))
        t["frames_visible"] = max(token_frame) + 1
        L = t["n_tokens"]
        t["sample_tokens"] = [int(round(i * (L - 1) / 23)) for i in range(24)]
        t["sample_time"] = [token_time[i] for i in t["sample_tokens"]]
        for tr in t["lambda_traces"].values():
            ci = min(L, tr["commit_token"]) - 1
            tr["commit_frame"] = token_frame[ci]
            tr["commit_time"] = token_time[ci]

    summary = {"meta": exp["meta"], "models": {}}
    for mk, m in exp["models"].items():
        mm = {k: m[k] for k in ("hf_id", "n_layers", "d_model", "ms_per_token")}
        mm["benchmarks"] = strip(m["benchmarks"])
        summary["models"][mk] = mm
    summary["trajectories"] = traj["trajectories"]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(OUT, "w"), separators=(",", ":"))
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "figures").iterdir():
        shutil.copy(f, FIG_OUT / f.name)
    pdf = ROOT / "paper" / "main.pdf"
    if pdf.exists():
        shutil.copy(pdf, ROOT / "blog" / "public" / "main.pdf")
    print(f"wrote {OUT} ({OUT.stat().st_size/1e3:.0f} kB)")
    for t in traj["trajectories"]:
        print(t["traj_id"], t["label_name"], t["regime"], "visible frames", t["frames_visible"],
              "full tokens", t["n_tokens_full"],
              {k: (v["pred_name"], v["commit_token"], v["commit_time"]) for k, v in t["lambda_traces"].items()})


if __name__ == "__main__":
    main()
