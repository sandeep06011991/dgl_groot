#!/usr/bin/env python3
"""gen_sec1_tables.py -- generate the two Section-1 tables (one per graph) from the
consolidated sweep CSV.

Section 1 compares **gsplit (``split``, k=0) vs DGL, both at a 0% feature cache**.
Each table has GAT and SAGE horizontal sections; within each, a hidden sweep (at L=3)
and a depth sweep (at h=1024), with (L=3, h=1024) the shared pivot. Columns are
PCIe (emulated) and NVLink, each showing DGL, gsplit, and Delta. Every system cell is
``epoch (train)`` seconds where ``train = forward + backward`` (the compute that survives
a perfect feature cache). Delta is gsplit's improvement over DGL, ``+% (+%)`` for
``epoch (train)``, **positive = gsplit faster**.

Quiver rows are filtered OUT of the render (they stay in the CSV; see prompt_monday.md
"remove the mention of quiver"). Missing cells render as \\placeholder; oom/timeout
sentinels render as OOM / t/o with Delta ``--``.

Usage:
    python3 gen_sec1_tables.py                                  # default csv -> tables/
    python3 gen_sec1_tables.py --csv results/sweep_all.csv --outdir tables --k 0
    python3 gen_sec1_tables.py --self-test                      # synthetic CSV, no real data
"""
import argparse
import os
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.realpath(__file__))
DEFAULT_CSV = os.path.join(HERE, "results", "sweep_all.csv")
DEFAULT_OUTDIR = os.path.join(HERE, "tables")

# --- grid (keep in sync with experiment/script/gen_settings.py) ---------------
GRAPHS = ["products", "papers100M"]
MODELS = ["sage", "gat"]
HID_SWEEP = [256, 1024, 4096]
DEPTH_SWEEP = [2, 3, 4]
DEPTH_ANCHOR = 3       # hidden sweep runs at this depth
HID_ANCHOR = 1024      # depth sweep runs at this hidden
HARDWARES = ["pcie_emu", "nvlink"]   # table column order: PCIe then NVLink

GRAPH_LABEL = {"products": ("products", "tab:sec1-products"),
               "papers100M": ("papers100M", "tab:sec1-papers")}
SENTINELS = {"oom": "OOM", "timeout": "t/o"}

# gsplit's hybrid knob: number of redundant (data-parallel) layers. Section 1 is pure split
# parallelism, k=0. sweep_all.csv also holds the hybrid sweeps (k>0, Section 2) at the same
# 0%-cache cells, so gsplit rows MUST be filtered on k or the last-written hybrid row would
# silently replace the k=0 number.
SPLIT_K = 0


def _depth_from_fanouts(s):
    s = str(s).strip().strip("[]")
    return len([x for x in s.replace(" ", "").split(",") if x != ""]) if s else 0


def _cache_gb(s):
    s = str(s).strip().upper().rstrip("B").rstrip("G")
    try:
        return float(s)
    except ValueError:
        return 0.0


def _num(x):
    """float, or None for sentinel/blank."""
    if isinstance(x, str) and x.strip().lower() in SENTINELS:
        return None
    try:
        v = float(x)
        return v
    except (TypeError, ValueError):
        return None


def load_lookup(csv_path, k=SPLIT_K):
    """(graph, hardware, model, depth, hid, system) -> dict(epoch, train, sentinel).

    Keeps only 0%-cache rows of dgl/split (the Section-1 condition), and for split only the
    rows with num_redundant_layers == k; on duplicates the last-written row wins (CSV is
    append-ordered)."""
    lut = {}
    if not os.path.isfile(csv_path):
        return lut
    df = pd.read_csv(csv_path)
    for _, r in df.iterrows():
        system = str(r.get("system"))
        if system not in ("dgl", "split"):
            continue
        if _cache_gb(r.get("cache_size", "0")) != 0.0:
            continue
        if system == "split":
            try:
                row_k = int(r.get("num_redundant_layers", 0) or 0)
            except (TypeError, ValueError):
                row_k = 0
            if row_k != k:
                continue
        try:
            if float(r.get("cache_frac", -1.0)) > 0:
                continue
        except (TypeError, ValueError):
            pass
        key = (str(r.get("graph_name")), str(r.get("hardware")), str(r.get("model")),
               _depth_from_fanouts(r.get("fanouts")), int(r.get("hid_size")), system)
        dur_raw = r.get("duration (s)")
        sentinel = None
        if isinstance(dur_raw, str) and dur_raw.strip().lower() in SENTINELS:
            sentinel = dur_raw.strip().lower()
        epoch = _num(dur_raw)
        fwd, bwd = _num(r.get("forward (s)")), _num(r.get("backward (s)"))
        train = (fwd + bwd) if (fwd is not None and bwd is not None) else None
        lut[key] = {"epoch": epoch, "train": train, "sentinel": sentinel}
    return lut


def _cell(lut, graph, hw, model, depth, hid, system):
    """LaTeX for one system cell: 'epoch (train)', OOM/t/o, or \\placeholder."""
    rec = lut.get((graph, hw, model, depth, hid, system))
    if rec is None:
        return r"\placeholder", None, None
    if rec["sentinel"]:
        return r"\textsc{%s}" % SENTINELS[rec["sentinel"]], None, None
    ep, tr = rec["epoch"], rec["train"]
    if ep is None:
        return r"\placeholder", None, None
    tr_s = f"{tr:.2f}" if tr is not None else "--"
    return f"{ep:.2f} ({tr_s})", ep, tr


def _delta(dgl_v, split_v):
    """gsplit improvement over DGL in %, positive = gsplit faster; None if not computable."""
    if dgl_v is None or split_v is None or dgl_v == 0:
        return None
    return 100.0 * (dgl_v - split_v) / dgl_v


def _delta_cell(dgl_ep, split_ep, dgl_tr, split_tr):
    de, dt = _delta(dgl_ep, split_ep), _delta(dgl_tr, split_tr)
    if de is None:
        return "--"
    dt_s = f"{dt:+.0f}\\%" if dt is not None else "--"
    return f"${de:+.0f}\\%\\,({dt_s})$"


def _data_cells(lut, graph, model, depth, hid):
    """The 6 data cells for one (depth,hid): PCIe DGL/gsplit/Delta, NVLink DGL/gsplit/Delta."""
    cells = []
    for hw in HARDWARES:
        dgl_s, dgl_ep, dgl_tr = _cell(lut, graph, hw, model, depth, hid, "dgl")
        spl_s, spl_ep, spl_tr = _cell(lut, graph, hw, model, depth, hid, "split")
        cells += [dgl_s, spl_s, _delta_cell(dgl_ep, spl_ep, dgl_tr, spl_tr)]
    return cells


def emit_table(lut, graph):
    name, label = GRAPH_LABEL[graph]
    nh, nd = len(HID_SWEEP), len(DEPTH_SWEEP)
    total = nh + nd
    L = []
    L.append(r"% AUTO-GENERATED by defense_latex/gen_sec1_tables.py -- do not edit by hand.")
    L.append(r"\begin{table}[!htb]")
    L.append(r"\centering")
    # Previous caption (kept for reference; reworded 2026-12-01 after advisor review -- "LLM-heavy",
    # and "the compute that survives a perfect feature cache" was unclear):
    #   Epoch time (s), with the FP + BP time (forward + backward passes) in parentheses --- the
    #   compute that survives a perfect feature cache. $\Delta$ is Gsplit's improvement over DGL, ...
    #   Two single-axis ablations per model crossing at the default (L, h) --- the value spanned
    #   (multirow) in each block: a hidden sweep at L, then a depth sweep at h. Gsplit runs at a 0%
    #   feature cache; PCIe is emulated via NCCL_P2P_DISABLE=1. Features random.
    # Draft caption of 2026-12-01 (kept for reference), replaced by the title/settings/results form:
    #   Gsplit vs. DGL on <graph>. Each cell gives the epoch time in seconds and, in parentheses, the
    #   forward + backward (FP + BP) time, i.e. the epoch time without sampling and feature loading.
    #   Delta is Gsplit's speedup over DGL (positive: Gsplit is faster). Within each model, the first
    #   three rows vary the hidden size h at L layers, and the last three vary L at h. No feature cache.
    L.append(r"\caption{\textbf{Performance of Gsplit vs.\ DGL on %s.}" % name)
    L.append(r"\emph{Settings:} hidden size $h$ and number of layers $L$.")
    L.append(r"\emph{Performance:} epoch time (s), with the training time (forward and backward passes) in parentheses.")
    L.append(r"$\Delta$: Gsplit's performance relative to DGL (positive: Gsplit is faster).}")
    L.append(r"\label{%s}" % label)
    L.append(r"\setlength{\tabcolsep}{4pt}")
    # Fit to text width (the 9-col grid overflows otherwise) and center.
    L.append(r"\resizebox{\textwidth}{!}{%")
    # cols: Model | h | L | PCIe(DGL,gsplit,D) | NVLink(DGL,gsplit,D) -- full vertical rules.
    L.append(r"\begin{tabular}{|l|c|c|r|r|r|r|r|r|}")
    L.append(r"\hline")
    L.append(r"\multicolumn{3}{|c|}{} & \multicolumn{3}{c|}{\textbf{PCIe}} & \multicolumn{3}{c|}{\textbf{NVLink}} \\")
    L.append(r"\cline{4-9}")
    L.append(r"\textbf{Model} & $\mathbf{h}$ & $\mathbf{L}$ & DGL & Gsplit & $\Delta$ & DGL & Gsplit & $\Delta$ \\")
    L.append(r"\hline")
    for model in MODELS:
        up = model.upper()
        # block 1 -- hidden sweep at the default depth; the L column is the fixed default (multirow).
        for i, h in enumerate(HID_SWEEP):
            c_model = r"\multirow{%d}{*}{\textbf{%s}}" % (total, up) if i == 0 else ""
            c_L = r"\multirow{%d}{*}{$%d$}" % (nh, DEPTH_ANCHOR) if i == 0 else ""
            cells = _data_cells(lut, graph, model, DEPTH_ANCHOR, h)
            L.append(" & ".join([c_model, "$%d$" % h, c_L] + cells) + r" \\")
        L.append(r"\cline{2-9}")
        # block 2 -- depth sweep at the default hidden; the h column is the fixed default (multirow).
        for j, d in enumerate(DEPTH_SWEEP):
            c_h = r"\multirow{%d}{*}{$%d$}" % (nd, HID_ANCHOR) if j == 0 else ""
            cells = _data_cells(lut, graph, model, d, HID_ANCHOR)
            L.append(" & ".join(["", c_h, "$%d$" % d] + cells) + r" \\")
        L.append(r"\hline")
    L.append(r"\end{tabular}%")
    L.append(r"}")
    L.append(r"\end{table}")
    return "\n".join(L) + "\n"


def write_tables(csv_path, outdir, k=SPLIT_K):
    lut = load_lookup(csv_path, k=k)
    os.makedirs(outdir, exist_ok=True)
    out = {}
    for graph in GRAPHS:
        slug = "products" if graph == "products" else "papers100M"
        path = os.path.join(outdir, f"sec1_{slug}.tex")
        with open(path, "w") as f:
            f.write(emit_table(lut, graph))
        out[graph] = path
    return out


def _synthetic_csv(path):
    cols = ["graph_name", "hardware", "system", "model", "fanouts", "hid_size",
            "cache_size", "cache_frac", "duration (s)", "forward (s)", "backward (s)"]
    rows = []
    for graph in GRAPHS:
        for hw in HARDWARES:
            for model in MODELS:
                for (depth, hid) in [(DEPTH_ANCHOR, h) for h in HID_SWEEP] + \
                                    [(d, HID_ANCHOR) for d in DEPTH_SWEEP]:
                    fan = "[" + ", ".join(["15"] * depth) + "]"
                    base = 0.5 + 0.0003 * hid + 0.1 * depth
                    for system, mult in (("dgl", 1.0), ("split", 0.9)):
                        rows.append([graph, hw, system, model, fan, hid, "0G", -1.0,
                                     round(base * mult, 3), round(base * mult * 0.4, 3),
                                     round(base * mult * 0.2, 3)])
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser(description="generate the two Section-1 tables")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR)
    ap.add_argument("--k", type=int, default=SPLIT_K,
                    help="gsplit num_redundant_layers to tabulate (Section 1 = 0, pure split)")
    ap.add_argument("--self-test", action="store_true", help="synthetic CSV -> tables, then print")
    args = ap.parse_args()

    if args.self_test:
        d = tempfile.mkdtemp(prefix="sec1_selftest_")
        csv = os.path.join(d, "synthetic.csv")
        _synthetic_csv(csv)
        out = write_tables(csv, d)
        for g, p in out.items():
            print(f"--- {g}: {p} ---")
            print(open(p).read())
        return

    out = write_tables(args.csv, args.outdir, k=args.k)
    for g, p in out.items():
        print(f"wrote {g:11s} -> {p}")


if __name__ == "__main__":
    main()
