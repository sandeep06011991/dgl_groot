#!/usr/bin/env python3
"""gen_hybrid_table.py -- lay out the gsplit-hybrid ablation as a PER-GRAPH table.

For every Section-1 ablation cell (graph x model x interconnect x (L,h)) we compare the
baseline full-split gsplit (system=split, k=0) against the two hybrid families and report,
per cell, the SINGLE FASTEST variant found in each family:

  baseline gsplit : system=split, k=0                       (from the sec1 rows)
  best DP         : min over system=split, k = 1 .. L-1     (k leading data-parallel layers)
  pipeline        : system=gsplit_pipepar, k = 0 ONLY (pure, fully non-redundant pipeline).
                    k>0 pipeline rows mix pipeline with the DP hybrid, so they are NOT
                    candidates for this column; they stay in hybrid_ablation.csv.
  Delta           : improvement of the fastest hybrid over baseline gsplit
                    (POSITIVE = hybrid faster), as per-epoch (training).

"Best" here is purely mechanical (the minimum measured per-epoch time) -- it is a readout
of the data, NOT an analytical claim. Every individual variant (all k) is also written to
results/hybrid_ablation.csv so nothing is hidden and missing points can be spotted by hand.

Times are per-epoch seconds with training-only (forward+backward) in parentheses. A family
whose every variant hit a sentinel is shown as that sentinel (e.g. OOM) -- the sentinel is
kept, never dropped.

Layout (matches sec1 per-graph style): one table per graph, Model multirow, the (L,h)
ablation cells with L/h multirow over the two interconnect (PCIe / NVLink) rows.

Preliminary observations (user-supplied, flagged "to verify") are emitted as notes under
each graph's table; edit OBSERVATIONS below.

Outputs:
  results/hybrid_ablation.csv        long format, EVERY variant (one row per graph,model,L,h,hw,system,k)
  tables/hybrid_<graph>.tex          per-graph LaTeX table (only graphs that have hybrid rows)

Usage: python3 gen_hybrid_table.py [--csv results/sweep_all.csv]
"""
import argparse
import csv
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.realpath(__file__))
DEFAULT_CSV = os.path.join(HERE, "results", "sweep_all.csv")
ABLATION_CELLS = [(3, 256), (3, 1024), (3, 4096), (2, 1024), (4, 1024)]  # sec1 order
HW_ORDER = ["pcie_emu", "nvlink"]
HW_LABEL = {"pcie_emu": "PCIe", "nvlink": "NVLink"}
SENTINELS = {"timeout": "t/o", "oom": "OOM"}

# Preliminary observations to print under each graph's table. User will verify these.
# Keyed by graph name; value is a list of (short) LaTeX lines.
OBSERVATIONS = {
    "papers100M": [
        r"\textbf{DP hybrid (\texttt{split}, $k>0$)} beats baseline Gsplit in 19 of 20 cells "
        r"(exception: GAT NVLink $L{=}2$, $-4.6\%$); the largest interior $k$ ($k{=}L{-}1$) is "
        r"its fastest variant in 18 of 20. Largest gains on \textbf{PCIe + deep/wide} "
        r"(SAGE PCIe $L{=}4$: $+33.8\%$; $L{=}3,h{=}1024$: $+29.7\%$).",
        r"\textbf{Pure pipeline} is slower than baseline Gsplit "
        r"in all 20 cells ($-69.9\%$ to $-4.6\%$); closest at $L{=}3,h{=}4096$ on NVLink.",
    ],
    "products": [
        r"\textbf{DP hybrid} beats baseline Gsplit in 18 of 20 cells (exceptions: GAT NVLink "
        r"$L{=}2$, $-6.0\%$; $L{=}4,h{=}1024$, $-1.1\%$); $k{=}L{-}1$ is its fastest variant "
        r"in 19 of 20. Largest gains on \textbf{PCIe + deep/wide} (SAGE PCIe "
        r"$L{=}3,h{=}4096$: $+38.9\%$; $L{=}4$: $+33.4\%$).",
        r"\textbf{Pure pipeline} is slower than baseline Gsplit in all 20 cells "
        r"($-40.5\%$ to $-8.7\%$); closest at $L{=}3,h{=}4096$ on NVLink.",
    ],
}


def depth_of(s):
    s = str(s).strip().strip("[]")
    return len([x for x in s.replace(" ", "").split(",") if x != ""]) if s else 0


def num(x):
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in SENTINELS or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def cache_gb(s):
    s = str(s).strip().upper().rstrip("B").rstrip("G")
    try:
        return float(s)
    except ValueError:
        return 0.0


def is_zero_cache(r):
    if cache_gb(r.get("cache_size", "0")) != 0.0:
        return False
    try:
        if float(r.get("cache_frac", -1) or -1) > 0:
            return False
    except ValueError:
        pass
    return True


def hybrid_label(system, k):
    if system == "split":
        return "gsplit" if k == 0 else f"DP k{k}"
    if system == "gsplit_pipepar":
        return "pipe" if k == 0 else f"pipe+DP k{k}"
    return f"{system} k{k}"


def load_rows(csv_path):
    """Return list of per-variant dicts for split/gsplit_pipepar at 0% cache in the grid."""
    out = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if r.get("system") not in ("split", "gsplit_pipepar"):
                continue
            if not is_zero_cache(r):
                continue
            L = depth_of(r.get("fanouts"))
            try:
                h = int(r.get("hid_size"))
            except (TypeError, ValueError):
                continue
            if (L, h) not in ABLATION_CELLS:
                continue
            try:
                k = int(r.get("num_redundant_layers", 0) or 0)
            except ValueError:
                k = 0
            dur = r.get("duration (s)")
            fwd, bwd = num(r.get("forward (s)")), num(r.get("backward (s)"))
            train = (fwd + bwd) if (fwd is not None and bwd is not None) else None
            sent = next((v for kk, v in SENTINELS.items()
                         if str(dur).strip().lower() == kk), None)
            out.append(dict(graph=r.get("graph_name"), model=r.get("model"),
                            hw=r.get("hardware"), L=L, h=h, system=r.get("system"), k=k,
                            hybrid=hybrid_label(r.get("system"), k),
                            epoch=num(dur), train=train, sentinel=sent))
    return out


def et(epoch, train):
    """format 'epoch (train)'."""
    e = f"{epoch:.2f}" if epoch is not None else "--"
    t = f"{train:.2f}" if train is not None else "--"
    return f"{e} ({t})"


def pct(new, base):
    return 100.0 * (base - new) / base if (new is not None and base) else None


def best_of(variants):
    """pick the fastest (min epoch) non-sentinel variant; else report the sentinel."""
    ok = [v for v in variants if v["epoch"] is not None]
    if ok:
        return min(ok, key=lambda v: v["epoch"]), None
    if variants:
        # all sentinel -> report the (first) sentinel label
        s = next((v["sentinel"] for v in variants if v["sentinel"]), None)
        return None, (s or "--")
    return None, None  # family absent entirely


# ------------------------------------------------------------------ CSV (all variants)
def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["graph", "model", "L", "h", "interconnect", "system",
                    "k", "hybrid", "epoch_s", "train_s", "status"])
        for r in sorted(rows, key=lambda x: (x["graph"], x["model"], x["L"], x["h"],
                                             x["hw"], x["system"], x["k"])):
            w.writerow([r["graph"], r["model"], r["L"], r["h"], r["hw"], r["system"],
                        r["k"], r["hybrid"],
                        "" if r["epoch"] is None else f"{r['epoch']:.3f}",
                        "" if r["train"] is None else f"{r['train']:.3f}",
                        r["sentinel"] or "ok"])
    print(f"wrote {path}")


# ------------------------------------------------------------------ per-graph LaTeX
def dp_cell(rows_bykhw):
    """rows for one (model,L,h,hw) family 'split k>=1' -> cell text with winning k."""
    v, sent = best_of(rows_bykhw)
    if v is not None:
        return f"{et(v['epoch'], v['train'])}~{{\\footnotesize $k{v['k']}$}}", v
    return (sent or "--"), None


def pipe_cell(rows_bykhw):
    """pure pipeline (k=0) -> cell text (sentinel kept if it failed)."""
    v, sent = best_of(rows_bykhw)
    if v is not None:
        return et(v["epoch"], v["train"]), v
    return (sent or "--"), None


def write_graph_tex(graph, rows, path):
    # index: model -> (L,h) -> hw -> system -> [variants]
    idx = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for r in rows:
        idx[r["model"]][(r["L"], r["h"])][r["hw"]][r["system"]].append(r)

    models = sorted(idx)  # gat, sage
    L = [f"% AUTO-GENERATED by defense_latex/gen_hybrid_table.py -- do not edit by hand.",
         r"\begin{table}[t]", r"\centering",
         (r"\caption{\textbf{__GRAPH__ --- Gsplit hybrids.} Per-epoch time (s), "
          r"training time (forward and backward passes) in parentheses. \textbf{best DP}: fastest "
          r"data-parallel hybrid over the split points $k{=}1..L{-}1$; "
          r"\textbf{pipeline}: pure pipeline hybrid ($k{=}0$, no "
          r"redundant layers); the winning DP $k$ is shown. $\Delta$ is the fastest hybrid's improvement over baseline Gsplit "
          r"(\textbf{positive $=$ hybrid faster}), per-epoch $(\text{training})$.}"
          ).replace("__GRAPH__", graph),
         r"\label{tab:hybrid-" + graph.lower() + "}",
         r"\setlength{\tabcolsep}{4pt}",
         r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{|l|c|c|c|r|r|r|r|}",
         r"\hline",
         r"\textbf{Model} & $\mathbf{L}$ & $\mathbf{h}$ & \textbf{Interconnect} & "
         r"\textbf{baseline Gsplit} & \textbf{best DP} & \textbf{pipeline} & $\mathbf{\Delta}$ \\",
         r"\hline"]

    for mi, model in enumerate(models):
        cells = [c for c in ABLATION_CELLS if c in idx[model]]
        nrows = sum(len(HW_ORDER) for _ in cells)
        first_model = True
        for (Lv, hv) in cells:
            hw_present = [hw for hw in HW_ORDER if hw in idx[model][(Lv, hv)]]
            for hi, hw in enumerate(hw_present):
                fam = idx[model][(Lv, hv)][hw]
                # baseline gsplit = split k=0
                base_list = [v for v in fam.get("split", []) if v["k"] == 0]
                base = base_list[0] if base_list else None
                dp_list = [v for v in fam.get("split", []) if v["k"] >= 1]
                # pure pipeline only: k>0 would conflate pipeline with the DP hybrid
                pipe_list = [v for v in fam.get("gsplit_pipepar", []) if v["k"] == 0]
                dptxt, dpv = dp_cell(dp_list)
                pptxt, ppv = pipe_cell(pipe_list)
                basetxt = et(base["epoch"], base["train"]) if base else "--"
                # delta: fastest hybrid (min epoch among dpv,ppv) vs baseline
                cands = [v for v in (dpv, ppv) if v is not None]
                if base and cands:
                    win = min(cands, key=lambda v: v["epoch"])
                    de = pct(win["epoch"], base["epoch"])
                    dt = pct(win["train"], base["train"]) if (win["train"] and base["train"]) else None
                    tag = "DP" if win is dpv else "pipe"
                    dtxt = (f"$+{de:.1f}\\%$" if de >= 0 else f"${de:.1f}\\%$")
                    if dt is not None:
                        dtxt += f"\\,({'+' if dt>=0 else ''}{dt:.0f}\\%)"
                    dtxt += f"~{{\\footnotesize {tag}}}"
                else:
                    dtxt = "--"

                # row prefix: model multirow on first row; L,h multirow on first hw row
                pre = ""
                if first_model:
                    pre += f"\\multirow{{{nrows}}}{{*}}{{\\textbf{{{model.upper()}}}}} "
                    first_model = False
                pre += "& "
                if hi == 0:
                    pre += f"\\multirow{{{len(hw_present)}}}{{*}}{{${Lv}$}} & " \
                           f"\\multirow{{{len(hw_present)}}}{{*}}{{${hv}$}} & "
                else:
                    pre += "& & "
                L.append(f"{pre}{HW_LABEL[hw]} & {basetxt} & {dptxt} & {pptxt} & {dtxt} \\\\")
            L.append(r"\cline{2-8}")
        L[-1] = r"\hline"  # close model block with full rule
    L += [r"\end{tabular}", r"}"]

    # observations note
    # Emitted as LaTeX COMMENTS (not printed): kept in the .tex for the author, out of the PDF.
    obs = OBSERVATIONS.get(graph)
    if obs:
        L += [r"% Preliminary observations (to verify) -- not printed:"]
        L += [f"%   - {o}" for o in obs]
    L += [r"\end{table}"]

    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {path}")


# ------------------------------------------------------------------ combined Delta-only table
GRAPH_ORDER = ["products", "papers100M"]


def write_delta_tex(rows, path, csv_path=DEFAULT_CSV):
    """One table for both graphs (2026-12-01, advisor review #11): rows = model x (L,h),
    columns = graph x interconnect, cell = epoch-time Delta of the best data-parallel hybrid
    (k = 1..L-1) over baseline Gsplit (k=0), with its k. The pipeline is not shown (slower
    than Gsplit in every cell; stated in the text). Absolute times stay in the per-graph
    tables and results/hybrid_ablation.csv.

    2026-12-02 (Marco review #2): each graph x interconnect now has TWO sub-columns, the
    same best-DP hybrid's Delta over Gsplit and over DGL. DGL numbers come from
    gen_sec1_tables.load_lookup, so they are exactly the DGL numbers of Tables 1.1/1.2."""
    from gen_sec1_tables import load_lookup
    lut = load_lookup(csv_path)
    idx = defaultdict(list)  # (graph, model, L, h, hw) -> split variants
    for r in rows:
        if r["system"] == "split":
            idx[(r["graph"], r["model"], r["L"], r["h"], r["hw"])].append(r)
    graphs = [g for g in GRAPH_ORDER if any(k[0] == g for k in idx)]
    models = sorted({k[1] for k in idx})
    ngh = len(graphs) * len(HW_ORDER)
    ncol = 3 + 2 * ngh

    def fmt(de):
        return f"$+{de:.1f}\\%$" if de >= 0 else f"${de:.1f}\\%$"

    L = [f"% AUTO-GENERATED by defense_latex/gen_hybrid_table.py -- do not edit by hand.",
         r"\begin{table}[t]", r"\centering",
         r"\caption{\textbf{Improvement of the data-parallel hybrid over Gsplit and DGL.}",
         r"\emph{Settings:} model, number of layers $L$, and hidden size $h$.",
         r"\emph{$\Delta$ vs.\ Gsplit / vs.\ DGL:} epoch-time improvement of the best data-parallel hybrid",
         r"over Gsplit and over DGL (positive: hybrid is faster); $k$ is the split point that achieves it.",
         r"Gsplit and DGL times are those of Tables~\ref{tab:sec1-products} and~\ref{tab:sec1-papers}.}",
         r"\label{tab:hybrid-delta}",
         r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{|l|c|c|" + "r|r|" * ngh + "}",
         r"\hline",
         r"\multicolumn{3}{|c|}{} & " + " & ".join(
             r"\multicolumn{%d}{c|}{\textbf{%s}}" % (2 * len(HW_ORDER), g) for g in graphs) + r" \\",
         r"\cline{4-%d}" % ncol,
         r"\multicolumn{3}{|c|}{} & " + " & ".join(
             r"\multicolumn{2}{c|}{%s}" % HW_LABEL[hw] for g in graphs for hw in HW_ORDER) + r" \\",
         r"\cline{4-%d}" % ncol,
         r"\textbf{Model} & $\mathbf{L}$ & $\mathbf{h}$ & " + " & ".join(
             r"vs.\ Gsplit & vs.\ DGL" for g in graphs for hw in HW_ORDER) + r" \\",
         r"\hline"]
    for model in models:
        cells = [c for c in ABLATION_CELLS
                 if any((g, model, c[0], c[1], hw) in idx for g in graphs for hw in HW_ORDER)]
        for ci, (Lv, hv) in enumerate(cells):
            pre = (r"\multirow{%d}{*}{\textbf{%s}}" % (len(cells), model.upper())) if ci == 0 else ""
            out = []
            for g in graphs:
                for hw in HW_ORDER:
                    fam = idx.get((g, model, Lv, hv, hw), [])
                    base = next((v for v in fam if v["k"] == 0 and v["epoch"] is not None), None)
                    dpv, sent = best_of([v for v in fam if v["k"] >= 1])
                    if base and dpv:
                        out.append(fmt(pct(dpv["epoch"], base["epoch"]))
                                   + f"~{{\\footnotesize $k{{=}}{dpv['k']}$}}")
                    else:
                        out.append(sent or "--")
                    dgl = lut.get((g, hw, model, Lv, hv, "dgl"))
                    if dpv and dgl and dgl["epoch"]:
                        out.append(fmt(pct(dpv["epoch"], dgl["epoch"])))
                    else:
                        out.append("--")
            L.append(f"{pre} & ${Lv}$ & ${hv}$ & " + " & ".join(out) + r" \\")
        L.append(r"\hline")
    L += [r"\end{tabular}%", r"}", r"\end{table}"]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--outdir", default=HERE)
    args = ap.parse_args()
    rows = load_rows(args.csv)
    print(f"loaded {len(rows)} split/gsplit_pipepar rows from {args.csv}")
    write_csv(rows, os.path.join(args.outdir, "results", "hybrid_ablation.csv"))
    graphs = sorted({r["graph"] for r in rows
                     if any(not (x["system"] == "split" and x["k"] == 0)
                            for x in rows if x["graph"] == r["graph"])})
    for g in graphs:
        grows = [r for r in rows if r["graph"] == g]
        has_hyb = any(not (r["system"] == "split" and r["k"] == 0) for r in grows)
        if not has_hyb:
            print(f"  skip {g}: no hybrid rows yet")
            continue
        write_graph_tex(g, grows, os.path.join(args.outdir, "tables", f"hybrid_{g}.tex"))
    write_delta_tex(rows, os.path.join(args.outdir, "tables", "hybrid_delta.tex"), args.csv)


if __name__ == "__main__":
    main()
