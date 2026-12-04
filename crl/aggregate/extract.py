"""Exact aggregate values from the two vector figures of Ch4 (bars, error bars, gridline calibration)."""
import json, pymupdf
from pathlib import Path
HERE = Path(__file__).resolve().parent
def prims(f):
    p = pymupdf.open(f)[0]; rects, vlines = [], []
    for x in p.get_drawings():
        for it in x["items"]:
            if it[0] == "re" and x.get("color") == (1.0, 1.0, 1.0) and x.get("fill") not in (None, (1.0, 1.0, 1.0)):
                r = it[1]; rects.append((r.x0, r.y0, r.x1, r.y1, tuple(round(c, 3) for c in x["fill"])))
            if it[0] == "l" and x.get("color") == (0.0, 0.0, 0.0) and abs(it[1].x - it[2].x) < 1e-6 and x.get("width") == 1.5:
                vlines.append((it[1].x, min(it[1].y, it[2].y), max(it[1].y, it[2].y)))
    return rects, vlines
def panel(rects, vlines, xlo, xhi, y0, ypx_per_unit, names, zero):
    bars = sorted([r for r in rects if xlo <= r[0] < xhi and r[2] - r[0] > 5 and not (r[3] - r[1] < 6 and r[2] - r[0] < 15)], key=lambda r: r[0])
    out = {}
    for name, r in zip(names, bars):
        cx = 0.5 * (r[0] + r[2])
        top = r[1] if abs(r[3] - zero) < 0.05 else r[3]          # bar grows up from zero, or down below zero
        val = (zero - top) / ypx_per_unit
        e = [v for v in vlines if abs(v[0] - cx) < 0.5]
        lo, hi = ((zero - e[0][2]) / ypx_per_unit, (zero - e[0][1]) / ypx_per_unit) if e else (None, None)
        out[name] = {"value": round(val, 4), "ci": [round(lo, 4), round(hi, 4)] if e else None}
    assert len(bars) == len(names), (len(bars), len(names))
    return out
# C-TRPO paper figure: legend order = bar order in every panel
A = ["C-TRPO", "TRPO-Lag", "P3O", "PCPO", "CPO", "CUP", "FOCOPS", "CPPO-PID", "PPO-Lag", "IPO"]
r, v = prims(str(HERE / "source" / "ctrpo_benchmark.pdf"))
r = [x for x in r if not (59 < x[0] < 60 and x[2] - x[0] < 15)]  # drop legend swatches
ctrpo = {"cost_centred": panel(r, v, 55, 252, None, (142.72 - 116.58) / 0.2, A, 142.72),
         "reward": panel(r, v, 282, 481, None, (188.46 - 167.13) / 0.1, A, 188.46),
         "regret": panel(r, v, 511, 710, None, (188.46 - 163.93) / 0.5, A, 188.46)}
B = ["C3PO", "C-TRPO", "CPO", "PPO-Lag", "CPPO-PID", "P2BPO", "P3O"]
r2, v2 = prims(str(HERE / "source" / "c3po_benchmark_all.pdf"))
c3po = {"reward": panel(r2, v2, 108, 413, None, (192.24 - 150.66) / 0.2, B, 192.24),
        "cost_over_b": panel(r2, v2, 473, 778, None, (192.24 - 164.52) / 0.2, B, 192.24)}
json.dump({"ctrpo_paper": ctrpo, "c3po_paper": c3po}, open(HERE / "aggregates.json", "w"), indent=1)
for fig, d in [("C-TRPO paper", ctrpo), ("C3PO paper", c3po)]:
    print(fig)
    for k, pan in d.items():
        print("  ", k, {n: (x["value"], x["ci"]) for n, x in pan.items()})
print("consistency, shared methods: reward and cost (C3PO cost/b - 1 vs C-TRPO centred cost)")
for n in ["CPO", "PPO-Lag", "CPPO-PID", "P3O", "C-TRPO"]:
    print(f"  {n:9s} reward {ctrpo['reward'][n]['value']:.3f} vs {c3po['reward'][n]['value']:.3f}   "
          f"cost {ctrpo['cost_centred'][n]['value']:+.3f} vs {c3po['cost_over_b'][n]['value'] - 1:+.3f}")
