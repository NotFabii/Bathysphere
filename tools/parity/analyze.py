"""(Copy of parity/analyze.py, adapted for Bathysphere) Evaluates the parity CSV against parity/tolerances.json.

Usage: python parity/analyze.py results/<run>.csv [--out report.md] [--detail]
Metrics per scenario and object at horizon H (state after H ticks):
  pos/vel/ang = Euclidean error (uu, uu/s, rad/s); rot = geodesic angle between the
  rotation matrices (degrees). Events: first tick at which a flag changes relative to tick 0, and
  first ball-contact tick; difference Bathysphere - RocketSim in ticks.
The class evaluation uses the maximum over all objects of a scenario and then median/p95/max per class.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
TOL = json.loads((HERE / "tolerances.json").read_text(encoding="utf-8"))
HZ = TOL["horizons"]
FLAGS = ["on_ground", "has_jumped", "has_djump", "has_flipped", "is_flipping", "demoed"]


def geodesic_deg(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
    A = a[["fx", "fy", "fz", "rx", "ry", "rz", "ux", "uy", "uz"]].to_numpy().reshape(-1, 3, 3)
    B = b[["fx", "fy", "fz", "rx", "ry", "rz", "ux", "uy", "uz"]].to_numpy().reshape(-1, 3, 3)
    # rows are the basis vectors here -> trace(A B^T) = sum of the dot products
    tr = np.einsum("nij,nij->n", A, B)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def err(df):
    c = df[df.sim == "bsim"].set_index(["scenario", "obj", "tick"]).sort_index()
    r = df[df.sim == "rs"].set_index(["scenario", "obj", "tick"]).sort_index()
    out = pd.DataFrame(index=c.index)
    out["cls"] = c["cls"]
    for k, cols in {"pos": ["px", "py", "pz"], "vel": ["vx", "vy", "vz"], "ang": ["wx", "wy", "wz"]}.items():
        out[k] = np.linalg.norm(c[cols].to_numpy() - r[cols].to_numpy(), axis=1)
    is_car = c.index.get_level_values("obj") != "ball"
    rot = np.full(len(c), np.nan)
    rot[is_car] = geodesic_deg(c[is_car], r[is_car])
    out["rot_deg"] = rot
    out["boost"] = (c["boost"] - r["boost"]).abs().where(is_car)
    return out, c, r


def first_change(s: pd.Series) -> int | None:
    v = s.to_numpy()
    idx = np.nonzero(v != v[0])[0]
    return int(s.index[idx[0]]) if len(idx) else None


def events(c, r):
    rows = []
    for (scn, obj), cg in c.groupby(level=[0, 1]):
        if obj == "ball":
            if "scored" in cg.columns:
                rg = r.loc[(scn, obj)]
                a, b = first_change(cg.droplevel([0, 1])["scored"]), first_change(rg["scored"])
                if a is not None or b is not None:
                    rows.append((scn, obj, "goal", a, b))
            continue
        cg = cg.droplevel([0, 1]); rg = r.loc[(scn, obj)]
        for f in FLAGS:
            a, b = first_change(cg[f]), first_change(rg[f])
            if a is None and b is None:
                continue
            rows.append((scn, obj, f, a, b))
        # first ball contact: tick from which ball_touch_tick >= 0
        a = cg.index[cg.ball_touch_tick >= 0]; b = rg.index[rg.ball_touch_tick >= 0]
        if len(a) or len(b):
            rows.append((scn, obj, "first_ball_touch", int(a[0]) if len(a) else None, int(b[0]) if len(b) else None))
        # boost pad pickup: first tick with a boost increase
        da = np.nonzero(np.diff(cg.boost.to_numpy()) > 0.5)[0]; db = np.nonzero(np.diff(rg.boost.to_numpy()) > 0.5)[0]
        if len(da) or len(db):
            rows.append((scn, obj, "boost_pickup", int(da[0]) + 1 if len(da) else None, int(db[0]) + 1 if len(db) else None))
    ev = pd.DataFrame(rows, columns=["scenario", "obj", "event", "bsim_tick", "rs_tick"])
    ev["dtick"] = ev.bsim_tick - ev.rs_tick
    tol = TOL["event_tick_tolerance"]
    ev["ok"] = ev.apply(lambda x: (pd.notna(x.bsim_tick) and pd.notna(x.rs_tick) and abs(x.dtick) <= tol), axis=1)
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="")
    ap.add_argument("--detail", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    e, c, r = err(df)

    # scenario x horizon: max over objects
    per = []
    for scn, g in e.groupby(level=0):
        cls = g.cls.iloc[0]; maxt = g.index.get_level_values("tick").max()
        for i, h in enumerate(HZ):
            if h > maxt:
                continue
            gh = g.xs(h, level="tick")
            per.append({"scenario": scn, "cls": cls, "h": h, "hi": i,
                        **{k: gh[k].max() for k in ["pos", "vel", "ang", "rot_deg", "boost"]}})
    per = pd.DataFrame(per)

    lines = [f"# Parity-Report `{Path(a.csv).name}`", "",
             "Error of Bathysphere vs. RocketSim v2.2.1 after H ticks (max over objects per scenario). "
             "Gate: median **and** max of the class ≤ tolerance (tolerances.json, fixed before the run).", ""]
    lines += ["| Class | H | n | pos med/p95/max | vel med/p95/max | ang med/p95/max | rot° med/p95/max | Gate |",
              "|---|---|---|---|---|---|---|---|"]
    gate_rows = []
    for cls, g in per.groupby("cls", sort=False):
        t = TOL["classes"][cls]; gated = TOL["gated_horizons"].get(cls, TOL["gated_horizons"]["default"])
        for h, gh in g.groupby("h"):
            i = HZ.index(h); cells = []; fails = []
            for k in ["pos", "vel", "ang", "rot_deg"]:
                v = gh[k].dropna()
                if v.empty:
                    cells.append("–"); continue
                med, p95, mx = v.median(), v.quantile(.95), v.max()
                cells.append(f"{med:.3g} / {p95:.3g} / {mx:.3g}")
                lim = t.get(k)[i] if t.get(k) else None
                if lim is not None and h in gated and (med > lim or mx > lim):
                    fails.append(f"{k}>{lim}")
            verdict = ("FAIL: " + ", ".join(fails)) if fails else ("ok" if h in gated else "info")
            gate_rows.append((cls, h, not fails))
            lines.append(f"| {cls} | {h} | {len(gh)} | " + " | ".join(cells) + f" | {verdict} |")

    ev = events(c, r)
    lines += ["", "## Events (first tick of the change; Δ = Bathysphere − RS; tolerance ±%d)" % TOL["event_tick_tolerance"], "",
              "| Scenario | Object | Event | Bathysphere | RS | Δ | ok |", "|---|---|---|---|---|---|---|"]
    for x in ev.itertuples():
        fmt = lambda v: "–" if pd.isna(v) else str(int(v))
        lines.append(f"| {x.scenario} | {x.obj} | {x.event} | {fmt(x.bsim_tick)} | {fmt(x.rs_tick)} | {fmt(x.dtick)} | {'yes' if x.ok else '**no**'} |")

    lines += ["", "## Scenarios (error at H=30 or at the last horizon)", "",
              "| Scenario | Class | pos@8 | pos@30 | vel@30 | rot°@30 | pos@max | boostΔ@max |", "|---|---|---|---|---|---|---|---|"]
    for scn, g in per.groupby("scenario", sort=False):
        gi = g.set_index("h"); last = gi.index.max()
        f = lambda h, k: f"{gi.loc[h, k]:.3g}" if h in gi.index and pd.notna(gi.loc[h, k]) else "–"
        lines.append(f"| {scn} | {g.cls.iloc[0]} | {f(8,'pos')} | {f(30,'pos')} | {f(30,'vel')} | {f(30,'rot_deg')} | {f(last,'pos')} | {f(last,'boost')} |")

    # Phase 1 brief: ball position error after 1, 10, 120 ticks
    lines += ["", "## Ball: position error (uu) after 1 / 10 / 120 ticks", "", "| Scenario | Class | 1 | 10 | 120 | max over run |", "|---|---|---|---|---|---|"]
    for scn, g in e.groupby(level=0):
        try:
            b = g.xs("ball", level="obj").droplevel(0)
        except KeyError:
            continue
        cls = b.cls.iloc[0]
        fh = lambda h: f"{b.loc[h, 'pos']:.3g}" if h in b.index else "–"
        lines.append(f"| {scn} | {cls} | {fh(1)} | {fh(10)} | {fh(120)} | {b.pos.max():.3g} |")

    n_ok = sum(ok for *_, ok in gate_rows); n_ev = int(ev.ok.sum())
    summary = f"Gates passed: {n_ok}/{len(gate_rows)} (class×horizon); events within tolerance: {n_ev}/{len(ev)}"
    lines.insert(2, f"**{summary}**\n")
    text = "\n".join(lines)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(summary)
    if a.detail:
        print(text)


if __name__ == "__main__":
    main()
