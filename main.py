#!/usr/bin/env python3
"""Undervisited Radar entry.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from /input/<id>.in
and writes a ranked list of at most 10 eligible game ids (visits < 25,000) to
/output/<id>.out: the games likeliest to pass 100,000 visits within 30 days.

Model: ridge regression on log final visits, fitted offline on the 12 public
practice snapshots (leave-one-snapshot-out mean score 0.514, 7/12 >= 0.4).
Week kind is read from the platform-wide daily drift (median week-over-week
log growth): a strongly negative drift means a week where nothing broke out,
answered with an empty list; the pick count follows the drift (viral 10,
normal 6, quiet 4).
"""
import json
import math
import os
import sys

# Ridge regression fitted on the 12 practice snapshots (eligible games only).
REG_W = [-0.248183, -0.226726, 0.265584, -0.41438, -0.107863, 0.015737,
         0.047125, 0.053174, 0.041041, -1.339039, 0.571859, 0.342863,
         1.276634, 0.608339, 0.448655]
REG_MY = 9.049839
REG_MU = [8.060291, 6.543975, 5.790997, 0.755272, 0.132413, 0.084304,
          0.052467, 13.89871, 3.651685, 0.721317, 0.205903, 1.284665,
          -1.892989, 0.602581, -2.615311]
REG_SD = [1.31499, 1.539383, 1.573843, 1.215981, 1.148759, 0.224072,
          0.029847, 7.748136, 1.480906, 0.765757, 0.183199, 0.969733,
          1.656002, 1.511075, 1.24942]

ELIGIBLE_MAX = 25000
TARGET = 100000.0


def clip(x, lo=-3.0, hi=3.0):
    return max(lo, min(hi, x))


def feats(g):
    """15 features from one game record."""
    dv = list(g.get("daily_visits") or [])
    while len(dv) < 14:
        dv.insert(0, 0)
    dv = dv[-14:]
    v = g.get("visits", 0)
    fav = g.get("favorites", 0)
    ses = g.get("avg_session_min", 0.0)
    age = g.get("days_since_release", 1)
    s7 = sum(dv[7:])
    p7 = sum(dv[:7])
    s3 = sum(dv[11:])
    p4 = sum(dv[7:11])
    s14 = s7 + p7
    mean14 = s14 / 14.0
    var = sum((x - mean14) ** 2 for x in dv) / 14.0
    sd = math.sqrt(var)
    ys = dv[7:]
    my = sum(ys) / 7.0
    den = sum((x - 3.0) ** 2 for x in range(7))
    slope = sum((x - 3.0) * (y - my) for x, y in enumerate(ys)) / den
    slope_n = slope / (my + 1.0)
    zeros7 = sum(1 for x in dv[7:] if x == 0)
    growth = clip((s7 + 7.0) / (p7 + 7.0), 0.4, 3.0)
    daily = s7 / 7.0
    proj30 = daily * 7.0 * (1 + growth + growth ** 2 + growth ** 3) * (30.0 / 28.0)
    proj_total = v + proj30
    flat_total = v + s7 * (30.0 / 7.0)
    return [
        math.log1p(v),
        math.log1p(s7),
        math.log1p(s3),
        clip(math.log((s7 + 1.0) / (p7 + 1.0))),
        clip(math.log((s3 + 1.0) / (p4 + 1.0))),
        clip(slope_n, -2.0, 2.0),
        fav / max(v, 1),
        float(ses),
        math.log1p(age),
        sd / (mean14 + 1.0),
        max(dv) / max(s14, 1),
        clip(dv[13] / (my + 1.0), 0.0, 5.0),
        math.log(max(proj_total, 1.0) / TARGET),
        float(zeros7),
        math.log(max(flat_total, 1.0) / TARGET),
    ]


def predict(r):
    return REG_MY + sum(
        w * (x - m) / s for w, x, m, s in zip(REG_W, r, REG_MU, REG_SD)
    )


def platform_drift(games):
    """Median week-over-week log growth across established games."""
    rs = []
    for g in games:
        dv = g.get("daily_visits") or []
        if len(dv) < 14:
            continue
        p7 = sum(dv[:7])
        s7 = sum(dv[7:])
        if p7 >= 20:
            rs.append(math.log((s7 + 1.0) / (p7 + 1.0)))
    if not rs:
        return 0.0
    rs.sort()
    return rs[len(rs) // 2]


def safe_predict(g):
    """Predicted log final visits; -inf when the record cannot be scored,
    so one malformed game never crashes the whole test."""
    try:
        p = predict(feats(g))
    except (TypeError, ValueError, OverflowError):
        return float("-inf")
    return p if math.isfinite(p) else float("-inf")


def solve(games):
    eligible = [g for g in games if g.get("visits", 0) < ELIGIBLE_MAX]
    if not eligible:
        return []
    drift = platform_drift(games)
    if drift < -0.09:
        return []
    if drift > 0.08:
        k = 10
    elif drift > -0.02:
        k = 6
    else:
        k = 4
    scored = sorted(
        ((safe_predict(g), g["id"]) for g in eligible),
        key=lambda t: (-t[0], t[1]),
    )
    return [gid for _, gid in scored[:k]]


def run_one(in_path, out_path):
    with open(in_path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    picks = solve(data.get("games", []))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"ranked": picks}, f)
        f.write("\n")
    os.chmod(out_path, 0o644)


def main():
    if len(sys.argv) >= 3:
        run_one(sys.argv[1], sys.argv[2])
        return
    # The grader names its mounts through these variables (on the server they
    # hold "/input" and "/output"; a local driver points them at host dirs).
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or (
        "/input" if os.path.isdir("/input") else "input"
    )
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or (
        "/output" if os.path.isdir("/output") else "output"
    )
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            run_one(
                os.path.join(in_dir, name),
                os.path.join(out_dir, name[:-3] + ".out"),
            )


if __name__ == "__main__":
    main()
