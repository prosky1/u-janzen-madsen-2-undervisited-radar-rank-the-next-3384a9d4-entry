import json, math, os, sys

MU = [4.7122, 0.0954, 0.072, 0.5742, 0.5247, 1.3899, 8.0603, 0.1273, 0.6773, 4.7275, -3.364, 9.648, 0.5593, 0.4092, 0.3432]
SD = [1.5461, 0.1453, 0.161, 0.2043, 0.2985, 0.7748, 1.315, 0.3333, 0.2695, 1.571, 1.6219, 1.6653, 0.857, 0.3, 0.2172]
W = [0.318, -0.18, 0.082, 0.729, 0.323, 0.241, 0.127, -0.134, 0.639, 0.469, 0.284, 0.159, -0.128, 0.444, -0.291]
B = -4.841


def slope_of(ys):
    n = len(ys)
    mx = (n - 1) / 2
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den == 0:
        return 0.0, my
    s = sum((x - mx) * (y - my) for x, y in enumerate(ys)) / den
    return s, my


def features(g):
    d = g["daily_visits"]
    n = len(d)
    last3 = sum(d[-3:]) / 3
    ys = [math.log(max(v, 1)) for v in d]
    slope, my = slope_of(ys)
    mx = (n - 1) / 2
    s7, _ = slope_of(ys[-7:])
    k = min(9, n - 1)
    up = sum(1 for i in range(n - k, n) if d[i] >= d[i - 1]) / k if k else 0.0
    peak = max(d)
    fade = d[-1] / peak if peak else 0.0
    need = (100000 - g["visits"]) / 30
    s = min(max(slope, 0.0), 0.3)
    proj = g["visits"] + sum(last3 * math.exp(s * t * math.exp(-t / 25)) for t in range(1, 31))
    diffs = [ys[i] - ys[i - 1] for i in range(1, n) if d[i] > 0 and d[i - 1] > 0]
    if len(diffs) > 2:
        md = sum(diffs) / len(diffs)
        dstd = (sum((x - md) ** 2 for x in diffs) / len(diffs)) ** 0.5
    else:
        dstd = 0.5
    ss = sum((y - (my + slope * (x - mx))) ** 2 for x, y in enumerate(ys))
    tt = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ss / tt if tt > 0 else 0.0
    sc = min(max(slope, -0.2), 0.35)
    return [
        math.log1p(last3), sc, min(max(s7, -0.2), 0.35), up,
        g["favorites"] / max(g["visits"], 1) * 10, g["avg_session_min"] / 10,
        math.log1p(g["visits"]), 1.0 if sum(1 for v in d if v > 0) <= 4 else 0.0,
        fade, math.log1p(d[-1]), math.log(max(last3, 1) / need), math.log1p(proj),
        sc * math.log1p(last3), r2, dstd,
    ]


def solve(snap):
    games = snap["games"]
    slopes = sorted(slope_of([math.log(max(v, 1)) for v in g["daily_visits"]])[0] for g in games)
    drift = slopes[len(slopes) // 2] if len(slopes) % 2 else (slopes[len(slopes) // 2 - 1] + slopes[len(slopes) // 2]) / 2
    if drift > 0.02:
        npick = 10
    elif drift > 0.006:
        npick = 7
    elif drift > -0.009:
        npick = 4
    else:
        return []
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        f = features(g)
        z = B + sum(w * (x - m) / s for w, x, m, s in zip(W, f, MU, SD))
        scored.append((z, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:npick]]


def run_file(inp, outp):
    with open(inp, encoding="utf-8-sig") as fh:
        snap = json.load(fh)
    ans = {"ranked": solve(snap)}
    os.makedirs(os.path.dirname(outp) or ".", exist_ok=True)
    with open(outp, "w", encoding="utf-8") as fh:
        json.dump(ans, fh, separators=(",", ":"))


def main():
    args = sys.argv[1:]
    if len(args) >= 2:
        run_file(args[0], args[1])
        return
    indir = "/input" if os.path.isdir("/input") else "input"
    outdir = "/output" if indir == "/input" else "output"
    os.makedirs(outdir, exist_ok=True)
    for name in sorted(os.listdir(indir)):
        if name.endswith(".in"):
            run_file(os.path.join(indir, name), os.path.join(outdir, name[:-3] + ".out"))


if __name__ == "__main__":
    main()
