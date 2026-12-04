# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/prosky1/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/prosky1/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A Python forecaster that ranks under-25,000-visit games by how likely they are to pass 100,000 visits within 30 days. It reads each snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`.

## How it works

- Per game: recent visit level, log-growth slope (full window and last 7 days), trend steadiness (R² of the log trend, day-to-day log-diff spread, up-day share), fade from peak, favorites share and session length as staying power, a damped-exponential 30-day projection, and the ratio of the current daily level to the daily average needed to reach 100,000.
- A logistic model over those features (fitted on the 12 public practice snapshots, validated leave-one-snapshot-out) ranks the eligible games.
- The platform-wide median log-growth drift classifies the week (viral / normal / quiet / empty) and sets how many picks to return: 10, 7, 4, or an empty list when nothing is likely to break out.

## Run it

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
python3 main.py in out     # single file
```

<sub>Entered on [make.fun](https://make.fun/?ref=&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
