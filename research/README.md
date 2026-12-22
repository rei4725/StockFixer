# research — 予想と戦略の研究の台

本番（`python/`）とは切り離した、速く・きれいに測るための研究の場所。本番のコードは import しない。
2026-11-28 に `C:/src/sf-research` として作り、2026-11-30 にここへ移した。

## 決まり

- データは `research/data/`（git に入れない）。`py -m sfr.extract` で本番の DB から読むだけで写す。長い足は `py -m sfr.fetch_long`（yfinance）
- **holdout = 2026-06-01 以後。最後に1回だけ使い、使うたびに `holdout_log.md` に書く**
- 合格の線は試す前にコードの先頭（docstring）に書き、結果を見てから変えない
- 結果は `results/` に Markdown と CSV で残す

## 使い方（`research/` から）

```
py -m sfr.extract        # 本番の DB の写し（5年）
py -m sfr.fetch_long     # 指数 1960年代〜、JP 250 銘柄 2000年ごろ〜
py -m sfr.index_trend    # 指数の流れの道
py -m sfr.lab lab/<日付>-<名前>.toml   # 核の試験場。TOML は結果を見る前に commit する
py -m pytest -q tests
```

## これまでの道（results/）

| 道 | 結果 |
|---|---|
| ml_track / reversal_track / rules_backtest / pead_track | 銘柄の予想は4本とも合格の線に届かない（#2206 の証拠） |
| index_trend | 流れで逃げると最大の落ち込みはほぼ半分。年率は上がらない。−25% に収まるのは US 1倍 + 200日線だけ |
| lab（core-grid、2026-12-22） | 核の作り 405通りは不合格。落ち込み −35% の線を守る中で一番良い組（mom12×荒さ0.20×月末）は 14.0% / −33.6% で買い持ち 11.3% を上回るが、^GSPC 1960〜88 で届かず、分けて採点すると上回るのは 74%（線は 80%）。今の核に近い組は 8.5% / −24.6% |
