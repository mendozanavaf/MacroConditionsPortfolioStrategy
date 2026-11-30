"""
Three-state regime framework: Aggressive / Moderate / Bear
  Aggressive (2): 25% TQQQ, 50% QQQ, 25% GLD
  Moderate   (1): 50% QQQ, 50% GLD
  Bear       (0): 100% cash

Pipeline: data -> signals (-1/0/+1) -> weighted score -> raw target
          -> hysteresis state machine -> alert on state change.

Usage:
  python regime_framework.py --demo        # synthetic data, verifies the code runs
  python regime_framework.py --backtest    # real data (needs internet: yfinance + FRED)
  python regime_framework.py --daily       # run after the close; alerts only on a change
  python regime_framework.py --scan        # scheduled 3x/day: refreshes docs/regime_export.json + alerts
  python regime_framework.py --export      # writes regime_export.json for the dashboard page

Engineering tool, not investment advice. Backtests are not live results.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# CONFIG - keep parameters few; every extra knob is another chance to overfit
# ----------------------------------------------------------------------------
CFG = dict(
    trend_band=0.02,          # +/-2% buffer around the 200DMA
    weights=dict(trend=3.0, vol=2.0, credit=2.0, real_yield=1.5,
                 policy=1.0, curve=0.5, dollar=0.5),
    agg_threshold=5.0,        # score needed for Aggressive
    mod_threshold=1.0,        # score needed for Moderate
    # TQQQ financing cost rises with the Fed funds rate, so demand more
    # conviction before holding the leveraged sleeve when rates are high.
    high_rate_level=4.0,      # Fed funds % above which the gate applies
    high_rate_penalty=1.5,    # added to agg_threshold when gate is on
    down_confirm=2,           # closes needed to de-risk (fast)
    up_confirm=5,             # closes needed to re-risk (slow)
    min_hold=5,               # min trading days between upward moves
    # hard Bear triggers: bypass confirmation entirely
    hard_vix=35.0,
    hard_inversion_vix=25.0,  # VIX/VIX3M > 1.05 AND VIX above this
    hard_hy_jump=1.5,         # HY OAS widening (pct pts) over 20 days
    # backtest assumptions
    tqqq_expense=0.0086,      # annual
    tqqq_borrow_spread=0.005, # annual spread over Fed funds on the 2x borrowed
    trade_cost_bps=5.0,       # per unit of one-way turnover
)

STATE_NAMES = {2: "AGGRESSIVE", 1: "MODERATE", 0: "BEAR"}
STATE_WEIGHTS = {
    2: dict(tqqq=0.25, qqq=0.50, gld=0.25, cash=0.0),
    1: dict(tqqq=0.00, qqq=0.50, gld=0.50, cash=0.0),
    0: dict(tqqq=0.00, qqq=0.00, gld=0.00, cash=1.0),
}


# ----------------------------------------------------------------------------
# 1. DATA
# ----------------------------------------------------------------------------
def load_data(start="2005-01-01"):
    """Prices from yfinance, macro from FRED's public CSV endpoint."""
    import yfinance as yf

    px = yf.download(["QQQ", "GLD", "^VIX", "^VIX3M"], start=start,
                     auto_adjust=True, progress=False)["Close"]
    px.columns = [c.replace("^", "").lower() for c in px.columns]

    def fred(series):
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
        s = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0]
        return pd.to_numeric(s, errors="coerce").rename(series)

    macro = pd.concat([fred("BAMLH0A0HYM2"),  # HY OAS
                       fred("DFII10"),         # 10Y TIPS real yield
                       fred("DFF"),            # effective Fed funds
                       fred("T10Y2Y"),         # 10Y-2Y curve
                       fred("DTWEXBGS")],      # broad dollar index
                      axis=1)
    macro.columns = ["hy", "real10", "dff", "curve", "usd"]
    df = px.join(macro, how="left").ffill()
    df = df.rename(columns={"vix3m": "vix3m"})
    # NOTE: FRED series are revised/released with lags. For a rigorous backtest
    # use vintage data (ALFRED) or lag these series by a day or more.
    macro_cols = ["hy", "real10", "dff", "curve", "usd"]
    df[macro_cols] = df[macro_cols].shift(1)  # conservative 1-day publication lag
    return df.dropna(subset=["qqq", "gld", "vix", "dff"])


def make_demo_data(n=5000, seed=7):
    """Synthetic data with a few regimes, only to exercise the code path."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    vol = np.where((np.arange(n) // 600) % 3 == 2, 0.025, 0.011)
    drift = np.where((np.arange(n) // 600) % 3 == 2, -0.0008, 0.0006)
    qqq = 50 * np.exp(np.cumsum(drift + vol * rng.standard_normal(n)))
    gld = 40 * np.exp(np.cumsum(0.0003 + 0.009 * rng.standard_normal(n)))
    rv = pd.Series(np.log(qqq)).diff().rolling(20).std().bfill().values * np.sqrt(252) * 100
    vix = 4 + 0.7 * rv + 1.5 * rng.standard_normal(n)
    df = pd.DataFrame(dict(
        qqq=qqq, gld=gld, vix=vix, vix3m=vix / (0.90 + 0.14 * np.clip((vix - 18) / 14, 0, 1) + 0.01 * rng.standard_normal(n)),
        hy=2.4 + 0.08 * vix + 0.05 * rng.standard_normal(n),
        real10=np.cumsum(0.01 * rng.standard_normal(n)),
        dff=np.clip(2 + np.cumsum(0.005 * rng.standard_normal(n)), 0, 6),
        curve=np.sin(np.arange(n) / 500) * 1.2,
        usd=100 + np.cumsum(0.05 * rng.standard_normal(n)),
    ), index=idx)
    return df


# ----------------------------------------------------------------------------
# 2. SIGNALS - each component is -1 (bearish), 0 (neutral), +1 (bullish)
# ----------------------------------------------------------------------------
def compute_signals(df, cfg=CFG):
    s = pd.DataFrame(index=df.index)
    band = cfg["trend_band"]

    # Trend: price vs 200DMA with buffer, confirmed by 50/200 cross
    ma50, ma200 = df.qqq.rolling(50).mean(), df.qqq.rolling(200).mean()
    dist = df.qqq / ma200 - 1
    s["trend"] = np.select([(dist > band) & (ma50 > ma200), dist < -band], [1, -1], 0)

    # Volatility: VIX level + term structure (VIX/VIX3M > 1 = inverted = stress)
    ratio = (df.vix / df.vix3m) if "vix3m" in df else pd.Series(np.nan, index=df.index)
    ratio = ratio.fillna(0.95)
    s["vol"] = np.select([(df.vix > 30) | (ratio > 1.0),
                          (df.vix < 20) & (ratio < 0.95)], [-1, 1], 0)

    # Credit: HY spread level and 20-day widening
    hy_chg = df.hy.diff(20)
    s["credit"] = np.select([(hy_chg > 0.75) | (df.hy > 6.0),
                             (df.hy < 4.5) & (hy_chg <= 0.25)], [-1, 1], 0)

    # Rates 1: 10Y real yield direction (60d). Rising real yields hurt gold + tech multiples
    ry_chg = df.real10.diff(60)
    s["real_yield"] = np.select([ry_chg > 0.30, ry_chg < -0.15], [-1, 1], 0)

    # Rates 2: Fed policy direction (90d change in Fed funds)
    ff_chg = df.dff.diff(90)
    s["policy"] = np.select([ff_chg >= 0.50, ff_chg <= -0.25], [-1, 1], 0)

    # Curve: inverted = late-cycle warning, steep = supportive
    s["curve"] = np.select([df.curve < 0, df.curve > 0.5], [-1, 1], 0)

    # Dollar: 60d trend (strong dollar is a headwind for gold and earnings)
    usd_chg = df.usd.pct_change(60)
    s["dollar"] = np.select([usd_chg > 0.03, usd_chg < -0.02], [-1, 1], 0)

    # Hard Bear flags (bypass hysteresis)
    s["hard_bear"] = ((df.vix > cfg["hard_vix"])
                      | ((ratio > 1.05) & (df.vix > cfg["hard_inversion_vix"]))
                      | (hy_chg > cfg["hard_hy_jump"]))

    # Warm-up: no decisions until the 200DMA exists
    comp = [c for c in s.columns if c != "hard_bear"]
    s[comp] = s[comp].astype(float)
    s.loc[ma200.isna(), comp] = np.nan
    s.loc[ma200.isna(), "hard_bear"] = False
    return s


def composite_score(sig, df, cfg=CFG):
    w = cfg["weights"]
    score = sum(sig[k] * v for k, v in w.items())
    # Raw target state from score, with trend gating:
    #   trend broken -> Bear only; trend inside the band -> capped at Moderate
    agg_th = cfg["agg_threshold"] + np.where(df.dff > cfg["high_rate_level"],
                                             cfg["high_rate_penalty"], 0.0)
    target = np.where(score >= agg_th, 2, np.where(score >= cfg["mod_threshold"], 1, 0))
    target = np.where(sig.trend == -1, 0, target)
    target = np.where(sig.trend == 0, np.minimum(target, 1), target)
    return score.rename("score"), pd.Series(target, index=df.index, name="target")


# ----------------------------------------------------------------------------
# 3. STATE MACHINE with hysteresis
#    - Hard Bear trigger: immediate
#    - Downgrades: confirmed after `down_confirm` closes, no hold period
#    - Upgrades: one step at a time, `up_confirm` closes + `min_hold` days
# ----------------------------------------------------------------------------
def run_state_machine(target, hard_bear, cfg=CFG):
    n = len(target)
    states = np.zeros(n, dtype=int)
    s, since_change, down_ct, up_ct = 0, 10**6, 0, 0
    tgt = target.fillna(0).astype(int).values
    hb = hard_bear.fillna(False).astype(bool).values
    for t in range(n):
        since_change += 1
        if hb[t]:
            if s != 0:
                s, since_change = 0, 0
            down_ct = up_ct = 0
        elif tgt[t] < s:
            down_ct, up_ct = down_ct + 1, 0
            if down_ct >= cfg["down_confirm"]:
                s, since_change, down_ct = tgt[t], 0, 0
        elif tgt[t] > s:
            up_ct, down_ct = up_ct + 1, 0
            if up_ct >= cfg["up_confirm"] and since_change >= cfg["min_hold"]:
                s, since_change, up_ct = s + 1, 0, 0   # step, don't jump
        else:
            down_ct = up_ct = 0
        states[t] = s
    return pd.Series(states, index=target.index, name="state")


# ----------------------------------------------------------------------------
# 4. BACKTEST (synthetic TQQQ includes Fed-funds-linked financing cost)
# ----------------------------------------------------------------------------
def backtest(df, states, cfg=CFG):
    r = df[["qqq", "gld"]].pct_change()
    ff = df.dff / 100.0
    r["cash"] = ff / 252
    # 3x daily QQQ, minus expense and the cost of borrowing 2x at (Fed funds + spread)
    r["tqqq"] = (3 * r.qqq - 2 * (ff + cfg["tqqq_borrow_spread"]) / 252
                 - cfg["tqqq_expense"] / 252)

    w = pd.DataFrame([STATE_WEIGHTS[int(x)] for x in states.shift(1).fillna(0)],
                     index=df.index)           # trade next day: no look-ahead
    turnover = w.diff().abs().sum(axis=1).fillna(0)
    strat = (w * r[["tqqq", "qqq", "gld", "cash"]]).sum(axis=1) \
        - turnover * cfg["trade_cost_bps"] / 1e4

    ma200 = df.qqq.rolling(200).mean()
    simple_in = (df.qqq > ma200).shift(1).fillna(False)
    simple = np.where(simple_in, r.qqq, r.cash)

    out = pd.DataFrame({"Three-state": strat, "QQQ buy&hold": r.qqq,
                        "200DMA switch": simple}, index=df.index).dropna()
    return out


def metrics(rets):
    eq = (1 + rets).cumprod()
    yrs = len(rets) / 252
    dd = (eq / eq.cummax() - 1).min()
    ann_vol = rets.std() * np.sqrt(252)
    return pd.DataFrame({
        "CAGR": eq.iloc[-1] ** (1 / yrs) - 1,
        "Vol": ann_vol,
        "Sharpe(rf=0)": rets.mean() * 252 / ann_vol,
        "MaxDD": dd,
    }).T


# ----------------------------------------------------------------------------
# 5. ALERTS - only on state change
# ----------------------------------------------------------------------------
def format_alert(prev, new, sig_row, score, df_row):
    w = STATE_WEIGHTS[new]
    lines = [f"REGIME CHANGE: {STATE_NAMES[prev]} -> {STATE_NAMES[new]}",
             f"Score: {score:.1f}   Fed funds: {df_row.dff:.2f}%",
             "Target: " + ", ".join(f"{k.upper()} {v:.0%}" for k, v in w.items() if v),
             "Signals: " + ", ".join(
                 f"{k}={int(v):+d}" for k, v in sig_row.items() if k != "hard_bear"),
             "HARD TRIGGER fired" if sig_row.get("hard_bear") else "",
             "Invalidation: reverses if trend and score recover for the confirm window."]
    return "\n".join(l for l in lines if l)


def send_alert(text):
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (token and chat):
        print(text)
        return
    import requests
    requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                  data={"chat_id": chat, "text": text}, timeout=15)


def run_daily(state_file="regime_state.json"):
    df = load_data()
    sig = compute_signals(df)
    score, target = composite_score(sig, df)
    states = run_state_machine(target, sig.hard_bear)
    new = int(states.iloc[-1])
    prev = json.load(open(state_file))["state"] if os.path.exists(state_file) else new
    if new != prev:
        send_alert(format_alert(prev, new, sig.iloc[-1], score.iloc[-1], df.iloc[-1]))
    json.dump({"state": new, "asof": str(df.index[-1].date())}, open(state_file, "w"))
    print(f"{df.index[-1].date()}  state={STATE_NAMES[new]}  score={score.iloc[-1]:.1f}")


# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# 6. DASHBOARD EXPORT - writes JSON that the dashboard page can load
# ----------------------------------------------------------------------------
def export_dashboard(df, path="regime_export.json", step=5, cfg=CFG, demo=False, provisional=False):
    sig = compute_signals(df)
    score, target = composite_score(sig, df)
    states = run_state_machine(target, sig.hard_bear)
    eq = (1 + backtest(df, states, cfg)).cumprod()
    states, score = states.loc[eq.index], score.loc[eq.index]
    chg = states[states != states.shift()].index
    cur = int(states.iloc[-1])
    prev = int(states[states.index < chg[-1]].iloc[-1]) if len(chg) > 1 else cur
    since = int((states.index > chg[-1]).sum()) + 1
    pos = sorted(set(list(range(0, len(eq), step)) + [len(eq) - 1]))
    last = sig.loc[eq.index[-1]]
    gate = bool(df.dff.iloc[-1] > cfg["high_rate_level"])
    agg = cfg["agg_threshold"] + (cfg["high_rate_penalty"] if gate else 0)
    out = dict(
        demo=demo, asof=str(eq.index[-1].date()), state=cur, prev_state=prev, days_in_state=since,
        dff=round(float(df.dff.iloc[-1]), 2), rate_gate=gate,
        agg_th=agg, why=explain(last, cfg), watch=watch_text(cur, float(score.iloc[-1]), agg, cfg),
        provisional=provisional, generated=pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"),
        mod_th=cfg["mod_threshold"], max_score=sum(cfg["weights"].values()),
        score=round(float(score.iloc[-1]), 2), hard_bear=bool(last["hard_bear"]),
        contrib={k: round(float(last[k] * w), 2) for k, w in cfg["weights"].items()},
        weights={str(k): v for k, v in STATE_WEIGHTS.items()},
        dates=[str(eq.index[i].date()) for i in pos],
        states=[int(states.iloc[i]) for i in pos],
        scores=[round(float(score.iloc[i]), 1) for i in pos],
        equity={c: [round(float(eq[c].iloc[i]), 3) for i in pos] for c in eq.columns},
        metrics=metrics(eq.pct_change().dropna()).round(4).to_dict(),
    )
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(out, open(path, "w"), separators=(",", ":"))
    print(f"wrote {path} ({os.path.getsize(path)/1024:.1f} KB)")
    return out


# ----------------------------------------------------------------------------
# 7. EXPLAIN + SCHEDULED SCAN (run 2-3x/day; see .github/workflows/scan.yml)
# ----------------------------------------------------------------------------
PHRASES = {
    "trend": ("QQQ is above its 200-day trend", "QQQ is below its 200-day trend"),
    "vol": ("Volatility is calm (low VIX, normal VIX curve)", "Volatility is elevated or the VIX curve is inverted"),
    "credit": ("Credit spreads are tight and stable", "Credit spreads are wide or widening"),
    "real_yield": ("Real yields are falling (supports gold and tech)", "Real yields are rising (pressures gold and tech)"),
    "policy": ("The Fed is cutting rates", "The Fed is hiking rates"),
    "curve": ("The yield curve is steep", "The yield curve is inverted"),
    "dollar": ("The dollar is weakening", "The dollar is strengthening"),
}


def explain(last, cfg=CFG, top=4):
    """Plain-English reasons, ordered by how much each signal moves the score."""
    items = sorted(((abs(last[k] * w), k, last[k]) for k, w in cfg["weights"].items()
                    if last[k] != 0), reverse=True)
    return [dict(sig=k, up=bool(v > 0), text=PHRASES[k][0 if v > 0 else 1]) for _, k, v in items[:top]]


def watch_text(state, score, agg, cfg=CFG):
    if state == 2:
        return f"Steps down to Moderate after 2 closes with score below {agg:g} or a trend slip."
    if state == 1:
        return (f"Needs {max(agg - score, 0):.1f} more points and a confirmed uptrend for "
                f"{cfg['up_confirm']} closes to reach Aggressive. Falls to Bear if trend breaks.")
    return (f"Needs score above {cfg['mod_threshold']:g} (now {score:.1f}) and a trend recovery "
            f"for {cfg['up_confirm']} closes to step up to Moderate.")


def scan(state_file="docs/regime_state.json", out="docs/regime_export.json", force_mode=None):
    """Before the close: refresh dashboard + warn on hard triggers only.
    After the close: full evaluation and a state-change alert. Safe to run 3x/day."""
    from zoneinfo import ZoneInfo
    now = pd.Timestamp.now(ZoneInfo("America/New_York"))
    closed = now.weekday() >= 5 or now.hour * 60 + now.minute >= 16 * 60 + 15
    if force_mode:
        closed = force_mode == "close"
    df = load_data()
    sig = compute_signals(df)
    export_dashboard(df, out, provisional=not closed)
    os.makedirs(os.path.dirname(state_file) or ".", exist_ok=True)
    st = json.load(open(state_file)) if os.path.exists(state_file) else {}
    if not closed:
        today = str(now.date())
        if bool(sig.hard_bear.iloc[-1]) and st.get("warned") != today:
            send_alert("INTRADAY WARNING: hard Bear trigger is firing (VIX or credit stress). "
                       "The confirmed state updates after the close.")
            st["warned"] = today
    else:
        score, target = composite_score(sig, df)
        new = int(run_state_machine(target, sig.hard_bear).iloc[-1])
        prev = st.get("state", new)
        if new != prev:
            send_alert(format_alert(prev, new, sig.iloc[-1], score.iloc[-1], df.iloc[-1])
                       + "\nWhy: " + "; ".join(x["text"] for x in explain(sig.iloc[-1])))
        st.update(state=new, asof=str(df.index[-1].date()))
    json.dump(st, open(state_file, "w"))


def analyze(df):
    sig = compute_signals(df)
    score, target = composite_score(sig, df)
    states = run_state_machine(target, sig.hard_bear)
    rets = backtest(df, states)
    print("State occupancy:\n", states.map(STATE_NAMES).value_counts(normalize=True).round(3))
    print("\nState changes:", int((states.diff().fillna(0) != 0).sum()))
    print("\n", metrics(rets).round(3))
    return sig, score, states, rets


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--daily", action="store_true")
    ap.add_argument("--test-alert", action="store_true", help="send a test message to confirm alerts work")
    ap.add_argument("--scan", action="store_true", help="scheduled run: refresh dashboard JSON + alerts")
    ap.add_argument("--export", action="store_true", help="write regime_export.json for the dashboard")
    a = ap.parse_args()
    if a.test_alert:
        send_alert("Regime alerts are connected. You will get a message when the state changes.")
    elif a.scan:
        scan()
    elif a.export:
        export_dashboard(make_demo_data() if a.demo else load_data(), demo=a.demo, step=20 if a.demo else 5)
    elif a.demo:
        analyze(make_demo_data())
    elif a.backtest:
        analyze(load_data())
    elif a.daily:
        run_daily()
    else:
        ap.print_help()
