"""
CIS 3100 Trading System (Option 2)
- Reads designed trades from trades.csv
- Pulls price history from Yahoo Finance (yfinance) since each trade's init date
- Detects ENTRY / EXIT from the price data itself (works even if the app was off)
- Shows status as DONE / NOT DONE plus a percent-progress-to-target number
- /api/trades.json = course TradingManifest schema (public webservice)
- /api/details.json = full detail used by the dashboard
Run:  python app.py        (or: gunicorn app:app)
"""
import os, time, math
from datetime import datetime, timezone
import pandas as pd
from flask import Flask, jsonify, render_template_string

app = Flask(__name__)
TRADER = os.environ.get("TRADER_NAME", "Your Name - ON Trader")
RF_ANNUAL = float(os.environ.get("RISK_FREE", "0.04"))   # annual risk-free rate for Sharpe/Sortino
CSV = os.environ.get("TRADES_FILE", os.path.join(os.path.dirname(__file__), "trades.csv"))
_cache = {}  # symbol -> (timestamp, bars, live_price)


# ---------- data ----------
def get_bars(symbol, start):
    """Daily bars (Open/High/Low/Close) from `start` to today, cached 60s."""
    now = time.time()
    hit = _cache.get((symbol, start))
    if hit and now - hit[0] < 60:
        return hit[1], hit[2]
    import yfinance as yf
    t = yf.Ticker(symbol)
    bars = t.history(start=start, interval="1d", auto_adjust=False)
    bars.index = pd.to_datetime(bars.index).tz_localize(None).normalize()
    live = None
    try:
        live = float(t.fast_info["last_price"])
    except Exception:
        pass
    if live is None and len(bars):
        live = float(bars["Close"].iloc[-1])
    _cache[(symbol, start)] = (now, bars, live)
    return bars, live


# ---------- trade logic ----------
def evaluate(bars, live, entry, target, stop=None):
    """
    Rules (documented in your paper):
    * BUY fills at `entry` on the first bar whose Low <= entry   (limit buy)
    * SELL fills at `target` on a LATER bar whose High >= target (limit sell)
    * Optional stop: first later bar whose Low <= stop (stop wins if both hit same bar)
    """
    entry_i = exit_i = None
    outcome = None
    lows, highs = bars["Low"].values, bars["High"].values
    for i in range(len(bars)):
        if entry_i is None:
            if lows[i] <= entry:
                entry_i = i
            continue
        if stop is not None and lows[i] <= stop:
            exit_i, outcome = i, "STOPPED"; break
        if highs[i] >= target:
            exit_i, outcome = i, "TARGET_HIT"; break
    return entry_i, exit_i, outcome


def held_path(bars, entry_i, exit_i, entry, exit_price):
    """Daily price path while the position was held (entry price -> closes -> exit price)."""
    end = exit_i if exit_i is not None else len(bars) - 1
    px = bars["Close"].iloc[entry_i:end + 1].copy()
    if exit_i is not None:
        px.iloc[-1] = exit_price
    prev = pd.concat([pd.Series([entry], index=[px.index[0] - pd.Timedelta(days=1)]), px.iloc[:-1]])
    return px, prev.values


def ratios(daily_returns):
    r = pd.Series(daily_returns).dropna()
    if len(r) < 2:
        return None, None
    ex = r - RF_ANNUAL / 252
    sd = ex.std(ddof=1)
    dd = math.sqrt((ex.clip(upper=0) ** 2).mean())
    sharpe = float(ex.mean() / sd * math.sqrt(252)) if sd > 0 else None
    sortino = float(ex.mean() / dd * math.sqrt(252)) if dd > 0 else None
    return sharpe, sortino


def build_state():
    df = pd.read_csv(CSV, dtype=str, encoding="utf-8-sig", skipinitialspace=True).fillna("")
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(lambda col: col.str.strip())
    df = df[df["symbol"] != ""]
    trades, pnl_series, capital = [], [], 0.0
    for _, r in df.iterrows():
        entry, target = float(r.entry_price), float(r.exit_price)
        stop = float(r.stop_price) if r.stop_price else None
        shares = float(r.shares or 1)
        t = {"id": r.id, "symbol": r.symbol, "exchange": r.exchange, "init_date": r.init_date,
             "end_date": r.get("end_date", "") or str((pd.Timestamp(r.init_date) + pd.Timedelta(days=7)).date()),
             "doi": r.get("doi", "") or "ONON-pullback-whitepaper-2026-12-02",
             "entry_price": entry, "exit_price": target, "stop_price": stop, "shares": shares,
             "customers": [c.strip() for c in r.customers.split(";") if c.strip()]}
        try:
            bars, live = get_bars(r.symbol, r.init_date)
            bars = bars[bars.index >= pd.Timestamp(r.init_date)]
            if bars.empty:
                raise ValueError("no price data yet")
            t["design_price"] = float(bars["Close"].iloc[0])   # close on the start date
            ei, xi, outcome = evaluate(bars, live, entry, target, stop)
            t["last_price"] = round(live, 2)
            if ei is None:
                t.update(status="NOT_ENTERED", done=False, progress_pct=0.0,
                         pct_to_entry=round((live / entry - 1) * 100, 2), pnl_per_share=0.0)
            else:
                t["entry_date"] = str(bars.index[ei].date())
                px, prev = held_path(bars, ei, xi, entry, target if outcome == "TARGET_HIT" else stop)
                exit_px = None if xi is None else float(px.iloc[-1])
                mark = exit_px if exit_px is not None else live
                t["pnl_per_share"] = round(mark - entry, 2)
                t["return_pct"] = round((mark / entry - 1) * 100, 2)
                t["progress_pct"] = round((mark - entry) / (target - entry) * 100, 1)
                if xi is None:
                    t.update(status="OPEN", done=False)
                else:
                    t.update(status=outcome, done=True, exit_date=str(bars.index[xi].date()),
                             exit_fill=round(exit_px, 2))
                pnl_series.append(pd.Series((px.values - prev) * shares, index=px.index))
                capital += shares * entry
        except Exception as e:
            t.update(status="DATA_ERROR", done=False, progress_pct=None, error=str(e))
        trades.append(t)
    sharpe = sortino = None
    if pnl_series and capital:
        port = pd.concat(pnl_series, axis=1).fillna(0).sum(axis=1) / capital
        sharpe, sortino = ratios(port)
    realized = sum(t.get("pnl_per_share", 0) * t["shares"] for t in trades if t["done"])
    unreal = sum(t.get("pnl_per_share", 0) * t["shares"] for t in trades if t["status"] == "OPEN")
    return {"trader": TRADER, "generated_utc": datetime.now(timezone.utc).isoformat(),
            "customers": sorted({c for t in trades for c in t["customers"]}),
            "performance": {"sharpe": sharpe, "sortino": sortino, "realized_pnl": round(realized, 2),
                            "unrealized_pnl": round(unreal, 2), "risk_free_annual": RF_ANNUAL,
                            "note": "annualized from daily returns while positions were held"},
            "trades": trades}


# ---------- web ----------
@app.after_request
def cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"   # lets other teams' ERP/CRM consume it
    return resp


TRADER_FIRST = os.environ.get("TRADER_FIRST", "Pablo")
TRADER_LAST = os.environ.get("TRADER_LAST", "Aguilar Bautista")


def build_manifest(state):
    """Course 'TradingManifest' schema (trading_manifest_schema.json)."""
    out = []
    for t in state["trades"]:
        live = t.get("last_price")
        if live is None:
            live = t["entry_price"]          # fallback so required numbers are never null
        out.append({
            "ticker": t["symbol"],
            "start_date": t["init_date"],
            "start_price": t["entry_price"],
            "end_date": t["end_date"],
            "target_price": t["exit_price"],
            "doi": t["doi"],
            # health at initiation: % gap between the price when the trade was designed and the start price
            "initiation_status_metric": round(t.get("design_price", t["entry_price"]) / t["entry_price"] * 100 - 100, 2),
            # % deviation of the current price from the target price
            "pct_diff_current_vs_target": round((live / t["exit_price"] - 1) * 100, 2),
        })
    return {"trader_first_name": TRADER_FIRST, "trader_last_name": TRADER_LAST,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "trades": out}


@app.route("/api/trades.json")
def api():
    return jsonify(build_manifest(build_state()))


@app.route("/api/details.json")
def details():
    return jsonify(build_state())


PAGE = """<!doctype html><title>Trader</title><meta name=viewport content="width=device-width,initial-scale=1">
<style>body{font:15px system-ui;max-width:860px;margin:2rem auto;padding:0 1rem}
.card{border:1px solid #8884;border-radius:10px;padding:1rem;margin:1rem 0}
.bar{height:14px;background:#8883;border-radius:7px;overflow:hidden}.bar i{display:block;height:100%;background:#2a9d5c}
.tag{padding:2px 8px;border-radius:6px;font-weight:600}.done{background:#2a9d5c33}.not{background:#e9a82033}
small{opacity:.7}</style>
<h1 id=h>Loading…</h1><div id=perf></div><div id=t></div>
<script>
async function load(){
 const d=await (await fetch('/api/details.json')).json();
 h.textContent=d.trader;
 const p=d.performance;
 perf.innerHTML=`<p>Sharpe: <b>${p.sharpe==null?'n/a':p.sharpe.toFixed(2)}</b> · Sortino: <b>${p.sortino==null?'n/a':p.sortino.toFixed(2)}</b> · Realized P&L: <b>$${p.realized_pnl}</b> · Unrealized: <b>$${p.unrealized_pnl}</b><br><small>Updated ${d.generated_utc} · <a href="/api/trades.json">manifest JSON</a></small></p>`;
 t.innerHTML=d.trades.map(x=>{
  const pr=x.progress_pct==null?0:Math.max(0,Math.min(100,x.progress_pct));
  return `<div class=card><b>${x.symbol}</b> <small>${x.exchange}</small>
  <span class="tag ${x.done?'done':'not'}">${x.done?'DONE':'NOT DONE'}</span> <small>${x.status}</small>
  <p>Entry $${x.entry_price} → Target $${x.exit_price} · Last $${x.last_price??'?'}${x.stop_price?` · Stop $${x.stop_price}`:''}</p>
  <div class=bar><i style="width:${pr}%"></i></div>
  <p><b>${x.progress_pct==null?'n/a':x.progress_pct+'% of the way to target'}</b>
  ${x.status=='NOT_ENTERED'?` · price is ${x.pct_to_entry}% from entry`:''}
  ${x.error?` · ${x.error}`:''}<br><small>Customers: ${x.customers.join(', ')||'-'}</small></p></div>`}).join('');
}
load();setInterval(load,60000);
</script>"""


@app.route("/")
def home():
    return render_template_string(PAGE)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
