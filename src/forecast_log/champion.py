"""Pure-NumPy runtime loader & live inference engine for the A100 V3 Champion Ensemble.

Zero PyTorch / LightGBM / XGBoost / Pandas dependencies at runtime:
  - Evaluates all 4 bagged `ChampionFiLMNet` causal Transformer + FiLM networks,
    4 bagged `LightGBM` boosters, and 4 bagged `XGBoost` boosters in pure NumPy.
  - Serves strictly out-of-sample Purged Walk-Forward probabilities on resolved
    historical sessions (2015+) so backtest metrics never suffer in-sample leakage,
    while computing live pre-open probabilities on recent & newly refreshed bars.
"""
from __future__ import annotations

from bisect import bisect_left
from datetime import date
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from forecast_log.db import connect, db_path

MODEL_REL_PATH = Path(__file__).resolve().parent / "models" / "champion_v3.npz"

MARKET_IDS = {"ssec": 0, "qqq": 1, "spy": 2, "ndx": 3}
MARKET_SYMBOLS = {"ssec": "000001.SS", "qqq": "QQQ", "spy": "SPY", "ndx": "^NDX"}
CORE_INDEX_BAR_SYMBOLS: tuple[str, ...] = (
    "^NDX", "SPY", "QQQ", "000001.SS",
    "^TNX", "^FVX", "DX-Y.NYB", "HYG", "TLT",
    "^VIX", "^VIX3M", "^VIX9D", "^VVIX", "^VXN", "^SKEW",
    "USO", "GC=F", "RSP",
    "SH", "SDS", "PSQ", "QID",
    "FXI", "ASHR", "CNY=X",
    "510300.SS", "510050.SS", "510500.SS", "159919.SZ",
)
CORE_INDEX_MARKETS: tuple[str, ...] = ("ndx", "spy", "qqq", "ssec")

_WEIGHTS_CACHE: dict[str, Any] | None = None
_EVAL_MEM_CACHE: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}

_POS_WORDS = frozenset((
    "rally", "surge", "gain", "rise", "jump", "beat", "growth", "record", "cut",
    "stimulus", "support", "rebound", "recover", "optimis", "bull", "upgrade", "boom",
))
_NEG_WORDS = frozenset((
    "drop", "fall", "plunge", "slump", "slide", "crash", "fear", "warn", "tariff",
    "inflation", "hawkish", "hike", "default", "recession", "deficit", "selloff", "bear",
))


def _unpack_slot(packed: int | float | None, slot: int) -> int:
    if packed is None:
        return 0
    p = int(packed)
    if slot < 8:
        return (p >> (4 * slot)) & 0xF
    return (p >> (32 + 2 * (slot - 8))) & 0x3


def _norm_ssec_vol(vol: float | int | None) -> float:
    if vol is None:
        return math.nan
    v = float(vol)
    if not math.isfinite(v) or v <= 0:
        return math.nan
    return v / 10000.0 if v > 50_000_000.0 else v


def _roll_z(arr: np.ndarray, w: int = 252, min_p: int = 30) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan)
    for i in range(min_p - 1, n):
        win = arr[max(0, i - w + 1) : i + 1]
        fin = win[np.isfinite(win)]
        if len(fin) >= min_p and np.isfinite(arr[i]):
            sd = float(np.std(fin))
            if sd > 1e-10:
                out[i] = (float(arr[i]) - float(np.mean(fin))) / sd
    return out


def _expanding_z(values: np.ndarray, min_p: int = 90) -> np.ndarray:
    out = np.full(len(values), np.nan)
    s1, s2, cnt = 0.0, 0.0, 0
    for i, val in enumerate(values):
        if np.isfinite(val):
            v = float(val)
            s1 += v
            s2 += v * v
            cnt += 1
            if cnt >= min_p:
                m = s1 / cnt
                sd = math.sqrt(max(0.0, s2 / cnt - m * m))
                if sd > 1e-12:
                    out[i] = (v - m) / sd
    return out


def load_weights() -> dict[str, Any] | None:
    global _WEIGHTS_CACHE
    if _WEIGHTS_CACHE is not None:
        return _WEIGHTS_CACHE
    if not MODEL_REL_PATH.is_file():
        return None
    with np.load(MODEL_REL_PATH, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}

    nets = [{k.split(".", 1)[1]: raw[k] for k in raw if k.startswith(f"net{fi}.")} for fi in range(4)]
    lgbs = [{k.split(".", 1)[1]: raw[k] for k in raw if k.startswith(f"lgb{fi}.")} for fi in range(4)]
    xgbs = [{k.split(".", 1)[1]: raw[k] for k in raw if k.startswith(f"xgb{fi}.")} for fi in range(4)]

    oos_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    mkts = raw["oos_market"].tolist()
    dts = raw["oos_date"].tolist()
    p_champ = raw["oos_p_champion"]
    p_v3 = raw["oos_p_v3"] if "oos_p_v3" in raw else p_champ
    p_3d = raw["oos_p_3d"]
    p_net = raw["oos_p_net"]
    t88 = raw["oos_thr_88"]
    t92 = raw["oos_thr_92"]
    t05 = raw["oos_thr_05"]
    t03 = raw["oos_thr_03"] if "oos_thr_03" in raw else t05
    for i in range(len(mkts)):
        oos_lookup[(str(mkts[i]), str(dts[i]))] = {
            "p_up_5d": float(p_champ[i]),
            "p_v3": float(p_v3[i]),
            "p_up_3d": float(p_3d[i]),
            "p_net": float(p_net[i]),
            "thr_88": float(t88[i]),
            "thr_92": float(t92[i]),
            "thr_05": float(t05[i]),
            "thr_03": float(t03[i]),
            "source": "oos_walk_forward",
        }

    news_sent_map = dict(zip(raw["news_dates"].tolist(), raw["news_fin_sent"].tolist()))
    news_neg_map = dict(zip(raw["news_dates"].tolist(), raw["news_fin_neg"].tolist()))

    mkt_meta = {}
    for m_id in range(4):
        thr_q = raw[f"mkt{m_id}.thr_q"].tolist()
        thr_v = raw[f"mkt{m_id}.thr_v"].tolist()
        mkt_meta[m_id] = {
            "w": raw[f"mkt{m_id}.w"],
            "coef": raw[f"mkt{m_id}.coef"],
            "intercept": float(raw[f"mkt{m_id}.intercept"][0]),
            "thr": {round(float(q), 2): float(v) for q, v in zip(thr_q, thr_v)},
        }

    _WEIGHTS_CACHE = {
        "med": raw["med"],
        "center": raw["scaler_center"],
        "scale": raw["scaler_scale"],
        "tab_cols": [str(x) for x in raw["tab_cols"].tolist()],
        "seq_cols": [str(x) for x in raw["seq_cols"].tolist()],
        "nets": nets,
        "lgbs": lgbs,
        "xgbs": xgbs,
        "mkt_meta": mkt_meta,
        "oos_lookup": oos_lookup,
        "news_sent_map": news_sent_map,
        "news_neg_map": news_neg_map,
    }
    return _WEIGHTS_CACHE


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _ln(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def _eval_film_net(seq: np.ndarray, tab: np.ndarray, mkt_id: np.ndarray, st: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    b, t_len, _ = seq.shape
    m_e = st["mkt_emb.weight"][mkt_id]
    h = _ln(seq @ st["seq_in.0.weight"].T + st["seq_in.0.bias"], st["seq_in.1.weight"], st["seq_in.1.bias"])
    h = h + st["pos_emb"][:, :t_len, :] + 0.5 * m_e[:, None, :]
    causal_mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)
    d_model = h.shape[-1]
    n_heads = 4
    hd = d_model // n_heads

    for l_idx in range(2):
        pfx = f"tr.layers.{l_idx}"
        zn = _ln(h, st[f"{pfx}.norm1.weight"], st[f"{pfx}.norm1.bias"])
        qkv = zn @ st[f"{pfx}.self_attn.in_proj_weight"].T + st[f"{pfx}.self_attn.in_proj_bias"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(b, t_len, n_heads, hd).transpose(0, 2, 1, 3)
        k = k.reshape(b, t_len, n_heads, hd).transpose(0, 2, 1, 3)
        v = v.reshape(b, t_len, n_heads, hd).transpose(0, 2, 1, 3)
        att = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(hd) + causal_mask[None, None, :, :]
        att = np.exp(att - att.max(axis=-1, keepdims=True))
        att = att / att.sum(axis=-1, keepdims=True)
        ctx = (att @ v).transpose(0, 2, 1, 3).reshape(b, t_len, d_model)
        h = h + (ctx @ st[f"{pfx}.self_attn.out_proj.weight"].T + st[f"{pfx}.self_attn.out_proj.bias"])
        zn2 = _ln(h, st[f"{pfx}.norm2.weight"], st[f"{pfx}.norm2.bias"])
        ff = _gelu(zn2 @ st[f"{pfx}.linear1.weight"].T + st[f"{pfx}.linear1.bias"])
        h = h + (ff @ st[f"{pfx}.linear2.weight"].T + st[f"{pfx}.linear2.bias"])

    z = _ln(h, st["tr.norm.weight"], st["tr.norm.bias"]) if "tr.norm.weight" in st else h
    pw = z @ st["pool.weight"].T + st["pool.bias"]
    pw = np.exp(pw - pw.max(axis=1, keepdims=True))
    pw = pw / pw.sum(axis=1, keepdims=True)
    s_rep = 0.5 * (z * pw).sum(axis=1) + 0.5 * z[:, -1, :]

    mod_tab = tab * st["film_gamma.weight"][mkt_id] + st["film_beta.weight"][mkt_id]
    t1 = _gelu(_ln(mod_tab @ st["tab_mlp.0.weight"].T + st["tab_mlp.0.bias"], st["tab_mlp.1.weight"], st["tab_mlp.1.bias"]))
    t_rep = _gelu(_ln(t1 @ st["tab_mlp.4.weight"].T + st["tab_mlp.4.bias"], st["tab_mlp.5.weight"], st["tab_mlp.5.bias"]))

    f_in = np.concatenate([s_rep, t_rep, m_e], axis=-1)
    f = _gelu(_ln(f_in @ st["fuse.0.weight"].T + st["fuse.0.bias"], st["fuse.1.weight"], st["fuse.1.bias"]))
    out = f @ st["shared_head.weight"].T + st["shared_head.bias"]
    for m in range(4):
        sel = mkt_id == m
        if np.any(sel):
            out[sel] += 0.6 * (f[sel] @ st[f"mkt_heads.{m}.weight"].T + st[f"mkt_heads.{m}.bias"])

    p5 = 0.60 / (1.0 + np.exp(-out[:, 0])) + 0.40 / (1.0 + np.exp(-out[:, 2]))
    p3 = 1.0 / (1.0 + np.exp(-out[:, 1]))
    return p5, p3


def _eval_trees(X: np.ndarray, t: dict[str, np.ndarray], is_xgb: bool) -> np.ndarray:
    n = X.shape[0]
    feat, thresh, left, right, val, dl = t["feat"], t["thresh"], t["left"], t["right"], t["val"], t["def_left"]
    total = np.full(n, float(t["base_margin"][0]) if is_xgb else 0.0, dtype=np.float64)
    rows = np.arange(n)
    for root in t["roots"]:
        cur = np.full(n, int(root), dtype=np.int32)
        for _ in range(6):
            f = feat[cur]
            act = f >= 0
            if not np.any(act):
                break
            ar, ac, af = rows[act], cur[act], f[act]
            xv = X[ar, af]
            isnan = ~np.isfinite(xv)
            go_l = np.where(isnan, dl[ac] == 1, xv < np.float32(thresh[ac]) if is_xgb else xv <= thresh[ac])
            cur[ar] = np.where(go_l, left[ac], right[ac])
        total += val[cur]
    return 1.0 / (1.0 + np.exp(-total))


def _lexicon_day_sentiment(titles: list[str]) -> tuple[float, float]:
    if not titles:
        return 0.0, 0.15
    pos_s, neg_s = 0.0, 0.0
    for t in titles[:32]:
        low = t.lower()
        p_hit = sum(1 for w in _POS_WORDS if w in low)
        n_hit = sum(1 for w in _NEG_WORDS if w in low)
        tot = p_hit + n_hit + 2.0
        p_prob = (p_hit + 0.4) / tot
        n_prob = (n_hit + 0.4) / tot
        pos_s += p_prob - n_prob
        neg_s += n_prob
    k = len(titles[:32])
    return pos_s / k, neg_s / k


def _compute_all_live_tail(root: Path, weights: dict[str, Any], tail_k: int = 25) -> dict[str, dict[str, dict[str, Any]]]:
    """Run live pure-NumPy inference on the most recent `tail_k` sessions of each market."""
    path = db_path(root)
    if not path.is_file():
        return {}
    conn = connect(path)
    try:
        sym_ph = ", ".join("?" for _ in CORE_INDEX_BAR_SYMBOLS)
        mkt_ph = ", ".join("?" for _ in CORE_INDEX_MARKETS)
        b_rows = conn.execute(
            f"SELECT symbol, date, open, high, low, close, volume FROM bars "
            f"WHERE is_closed = 1 AND close > 0 AND symbol IN ({sym_ph}) ORDER BY symbol, date",
            CORE_INDEX_BAR_SYMBOLS,
        ).fetchall()
        s_rows = conn.execute(
            f"SELECT market, date, flag, sell_flag, factors_packed FROM signals "
            f"WHERE market IN ({mkt_ph}) ORDER BY market, date",
            CORE_INDEX_MARKETS,
        ).fetchall()
    finally:
        conn.close()

    bars: dict[str, dict[str, Any]] = {}
    for r in b_rows:
        sym = str(r["symbol"])
        d_s = str(r["date"])
        b = bars.setdefault(sym, {"dates": [], "o": [], "h": [], "l": [], "c": [], "v": []})
        if b["dates"] and b["dates"][-1] == d_s:
            idx = -1
            b["o"][idx] = float(r["open"]) if r["open"] is not None else math.nan
            b["h"][idx] = float(r["high"]) if r["high"] is not None else math.nan
            b["l"][idx] = float(r["low"]) if r["low"] is not None else math.nan
            b["c"][idx] = float(r["close"])
            b["v"][idx] = _norm_ssec_vol(r["volume"]) if sym == "000001.SS" else (float(r["volume"]) if r["volume"] and float(r["volume"]) > 0 else math.nan)
        else:
            b["dates"].append(d_s)
            b["o"].append(float(r["open"]) if r["open"] is not None else math.nan)
            b["h"].append(float(r["high"]) if r["high"] is not None else math.nan)
            b["l"].append(float(r["low"]) if r["low"] is not None else math.nan)
            b["c"].append(float(r["close"]))
            b["v"].append(_norm_ssec_vol(r["volume"]) if sym == "000001.SS" else (float(r["volume"]) if r["volume"] and float(r["volume"]) > 0 else math.nan))

    if "SPY" not in bars or "000001.SS" not in bars:
        return {}

    sig_by_mkt: dict[str, dict[str, tuple[int, int, int]]] = {}
    for r in s_rows:
        sig_by_mkt.setdefault(str(r["market"]), {})[str(r["date"])] = (
            int(r["flag"] or 0),
            int(r["sell_flag"] or 0),
            int(r["factors_packed"] or 0),
        )

    # 彻底切断实时推理与 `news` 表的耦合：新日期不再做单词计数拼接，避免 FinBERT -> Lexicon 尺度断层
    sent_map = dict(weights["news_sent_map"])
    neg_map = dict(weights["news_neg_map"])
    max_cached_news = max(sent_map.keys()) if sent_map else "1900-01-01"

    all_dates = sorted(set(bars["SPY"]["dates"]).union(set(bars["000001.SS"]["dates"])))
    all_ords = [date.fromisoformat(d).toordinal() for d in all_dates]
    n_all = len(all_dates)
    d_idx_map = {d: i for i, d in enumerate(all_dates)}

    def ffill_arr(sym: str, dv: bool = False) -> np.ndarray:
        out = np.full(n_all, np.nan)
        b = bars.get(sym)
        if not b:
            return out
        for d_s, c_v, v_v in zip(b["dates"], b["c"], b["v"]):
            pos = d_idx_map.get(d_s)
            if pos is not None:
                out[pos] = (c_v * v_v) if dv else c_v
        last = math.nan
        last_ord = -10**9
        for i in range(n_all):
            if math.isfinite(out[i]):
                last = out[i]
                last_ord = all_ords[i]
            elif math.isfinite(last) and (all_ords[i] - last_ord) <= 14:
                out[i] = last
            else:
                out[i] = math.nan
        return out

    tnx, fvx, dxy = ffill_arr("^TNX"), ffill_arr("^FVX"), ffill_arr("DX-Y.NYB")
    hyg, tlt = ffill_arr("HYG"), ffill_arr("TLT")
    vix, vix3m, vix9d, vvix, vxn, skew = (
        ffill_arr("^VIX"), ffill_arr("^VIX3M"), ffill_arr("^VIX9D"),
        ffill_arr("^VVIX"), ffill_arr("^VXN"), ffill_arr("^SKEW"),
    )
    uso, gold = ffill_arr("USO"), ffill_arr("GC=F")
    rsp, spy, qqq = ffill_arr("RSP"), ffill_arr("SPY"), ffill_arr("QQQ")
    fxi, ashr, cny = ffill_arr("FXI"), ffill_arr("ASHR"), ffill_arr("CNY=X")

    def sdiff(a: np.ndarray, k: int) -> np.ndarray:
        o = np.full(n_all, np.nan)
        o[k:] = a[k:] - a[:-k]
        return o

    def slret(a: np.ndarray, k: int) -> np.ndarray:
        o = np.full(n_all, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            l = np.where(a > 0, np.log(a), np.nan)
        o[k:] = l[k:] - l[:-k]
        return o

    vix_off = np.full(n_all, np.nan)
    for i in range(252, n_all):
        w = vix[i - 251 : i + 1]
        if np.all(np.isfinite(w)) and np.median(w) > 0:
            vix_off[i] = math.log(vix[i] / float(np.median(w)))

    f1 = -_expanding_z(sdiff(tnx, 20), 90)
    f2 = -_expanding_z(sdiff(tnx, 5), 90)
    f3 = -_expanding_z(slret(dxy, 20), 90)
    f4 = _expanding_z(slret(hyg / np.where(tlt > 0, tlt, np.nan), 20), 90)
    f5 = _expanding_z(vix_off, 90)
    st = np.column_stack([f1, f2, f3, f4, f5])
    comp5 = np.full(n_all, np.nan)
    fin_c5 = np.isfinite(st)
    cnt_c5 = fin_c5.sum(axis=1)
    warm_c5 = np.flatnonzero(cnt_c5 == 5)
    if len(warm_c5):
        ok_c5 = (np.arange(n_all) >= int(warm_c5[0])) & (cnt_c5 >= 4)
        comp5[ok_c5] = np.where(fin_c5, st, 0.0).sum(axis=1)[ok_c5] / cnt_c5[ok_c5]
    comp5_pct = np.full(n_all, np.nan)
    from bisect import bisect_right, insort
    hc: list[float] = []
    for i, v in enumerate(comp5):
        if np.isfinite(v):
            fv = float(v)
            insort(hc, fv)
            if len(hc) >= 120:
                comp5_pct[i] = bisect_right(hc, fv) / len(hc)

    dv_sh, dv_sds, dv_psq, dv_qid = ffill_arr("SH", True), ffill_arr("SDS", True), ffill_arr("PSQ", True), ffill_arr("QID", True)
    dv_spy, dv_qqq = ffill_arr("SPY", True), ffill_arr("QQQ", True)
    sr_us = (dv_sh + 2.0 * dv_sds + dv_psq + 2.0 * dv_qid) / np.where((dv_spy + dv_qqq) > 0, dv_spy + dv_qqq, np.nan)
    short_z20_us = _roll_z(np.where(sr_us > 0, np.log(sr_us), np.nan), 20, 20)

    ssec_b = bars["000001.SS"]
    ssec_dv_map = {d: c_v * v_v for d, c_v, v_v in zip(ssec_b["dates"], ssec_b["c"], ssec_b["v"]) if math.isfinite(c_v) and math.isfinite(v_v) and v_v > 0}
    hz_mat = np.full((n_all, 4), np.nan)
    for j, sym in enumerate(("510300.SS", "510050.SS", "510500.SS", "159919.SZ")):
        eb = bars.get(sym)
        if not eb:
            continue
        m_dates, m_ratios = [], []
        for d_s, c_v, v_v in zip(eb["dates"], eb["c"], eb["v"]):
            den = ssec_dv_map.get(d_s)
            if den and den > 0 and math.isfinite(c_v) and math.isfinite(v_v) and v_v > 0:
                m_dates.append(d_s)
                m_ratios.append(math.log((c_v * v_v) / den))
        z_arr = _roll_z(np.array(m_ratios, dtype=np.float64), 20, 20)
        for d_s, z_v in zip(m_dates, z_arr):
            pos = d_idx_map.get(d_s)
            if pos is not None:
                hz_mat[pos, j] = z_v
        last = math.nan
        last_ord = -10**9
        for i in range(n_all):
            if math.isfinite(hz_mat[i, j]):
                last = hz_mat[i, j]
                last_ord = all_ords[i]
            elif math.isfinite(last) and (all_ords[i] - last_ord) <= 14:
                hz_mat[i, j] = last
            else:
                hz_mat[i, j] = math.nan

    h_act = np.sum(np.isfinite(hz_mat), axis=1)
    h_mean = np.zeros(n_all, dtype=np.float64)
    if np.any(h_act > 0):
        h_mean[h_act > 0] = np.nanmean(hz_mat[h_act > 0], axis=1)

    ev_file = root / "data" / "events.json"
    cal = json.loads(ev_file.read_text(encoding="utf-8"))["calendar"] if ev_file.is_file() else {"cpi": [], "nfp": [], "fomc": []}
    def days_to(ev_list: list[str]) -> np.ndarray:
        ords = sorted(date.fromisoformat(d).toordinal() for d in ev_list)
        out = np.full(n_all, 30.0)
        for i, d_s in enumerate(all_dates):
            cur = date.fromisoformat(d_s).toordinal()
            p = bisect_left(ords, cur)
            if p < len(ords):
                out[i] = min(30.0, float(ords[p] - cur))
        return out

    to_cpi, to_nfp, to_fomc = days_to(cal["cpi"]), days_to(cal["nfp"]), days_to(cal["fomc"])

    fs = np.full(n_all, np.nan)
    fn = np.full(n_all, np.nan)
    for i, d_s in enumerate(all_dates):
        if d_s in sent_map:
            fs[i] = sent_map[d_s]
            fn[i] = neg_map[d_s]
    # Forward-fill up to 3 days then 0
    for arr in (fs, fn):
        last, gap = 0.0, 99
        for i in range(n_all):
            if math.isfinite(arr[i]):
                last, gap = arr[i], 0
            elif gap < 3:
                arr[i] = last
                gap += 1
            else:
                arr[i] = 0.0

    z_fs = _roll_z(fs, 60, 20)
    z_fn = _roll_z(fn, 60, 20)
    for i, d_s in enumerate(all_dates):
        if d_s > max_cached_news:
            z_fs[i] = 0.0
            z_fn[i] = 0.0

    cross_mat = np.column_stack([
        comp5, comp5_pct, f1, f2, f3, f4, f5,
        sdiff(tnx, 5), _roll_z(tnx - fvx, 252, 40),
        np.log(np.where((vix > 0) & (vix3m > 0), vix / vix3m, np.nan)),
        np.log(np.where((vix9d > 0) & (vix > 0), vix9d / vix, np.nan)),
        np.log(np.where((vxn > 0) & (vix > 0), vxn / vix, np.nan)),
        _roll_z(np.where(vvix > 0, np.log(vvix), np.nan), 20, 20),
        _roll_z(skew, 252, 40), (skew >= 145.0).astype(np.float64),
        slret(uso, 20), slret(gold, 20),
        slret(rsp / np.where(spy > 0, spy, np.nan), 20),
        slret(qqq / np.where(spy > 0, spy, np.nan), 20),
        slret(fxi, 1), slret(fxi, 5), slret(ashr, 1), slret(cny, 20),
        short_z20_us, h_mean, ((h_act >= 3) & (h_mean >= 1.5)).astype(np.float64),
        ((to_cpi <= 3.0) & (comp5_pct >= 0.5)).astype(np.float64),
        ((to_nfp >= 3.0) & (to_nfp <= 7.0) & (comp5_pct >= 0.5)).astype(np.float64),
        (to_fomc <= 1.0).astype(np.float64),
        z_fs, z_fn,
    ]).astype(np.float32)

    tab_cols = weights["tab_cols"]
    seq_cols = weights["seq_cols"]
    seq_idx = [tab_cols.index(c) for c in seq_cols]
    med = weights["med"]
    center = weights["center"]
    scale = weights["scale"]

    out_by_mkt: dict[str, dict[str, dict[str, Any]]] = {}
    for mkt, sym in MARKET_SYMBOLS.items():
        if sym not in bars:
            continue
        m_id = MARKET_IDS[mkt]
        b = bars[sym]
        msig = sig_by_mkt.get(mkt, {})
        # Include any signal dates that don't yet have closed bars (e.g. intraday / pre-open)
        extra_sig_dates = sorted(d for d in msig if d > b["dates"][-1])
        dates = list(b["dates"]) + extra_sig_dates + ["next_open"]
        n_m = len(dates)
        n_b = len(b["dates"])

        c = np.full(n_m, np.nan)
        o = np.full(n_m, np.nan)
        v = np.full(n_m, np.nan)
        c[:n_b] = b["c"]
        o[:n_b] = b["o"]
        v[:n_b] = b["v"]

        log_c = np.where(c > 0, np.log(c), np.nan)
        ret1 = np.full(n_m, np.nan)
        ret1[1:] = log_c[1:] - log_c[:-1]
        sig20 = np.full(n_m, np.nan)
        for i in range(19, n_m):
            w = ret1[i - 19 : i + 1]
            if np.all(np.isfinite(w)):
                sig20[i] = float(np.std(w))

        def rk(k: int) -> np.ndarray:
            r = np.full(n_m, np.nan)
            r[k:] = log_c[k:] - log_c[:-k]
            return r

        r5, r10, r20, r60 = rk(5), rk(10), rk(20), rk(60)
        s5 = np.where(sig20 > 1e-8, r5 / (math.sqrt(5.0) * sig20), np.nan)
        s10 = np.where(sig20 > 1e-8, r10 / (math.sqrt(10.0) * sig20), np.nan)
        s20 = np.where(sig20 > 1e-8, r20 / (math.sqrt(20.0) * sig20), np.nan)
        vol_z20 = _roll_z(np.where(v > 0, np.log(v), np.nan), 20, 20)
        dd60 = np.full(n_m, np.nan)
        for i in range(59, n_m):
            if np.isfinite(sig20[i]) and sig20[i] > 1e-8 and np.all(np.isfinite(log_c[i - 59 : i + 1])):
                dd60[i] = (log_c[i] - float(np.max(log_c[i - 59 : i + 1]))) / (math.sqrt(20.0) * sig20[i])

        tgt_raw = np.column_stack([
            np.where(sig20 > 1e-8, ret1 / sig20, np.nan),
            s5, s10, s20, r60, vol_z20, s5 * vol_z20, dd60,
            _roll_z(np.where(sig20 > 0, np.log(sig20), np.nan), 252, 40),
        ]).astype(np.float32)
        tgt_t1 = np.full_like(tgt_raw, np.nan)
        tgt_t1[1:] = tgt_raw[:-1]
        # For extra_sig_dates / next_open beyond n_b, forward-fill last closed T-1 row (n_b - 1)
        for i in range(n_b + 1, n_m):
            tgt_t1[i] = tgt_raw[n_b - 1]

        gap_ret = np.zeros(n_m, dtype=np.float32)
        gap_z = np.zeros(n_m, dtype=np.float32)
        for i in range(1, n_b):
            if np.isfinite(o[i]) and o[i] > 0 and np.isfinite(c[i - 1]) and c[i - 1] > 0:
                gr = math.log(o[i] / c[i - 1])
                gap_ret[i] = gr
                if np.isfinite(sig20[i - 1]) and sig20[i - 1] > 1e-8:
                    gap_z[i] = float(np.clip(gr / sig20[i - 1], -6.0, 6.0))

        al_cross = np.full((n_m, cross_mat.shape[1]), np.nan, dtype=np.float32)
        for i, d_s in enumerate(dates):
            q_d = "9999-12-31" if d_s == "next_open" else d_s
            idx = bisect_left(all_dates, q_d) - 1
            if idx >= 0:
                al_cross[i] = cross_mat[idx]

        rb_full = np.zeros(n_m, dtype=np.float32)
        rs_full = np.zeros(n_m, dtype=np.float32)
        for i, d_s in enumerate(dates):
            if d_s in msig:
                fl, sfl, fp = msig[d_s]
                if mkt in ("spy", "qqq"):
                    sl = [_unpack_slot(fp, s) for s in range(9)]
                    rb_full[i] = float(((sl[0] > 0) or (sl[1] > 0) or (sl[2] > 0)) and sl[3] == 0 and sl[4] == 0 and sl[5] == 0 and sl[7] == 0 and sl[8] == 0)
                else:
                    rb_full[i] = float(fl)
                rs_full[i] = float(sfl)

        X_tab = np.column_stack([tgt_t1, al_cross, gap_ret, gap_z, rb_full, rs_full]).astype(np.float32)
        s_raw = np.clip(np.nan_to_num(X_tab[:, seq_idx], nan=0.0), -6.0, 6.0)

        eval_start = max(44, n_m - tail_k)
        eval_indices = list(range(eval_start, n_m))
        seqs = np.stack([s_raw[i - 44 : i + 1] for i in eval_indices], axis=0).astype(np.float32)
        X_sub = X_tab[eval_indices]
        X_imp = X_sub.copy()
        bad = ~np.isfinite(X_imp)
        if np.any(bad):
            X_imp[bad] = np.take(med, np.where(bad)[1])
        X_nn = np.clip((X_imp - center) / scale, -5.0, 5.0).astype(np.float32)
        mkt_arr = np.full(len(eval_indices), m_id, dtype=np.int64)
        X_gb = np.column_stack([X_sub, mkt_arr]).astype(np.float32)

        net_p5 = np.mean([_eval_film_net(seqs, X_nn, mkt_arr, st)[0] for st in weights["nets"]], axis=0)
        net_p3 = np.mean([_eval_film_net(seqs, X_nn, mkt_arr, st)[1] for st in weights["nets"]], axis=0)
        lgb_p5 = np.mean([_eval_trees(X_gb, t, is_xgb=False) for t in weights["lgbs"]], axis=0)
        xgb_p5 = np.mean([_eval_trees(X_gb, t, is_xgb=True) for t in weights["xgbs"]], axis=0)

        meta = weights["mkt_meta"][m_id]
        raw_ens = np.column_stack([net_p5, lgb_p5, xgb_p5]) @ meta["w"]
        logit = np.column_stack([raw_ens, X_sub[:, -2], X_sub[:, -1]]) @ meta["coef"] + meta["intercept"]
        cal_p5 = 1.0 / (1.0 + np.exp(-logit))

        thr = meta["thr"]
        comp5_col = tab_cols.index("comp5") if "comp5" in tab_cols else -1
        s5_col = tab_cols.index("s5") if "s5" in tab_cols else -1
        last_b_dt = date.fromisoformat(b["dates"][-1])
        mkt_map: dict[str, dict[str, Any]] = {}
        for k_i, idx in enumerate(eval_indices):
            d_s = dates[idx]
            dt_obj = last_b_dt if d_s == "next_open" else date.fromisoformat(d_s)
            q_d = "9999-12-31" if d_s == "next_open" else d_s
            c_idx = bisect_left(all_dates, q_d) - 1
            is_blind = bool(
                c_idx < 0
                or (dt_obj - date.fromisoformat(all_dates[c_idx])).days > 14
                or (comp5_col >= 0 and not math.isfinite(float(X_sub[k_i, comp5_col])))
                or (s5_col >= 0 and not math.isfinite(float(X_sub[k_i, s5_col])))
            )
            p5 = float(cal_p5[k_i])
            mkt_map[d_s] = {
                "p_up_5d": p5,
                "p_v3": p5,
                "p_up_3d": float(net_p3[k_i]),
                "p_net": float(net_p5[k_i]),
                "thr_88": thr[0.88],
                "thr_92": thr[0.92],
                "thr_05": thr[0.05],
                "thr_03": thr.get(0.03, thr[0.05]),
                "blind": is_blind,
                "source": "live_numpy_ensemble",
            }
        out_by_mkt[mkt] = mkt_map

    return out_by_mkt


def _get_live_map(root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    weights = load_weights()
    if weights is None:
        return {}
    path = db_path(root)
    if not path.is_file():
        return {}
    conn = connect(path)
    try:
        sym_ph = ", ".join("?" for _ in CORE_INDEX_BAR_SYMBOLS)
        mkt_ph = ", ".join("?" for _ in CORE_INDEX_MARKETS)
        fp_row = conn.execute(
            f"SELECT MAX(date), COUNT(*), MAX(fetched_at) FROM bars WHERE symbol IN ({sym_ph})",
            CORE_INDEX_BAR_SYMBOLS,
        ).fetchone()
        sig_row = conn.execute(
            f"SELECT MAX(date), COUNT(*) FROM signals WHERE market IN ({mkt_ph})",
            CORE_INDEX_MARKETS,
        ).fetchone()
    finally:
        conn.close()
    key = (str(root.resolve()), f"{tuple(fp_row) if fp_row else None}:{tuple(sig_row) if sig_row else None}")
    cached = _EVAL_MEM_CACHE.get(key)
    if cached is not None:
        return cached
    res = _compute_all_live_tail(root, weights, tail_k=25)
    if len(_EVAL_MEM_CACHE) >= 4:
        _EVAL_MEM_CACHE.pop(next(iter(_EVAL_MEM_CACHE)))
    _EVAL_MEM_CACHE[key] = res
    return res


def get_day_prediction(root: Path, market: str, date_str: str) -> dict[str, Any] | None:
    weights = load_weights()
    if weights is None:
        return None
    mkt = market if market in MARKET_IDS else "spy"
    oos = weights["oos_lookup"].get((mkt, date_str))
    if oos is not None:
        return oos
    live = _get_live_map(root).get(mkt, {})
    return live.get(date_str)


OOS_BENCHMARKS: dict[str, dict[str, Any]] = {
    "ssec": {
        "auc_2015": 0.5518,
        "auc_2020": 0.5662,
        "brier_2015": 0.2457,
        "buy_hit_2015": 0.7558,
        "sell_hit_2015": 0.7037,
        "hf_buy_n": 172,
        "hf_buy_hit_5d": 0.7558,
        "hf_buy_hit_d3d5": 0.8430,
        "hf_buy_avg_ret5_pct": 1.096,
        "hf_sell_n": 27,
        "hf_sell_hit_5d": 0.7037,
        "hf_combined_n": 199,
        "hf_combined_hit_5d": 0.7487,
        "sniper_buy_n": 35,
        "sniper_buy_hit_5d": 0.7143,
        "sniper_buy_hit_d3d5": 0.8286,
        "sniper_buy_tp_hit": 0.8571,
        "sniper_buy_avg_ret5_pct": 1.311,
        "sniper_sell_n": 12,
        "sniper_sell_hit_5d": 0.7500,
        "sniper_sell_hit_d3d5": 0.8333,
    },
    "qqq": {
        "auc_2015": 0.5330,
        "auc_2020": 0.5391,
        "brier_2015": 0.2402,
        "buy_hit_2015": 0.7250,
        "resonance_hit_2015": 0.7285,
        "sell_hit_2015": 0.6486,
        "hf_buy_n": 280,
        "hf_buy_hit_5d": 0.7250,
        "hf_buy_hit_d3d5": 0.8250,
        "hf_buy_avg_ret5_pct": 1.477,
        "hf_sell_n": 37,
        "hf_sell_hit_5d": 0.6486,
        "hf_combined_n": 317,
        "hf_combined_hit_5d": 0.7161,
        "sniper_buy_n": 27,
        "sniper_buy_hit_5d": 0.8148,
        "sniper_buy_hit_d3d5": 0.8519,
        "sniper_buy_tp_hit": 0.9630,
        "sniper_buy_avg_ret5_pct": 3.528,
        "sniper_sell_n": 24,
        "sniper_sell_hit_5d": 0.6250,
        "sniper_sell_hit_d3d5": 0.7917,
    },
    "spy": {
        "auc_2015": 0.5405,
        "auc_2020": 0.5572,
        "brier_2015": 0.2393,
        "buy_hit_2015": 0.7329,
        "sell_hit_2015": 0.7143,
        "hf_buy_n": 307,
        "hf_buy_hit_5d": 0.7329,
        "hf_buy_hit_d3d5": 0.8176,
        "hf_buy_avg_ret5_pct": 0.853,
        "hf_sell_n": 28,
        "hf_sell_hit_5d": 0.7143,
        "hf_combined_n": 335,
        "hf_combined_hit_5d": 0.7313,
        "sniper_buy_n": 38,
        "sniper_buy_hit_5d": 0.8158,
        "sniper_buy_hit_d3d5": 0.9211,
        "sniper_buy_tp_hit": 0.9211,
        "sniper_buy_avg_ret5_pct": 2.485,
        "sniper_sell_n": 18,
        "sniper_sell_hit_5d": 0.7222,
        "sniper_sell_hit_d3d5": 0.9444,
    },
}


def _eval_sniper_flags(eff_mkt: str, srec: dict[str, Any] | None, pv3: float | None, t88: float | None, t03: float | None) -> tuple[int, int]:
    if srec is None or srec.get("blind"):
        return 0, 0
    pb = srec["p_sniper_buy"]
    ps = srec["p_sniper_sell"]
    if eff_mkt == "spy":
        is_sb = 1 if (pb >= srec["buy_q965"] and pv3 is not None and t88 is not None and pv3 >= t88) else 0
        is_ss = 1 if (ps >= srec["sell_q99"] and not is_sb) else 0
    elif eff_mkt == "qqq":
        is_sb = 1 if pb >= srec["buy_q985"] else 0
        is_ss = 1 if (ps >= srec["sell_q985"] and pv3 is not None and t03 is not None and pv3 <= t03 and not is_sb) else 0
    else:
        is_sb = 1 if pb >= srec["buy_q985"] else 0
        is_ss = 1 if (ps >= srec["sell_q99"] and not is_sb) else 0
    return is_sb, is_ss


def enrich_cross_doc(
    root: Path,
    market: str,
    dates: list[str],
    rule_flags: list[int] | None = None,
    rule_sell_flags: list[int] | None = None,
) -> dict[str, Any] | None:
    """Build point-in-time V5 High-Frequency + V4 Sniper signal arrays & summary metadata for `load_cross_market`."""
    from forecast_log.highfreq import get_highfreq_gate_masks, get_highfreq_live_map, load_highfreq_weights
    from forecast_log.sniper import get_sniper_live_map, load_sniper_weights

    weights = load_weights()
    if weights is None or market not in ("ssec", "qqq", "spy", "ndx"):
        return None
    eff_mkt = "qqq" if market == "ndx" else market
    live_mkt = _get_live_map(root).get(eff_mkt, {})
    oos_lookup = weights["oos_lookup"]
    meta_thr = weights["mkt_meta"][MARKET_IDS[eff_mkt]]["thr"]

    sw = load_sniper_weights()
    sniper_oos = sw["oos_lookup"] if sw is not None else {}
    sniper_live = get_sniper_live_map(root).get(eff_mkt, {}) if sw is not None else {}

    hw = load_highfreq_weights()
    hf_oos = hw["oos_lookup"] if hw is not None else {}
    hf_live = get_highfreq_live_map(root).get(eff_mkt, {}) if hw is not None else {}
    hf_gates = get_highfreq_gate_masks(root).get(eff_mkt, {}) if hw is not None else {}

    p5_list: list[float | None] = []
    p3_list: list[float | None] = []
    p_tp_list: list[float | None] = []
    p_sniper_list: list[float | None] = []
    buy_flags: list[int] = []
    resonance_buy_flags: list[int] = []
    sell_flags: list[int] = []
    sniper_buy_flags: list[int] = []
    sniper_sell_flags: list[int] = []
    ai_gate_masks: list[int] = []

    gate_cut = {"ssec": 0.533, "qqq": 0.612, "spy": 0.608}.get(eff_mkt, 0.60)

    for idx, d_s in enumerate(dates):
        rec = oos_lookup.get((eff_mkt, d_s)) or live_mkt.get(d_s)
        srec = sniper_oos.get((eff_mkt, d_s)) or sniper_live.get(d_s)
        hrec = hf_oos.get((eff_mkt, d_s)) or hf_live.get(d_s)
        r_buy = int(rule_flags[idx]) if (rule_flags is not None and idx < len(rule_flags) and rule_flags[idx]) else 0
        r_sell = int(rule_sell_flags[idx]) if (rule_sell_flags is not None and idx < len(rule_sell_flags) and rule_sell_flags[idx]) else 0
        if rec is None and hrec is None:
            p5_list.append(None)
            p3_list.append(None)
            p_tp_list.append(None)
            p_sniper_list.append(None)
            buy_flags.append(r_buy if d_s < "2015-01-01" else 0)
            resonance_buy_flags.append(r_buy if d_s < "2015-01-01" else 0)
            sell_flags.append(r_sell if d_s < "2015-01-01" else 0)
            sniper_buy_flags.append(0)
            sniper_sell_flags.append(0)
            ai_gate_masks.append(0)
        else:
            p5_v3 = rec["p_up_5d"] if rec is not None else None
            pv3 = rec.get("p_v3", p5_v3) if rec is not None else None
            t88 = rec["thr_88"] if rec is not None else None
            t03 = rec.get("thr_03", rec["thr_05"]) if rec is not None else None

            if hrec is not None:
                p5_out = hrec["p_hf"]
                is_ai_buy = int(hrec["buy_flag"])
                is_ai_sell = int(hrec["sell_flag"]) if not is_ai_buy else 0
                is_res_buy = 1 if (is_ai_buy and p5_out >= hrec["thr_strong"]) else 0
                ptp_out = srec["p_tp_5d"] if srec is not None else hrec["p_tp_hf"]
            else:
                p5_out = float(p5_v3)
                is_ai_buy = 1 if (pv3 is not None and t88 is not None and pv3 >= t88) else 0
                is_ai_sell = 1 if (pv3 is not None and t03 is not None and pv3 <= t03 and not is_ai_buy) else 0
                is_res_buy = 1 if (is_ai_buy and p5_out >= gate_cut) else 0
                ptp_out = srec["p_tp_5d"] if srec is not None else None

            p5_list.append(round(p5_out, 4))
            p3_list.append(round(rec["p_up_3d"], 4) if rec is not None else None)
            p_tp_list.append(round(ptp_out, 4) if ptp_out is not None else None)
            p_sniper_list.append(round(srec["p_sniper_buy"], 4) if srec is not None else None)
            is_sb, is_ss = _eval_sniper_flags(eff_mkt, srec, pv3, t88, t03)
            if eff_mkt == "qqq" and is_ss and not is_ai_buy:
                is_ai_sell = 1
            buy_flags.append(is_ai_buy)
            resonance_buy_flags.append(is_res_buy)
            sell_flags.append(is_ai_sell)
            sniper_buy_flags.append(is_sb)
            sniper_sell_flags.append(is_ss)
            ai_gate_masks.append(int(hf_gates.get(d_s, 0)))

    next_open = live_mkt.get("next_open")
    last_day = (live_mkt.get(dates[-1]) or oos_lookup.get((eff_mkt, dates[-1]))) if dates else None
    active_rec = next_open or last_day
    active_srec = sniper_live.get("next_open") or ((sniper_live.get(dates[-1]) or sniper_oos.get((eff_mkt, dates[-1]))) if dates else None)
    active_hrec = hf_live.get("next_open") or ((hf_live.get(dates[-1]) or hf_oos.get((eff_mkt, dates[-1]))) if dates else None)
    latest_summary = None
    if active_rec is not None:
        p5_v3 = active_rec["p_up_5d"]
        pv3 = active_rec.get("p_v3", p5_v3)
        t88 = active_rec["thr_88"]
        t92 = active_rec["thr_92"]
        t03 = active_rec.get("thr_03", active_rec["thr_05"])
        sb_now, ss_now = _eval_sniper_flags(eff_mkt, active_srec, pv3, t88, t03)
        sniper_sig = "SNIPER_BUY" if sb_now else ("SNIPER_SELL" if ss_now else "WAIT")

        if active_hrec is not None:
            p5_now = active_hrec["p_hf"]
            hb_now = int(active_hrec["buy_flag"])
            hs_now = int(active_hrec["sell_flag"]) if not hb_now else 0
            sig = (
                "STRONG_BUY" if (hb_now and p5_now >= active_hrec["thr_strong"])
                else "BUY" if hb_now
                else "SELL" if hs_now
                else "HOLD"
            )
            hf_sig = "BUY" if hb_now else ("SELL" if hs_now else "HOLD")
            ptp_now = active_srec["p_tp_5d"] if active_srec is not None else active_hrec["p_tp_hf"]
            src_now = active_hrec["source"]
        else:
            p5_now = p5_v3
            sig = "STRONG_BUY" if pv3 >= t92 else ("BUY" if pv3 >= t88 else ("SELL" if pv3 <= t03 else "HOLD"))
            hf_sig = "BUY" if pv3 >= t88 else ("SELL" if pv3 <= t03 else "HOLD")
            ptp_now = active_srec["p_tp_5d"] if active_srec is not None else None
            src_now = active_rec["source"]

        lf_sig_now = "BUY" if sb_now else ("SELL" if ss_now else "HOLD")
        try:
            from forecast_log.risk_wall import evaluate_risk_wall

            rw_summary = evaluate_risk_wall(
                root,
                eff_mkt,
                high_freq_signal=hf_sig,
                low_freq_signal=lf_sig_now,
            )
        except Exception:
            rw_summary = None

        latest_summary = {
            "signal": sig,
            "sniper_signal": sniper_sig,
            "high_freq_signal": hf_sig,
            "low_freq_signal": lf_sig_now,
            "p_up_5d": round(p5_now, 4),
            "p_v3_cal": round(pv3, 4),
            "p_up_3d": round(active_rec["p_up_3d"], 4),
            "p_tp_5d": round(ptp_now, 4) if ptp_now is not None else None,
            "p_sniper_buy": round(active_srec["p_sniper_buy"], 4) if active_srec is not None else None,
            "p_film_transformer": round(active_rec["p_net"], 4),
            "thr_buy_hf": round(active_hrec["thr_buy"], 4) if active_hrec is not None else round(meta_thr[0.88], 4),
            "thr_strong_hf": round(active_hrec["thr_strong"], 4) if active_hrec is not None else round(meta_thr[0.92], 4),
            "thr_buy_88": round(meta_thr[0.88], 4),
            "thr_buy_92": round(meta_thr[0.92], 4),
            "thr_sell_03": round(meta_thr.get(0.03, meta_thr[0.05]), 4),
            "source": src_now,
            "risk_wall": rw_summary,
        }

    return {
        "model_version": "v6_2_vibe_fused_regime_and_v4_sniper_numpy",
        "release": "v6.2",
        "architecture": "V6.2 Zero-News Forced-Flow & Cross-Asset FUSED Regime Meta-Ensemble (Hierarchical BSQ Candlestick Tokenizer + VWAP Microstructure + T-2 RZRQ Margin Deleveraging + Cross-Asset Edge-Density FUSED & Qlib158 VSUMD5 Volume-Apathy Gate + Uncertainty LCB) + V4 Sniper + V3 FiLMNet (Pure-NumPy)",
        "p_up_5d": p5_list,
        "p_up_3d": p3_list,
        "p_tp_5d": p_tp_list,
        "p_sniper_buy": p_sniper_list,
        "buy_flag": buy_flags,
        "resonance_buy_flag": resonance_buy_flags,
        "sell_flag": sell_flags,
        "sniper_buy_flag": sniper_buy_flags,
        "sniper_sell_flag": sniper_sell_flags,
        "ai_gate_mask": ai_gate_masks,
        "oos_metrics": OOS_BENCHMARKS.get(eff_mkt, {}),
        "latest": latest_summary,
    }


def signal_popover_item(root: Path, market: str, mkt_date_str: str) -> dict[str, Any] | None:
    """Format point-in-time V5 High-Frequency + V4 Sniper prediction for `#signal-popover`."""
    from forecast_log.highfreq import get_highfreq_day
    from forecast_log.sniper import get_sniper_day

    eff_mkt = "qqq" if market == "ndx" else market
    rec = get_day_prediction(root, eff_mkt, mkt_date_str)
    hrec = get_highfreq_day(root, eff_mkt, mkt_date_str)
    if rec is None and hrec is None:
        return None
    srec = get_sniper_day(root, eff_mkt, mkt_date_str)
    p5_v3 = rec["p_up_5d"] if rec is not None else None
    pv3 = rec.get("p_v3", p5_v3) if rec is not None else None
    p3 = rec["p_up_3d"] if rec is not None else None
    pnet = rec["p_net"] if rec is not None else None
    t88 = rec["thr_88"] if rec is not None else None
    t92 = rec["thr_92"] if rec is not None else None
    t03 = rec.get("thr_03", rec["thr_05"]) if rec is not None else None
    sb_now, ss_now = _eval_sniper_flags(eff_mkt, srec, pv3, t88, t03)

    if hrec is not None:
        p5 = hrec["p_hf"]
        hb_now = bool(hrec["buy_flag"])
        hs_now = bool(hrec["sell_flag"]) and not hb_now
        hstrong = bool(hb_now and p5 >= hrec["thr_strong"])
        tb_disp = hrec["thr_buy"]
        ts_disp = hrec["thr_strong"]
        src_tag = hrec["source"]
        ptp_val = srec["p_tp_5d"] if srec is not None else hrec["p_tp_hf"]
    else:
        assert p5_v3 is not None and t88 is not None and t92 is not None and t03 is not None
        p5 = p5_v3
        hb_now = bool((not rec.get("blind")) and pv3 is not None and pv3 >= t88)
        hs_now = bool((not rec.get("blind")) and pv3 is not None and pv3 <= t03 and not hb_now)
        hstrong = bool(hb_now and pv3 is not None and pv3 >= t92)
        tb_disp = t88
        ts_disp = t92
        src_tag = rec["source"] if rec is not None else "live"
        ptp_val = srec["p_tp_5d"] if srec is not None else None

    is_blind_day = bool((hrec and hrec.get("blind")) or (hrec is None and rec and rec.get("blind")))
    verdict = (
        "数据盲态/观望" if is_blind_day
        else "低频+高频共振看涨" if (sb_now and hb_now)
        else "低频看涨" if sb_now
        else "低频+高频共振看跌" if (ss_now and hs_now)
        else "低频看跌" if ss_now
        else "高频强看涨" if hstrong
        else "高频看涨" if hb_now
        else "高频看跌" if hs_now
        else "中性观望"
    )
    tone = "bull" if (sb_now or hb_now) else ("bear" if (ss_now or hs_now) else "neutral")
    mode_tag = "样本外盲测" if src_tag == "oos_walk_forward" else "实时纯NumPy推理"
    p3_txt = f" · 3d {p3*100:.1f}%" if p3 is not None else ""
    tp_txt = f" · 5d止盈率 {ptp_val*100:.1f}%" if ptp_val is not None else ""
    film_txt = f"FiLM {pnet*100:.1f}% | " if pnet is not None else ""
    t03_txt = f" · 卖线 ≤{t03*100:.1f}%" if t03 is not None else ""
    return {
        "symbol": "A100·AI",
        "label": f"AI 高低频双模集成（{mode_tag}）",
        "date": mkt_date_str,
        "display": f"{p5 * 100.0:.1f}%",
        "close": round(p5 * 100.0, 1),
        "metric": f"5d看涨 {p5*100:.1f}%{p3_txt}{tp_txt}",
        "tone": tone,
        "note": f"判定 {verdict}（{film_txt}高频买线 ≥{tb_disp*100:.1f}% · 强买 ≥{ts_disp*100:.1f}%{t03_txt}）",
    }


def champion_status_payload(root: Path) -> dict[str, Any]:
    """Return live multi-market status & OOS benchmark summary for `GET /api/champion`."""
    from forecast_log.highfreq import get_highfreq_live_map
    from forecast_log.sniper import get_sniper_live_map

    weights = load_weights()
    if weights is None:
        return {"ok": False, "error": "champion_v3.npz not found"}
    live_all = _get_live_map(root)
    sniper_all = get_sniper_live_map(root)
    hf_all = get_highfreq_live_map(root)
    markets_out: dict[str, Any] = {}
    for mkt in ("spy", "qqq", "ssec"):
        m_live = live_all.get(mkt, {})
        s_live = sniper_all.get(mkt, {})
        h_live = hf_all.get(mkt, {})
        rec = m_live.get("next_open")
        srec = s_live.get("next_open")
        hrec = h_live.get("next_open")
        latest_closed_date = max((k for k in m_live if k != "next_open"), default=None)
        if rec is None and latest_closed_date:
            rec = m_live[latest_closed_date]
        if srec is None and latest_closed_date:
            srec = s_live.get(latest_closed_date)
        if hrec is None and latest_closed_date:
            hrec = h_live.get(latest_closed_date)
        meta_thr = weights["mkt_meta"][MARKET_IDS[mkt]]["thr"]
        if rec is not None:
            pv3 = rec.get("p_v3", rec["p_up_5d"])
            t88 = rec["thr_88"]
            t92 = rec["thr_92"]
            t03 = rec.get("thr_03", rec["thr_05"])
            sb_now, ss_now = _eval_sniper_flags(mkt, srec, pv3, t88, t03)
            if hrec is not None:
                p5_now = hrec["p_hf"]
                hb_now = int(hrec["buy_flag"])
                hs_now = int(hrec["sell_flag"]) if not hb_now else 0
                sig = "STRONG_BUY" if (hb_now and p5_now >= hrec["thr_strong"]) else ("BUY" if hb_now else ("SELL" if hs_now else "HOLD"))
                hf_sig = "BUY" if hb_now else ("SELL" if hs_now else "HOLD")
                ptp_now = srec["p_tp_5d"] if srec is not None else hrec["p_tp_hf"]
            else:
                p5_now = rec["p_up_5d"]
                sig = "STRONG_BUY" if pv3 >= t92 else ("BUY" if pv3 >= t88 else ("SELL" if pv3 <= t03 else "HOLD"))
                hf_sig = "BUY" if pv3 >= t88 else ("SELL" if pv3 <= t03 else "HOLD")
                ptp_now = srec["p_tp_5d"] if srec is not None else None
            markets_out[mkt] = {
                "latest_closed_date": latest_closed_date,
                "signal": sig,
                "sniper_signal": "SNIPER_BUY" if sb_now else ("SNIPER_SELL" if ss_now else "WAIT"),
                "high_freq_signal": hf_sig,
                "low_freq_signal": "BUY" if sb_now else ("SELL" if ss_now else "HOLD"),
                "p_up_5d": round(p5_now, 4),
                "p_up_3d": round(rec["p_up_3d"], 4),
                "p_tp_5d": round(ptp_now, 4) if ptp_now is not None else None,
                "p_sniper_buy": round(srec["p_sniper_buy"], 4) if srec is not None else None,
                "p_film_transformer": round(rec["p_net"], 4),
                "thr_buy_hf": round(hrec["thr_buy"], 4) if hrec is not None else round(meta_thr[0.88], 4),
                "thr_strong_hf": round(hrec["thr_strong"], 4) if hrec is not None else round(meta_thr[0.92], 4),
                "thr_buy_88": round(meta_thr[0.88], 4),
                "thr_buy_92": round(meta_thr[0.92], 4),
                "thr_sell_03": round(meta_thr.get(0.03, meta_thr[0.05]), 4),
                "oos_metrics": OOS_BENCHMARKS.get(mkt, {}),
            }
    return {
        "ok": True,
        "model_version": "v6_2_vibe_fused_regime_and_v4_sniper_numpy",
        "release": "v6.2",
        "runtime": "pure_numpy_stdlib",
        "weights_path": str(MODEL_REL_PATH.relative_to(root)) if MODEL_REL_PATH.is_relative_to(root) else str(MODEL_REL_PATH),
        "markets": markets_out,
    }
