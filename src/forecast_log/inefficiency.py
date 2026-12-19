"""四大定价偏差与被迫交易对手方归因引擎（4-Family Forced-Flow Inefficiency Attribution）。

彻底废弃「读新闻标题猜大盘涨跌 / 泛泛打 risk_on・risk_off 情绪分」的高噪做法：
1. 先用确定性噪音筛子（`filter_actionable_titles`）剔除百科社会新闻、纯币圈行情播报与事后看图说话股评；
2. 强制 DeepSeek 与 Qwen 将剩余事件归入机构量化的四大真实定价偏差家族：
   - `forced_flow`       被迫成交 / 刚性资金流（强平、逼空、被动调仓、汇金/央行刚性干预、关税合规清仓）
   - `underreaction`     反应不足 / 硬数据与发布会预期差（CPI/非农/央行决议措辞突变、龙头财报指引超预期）
   - `microstructure`    微观结构 / 流动性与信用失衡（国债拍卖失衡、信用利差骤扩、做市商撤单）
   - `volatility_regime` 波动率机制切换 / 风控被动调仓（恐慌脉冲迫使 Vol-Target/CTA 被动砍仓或回补）
   - `noise`             无被迫交易对手方的常规媒体噪音（一律丢弃，严禁强行解读多空）
3. 铁律：说不出「谁被迫不计价格交易（`forced_actor`）」与「用什么盘面数据验证（`verify_metric`）」的，
   一律判为 `noise`（`actionable = false`），且绝不直接覆盖纯 NumPy 主模型（V6.0 / V4）的买卖信号。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from forecast_log.agent.env import merged_env
from forecast_log.agent.llm import LLM, OpenAICompatLLM

PROMPT_VERSION = "inefficiency-v2"
BATCH_DAYS = 8
MAX_TITLES = 22

FAMILIES = (
    "forced_flow",
    "underreaction",
    "microstructure",
    "volatility_regime",
    "noise",
)

FAMILY_LABELS_CN: dict[str, str] = {
    "forced_flow": "被迫成交·刚性资金流",
    "underreaction": "反应不足·预期差漂移",
    "microstructure": "微观结构·流动性失衡",
    "volatility_regime": "波动率扎堆·风控调仓",
    "noise": "常规噪音·无被迫对手方",
}

# 1. 纯百科社会杂讯 / 纯币圈价格播报 / 事后看图说话股评（无实质催化剂时直接剔除）
_NON_MARKET_NOISE_RE = re.compile(
    r"\b(gunmen|hostage|kidnap|murder|archaeolog|dinosaur|asteroid|fifa|world cup|olympic|"
    r"grammy|oscar|celebrity|box office|train derail|ferry sinks|bus crash|wildfire kills|"
    r"tropical storm|hurricane makes landfall)\b",
    re.I,
)
_PURE_CRYPTO_CHATTER_RE = re.compile(
    r"\b(bitcoin|btc|ethereum|dogecoin|solana|memecoin|altcoin|nft)\b",
    re.I,
)
_SYSTEMIC_SPILLOVER_RE = re.compile(
    r"\b(fed|sec|treasury|bank|banking|contagion|systemic|liquidity|margin call|nasdaq|s&p)\b",
    re.I,
)
_TAUTOLOGICAL_RECAP_RE = re.compile(
    r"\b(stocks (rise|fall|slip|gain|mixed|little changed)|futures (dip|edge|await|mixed|little changed)|"
    r"wall street (awaits|eyes|watches|mixed)|investors (await|digest|weigh|eye))\b",
    re.I,
)
_HARD_CATALYST_RE = re.compile(
    r"\b(unexpectedly|emergency|surprise|shock|default|bankrupt|liquidat|margin call|short squeeze|"
    r"intervention|rate cut|rate hike|tariff|sanction|cpi|payrolls|fomc|powell|pboc|stimulus|"
    r"beat estimates|missed estimates|guidance|auction|yields? surge|credit spread)\b|"
    r"(超预期|紧急|降准|降息|汇金|平准|强平|爆仓|跌停潮|关税|违约|停牌|国常会|社融)",
    re.I,
)

# 2. 确定性四大家族扫描规则（同时用于离线秒级归因与 Worker 边缘端）
MECHANISM_RULES: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        "forced_flow",
        "高杠杆融资盘 / 拥挤空头 / 被动调仓与刚性护盘资金",
        "美股反向ETF做空比 Z20 / A股四大宽基ETF放量 Z20 / 两融余额变化",
        re.compile(
            r"\b(margin call|liquidat|forced sell|short squeeze|rebalanc|intervention|bailout|"
            r"sovereign fund|state fund|tariff|sanction|ban|redemption)\b|"
            r"(汇金|国家队|宽基护盘|强平|平仓|逼空|赎回潮|被动调仓|两融|去杠杆|关税)",
            re.I,
        ),
    ),
    (
        "underreaction",
        "滞后修正预期的主动机构与宏观对冲盘",
        "CPI/NFP 窗口复合分 + 开盘跳空 Gap Z + 10Y美债5日变动(bp)",
        re.compile(
            r"\b(unexpectedly|beat estimates|missed estimates|raises guidance|cuts guidance|"
            r"emergency|surprise cut|surprise hike|hotter than expected|cooler than expected|"
            r"fomc|powell|press conference|earnings call)\b|"
            r"(超预期|不及预期|业绩暴雷|上调指引|紧急降息|非农|央行发布会)",
            re.I,
        ),
    ),
    (
        "microstructure",
        "撤单避险的做市商与一级交易商",
        "HYG/TLT 信用风险比 + 10Y美债急升(>=15bp) + 盘口高低振幅比",
        re.compile(
            r"\b(liquidity crisis|credit spread|repo|treasury auction|bid-to-cover|bank run|"
            r"default|insolven|bankrupt|halted|circuit breaker|funding stress)\b|"
            r"(流动性枯竭|信用利差|国债拍卖|违约|破产|熔断|挤兑|回购利率)",
            re.I,
        ),
    ),
    (
        "volatility_regime",
        "波动率目标基金 (Vol-Target / CTA / 风险平价) 被动风控盘",
        "VIX Z20 / VIX冲顶回落 + ^SKEW(>=145尾部期权偏度) + ATR20",
        re.compile(
            r"\b(vix|volatility spike|tail risk|put buying|panic sell-?off|capitulation|"
            r"de-?risking|risk parity|cta selling|flash crash)\b|"
            r"(恐慌抛售|波动率飙升|尾部风险|恐慌见顶|风控砍仓|情绪冰点)",
            re.I,
        ),
    ),
)

SYSTEM_DEEPSEEK = """You are an institutional quantitative researcher auditing daily headlines for structural market inefficiencies.

STRICT PROHIBITIONS:
- NEVER forecast stock prices or guess "bullish" / "bearish" direction from headlines.
- NEVER treat routine market recaps ("stocks fall on fears", "investors await CPI"), crypto price chatter, or localized non-economic news as signals.
- Every surviving market inefficiency MUST belong to one of 4 families AND have a concrete forced/rigid counterparty:
  1. "forced_flow": Someone MUST trade regardless of price (margin calls, liquidations, short squeezes, central-bank/state-fund intervention, index rebalancing, tariff/sanction forced exits).
  2. "underreaction": Hard data, central-bank press conference, or bellwether earnings/guidance significantly surprised consensus and is still being digested.
  3. "microstructure": Orderbook/credit/funding dislocation (Treasury auction tail, credit spread widening, repo/banking liquidity withdrawal).
  4. "volatility_regime": Volatility spike or tail-hedging shock forcing Vol-Target / CTA / risk-parity funds to mechanically de-risk or re-lever.
  5. "noise": Routine commentary, expected events, or headlines where you CANNOT name who is forced to trade.

If you cannot name a specific forced/mechanical trader AND a measurable market metric to verify it, you MUST set "actionable": false and "primary_family": "noise".

Return ONLY valid JSON matching this schema:
{"days": [{
  "as_of": "YYYY-MM-DD",
  "actionable": true | false,
  "primary_family": "forced_flow" | "underreaction" | "microstructure" | "volatility_regime" | "noise",
  "forced_actor": "<who is forced/mechanically compelled to trade, in concise Chinese, or '无（常规媒体噪音）'>",
  "verify_metric": "<which market metric tests this: e.g. '10Y美债5d变动 / HYG÷TLT / 反向ETF做空比Z20 / ^SKEW / 宽基ETF成交Z20', or '无需验证'>",
  "shock_score": 0.0-1.0,
  "noise_ratio": 0.0-1.0,
  "evidence": "<verbatim phrase copied from the headlines, or '' if noise>",
  "note": "<=120 chars concise Chinese mechanism audit; NO price prediction>"
}]}"""

SYSTEM_QWEN = """You are the risk & microstructure verifier on a quantitative trading desk.

Your job is to REJECT noisy headlines and only flag genuine structural shocks across 4 families:
- "forced_flow" (forced liquidations, short squeezes, state-fund buying, passive rebalancing, compliance dumps)
- "underreaction" (hard macro data / central-bank speech / bellwether guidance shock vs expectations)
- "microstructure" (credit spread, bank funding, Treasury auction, market-maker liquidity withdrawal)
- "volatility_regime" (VIX/tail-risk spike forcing Vol-Target / CTA mechanical position cuts)
- "noise" (everything else: market recaps, crypto chatter, politics/violence without credit/oil/rate transmission)

Never guess up or down. If there is no identifiable forced trader, output "actionable": false, "primary_family": "noise", "shock_score": 0.0.

Return ONLY valid JSON with key "days", same schema:
{"days": [{
  "as_of": "YYYY-MM-DD",
  "actionable": true | false,
  "primary_family": "forced_flow" | "underreaction" | "microstructure" | "volatility_regime" | "noise",
  "forced_actor": "<concise Chinese description of forced counterparty, or '无（常规媒体噪音）'>",
  "verify_metric": "<measurable market series in Chinese, or '无需验证'>",
  "shock_score": 0.0-1.0,
  "noise_ratio": 0.0-1.0,
  "evidence": "<verbatim phrase from headlines, or ''>",
  "note": "<=120 chars concise Chinese audit; never predict up/down>"
}]}"""


def filter_actionable_titles(titles: list[str]) -> tuple[list[str], list[str]]:
    """事前确定性筛除纯社会百科杂讯、纯币圈播报与无催化剂的事后涨跌股评。"""
    kept: list[str] = []
    dropped: list[str] = []
    for raw in titles:
        t = " ".join(str(raw or "").split()).strip()
        if not t:
            continue
        has_catalyst = bool(_HARD_CATALYST_RE.search(t))
        if _NON_MARKET_NOISE_RE.search(t) and not has_catalyst:
            dropped.append(t)
            continue
        if _PURE_CRYPTO_CHATTER_RE.search(t) and not _SYSTEMIC_SPILLOVER_RE.search(t):
            dropped.append(t)
            continue
        if _TAUTOLOGICAL_RECAP_RE.search(t) and not has_catalyst:
            dropped.append(t)
            continue
        kept.append(t)
    return kept, dropped


def scan_forced_mechanisms(titles: list[str]) -> dict[str, Any]:
    """无需调用 LLM 的确定性四大家族机制扫描（用于标题过滤统计、离线兜底与边缘端）。"""
    kept, dropped = filter_actionable_titles(titles)
    total = len(kept) + len(dropped)
    family_hits: dict[str, list[str]] = {
        "forced_flow": [],
        "underreaction": [],
        "microstructure": [],
        "volatility_regime": [],
    }
    actors: list[str] = []
    metrics: list[str] = []
    for t in kept:
        for fam, actor, metric, pat in MECHANISM_RULES:
            if pat.search(t):
                if len(family_hits[fam]) < 3:
                    family_hits[fam].append(t[:140])
                if actor not in actors:
                    actors.append(actor)
                if metric not in metrics:
                    metrics.append(metric)

    active_families = [f for f, arr in family_hits.items() if arr]
    primary = active_families[0] if active_families else "noise"
    hit_count = sum(len(v) for v in family_hits.values())
    noise_ratio = round(1.0 - (min(hit_count, max(len(kept), 1)) / max(total, 1)), 3) if total else 1.0
    return {
        "total_titles": total,
        "kept_titles": len(kept),
        "noise_filtered": len(dropped),
        "noise_ratio": noise_ratio,
        "actionable": bool(active_families),
        "primary_family": primary,
        "primary_family_cn": FAMILY_LABELS_CN[primary],
        "active_families": active_families,
        "active_families_cn": [FAMILY_LABELS_CN[f] for f in active_families],
        "forced_actor": actors[0] if actors else "无（常规媒体噪音）",
        "verify_metric": metrics[0] if metrics else "无需验证（以纯量价模型为准）",
        "family_evidence": {k: v for k, v in family_hits.items() if v},
    }


def _clamp(val: Any, default: float = 0.0) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return round(min(max(num, 0.0), 1.0), 3)


def normalize_label_record(day: str, raw: dict[str, Any], model_default: str = "") -> dict[str, Any]:
    """统一归一化 `inefficiency-v2` 记录，并向后兼容旧库里的 `surprise-v1` / `news-label-v1` 行。"""
    lbl = raw.get("label") if isinstance(raw.get("label"), dict) else raw
    model = str(raw.get("model") or lbl.get("model") or model_default or "unknown")

    if "primary_family" in lbl or "forced_actor" in lbl:
        fam = str(lbl.get("primary_family") or "noise").lower()
        if fam not in FAMILIES:
            fam = "noise"
        actor = str(lbl.get("forced_actor") or "").strip() or "无（常规媒体噪音）"
        has_actor = fam != "noise" and not actor.startswith("无")
        actionable = bool(lbl.get("actionable")) and has_actor
        if not actionable:
            fam = "noise"
        shock = _clamp(lbl.get("shock_score"), 0.0) if actionable else 0.0
        return {
            "as_of": day,
            "model": model,
            "prompt_version": PROMPT_VERSION,
            "actionable": actionable,
            "primary_family": fam,
            "primary_family_cn": FAMILY_LABELS_CN[fam],
            "forced_actor": actor if actionable else "无（常规媒体噪音）",
            "verify_metric": str(lbl.get("verify_metric") or "纯量价与跨资产因子").strip()[:120],
            "shock_score": shock,
            "noise_ratio": _clamp(lbl.get("noise_ratio"), 0.8 if not actionable else 0.4),
            "size_haircut": 0.5 if (actionable and shock >= 0.75) else (0.75 if (actionable and shock >= 0.55) else 1.0),
            "structural_alert": bool(actionable and shock >= 0.65),
            "evidence": str(lbl.get("evidence") or "")[:200],
            "note": str(lbl.get("note") or "")[:160],
            "legacy": False,
        }

    # 向后兼容历史旧标签（不重跑全库 1500+ 天历史 API，直接做只读归因映射并标记 legacy=True）
    if "surprise" in lbl:
        sur = str(lbl.get("surprise") or "none").lower()
        cat = str(lbl.get("category") or "other").lower()
        ev = str(lbl.get("evidence") or "")
        kept, _ = filter_actionable_titles([ev] if ev else [])
        if not kept or sur == "none":
            fam, actionable, shock = "noise", False, 0.0
        else:
            fam_map = {
                "monetary": "underreaction",
                "inflation": "underreaction",
                "growth": "underreaction",
                "credit": "microstructure",
                "trade": "forced_flow",
            }
            fam = fam_map.get(cat, "volatility_regime" if sur == "strong" else "noise")
            actionable = fam != "noise"
            shock = 0.72 if (actionable and sur == "strong") else (0.42 if actionable else 0.0)
        return {
            "as_of": day,
            "model": model,
            "prompt_version": "surprise-v1",
            "actionable": actionable,
            "primary_family": fam,
            "primary_family_cn": FAMILY_LABELS_CN[fam],
            "forced_actor": "历史旧标签映射（未审计具体对手方）" if actionable else "无（常规媒体噪音）",
            "verify_metric": "跨资产5因子与开盘跳空",
            "shock_score": shock,
            "noise_ratio": 0.5 if actionable else 0.9,
            "size_haircut": 0.75 if shock >= 0.7 else 1.0,
            "structural_alert": bool(actionable and shock >= 0.65),
            "evidence": ev[:200],
            "note": f"[旧版记录映射] category={cat}, surprise={sur}",
            "legacy": True,
        }

    sev = _clamp(lbl.get("severity"), 0.0)
    evs = list(lbl.get("events") or [])
    ev_txt = str((evs[0].get("evidence") if evs and isinstance(evs[0], dict) else "") or lbl.get("note") or "")
    kept, _ = filter_actionable_titles([ev_txt] if ev_txt else [])
    actionable = bool(kept and sev >= 0.45)
    ev_type = str((evs[0].get("type") if evs and isinstance(evs[0], dict) else "other") or "other").lower()
    fam = (
        "microstructure" if ev_type == "credit"
        else "forced_flow" if ev_type == "trade"
        else "underreaction" if ev_type in ("monetary_policy", "inflation", "growth")
        else "volatility_regime" if actionable
        else "noise"
    )
    if not actionable:
        fam = "noise"
    return {
        "as_of": day,
        "model": model,
        "prompt_version": "news-label-v1",
        "actionable": actionable,
        "primary_family": fam,
        "primary_family_cn": FAMILY_LABELS_CN[fam],
        "forced_actor": "历史旧标签映射（未审计具体对手方）" if actionable else "无（常规媒体噪音）",
        "verify_metric": "波动率 VIX/ATR 与信用利差",
        "shock_score": sev if actionable else 0.0,
        "noise_ratio": round(1.0 - min(sev, 0.8), 2) if actionable else 0.9,
        "size_haircut": 0.75 if (actionable and sev >= 0.65) else 1.0,
        "structural_alert": bool(actionable and sev >= 0.65),
        "evidence": ev_txt[:200],
        "note": str(lbl.get("note") or "")[:160],
        "legacy": True,
    }


def _read_day_titles_filtered(root: Path, day_iso: str) -> tuple[list[str], float]:
    from forecast_log.db import get_news_fetch

    raw_titles: list[str] = []
    try:
        cached = get_news_fetch(root, date.fromisoformat(day_iso))
    except ValueError:
        cached = None
    if cached and cached.get("documents"):
        raw_titles = [str(d.get("title", "")).strip() for d in cached["documents"] if d.get("title")]
    else:
        path = root / "data" / "news" / f"{day_iso}.json"
        if path.is_file():
            try:
                rec = json.loads(path.read_text())
                raw_titles = [str(d.get("title", "")).strip() for d in rec.get("documents", []) if d.get("title")]
            except json.JSONDecodeError:
                raw_titles = []

    if not raw_titles:
        return [], 1.0
    kept, dropped = filter_actionable_titles(raw_titles)
    noise_ratio = round(len(dropped) / max(len(raw_titles), 1), 3)
    return kept[:MAX_TITLES], noise_ratio


def _build_prompt(batch: dict[str, tuple[list[str], float]]) -> str:
    lines = [
        "Audit each day below for structural market inefficiencies across the 4 families.",
        "If no concrete forced counterparty exists, mark actionable=false and primary_family='noise'.",
        "",
    ]
    for day_iso, (titles, pre_noise) in batch.items():
        lines.append(f"### {day_iso} (pre-filtered noise ratio: {pre_noise:.2f})")
        if not titles:
            lines.append("- [All headlines on this day were pre-filtered as non-market/recap noise]")
        else:
            for t in titles:
                lines.append(f"- {t[:210]}")
        lines.append("")
    lines.append("Return ONLY the JSON object now.")
    return "\n".join(lines)


def _parse_response(content: str, expected: list[str], model_name: str) -> list[dict[str, Any]]:
    text = (content or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"no JSON object in response: {text[:140]!r}")
    body = json.loads(text[start : end + 1])
    days = body.get("days")
    if not isinstance(days, list):
        raise ValueError("missing `days` array")
    out: list[dict[str, Any]] = []
    for entry in days:
        if not isinstance(entry, dict):
            continue
        day_iso = str(entry.get("as_of") or "").strip()
        if day_iso not in expected:
            continue
        norm = normalize_label_record(day_iso, entry, model_default=model_name)
        out.append(norm)
    return out


def run_attribution(
    root: Path,
    days: list[date],
    model_slug: str,
    llm: LLM | None = None,
    *,
    role: str = "deepseek",
    workers: int = 2,
    overwrite_days: set[str] | None = None,
) -> dict[str, Any]:
    """用指定模型（DeepSeek 或 Qwen）对近期新闻执行四大定价偏差与被迫交易对手方归因，落库 `news_labels`。"""
    from forecast_log.db import existing_news_label_dates, save_news_labels

    overwrite = overwrite_days or set()
    done = existing_news_label_dates(root, prompt_version=PROMPT_VERSION, model=model_slug)
    todo = [d for d in days if d.isoformat() in overwrite or d.isoformat() not in done]
    stats: dict[str, Any] = {"todo": len(todo), "days": 0, "failed": 0, "cost_usd": 0.0, "errors": []}
    if not todo:
        return stats

    batch_map: dict[str, tuple[list[str], float]] = {}
    empty_noise_rows: list[dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for d in todo:
        iso = d.isoformat()
        from forecast_log.db import get_news_fetch

        has_any = bool(get_news_fetch(root, d) or (root / "data" / "news" / f"{iso}.json").is_file())
        if not has_any:
            continue
        kept, pre_noise = _read_day_titles_filtered(root, iso)
        if not kept:
            # 100% 都是已被确定性规则过滤的杂讯，零 Token 消耗直接记为 noise！
            empty_noise_rows.append(
                {
                    "as_of": iso,
                    "model": model_slug,
                    "prompt_version": PROMPT_VERSION,
                    "label": {
                        "as_of": iso,
                        "actionable": False,
                        "primary_family": "noise",
                        "forced_actor": "无（常规媒体噪音）",
                        "verify_metric": "无需验证",
                        "shock_score": 0.0,
                        "noise_ratio": 1.0,
                        "evidence": "",
                        "note": "当日标题已由确定性筛子 100% 判定为常规复盘/非市场杂讯。",
                    },
                    "meta": {"labeled_at": now_iso, "pre_filtered_all": True},
                }
            )
        else:
            batch_map[iso] = (kept, pre_noise)

    if empty_noise_rows:
        save_news_labels(root, empty_noise_rows)
        stats["days"] += len(empty_noise_rows)

    keys = list(batch_map)
    if not keys:
        return stats

    if llm is None:
        llm = OpenAICompatLLM.from_env(merged_env(root))

    chunks = [{k: batch_map[k] for k in keys[i : i + BATCH_DAYS]} for i in range(0, len(keys), BATCH_DAYS)]
    sys_prompt = SYSTEM_QWEN if role == "qwen" else SYSTEM_DEEPSEEK

    def _one(chunk: dict[str, tuple[list[str], float]]):
        try:
            reply = llm.chat(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": _build_prompt(chunk)},
                ],
                temperature=0.0,
                max_tokens=4500,
            )
            return chunk, reply
        except Exception as exc:
            return chunk, exc

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for chunk, res in pool.map(_one, chunks):
            if isinstance(res, Exception):
                stats["failed"] += len(chunk)
                stats["errors"].append(f"{min(chunk)}: {type(res).__name__}: {res}")
                continue
            try:
                parsed = _parse_response(res.content or "", list(chunk), model_slug)
            except Exception as exc:
                stats["failed"] += len(chunk)
                stats["errors"].append(f"{min(chunk)}: parse {exc}")
                continue
            stats["cost_usd"] += res.usage.cost_usd
            usage_json = res.usage.to_json()
            rows_to_save = []
            for item in parsed:
                _, pre_n = chunk.get(item["as_of"], ([], 0.5))
                item["noise_ratio"] = round(max(float(item.get("noise_ratio") or 0.0), pre_n), 3)
                rows_to_save.append(
                    {
                        "as_of": item["as_of"],
                        "model": model_slug,
                        "prompt_version": PROMPT_VERSION,
                        "label": {
                            "as_of": item["as_of"],
                            "actionable": item["actionable"],
                            "primary_family": item["primary_family"],
                            "forced_actor": item["forced_actor"],
                            "verify_metric": item["verify_metric"],
                            "shock_score": item["shock_score"],
                            "noise_ratio": item["noise_ratio"],
                            "evidence": item["evidence"],
                            "note": item["note"],
                        },
                        "meta": {"labeled_at": now_iso, "usage": usage_json},
                    }
                )
            if rows_to_save:
                save_news_labels(root, rows_to_save)
                stats["days"] += len(rows_to_save)
    return stats


def load_model_attributions(root: Path, model_hint: str) -> dict[str, dict[str, Any]]:
    """按模型家族（'deepseek' 或 'qwen' 或具体 slug）读取最新归因结果，优先 `inefficiency-v2`，回退旧版映射。"""
    from forecast_log.db import load_news_labels

    out: dict[str, dict[str, Any]] = {}
    hint = model_hint.lower()

    # 先读旧版作为底层兜底，再用 `inefficiency-v2` 覆盖
    for pv in ("news-label-v1", "surprise-v1", PROMPT_VERSION):
        rows = load_news_labels(root, prompt_version=pv)
        for row in rows:
            m = str(row.get("model") or "").lower()
            if hint == "deepseek":
                if "qwen" in m:
                    continue
                if pv == "news-label-v1" and "deepseek" not in m:
                    continue
            elif hint == "qwen":
                if "qwen" not in m:
                    continue
            else:
                if m != hint:
                    continue
            day = str(row["as_of"])
            out[day] = normalize_label_record(day, {"model": row.get("model"), "label": row.get("label") or {}}, model_default=model_hint)
    return out
