"""个股专属新闻抓取与事件转换（优先服务港股 MiniMax 0100.HK）。

复用现有 SQLite `data/forecast.db` 的 `news` 表，不新建表结构；
通过 `source` 前缀（`yahoo-0100hk-*` / `gnews-minimax-*` / `eastmoney-minimax`）区分归属。
"""

from __future__ import annotations

import email.utils
import hashlib
import json
import logging
import re
import sqlite3
import urllib.parse
import urllib.request
from bisect import bisect_left
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)
SHANGHAI = ZoneInfo("Asia/Shanghai")
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"

COMPANY_NEWS_CONFIG: dict[str, dict[str, Any]] = {
    "minimax": {
        "sources": (
            "yahoo-0100hk-en",
            "yahoo-0100hk-hk",
            "gnews-minimax-en",
            "gnews-minimax-zh",
            "eastmoney-minimax",
        ),
        "keywords": (
            "minimax",
            "0100.hk",
            "00100",
            "mmxgy",
            "稀宇",
            "talkie",
            "hailuo",
            "海螺",
        ),
        "rss": (
            ("yahoo-0100hk-en", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=0100.HK&region=US&lang=en-US"),
            ("yahoo-0100hk-hk", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=0100.HK&region=HK&lang=zh-Hant-HK"),
            (
                "gnews-minimax-en",
                "https://news.google.com/rss/search?q="
                + urllib.parse.quote("MiniMax 0100.HK OR MiniMax AI model OR MiniMax stock")
                + "&hl=en-US&gl=US&ceid=US:en",
            ),
            (
                "gnews-minimax-zh",
                "https://news.google.com/rss/search?q="
                + urllib.parse.quote("MiniMax 港股 OR MiniMax 大模型 OR MINIMAX-W OR 00100.HK")
                + "&hl=zh-CN&gl=CN&ceid=CN:zh-Hans",
            ),
        ),
        "eastmoney_kw": "MiniMax",
        "eastmoney_pages": 3,
        "eastmoney_page_size": 20,
    },
}

_SOURCE_PRIORITY = {
    "eastmoney-minimax": 4,
    "yahoo-0100hk-hk": 3,
    "yahoo-0100hk-en": 3,
    "gnews-minimax-zh": 2,
    "gnews-minimax-en": 2,
}

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(s: str) -> str:
    return " ".join(_HTML_TAG_RE.sub(" ", s or "").split())


def _is_relevant(title: str, text: str, keywords: tuple[str, ...]) -> bool:
    blob = f"{title} {text}".lower()
    return any(k in blob for k in keywords)


def _parse_pubdate(raw: str) -> tuple[str, str]:
    """Return `(as_of_iso_date_sh, published_at_utc_iso)`."""
    raw = (raw or "").strip()
    if raw:
        try:
            dt = email.utils.parsedate_to_datetime(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(SHANGHAI).date().isoformat(), dt.astimezone(timezone.utc).isoformat(timespec="seconds")
        except Exception:
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(raw[:19], fmt).replace(tzinfo=SHANGHAI)
                return dt.date().isoformat(), dt.astimezone(timezone.utc).isoformat(timespec="seconds")
            except Exception:
                continue
    now = datetime.now(timezone.utc)
    return now.astimezone(SHANGHAI).date().isoformat(), now.isoformat(timespec="seconds")


def _fetch_rss(source: str, url: str, keywords: tuple[str, ...], timeout: float = 12.0) -> list[dict[str, str]]:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    raw = urllib.request.urlopen(req, timeout=timeout).read()
    root = ElementTree.fromstring(raw)
    rows: list[dict[str, str]] = []
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for it in root.findall(".//item"):
        title = _strip_html(it.findtext("title") or "")[:400]
        desc = _strip_html(it.findtext("description") or "")[:600]
        link = (it.findtext("link") or "").strip()
        if not title or not link:
            continue
        if not _is_relevant(title, desc, keywords):
            continue
        as_of, published_at = _parse_pubdate(it.findtext("pubDate") or "")
        domain = link.split("/")[2] if "://" in link else source
        doc_id = hashlib.sha1(f"{source}|{link}|{title}".encode("utf-8")).hexdigest()[:12]
        rows.append(
            {
                "as_of": as_of,
                "doc_id": doc_id,
                "published_at": published_at,
                "title": title,
                "text": desc or title,
                "url": link,
                "domain": domain,
                "depth": 1,
                "source": source,
                "page": "",
                "fetched_at": fetched_at,
            }
        )
    return rows


def _fetch_eastmoney(
    source: str,
    keyword: str,
    keywords: tuple[str, ...],
    pages: int = 3,
    page_size: int = 20,
    timeout: float = 12.0,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    kw_enc = urllib.parse.quote(keyword)
    for page_idx in range(1, pages + 1):
        param = {
            "uid": "",
            "keyword": keyword,
            "type": ["cmsArticleWebOld"],
            "client": "web",
            "clientType": "web",
            "clientVersion": "curr",
            "param": {
                "cmsArticleWebOld": {
                    "searchScope": "default",
                    "sort": "default",
                    "pageIndex": page_idx,
                    "pageSize": page_size,
                    "preTag": "",
                    "postTag": "",
                }
            },
        }
        url = (
            "https://search-api-web.eastmoney.com/search/jsonp?cb=j&param="
            + urllib.parse.quote(json.dumps(param, ensure_ascii=False))
        )
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": "https://so.eastmoney.com/"})
        raw = urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "replace")
        start = raw.find("(")
        end = raw.rfind(")")
        if start < 0 or end <= start:
            continue
        payload = json.loads(raw[start + 1 : end])
        arts = ((payload.get("result") or {}).get("cmsArticleWebOld")) or []
        if not arts:
            break
        for a in arts:
            title = _strip_html(str(a.get("title") or ""))[:400]
            content = _strip_html(str(a.get("content") or ""))[:600]
            media = _strip_html(str(a.get("mediaName") or ""))
            link = str(a.get("url") or "").strip()
            if not title or not link:
                continue
            if not _is_relevant(title, content, keywords):
                continue
            as_of, published_at = _parse_pubdate(str(a.get("date") or ""))
            doc_id = hashlib.sha1(f"{source}|{a.get('code') or link}|{title}".encode("utf-8")).hexdigest()[:12]
            text = f"[{media}] {content}" if (media and content) else (content or title)
            rows.append(
                {
                    "as_of": as_of,
                    "doc_id": doc_id,
                    "published_at": published_at,
                    "title": title,
                    "text": text[:600],
                    "url": link,
                    "domain": media or "eastmoney.com",
                    "depth": 1,
                    "source": source,
                    "page": kw_enc,
                    "fetched_at": fetched_at,
                }
            )
    return rows


def sync_company_news(root: Path, market: str = "minimax") -> dict[str, Any]:
    """抓取指定个股的专属新闻并写入 `data/forecast.db` 的 `news` 表。"""
    cfg = COMPANY_NEWS_CONFIG.get(market)
    if not cfg:
        return {"ok": False, "market": market, "error": "unsupported market"}

    keywords = cfg["keywords"]
    all_rows: list[dict[str, str]] = []
    source_counts: dict[str, int] = {}
    errors: dict[str, str] = {}

    for src, url in cfg["rss"]:
        try:
            got = _fetch_rss(src, url, keywords)
            source_counts[src] = len(got)
            all_rows.extend(got)
        except Exception as exc:
            errors[src] = str(exc)

    em_src = f"eastmoney-{market}"
    try:
        got = _fetch_eastmoney(
            em_src,
            cfg["eastmoney_kw"],
            keywords,
            pages=cfg.get("eastmoney_pages", 3),
            page_size=cfg.get("eastmoney_page_size", 20),
        )
        source_counts[em_src] = len(got)
        all_rows.extend(got)
    except Exception as exc:
        errors[em_src] = str(exc)

    db_path = root / "data" / "forecast.db"
    saved = 0
    if all_rows:
        con = sqlite3.connect(str(db_path))
        try:
            cur = con.cursor()
            cur.executemany(
                """
                INSERT OR REPLACE INTO news
                (as_of, doc_id, published_at, title, text, url, domain, depth, source, page, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["as_of"],
                        r["doc_id"],
                        r["published_at"],
                        r["title"],
                        r["text"],
                        r["url"],
                        r["domain"],
                        r["depth"],
                        r["source"],
                        r["page"],
                        r["fetched_at"],
                    )
                    for r in all_rows
                ],
            )
            con.commit()
            saved = len(all_rows)
        finally:
            con.close()

    return {
        "ok": True,
        "market": market,
        "saved": saved,
        "sources": source_counts,
        "errors": errors,
    }


def _classify_company_event(title: str, note: str) -> tuple[str, str, float]:
    """Return `(category, tone, base_score)` for company/sector news."""
    blob = f"{title} {note}".lower()

    # Category
    if any(k in blob for k in ("m4", "model", "模型", "發布", "发布", "unveils", "release", "highspeed", "上線", "上线", "open-source", "开源")):
        cat = "model"
        score = 0.98
    elif any(k in blob for k in ("eda", "合作", "partnership", "聯手", "牵手", "战略", "戰略", "协议", "協議")):
        cat = "collab"
        score = 0.95
    elif any(k in blob for k in ("高盛", "中金", "东方证券", "rating", "target", "目標價", "评级", "評級", "维持", "維持", "goldman", "cicc", "morgan", "upgrade", "downgrade", "看高")):
        cat = "rating"
        score = 0.92
    elif any(k in blob for k in ("财报", "財報", "业绩", "業績", "revenue", "earnings", "ipo", "listing", "上市", "估值", "reprice", "重定价")):
        cat = "earnings"
        score = 0.90
    elif any(k in blob for k in ("talkie", "app store", "remove", "block", "下架", "禁令", "規制", "监管", "訴訟", "诉讼")):
        cat = "risk"
        score = 0.94
    else:
        cat = "stock"
        score = 0.80

    # Tone
    pos_kw = ("surge", "soar", "rally", "jump", "gain", "rise", "unveils", "launch", "飙升", "飆升", "涨", "漲", "领涨", "領漲", "回暖", "强势", "強勢", "看好", "看高", "潜力", "潛力", "战略合作", "戰略合作", "牵手", "达成", "達成", "上線", "上线", "维持", "維持")
    neg_kw = ("remove", "block", "drop", "fall", "plunge", "slump", "crash", "cut", "downgrade", "下架", "跌", "暴跌", "回撤", "倒跌", "亏", "虧", "警示", "风险", "風險", "封杀")
    pos_hit = any(k in blob for k in pos_kw)
    neg_hit = any(k in blob for k in neg_kw)
    if pos_hit and not neg_hit:
        tone = "bullish"
    elif neg_hit and not pos_hit:
        tone = "bearish"
    else:
        tone = "mixed"
    return cat, tone, score


def _norm_title_key(title: str) -> str:
    # Strip trailing " - SourceName" added by Google News
    t = re.sub(r"\s+-\s+[^-]{2,35}$", "", title or "").strip().lower()
    t = re.sub(r"[\W_]+", "", t)
    return t[:26]


def _snap_day(trading_dates: list[str], target: str) -> str | None:
    if not trading_dates:
        return None
    idx = bisect_left(trading_dates, target)
    if idx >= len(trading_dates):
        return trading_dates[-1]
    return trading_dates[idx]


def load_company_events(
    root: Path,
    market: str,
    trading_dates: list[str],
    ret1d_by_day: dict[str, float],
) -> list[dict[str, Any]]:
    """从 SQLite `news` 表读取某只股票的专属新闻，转为 `major_events` 图表事件格式。"""
    cfg = COMPANY_NEWS_CONFIG.get(market)
    if not cfg:
        return []
    db_path = root / "data" / "forecast.db"
    if not db_path.exists():
        return []

    sources = cfg["sources"]
    placeholders = ",".join("?" for _ in sources)
    con = sqlite3.connect(str(db_path))
    try:
        rows = con.execute(
            f"""
            SELECT as_of, title, text, url, domain, source
            FROM news
            WHERE source IN ({placeholders})
            ORDER BY as_of DESC, fetched_at DESC
            """,
            sources,
        ).fetchall()
    finally:
        con.close()

    if not rows:
        return []

    items: list[dict[str, Any]] = []
    for as_of, title, text, url, domain, source in rows:
        title_s = " ".join(str(title or "").split())
        if not title_s:
            continue
        bar_day = _snap_day(trading_dates, str(as_of))
        if not bar_day:
            continue
        note_s = " ".join(str(text or "").split())
        if note_s.lower() == title_s.lower():
            note_s = ""
        cat, tone, base_score = _classify_company_event(title_s, note_s)
        ret1d = ret1d_by_day.get(bar_day)
        abs_ret = abs(ret1d) if ret1d is not None else 0.0
        src_pri = _SOURCE_PRIORITY.get(str(source), 1)
        score = round(base_score + min(0.18, abs_ret * 0.8) + src_pri * 0.01, 3)

        # Clean trailing " - MediaName" for display when Google News already puts domain
        clean_title = re.sub(r"\s+-\s+https?://\S+$", "", title_s).strip()
        if not note_s and domain:
            note_s = f"来源：{domain}"

        items.append(
            {
                "date": str(as_of),
                "bar_date": bar_day,
                "score": score,
                "tone": tone,
                "category": cat,
                "title": clean_title[:180],
                "note": note_s[:220],
                "url": str(url or ""),
                "source": str(source or ""),
                "ret_1d": round(ret1d * 100.0, 2) if ret1d is not None else None,
                "severity": round(min(1.0, base_score), 2),
                "surprise": "strong" if abs_ret >= 0.08 else "mild" if abs_ret >= 0.03 else "none",
                "macro": [],
            }
        )

    # Dedupe near-duplicate headlines on the same bar_date, keeping highest score first
    items.sort(key=lambda x: (-float(x["score"]), x["date"]))
    seen: set[tuple[str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for it in items:
        key = (it["bar_date"], _norm_title_key(it["title"]))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(it)

    deduped.sort(key=lambda x: (x["date"], -float(x["score"])))
    return deduped
