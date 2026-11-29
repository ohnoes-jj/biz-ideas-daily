#!/usr/bin/env python3
"""Gemini로 사업 이슈 1건 또는 오픈소스 조사 파일을 만듭니다.

API 키는 환경 변수 GEMINI_API_KEY 로만 받습니다.
키는 URL 쿼리가 아니라 x-goog-api-key 헤더로만 보내고,
로그·예외 메시지에 키나 오류 본문을 출력하지 않습니다.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import requests

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
FALLBACK_MODEL = "gemini-3.5-flash-lite"
# 2026-11 기준 무료 한도에 없는 모델. 호출하면 과금될 수 있어 쓰지 않습니다.
PAID_ONLY_MODELS = frozenset({
    "gemini-4-carbon",
    "gemini-4-argon",
    "gemini-4-neon",
    "gemini-3.1-pro-preview",
    "gemini-3.1-pro-preview-customtools",
    "gemini-2.5-pro",
    "gemini-pro-latest",
})
# 더 깊은(사고/최신) 모델 우선, 확인된 무료 한도 모델만.
PREFERRED_MODELS = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)
KST = timezone(timedelta(hours=9))
ROOT = Path(__file__).resolve().parent
IDEAS_DIR = ROOT / "ideas"
RESEARCH_DIR = ROOT / "research"
REQUEST_TIMEOUT = 180
MAX_RETRIES = 3


def now_kst() -> datetime:
    return datetime.now(KST)


def redact(text: str) -> str:
    """로그에 키가 섞여 나가지 않게 가립니다. 결과는 채팅에 키를 남기지 않습니다."""
    if not text:
        return text
    key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if key:
        text = text.replace(key, "[REDACTED]")
        if len(key) >= 12:
            text = text.replace(key[:12], "[REDACTED]")
    text = re.sub(r"([?&](?:key|api_key|apikey)=)[^&\s\"']+",
                  r"\1[REDACTED]", text, flags=re.I)
    return text


def log(msg: str) -> None:
    print(redact(str(msg)), flush=True)


def api_key() -> str:
    key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise SystemExit("GEMINI_API_KEY 환경 변수가 없습니다. GitHub Secrets에만 넣으세요.")
    return key


def auth_headers() -> dict:
    return {"x-goog-api-key": api_key(), "Content-Type": "application/json",
            "Accept": "application/json"}


def list_model_ids() -> list[str]:
    names: list[str] = []
    page_token = None
    for _ in range(10):
        params = {}
        if page_token:
            # 페이지 토큰만. 키는 쿼리에 넣지 않습니다.
            params["pageToken"] = page_token
        try:
            r = requests.get(f"{API_BASE}/models", headers=auth_headers(),
                             params=params or None, timeout=30)
        except requests.RequestException as e:
            log(f"모델 목록 조회 실패: {type(e).__name__}")
            break
        if r.status_code != 200:
            log(f"모델 목록 조회 실패: HTTP {r.status_code}")
            break
        data = r.json()
        for m in data.get("models") or []:
            name = (m.get("name") or "").removeprefix("models/")
            methods = m.get("supportedGenerationMethods") or []
            if name and "generateContent" in methods:
                names.append(name)
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return names


def pick_models(available: list[str], override: str | None) -> list[str]:
    """시도 순서. 유료 전용은 제외하고, 목록의 끝은 항상 폴백 모델."""
    avail = set(available)
    ordered: list[str] = []

    def add(name: str) -> None:
        name = (name or "").removeprefix("models/").strip()
        if not name or name in ordered or name in PAID_ONLY_MODELS:
            return
        if avail and name not in avail:
            return
        ordered.append(name)

    if override:
        if override.removeprefix("models/") in PAID_ONLY_MODELS:
            log(f"지정 모델은 무료 한도가 아니라 건너뜁니다.")
        else:
            add(override)
    for name in PREFERRED_MODELS:
        add(name)
    add(FALLBACK_MODEL)
    if not ordered:
        ordered.append(FALLBACK_MODEL)
    return ordered


def extract_text_and_grounding(payload: dict) -> tuple[str, list[dict], str]:
    cands = payload.get("candidates") or []
    if not cands:
        feedback = payload.get("promptFeedback") or payload.get("prompt_feedback") or {}
        block = feedback.get("blockReason") or feedback.get("block_reason") or "no_candidates"
        return "", [], str(block)
    cand = cands[0]
    finish = cand.get("finishReason") or cand.get("finish_reason") or ""
    parts = ((cand.get("content") or {}).get("parts")) or []
    texts = []
    for p in parts:
        if p.get("thought"):
            continue
        t = p.get("text")
        if t:
            texts.append(t)
    text = "".join(texts).strip()
    meta = cand.get("groundingMetadata") or cand.get("grounding_metadata") or {}
    sources = []
    seen = set()
    for chunk in meta.get("groundingChunks") or meta.get("grounding_chunks") or []:
        web = chunk.get("web") or {}
        uri = (web.get("uri") or web.get("url") or "").strip()
        title = (web.get("title") or "").strip()
        if uri and uri not in seen:
            seen.add(uri)
            sources.append({"uri": uri, "title": title})
    return text, sources, str(finish)


def generate(model: str, prompt: str, use_grounding: bool) -> tuple[str, list[dict], str, bool]:
    """(text, sources, finish_reason, grounding_used). 실패 시 예외."""
    url = f"{API_BASE}/models/{model}:generateContent"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 16384,
        },
    }
    if use_grounding:
        # REST는 camelCase. 거부되면 아래에서 snake_case로 한 번 더 시도합니다.
        body["tools"] = [{"googleSearch": {}}]

    last_status = None
    last_kind = "unknown"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.post(url, headers=auth_headers(), json=body, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as e:
            last_kind = type(e).__name__
            log(f"Gemini 호출 실패({attempt}/{MAX_RETRIES}): {last_kind}")
            time.sleep(5 * attempt)
            continue

        last_status = r.status_code
        if r.status_code == 200:
            payload = r.json()
            text, sources, finish = extract_text_and_grounding(payload)
            if not text:
                raise RuntimeError(f"빈 응답 (finish={finish or 'unknown'})")
            return text, sources, finish, bool(use_grounding and sources)

        # 본문은 출력하지 않습니다(키가 메아리칠 수 있음). 상태만.
        log(f"Gemini 응답 오류: HTTP {r.status_code} (시도 {attempt}/{MAX_RETRIES})")

        # 무료 한도에서 그라운딩은 400/403/429로 막히는 경우가 많음.
        # 같은 모드로 반복하지 않고, 검색 없이 한 번 더 시도하도록 상위에 알림.
        if use_grounding and r.status_code in (400, 403, 404, 429):
            raise GroundingUnsupported(f"HTTP {r.status_code}")
        if r.status_code in (400, 403, 404):
            raise ModelUnavailable(f"HTTP {r.status_code}")
        if r.status_code not in (429, 500, 503):
            raise RuntimeError(f"HTTP {r.status_code}")
        time.sleep(8 * attempt)

    if use_grounding and last_status in (400, 403, 404, 429):
        raise GroundingUnsupported(f"HTTP {last_status}")
    if last_status in (400, 403, 404):
        raise ModelUnavailable(f"HTTP {last_status}")
    raise RuntimeError(f"재시도 실패 (HTTP {last_status}, {last_kind})")


class GroundingUnsupported(RuntimeError):
    pass


class ModelUnavailable(RuntimeError):
    pass


def call_gemini(models: list[str], prompt: str, want_grounding: bool) -> tuple[str, list[dict], str, bool, str]:
    """모델·그라운딩을 순서대로 시도. (text, sources, finish, grounded, model_used)"""
    last_err = None
    for model in models:
        # 그라운딩을 먼저 시도하고, 안 되면 없이.
        modes = [True, False] if want_grounding else [False]
        for grounding in modes:
            try:
                log(f"호출: 모델={model} grounding={'on' if grounding else 'off'}")
                text, sources, finish, used = generate(model, prompt, grounding)
                log(f"성공: 모델={model} grounding={'on' if (grounding and sources) else 'off'} "
                    f"finish={finish} 출처={len(sources)}")
                grounded = bool(grounding and sources)
                return text, sources, finish, grounded, model
            except GroundingUnsupported:
                log(f"그라운딩 미지원, 검색 없이 다시 시도합니다. 모델={model}")
                last_err = "grounding_unsupported"
                continue
            except ModelUnavailable as e:
                log(f"모델 사용 불가, 다음 모델로: {model} ({e})")
                last_err = str(e)
                break
            except Exception as e:
                log(f"호출 실패: 모델={model} 오류유형={type(e).__name__}")
                last_err = type(e).__name__
                # 429 등은 다음 모델로
                break
    raise RuntimeError(f"모든 모델 호출 실패 ({last_err})")


def strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n", "", text, count=1)
        if text.endswith("```"):
            text = text[: text.rfind("```")].rstrip()
    return text.strip() + "\n"


def recent_titles(limit: int = 14) -> list[tuple[str, str]]:
    if not IDEAS_DIR.exists():
        return []
    files = sorted(IDEAS_DIR.glob("????-??-??.md"), reverse=True)[:limit]
    out = []
    for f in files:
        try:
            raw = f.read_text(encoding="utf-8")
        except OSError:
            continue
        m = re.search(r"^#\s+(.+)$", raw, re.M)
        title = m.group(1).strip() if m else f.stem
        out.append((f.stem, title))
    return out


def markdown_urls(text: str) -> list[str]:
    urls = re.findall(r"\[[^\]]*\]\((https?://[^)\s]+)\)", text)
    urls += re.findall(r"(?<!\()(?<!\[)(https?://[^\s)>\"]+)", text)
    cleaned = []
    seen = set()
    for u in urls:
        u = u.rstrip(".,;)]}")
        if u not in seen:
            seen.add(u)
            cleaned.append(u)
    return cleaned


def url_ok(url: str) -> bool:
    try:
        headers = {"User-Agent": "biz-ideas-daily-link-check/1.0"}
        r = requests.head(url, allow_redirects=True, timeout=12, headers=headers)
        if r.status_code < 400 or r.status_code in (401, 403, 405, 429):
            return True
        r = requests.get(url, allow_redirects=True, timeout=12, headers=headers, stream=True)
        ok = r.status_code < 400 or r.status_code in (401, 403, 429)
        r.close()
        return ok
    except requests.RequestException:
        return False


def filter_unverified_links(text: str, allowed: set[str]) -> str:
    """allowed에 없거나 살아 있지 않은 링크는 문구만 남기고 주소를 뺍니다."""
    allowed_norm = {u.rstrip("/") for u in allowed}

    def keep(url: str) -> bool:
        if url.rstrip("/") in allowed_norm or url in allowed:
            return True
        return url_ok(url)

    def repl_md(m: re.Match) -> str:
        label, url = m.group(1), m.group(2)
        return m.group(0) if keep(url) else label

    def repl_bare(m: re.Match) -> str:
        url = m.group(1)
        return url if keep(url) else ""

    text = re.sub(r"\[([^\]]*)\]\((https?://[^)\s]+)\)", repl_md, text)
    text = re.sub(r"(?<!\()(?<!\[)(https?://[^\s)>\"]+)", repl_bare, text)
    return text


def append_sources(text: str, sources: list[dict]) -> str:
    if not sources:
        return text
    existing = set(markdown_urls(text))
    missing = [s for s in sources if s["uri"] not in existing]
    if not missing:
        return text
    lines = ["", "### 참고 출처", ""]
    for s in sources:
        title = s["title"] or s["uri"]
        lines.append(f"- [{title}]({s['uri']})")
    # 이미 본문에 있는 것도 한곳에 모을 필요는 없고, 빠진 것만 추가
    if missing != sources:
        lines = ["", "### 추가 출처", ""]
        for s in missing:
            title = s["title"] or s["uri"]
            lines.append(f"- [{title}]({s['uri']})")
    return text.rstrip() + "\n" + "\n".join(lines) + "\n"


def footer(model: str, when: datetime) -> str:
    return f"\n---\n생성: {model} · {when.strftime('%Y-%m-%d %H:%M')} KST\n"



NEWS_FEEDS = (
    ("구글뉴스 한국", "https://news.google.com/rss?hl=ko&gl=KR&ceid=KR:ko"),
    ("구글뉴스 한국 비즈니스", "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=ko&gl=KR&ceid=KR:ko"),
    ("구글뉴스 한국 기술", "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=ko&gl=KR&ceid=KR:ko"),
    ("구글뉴스 세계 비즈니스", "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-US&gl=US&ceid=US:en"),
)


def _rss_text(el, *names) -> str:
    if el is None:
        return ""
    for n in names:
        c = el.find(n)
        if c is not None and (c.text or "").strip():
            return c.text.strip()
        # namespaced
        for child in list(el):
            if child.tag.endswith(n) and (child.text or "").strip():
                return child.text.strip()
    return ""


def fetch_news_briefs(limit: int = 28, per_feed: int = 8) -> list[dict]:
    """공개 RSS에서 실제 기사 제목·링크를 모읍니다. 회원가입·키 없음."""
    headers = {"User-Agent": "biz-ideas-daily/1.0 (RSS reader)"}
    items: list[dict] = []
    seen = set()
    for source, url in NEWS_FEEDS:
        try:
            r = requests.get(url, headers=headers, timeout=20)
        except requests.RequestException as e:
            log(f"RSS 실패: {source} {type(e).__name__}")
            continue
        if r.status_code != 200:
            log(f"RSS 실패: {source} HTTP {r.status_code}")
            continue
        try:
            root = ET.fromstring(r.content)
        except ET.ParseError:
            log(f"RSS 파싱 실패: {source}")
            continue
        entries = root.findall(".//item") + root.findall(".//{http://www.w3.org/2005/Atom}entry")
        for el in entries:
            title = _rss_text(el, "title")
            link = _rss_text(el, "link")
            if not link:
                # atom href
                link_el = el.find("link")
                if link_el is None:
                    for child in list(el):
                        if child.tag.endswith("link"):
                            link_el = child
                            break
                if link_el is not None:
                    link = (link_el.get("href") or link_el.text or "").strip()
            pub = _rss_text(el, "pubDate", "published", "updated", "date")
            if not title or not link or not link.startswith("http"):
                continue
            key = title.strip()
            if key in seen:
                continue
            seen.add(key)
            pub_s = ""
            if pub:
                try:
                    pub_s = parsedate_to_datetime(pub).astimezone(KST).strftime("%Y-%m-%d %H:%M")
                except (TypeError, ValueError, OSError):
                    pub_s = pub[:16]
            items.append({"title": title.strip(), "url": link, "published": pub_s, "feed": source})
            if sum(1 for it in items if it["feed"] == source) >= per_feed:
                break
    items = items[:limit]
    log(f"수집한 뉴스: {len(items)}건")
    return items


def format_news(items: list[dict]) -> str:
    lines = []
    for i, it in enumerate(items, 1):
        when = f" ({it['published']} KST)" if it["published"] else ""
        lines.append(f"{i}. [{it['feed']}] {it['title']}{when}\n   {it['url']}")
    return "\n".join(lines)


def idea_prompt(today: datetime, prev: list[tuple[str, str]], news: list[dict],
                rejected: list[str] | None = None) -> str:
    prev_block = "없음 (첫 실행)"
    if prev:
        prev_block = "\n".join(f"- {d}: {t}" for d, t in prev)
    news_block = format_news(news)
    rejected_block = ""
    if rejected:
        rejected_block = (
            "\n아래 초안·주제는 조건에 맞지 않아 버려야 합니다. 같은 주제를 다시 쓰지 말고 목록에서 다른 이슈를 고르세요:\n"
            + "\n".join(f"- {t}" for t in rejected)
            + "\n"
        )
    return f"""오늘 날짜는 {today.strftime('%Y-%m-%d')} (한국 시간)입니다.
집에서 컴퓨터와 온라인만으로 할 수 있는 **오늘의 사업 이슈 아이템 딱 1건**을 고르세요.
소자본 부업으로 시작할 수 있어야 합니다. 한국 또는 세계 트렌드·뉴스·기회 모두 가능합니다.

[필수 조건 — 하나라도 어기면 그 뉴스는 고르지 마세요]
- 집에서 컴퓨터·온라인만으로 끝까지 할 수 있어야 합니다.
- 실물 재고, 매장, 방문, 배송·출고·포장 같은 작업이 필요한 아이템은 고르지 마세요.
- 실물 매입·검수·리셀, 오프라인 판매, 현장 출장도 안 됩니다.
- 조건에 맞는 뉴스가 목록에 있으면 그중에서 고르세요. 기사가 오프라인 이야기여도, 온라인만으로 할 수 있는 각도(정보 콘텐츠, 제휴, 디지털 상품, 온라인 서비스 등)가 확실할 때만 그 각도로 쓰세요. 각도가 억지이면 다른 뉴스를 고르세요.
- 조건에 맞는 것이 하나도 없으면 작성을 거절하지 말고, 목록 안에서 가장 가까운 온라인 전용 각도를 고르세요. 그래도 안 되면 온라인 전용으로 재구성할 수 있는 이슈만 남기고 다시 고르세요.
- 조건을 어긴 아이디어는 절대 출력하지 마세요.

아래는 방금 공개 RSS에서 수집한 **실제 뉴스 목록**입니다. 반드시 이 목록 안에서 1건을 고르세요.
검색 도구가 없어도, 이 목록이 오늘의 확인된 뉴스입니다. 목록이 있다고 해서 작성을 거절하지 마세요.
목록에 없는 사건·숫자·링크를 보태지 마세요. 출처 URL은 목록에 있는 주소만 쓰세요.

수집된 뉴스:
{news_block}

최근 14개 파일에서 이미 다룬 주제는 반복하지 마세요:
{prev_block}
{rejected_block}
작성 규칙:
- 한국어 마크다운으로만 답하세요. 서문, 거절 문구, 코드펜스는 넣지 마세요.
- 확인되지 않은 사실, 추측, 모르는 숫자·일정은 쓰지 마세요. 모르면 그 항목을 생략하세요.
- 아래 소제목을 이 순서와 이름으로 쓰세요.

# (한 줄 제목, 주제 핵심)

## 왜 지금 이슈인지

## 근거 뉴스·데이터

## 기회 요약

## 리스크

## 작게 시작하는 방법

## 온라인 전용 확인
- 집에서 컴퓨터·온라인만으로 가능한가: 예
- 실물 재고·매장·방문·배송 작업이 필요한가: 아니오
- 소자본 부업으로 시작할 수 있는가: 예
(위 세 줄의 답은 실제 내용과 같아야 합니다. 내용이 조건에 맞지 않으면 다른 이슈를 고르세요.)
"""


# 기회 요약·시작 방법에서 실물 사업으로 보이는 표현. 부정(없이, 하지 않 등)이 있으면 넘어갑니다.
PHYSICAL_PATTERNS = (
    r"실물\s*재고",
    r"재고\s*확보",
    r"재고를\s*쌓",
    r"선매입",
    r"오프라인\s*매장",
    r"매장\s*운영",
    r"매장에\s*방문",
    r"방문\s*판매",
    r"방문\s*검수",
    r"현장\s*방문",
    r"직접\s*배송",
    r"택배\s*발송",
    r"택배\s*포장",
    r"배송\s*작업",
    r"포장[·ㆍ]배송",
    r"창고에\s*보",
    r"출장\s*설치",
    r"부품\s*매입",
    r"실물\s*매입",
    r"검수[·ㆍ](?:테스트|배송)",
    r"검수\s*대행",
    r"풀필먼트",
    r"매입해\s*(?:되팔|재판매)",
    r"매입\s*및\s*(?:리셀|재판매|유통)",
    r"중고\s*(?:부품|상품)\s*(?:매입|리셀|재판매)",
)
_NEGATION = re.compile(r"지\s*않|지\s*말|없이|필요\s*없|제외|하지\s*않|아닙니다|아닌|금지|무재고")


def _section(text: str, heading: str) -> str:
    pat = re.compile(
        rf"^##\s*{re.escape(heading)}\s*$\n?(.*?)(?=^##\s+|\Z)",
        re.M | re.S,
    )
    m = pat.search(text)
    return m.group(1).strip() if m else ""


def _yn(text: str) -> str | None:
    t = text.strip().lower()
    if re.search(r"^(예|yes|y|o|가능)", t):
        return "yes"
    if re.search(r"^(아니오|아니요|no|n|x|불가|없음)", t):
        return "no"
    return None


def parse_online_check(text: str) -> dict[str, str | None]:
    block = _section(text, "온라인 전용 확인")
    out = {"home_online": None, "needs_physical": None, "small_capital": None}
    if not block:
        return out

    def after(label: str) -> str:
        m = re.search(label + r"\s*[:：]\s*([^\n]+)", block)
        return m.group(1) if m else ""

    out["home_online"] = _yn(after(r"집에서\s*컴퓨터[·ㆍ]?온라인만으로\s*가능한가"))
    out["needs_physical"] = _yn(after(r"실물\s*재고[·ㆍ]?매장[·ㆍ]?방문[·ㆍ]?배송\s*작업이\s*필요한가"))
    out["small_capital"] = _yn(after(r"소자본\s*부업으로\s*시작할\s*수\s*있는가"))
    # 파일에 남기는 짧은 확인 한 줄도 통과시킵니다.
    if None in out.values() and (
        "집에서 컴퓨터·온라인만으로 가능" in block
        and "실물 재고·매장·방문·배송 작업 없음" in block
        and "소자본 부업 가능" in block
    ):
        out = {"home_online": "yes", "needs_physical": "no", "small_capital": "yes"}
    return out


def check_online_only(text: str) -> list[str]:
    """조건 미충족 이유를 돌려줍니다. 비어 있으면 통과."""
    reasons: list[str] = []
    chk = parse_online_check(text)
    if chk["home_online"] is None or chk["needs_physical"] is None or chk["small_capital"] is None:
        reasons.append("온라인 전용 확인 칸이 없거나 답이 분명하지 않음")
    else:
        if chk["home_online"] != "yes":
            reasons.append("집에서 컴퓨터·온라인만으로 가능하지 않다고 확인됨")
        if chk["needs_physical"] != "no":
            reasons.append("실물 재고·매장·방문·배송 작업이 필요하다고 확인됨")
        if chk["small_capital"] != "yes":
            reasons.append("소자본 부업으로 시작하기 어렵다고 확인됨")

    body = "\n".join([
        _section(text, "기회 요약"),
        _section(text, "작게 시작하는 방법"),
    ])
    for pat in PHYSICAL_PATTERNS:
        for m in re.finditer(pat, body, re.I):
            start = max(0, m.start() - 24)
            end = min(len(body), m.end() + 24)
            window = body[start:end]
            if _NEGATION.search(window):
                continue
            reasons.append(f"실물 사업 표현: {m.group(0)}")
            break
    # 중복 제거, 순서 유지
    seen = set()
    uniq = []
    for r in reasons:
        if r not in seen:
            seen.add(r)
            uniq.append(r)
    return uniq


def compact_online_check() -> str:
    return (
        "\n## 온라인 전용 확인\n"
        "집에서 컴퓨터·온라인만으로 가능 · 실물 재고·매장·방문·배송 작업 없음 · 소자본 부업 가능\n"
    )


def research_prompt() -> str:
    return """GitHub에서 **사업 아이디어·시장 트렌드·기회**를 찾아 주는 오픈소스 프로젝트를 조사하세요.
예: 트렌드 스크래퍼, 아이디어 생성기, 시장 조사 에이전트, 스타트업 아이디어 발굴 도구, 뉴스/트렌드 모니터링 봇.

규칙:
- 실제로 GitHub에 있는 저장소만 나열하세요. 없는 저장소를 만들지 마세요.
- 가능하면 15개 안팎, 최소 8개. 관련 없는 것은 넣지 마세요.
- 각 항목은 아래 형식을 지키세요. 서문 한 단락 뒤에 목록만 적으세요.
- 한국어로 쓰세요. 확인하지 못한 스타 수나 날짜는 비워 두지 말고 그 항목 자체를 빼세요.
  (스타 수·날짜는 나중에 GitHub API로 다시 확인하므로, 확실한 owner/repo 가 더 중요합니다.)

출력 형식 (코드펜스 없이):

# GitHub에서 사업 아이디어·트렌드를 찾아 주는 오픈소스

(조사 방법과 범위를 두세 문장으로)

## 후보 목록

### github.com/OWNER/REPO
- 한 줄 설명:
- 활용 방법:
"""


def parse_repo_candidates(text: str) -> list[tuple[str, str, str, str]]:
    """[(owner, repo, description, how_to), ...]"""
    found: list[tuple[str, str, str, str]] = []
    seen = set()

    def add(owner: str, repo: str, desc: str = "", how: str = "") -> None:
        owner, repo = owner.strip(), repo.strip()
        repo = repo.removesuffix(".git")
        key = (owner.lower(), repo.lower())
        if not owner or not repo or key in seen:
            return
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", owner):
            return
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", repo):
            return
        if owner.lower() in {"github.com", "www.github.com", "http", "https"}:
            return
        if repo.lower() in {"github.com"}:
            return
        seen.add(key)
        found.append((owner, repo, desc.strip(), how.strip()))

    # Headings like ### github.com/owner/repo or ## owner/repo
    for m in re.finditer(
        r"^#{2,3}\s+(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)",
        text, re.M | re.I,
    ):
        add(m.group(1), m.group(2))
    for m in re.finditer(
        r"^#{2,3}\s+([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)\s*$",
        text, re.M,
    ):
        add(m.group(1), m.group(2))
    for m in re.finditer(
        r"https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)",
        text, re.I,
    ):
        add(m.group(1), m.group(2))
    for m in re.finditer(r"\b([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)\b", text):
        # 너무 광범위해서 heading/목록 줄만
        line_start = text.rfind("\n", 0, m.start()) + 1
        line = text[line_start:text.find("\n", m.end())]
        if line.strip().startswith(("-", "*", "#")) or "github.com" in line.lower():
            add(m.group(1), m.group(2))

    # Attach nearby description / how-to from the heading block
    blocks = re.split(r"\n(?=#{2,3}\s+)", text)
    desc_map: dict[tuple[str, str], tuple[str, str]] = {}
    for block in blocks:
        om = re.search(
            r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)|"
            r"^#{2,3}\s+([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)",
            block, re.I | re.M,
        )
        if not om:
            continue
        owner = om.group(1) or om.group(3)
        repo = om.group(2) or om.group(4)
        desc = ""
        how = ""
        dm = re.search(r"한 줄 설명\s*[:：]\s*(.+)", block)
        hm = re.search(r"활용 방법\s*[:：]\s*(.+)", block)
        if dm:
            desc = dm.group(1).strip()
        if hm:
            how = hm.group(1).strip()
        desc_map[(owner.lower(), repo.lower())] = (desc, how)

    enriched = []
    for owner, repo, desc, how in found:
        d2, h2 = desc_map.get((owner.lower(), repo.lower()), ("", ""))
        enriched.append((owner, repo, desc or d2, how or h2))
    return enriched


def github_repo_info(owner: str, repo: str) -> dict | None:
    token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
               "User-Agent": "biz-ideas-daily"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        r = requests.get(f"https://api.github.com/repos/{owner}/{repo}",
                         headers=headers, timeout=20)
    except requests.RequestException as e:
        log(f"GitHub API 실패: {owner}/{repo} {type(e).__name__}")
        return _github_via_gh(owner, repo)
    if r.status_code == 200:
        return _shape_repo(r.json())
    if r.status_code == 404:
        return None
    # 인증 문제 등이면 gh 로 한 번 더
    log(f"GitHub API HTTP {r.status_code}: {owner}/{repo}")
    return _github_via_gh(owner, repo)


def _github_via_gh(owner: str, repo: str) -> dict | None:
    try:
        proc = subprocess.run(
            ["gh", "api", f"repos/{owner}/{repo}"],
            capture_output=True, text=True, timeout=20, check=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        log(f"gh api 실패: {owner}/{repo} {type(e).__name__}")
        return None
    if proc.returncode != 0:
        # stderr에 토큰이 있을 수 있어 본문은 출력하지 않음
        log(f"gh api 실패: {owner}/{repo} exit={proc.returncode}")
        return None
    try:
        return _shape_repo(json.loads(proc.stdout))
    except ValueError:
        return None


def _shape_repo(d: dict) -> dict | None:
    if d.get("message") == "Not Found" or not d.get("full_name"):
        return None
    pushed = d.get("pushed_at") or d.get("updated_at") or ""
    pushed_kst = ""
    if pushed:
        try:
            dt = datetime.fromisoformat(pushed.replace("Z", "+00:00")).astimezone(KST)
            pushed_kst = dt.strftime("%Y-%m-%d")
        except ValueError:
            pushed_kst = pushed[:10]
    return {
        "full_name": d["full_name"],
        "html_url": d.get("html_url") or f"https://github.com/{d['full_name']}",
        "description": (d.get("description") or "").strip(),
        "stars": int(d.get("stargazers_count") or 0),
        "pushed_kst": pushed_kst,
        "archived": bool(d.get("archived")),
        "owner": (d.get("owner") or {}).get("login") or d["full_name"].split("/")[0],
        "name": d.get("name") or d["full_name"].split("/")[-1],
    }


def write_idea(models: list[str], force: bool) -> Path:
    today = now_kst()
    out = IDEAS_DIR / f"{today.strftime('%Y-%m-%d')}.md"
    event = (os.environ.get("GITHUB_EVENT_NAME") or "").strip()
    if out.exists() and event == "schedule" and not force:
        log(f"오늘 파일이 이미 있어 건너뜁니다: {out.relative_to(ROOT)}")
        return out
    IDEAS_DIR.mkdir(parents=True, exist_ok=True)
    prev = recent_titles(14)
    news = fetch_news_briefs()
    if len(news) < 5:
        raise RuntimeError("수집된 뉴스가 너무 적어 작성하지 않습니다")
    allowed = {it["url"] for it in news}
    rejected: list[str] = []
    last_err = "조건 미충족"
    chosen = None
    for attempt in range(1, 4):
        text, sources, finish, grounded, model = call_gemini(
            models, idea_prompt(today, prev, news, rejected), want_grounding=True,
        )
        text = strip_fences(text)
        allowed.update(s["uri"] for s in sources)
        text = filter_unverified_links(text, allowed)
        if grounded:
            text = append_sources(text, sources)
        if not re.search(r"^#\s+.+", text, re.M) or re.search(
            r"작성할 수 없습니다|확인할 수 없습니다|다시 실행|도구가 없", text
        ):
            last_err = "모델이 아이디어 본문을 작성하지 않았습니다"
            log(f"초안 {attempt} 실패: {last_err}")
            rejected.append(f"초안 {attempt}: 본문 없음/거절")
            continue
        reasons = check_online_only(text)
        title_m = re.search(r"^#\s+(.+)$", text, re.M)
        title = title_m.group(1).strip() if title_m else f"초안 {attempt}"
        if reasons:
            last_err = "; ".join(reasons)
            log(f"초안 {attempt} 조건 미충족, 다른 이슈로 다시 고릅니다: {last_err}")
            rejected.append(title + " — " + last_err)
            continue
        if finish and finish not in ("STOP", "stop", "END_TURN", "end_turn"):
            log(f"주의: finish_reason={finish}")
        # 확인 칸은 짧은 한 줄로 정리해 남깁니다.
        text = re.sub(
            r"^##\s*온라인 전용 확인\s*$\n?.*?(?=^##\s+|\Z)",
            compact_online_check().lstrip() + "\n",
            text,
            count=1,
            flags=re.M | re.S,
        )
        if "## 온라인 전용 확인" not in text:
            text = text.rstrip() + "\n" + compact_online_check()
        chosen = (text, model)
        break
    if not chosen:
        raise RuntimeError(f"온라인 전용 조건에 맞는 아이템을 찾지 못했습니다 ({last_err})")
    text, model = chosen
    body = text.rstrip() + "\n" + footer(model, now_kst())
    out.write_text(body, encoding="utf-8")
    log(f"저장: {out.relative_to(ROOT)}")
    return out


def write_research(models: list[str]) -> Path:
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    out = RESEARCH_DIR / "open-source-trend-tools.md"
    text, sources, finish, grounded, model = call_gemini(
        models, research_prompt(), want_grounding=True,
    )
    text = strip_fences(text)
    candidates = parse_repo_candidates(text)
    log(f"후보 저장소 {len(candidates)}개 확인 중")
    verified: list[tuple[dict, str, str]] = []
    skipped = 0
    for owner, repo, desc, how in candidates:
        info = github_repo_info(owner, repo)
        if not info:
            skipped += 1
            log(f"없음/확인 실패, 제외: {owner}/{repo}")
            continue
        # Gemini 설명이 없으면 GitHub description 사용
        one = desc or info["description"] or "(설명 없음)"
        # 너무 긴 한 줄은 자름
        one = re.sub(r"\s+", " ", one).strip()
        if len(one) > 200:
            one = one[:197] + "..."
        how = how or "저장소 README를 보고 트렌드·아이디어 조사에 활용합니다."
        verified.append((info, one, how))

    # 중복 full_name 제거, 스타 많은 순
    uniq = {}
    for info, one, how in verified:
        key = info["full_name"].lower()
        if key not in uniq:
            uniq[key] = (info, one, how)
    rows = sorted(uniq.values(), key=lambda x: (-x[0]["stars"], x[0]["full_name"].lower()))

    when = now_kst()
    lines = [
        "# GitHub에서 사업 아이디어·트렌드를 찾아 주는 오픈소스",
        "",
        f"조사일: {when.strftime('%Y-%m-%d')} (KST)",
        "",
        "Gemini가 찾아 온 후보를 GitHub API로 하나씩 확인했습니다. "
        "실제로 존재하는 저장소만 넣었고, 확인되지 않은 항목은 제외했습니다.",
        "",
        f"확인된 저장소: {len(rows)}개 (후보 {len(candidates)}개 중, 제외 {skipped}개)",
        "",
    ]
    if grounded and sources:
        lines.append("조사에 참고한 검색 출처가 아래에 있습니다.")
        lines.append("")
    if not rows:
        lines.append("확인된 저장소가 없습니다.")
        lines.append("")
    for i, (info, one, how) in enumerate(rows, 1):
        arch = " (archived)" if info["archived"] else ""
        lines.extend([
            f"## {i}. {info['full_name']}{arch}",
            "",
            f"- 설명: {one}",
            f"- 스타: {info['stars']:,}",
            f"- 최근 업데이트: {info['pushed_kst'] or '확인되지 않음'} (KST 기준 날짜)",
            f"- 활용 방법: {how}",
            f"- 주소: {info['html_url']}",
            "",
        ])
    if grounded and sources:
        lines.append("## 조사 참고 출처")
        lines.append("")
        for s in sources:
            title = s["title"] or s["uri"]
            lines.append(f"- [{title}]({s['uri']})")
        lines.append("")
    if finish and finish not in ("STOP", "stop", "END_TURN", "end_turn"):
        log(f"주의: finish_reason={finish}")
    body = "\n".join(lines).rstrip() + "\n" + footer(model, now_kst())
    out.write_text(body, encoding="utf-8")
    log(f"저장: {out.relative_to(ROOT)} (확인 {len(rows)}개)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="사업 아이디어 일일 생성 / 오픈소스 조사")
    ap.add_argument("--mode", choices=("idea", "research"), default="idea")
    ap.add_argument("--force", action="store_true", help="오늘 파일이 있어도 다시 씁니다")
    ap.add_argument("--model", default="", help="사용할 모델. 유료 전용은 거부합니다")
    args = ap.parse_args()

    # 키 존재만 확인하고 값은 출력하지 않음
    api_key()
    override = (args.model or os.environ.get("GEMINI_MODEL") or "").strip() or None
    available = list_model_ids()
    log(f"사용 가능 generateContent 모델: {len(available)}개")
    models = pick_models(available, override)
    log("시도 순서: " + ", ".join(models))

    if args.mode == "research":
        write_research(models)
    else:
        write_idea(models, force=args.force)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as e:
        log(f"실패: {type(e).__name__}")
        raise SystemExit(1)
