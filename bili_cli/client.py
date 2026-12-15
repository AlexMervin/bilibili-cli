"""Bilibili API client — thin async wrappers around bilibili-api-python.

All public functions are async and accept an optional Credential for
authenticated operations (subtitles, favorites, etc.).
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlparse

import aiohttp
from bilibili_api import channel_series, comment, dynamic, favorite_list, homepage, hot, rank, search, user, video
from bilibili_api.exceptions import (
    ApiException,
    CredentialNoBiliJctException,
    CredentialNoSessdataException,
    NetworkException,
    ResponseCodeException,
    ResponseException,
)
from bilibili_api.utils.network import Credential

from .exceptions import AuthenticationError, BiliError, InvalidBvidError, NetworkError, NotFoundError, RateLimitError

logger = logging.getLogger(__name__)

_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/133.0.0.0 Safari/537.36"
)


# ---------------------------------------------------------------------------
# BV ID helpers
# ---------------------------------------------------------------------------

_BVID_RE = re.compile(r"\bBV[0-9A-Za-z]{10}\b")


def extract_bvid(url_or_bvid: str) -> str:
    """Extract BV ID from a Bilibili URL or return as-is if already a BV ID."""
    match = _BVID_RE.search(url_or_bvid)
    if match:
        return match.group(0)
    raise InvalidBvidError(f"无法提取 BV 号: {url_or_bvid}")


def extract_page(url_or_bvid: str) -> int | None:
    """Extract 1-based page number from a Bilibili URL's `?p=N` parameter."""
    parsed = urlparse(url_or_bvid)
    if not parsed.query:
        return None
    values = parse_qs(parsed.query).get("p")
    if not values:
        return None
    try:
        page = int(values[0])
    except ValueError:
        return None
    return page if page >= 1 else None


def _map_api_error(action: str, exc: Exception) -> BiliError:
    """Map third-party API exceptions into stable local exception types."""
    if isinstance(exc, BiliError):
        return exc

    if isinstance(exc, (CredentialNoSessdataException, CredentialNoBiliJctException)):
        return AuthenticationError(f"{action}: {exc}")

    if isinstance(exc, ResponseCodeException):
        code = getattr(exc, "code", None)
        # Auth failures
        if code in {-101, -111}:
            return AuthenticationError(f"{action}: {exc}")
        # Not found
        if code in {-404, 62002, 62004}:
            return NotFoundError(f"{action}: {exc}")
        # Rate limit / anti-scraping
        if code in {-412, 412}:
            return RateLimitError(f"{action}: {exc}")
        return BiliError(f"{action}: [{code}] {exc}")

    if isinstance(exc, NetworkException) and getattr(exc, "status", None) == 412:
        return RateLimitError(f"{action}: {exc}")

    if isinstance(exc, (NetworkException, ResponseException, aiohttp.ClientError, asyncio.TimeoutError)):
        return NetworkError(f"{action}: {exc}")

    if isinstance(exc, ApiException):
        return BiliError(f"{action}: {exc}")

    return BiliError(f"{action}: {exc}")


async def _call_api(action: str, awaitable):
    """Run an awaitable and normalize API/network/auth errors."""
    try:
        return await awaitable
    except Exception as exc:
        raise _map_api_error(action, exc) from exc


# ---------------------------------------------------------------------------
# Video
# ---------------------------------------------------------------------------


async def get_video_info(bvid: str, credential: Credential | None = None) -> dict[str, Any]:
    """Fetch video metadata (title, duration, stats, owner, etc.)."""
    v = video.Video(bvid=bvid, credential=credential)
    return await _call_api("获取视频信息", v.get_info())


def format_subtitle_timeline(
    raw: list[dict[str, Any]] | None,
    output_format: str = "timeline",
) -> str:
    """Format subtitle items with timestamps."""
    if not raw:
        return ""

    if output_format == "srt":
        lines: list[str] = []
        for index, item in enumerate(raw, 1):
            lines.append(str(index))
            lines.append(
                f"{_format_subtitle_srt_time(item.get('from', 0.0))} --> "
                f"{_format_subtitle_srt_time(item.get('to', 0.0))}"
            )
            lines.append(item.get("content", ""))
            lines.append("")
        return "\n".join(lines)

    return "\n".join(
        (
            f"[{_format_subtitle_time(item.get('from', 0.0))} --> "
            f"{_format_subtitle_time(item.get('to', 0.0))}] "
            f"{item.get('content', '')}"
        )
        for item in raw
    )


def _format_subtitle_time(seconds: float) -> str:
    """Format seconds as MM:SS.mmm."""
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes:02d}:{secs:06.3f}"


def _format_subtitle_srt_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS,mmm for SRT output."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}".replace(".", ",")


async def _resolve_page_cid(v: video.Video, bvid: str, page: int = 1) -> int | None:
    """Resolve the 1-based page number to a cid, validating bounds."""
    if page < 1:
        raise InvalidBvidError(f"分P页码必须大于等于 1，收到: {page}")
    pages = await _call_api("获取视频分P信息", v.get_pages())
    if not pages:
        logger.warning("No pages found for %s", bvid)
        return None
    if page > len(pages):
        raise InvalidBvidError(f"视频 {bvid} 共 {len(pages)} 个分P，无法访问第 {page}P")
    cid = pages[page - 1].get("cid")
    if not cid:
        logger.warning("No cid found for %s page %d", bvid, page)
        return None
    return int(cid)


def _build_cookie_header(credential: Credential | None) -> str:
    """Build Cookie header string from a Credential."""
    if not credential or not credential.sessdata:
        return ""
    cookies = [f"SESSDATA={credential.sessdata}"]
    if credential.bili_jct:
        cookies.append(f"bili_jct={credential.bili_jct}")
    if credential.buvid3:
        cookies.append(f"buvid3={credential.buvid3}")
    if credential.buvid4:
        cookies.append(f"buvid4={credential.buvid4}")
    if credential.dedeuserid:
        cookies.append(f"DedeUserID={credential.dedeuserid}")
    return "; ".join(cookies)


async def _get_player_info_direct(
    bvid: str,
    cid: int,
    credential: Credential,
) -> dict[str, Any]:
    """Direct fallback to x/player/v2 when SDK x/player/wbi/v2 omits AI subtitles."""
    cookie_header = _build_cookie_header(credential)
    if not cookie_header:
        return {}
    headers = {
        "User-Agent": _USER_AGENT,
        "Referer": f"https://www.bilibili.com/video/{bvid}/",
        "Origin": "https://www.bilibili.com",
        "Accept": "application/json, text/plain, */*",
        "Cookie": cookie_header,
    }
    timeout = aiohttp.ClientTimeout(total=15)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(
            "https://api.bilibili.com/x/player/v2",
            params={"bvid": bvid, "cid": cid},
            headers=headers,
        ) as resp:
            resp.raise_for_status()
            payload = await resp.json(content_type=None)
    if not isinstance(payload, dict) or payload.get("code") != 0:
        return {}
    data = payload.get("data")
    return data if isinstance(data, dict) else {}


def _pick_preferred_subtitle_url(subtitle_list: list[dict[str, Any]]) -> str:
    """Select the best subtitle URL: prefer human Chinese, then AI Chinese, then first available."""
    human_zh = ""
    any_zh = ""
    first_url = ""
    for sub in subtitle_list:
        if not isinstance(sub, dict):
            continue
        url = str(sub.get("subtitle_url") or "")
        if not url:
            continue
        if not first_url:
            first_url = url
        lan = str(sub.get("lan") or "").lower()
        if "zh" in lan:
            if not any_zh:
                any_zh = url
            if not lan.startswith("ai-") and not human_zh:
                human_zh = url
    return human_zh or any_zh or first_url


async def get_video_subtitle(
    bvid: str, credential: Credential | None = None, page: int = 1
) -> tuple[str, list]:
    """Fetch video subtitle content for a given 1-based page.

    Returns (plain_text, raw_subtitle_items).
    An empty tuple element means no subtitle available.
    """
    v = video.Video(bvid=bvid, credential=credential)

    cid = await _resolve_page_cid(v, bvid, page=page)
    if not cid:
        return "", []

    # Get subtitle list from player info
    player_info = await _call_api("获取播放器信息", v.get_player_info(cid=cid))
    subtitle_info = player_info.get("subtitle", {}) if isinstance(player_info, dict) else {}
    subtitle_list = subtitle_info.get("subtitles") if isinstance(subtitle_info, dict) else None

    # Fallback: some logged-in sessions receive empty subtitles from SDK wbi/v2 but succeed via x/player/v2
    if not subtitle_list and credential and credential.sessdata:
        try:
            direct_info = await _get_player_info_direct(bvid, cid, credential)
            direct_sub = direct_info.get("subtitle", {}) if isinstance(direct_info, dict) else {}
            if isinstance(direct_sub, dict) and direct_sub.get("subtitles"):
                subtitle_list = direct_sub["subtitles"]
        except Exception as exc:
            logger.debug("Direct x/player/v2 subtitle fallback failed for %s: %s", bvid, exc)

    if not subtitle_list:
        return "", []

    subtitle_url = _pick_preferred_subtitle_url(subtitle_list)
    if not subtitle_url:
        return "", []

    # Ensure absolute URL
    if subtitle_url.startswith("//"):
        subtitle_url = "https:" + subtitle_url

    # Download subtitle JSON
    try:
        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout, headers=_DOWNLOAD_HEADERS) as session:
            async with session.get(subtitle_url) as resp:
                resp.raise_for_status()
                subtitle_data = await resp.json(content_type=None)
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
        raise NetworkError(f"下载字幕失败: {e}") from e

    if isinstance(subtitle_data, dict) and "body" in subtitle_data:
        raw = subtitle_data["body"]
        texts = [item.get("content", "") for item in raw]
        return "\n".join(texts), raw

    return "", []


# ---------------------------------------------------------------------------
# User
# ---------------------------------------------------------------------------


async def get_user_info(uid: int, credential: Credential | None = None) -> dict[str, Any]:
    """Fetch user profile information."""
    u = user.User(uid=uid, credential=credential)
    return await _call_api("获取用户信息", u.get_user_info())


async def get_user_relation_info(uid: int, credential: Credential | None = None) -> dict[str, Any]:
    """Fetch user relation stats (follower count, following count)."""
    u = user.User(uid=uid, credential=credential)
    return await _call_api("获取用户关系信息", u.get_relation_info())


async def get_user_videos(
    uid: int, count: int = 10, credential: Credential | None = None
) -> list[dict[str, Any]]:
    """Fetch a user's latest videos.

    Returns list of video dicts (bvid, title, play, length, etc.).
    """
    u = user.User(uid=uid, credential=credential)

    results: list[dict[str, Any]] = []
    page = 1
    per_page = min(count, 50)

    while len(results) < count:
        try:
            data = await _call_api("获取用户视频列表", u.get_videos(ps=per_page, pn=page))
        except BiliError as e:
            if page == 1:
                raise
            logger.warning("Failed to get videos page %d: %s", page, e)
            break

        vlist = data.get("list", {}).get("vlist", [])
        if not vlist:
            break

        for v in vlist:
            results.append(v)
            if len(results) >= count:
                break

        page += 1
        if page > 20:
            break

    return results


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


async def search_user(keyword: str, page: int = 1) -> list[dict[str, Any]]:
    """Search for users by keyword.

    Returns list of user result dicts.
    """
    res = await _call_api("搜索用户", search.search_by_type(
        keyword=keyword,
        search_type=search.SearchObjectType.USER,
        page=page,
    ))
    return res.get("result", [])


# ---------------------------------------------------------------------------
# Favorites
# ---------------------------------------------------------------------------


async def get_self_info(credential: Credential) -> dict[str, Any]:
    """Get logged-in user's own info."""
    return await _call_api("获取当前登录用户信息", user.get_self_info(credential))


async def get_favorite_list(credential: Credential) -> list[dict[str, Any]]:
    """List all favorite folders for the logged-in user."""
    me = await get_self_info(credential)
    uid = me.get("mid")
    if uid is None:
        raise BiliError("获取收藏夹列表: 当前用户信息缺少 mid")

    fav_data = await _call_api(
        "获取收藏夹列表",
        favorite_list.get_video_favorite_list(uid=uid, credential=credential),
    )
    return fav_data.get("list", [])


async def get_favorite_videos(
    fav_id: int, credential: Credential, page: int = 1
) -> dict[str, Any]:
    """Get videos in a specific favorite folder.

    Returns the raw response dict with 'medias', 'has_more', etc.
    """
    return await _call_api(
        "获取收藏夹内容",
        favorite_list.get_video_favorite_list_content(
            media_id=fav_id, page=page, credential=credential
        ),
    )


# ---------------------------------------------------------------------------
# Collections (合集 season & 视频列表 series)
# ---------------------------------------------------------------------------


async def _fetch_channel_collection_once(
    collection_id: int,
    *,
    uid: int | None,
    kind: str,
    max_count: int | None,
    credential: Credential | None,
) -> dict[str, Any]:
    """Fetch paginated items from a single Bilibili season or series collection."""
    series_type = (
        channel_series.ChannelSeriesType.SEASON
        if kind == "season"
        else channel_series.ChannelSeriesType.SERIES
    )
    cs = channel_series.ChannelSeries(
        uid=uid if uid is not None else -1,
        type_=series_type,
        id_=collection_id,
        credential=credential,
    )

    resolved_uid = uid
    title = ""
    if resolved_uid is None:
        meta = await _call_api("获取合集信息", cs.get_meta())
        if isinstance(meta, dict):
            title = str(meta.get("title") or meta.get("name") or "")
            mid_raw = meta.get("mid") or (meta.get("upper") or {}).get("mid")
            resolved_uid = _safe_int(mid_raw)

    items: list[dict[str, Any]] = []
    seen_bvids: set[str] = set()
    page_num = 1
    page_size = 100
    total = 0

    while True:
        ps = page_size
        if max_count is not None:
            remaining = max_count - len(items)
            if remaining <= 0:
                break
            ps = min(page_size, remaining)

        data = await _call_api(
            "获取合集视频列表",
            cs.get_videos(pn=page_num, ps=ps),
        )
        if not isinstance(data, dict):
            break

        meta_block = data.get("meta")
        if isinstance(meta_block, dict):
            if not title:
                title = str(meta_block.get("title") or meta_block.get("name") or "")
            if resolved_uid is None:
                resolved_uid = _safe_int(meta_block.get("mid"))

        page_info = data.get("page")
        if isinstance(page_info, dict):
            total = _safe_int(page_info.get("total")) or total

        archives = data.get("archives") or []
        if not archives:
            break

        added_this_page = 0
        for arc in archives:
            if not isinstance(arc, dict):
                continue
            bvid = str(arc.get("bvid") or "")
            if not bvid or bvid in seen_bvids:
                continue
            seen_bvids.add(bvid)
            items.append(
                {
                    "bvid": bvid,
                    "aid": _safe_int(arc.get("aid")) or 0,
                    "title": str(arc.get("title") or ""),
                    "duration": _safe_int(arc.get("duration")) or 0,
                }
            )
            added_this_page += 1
            if max_count is not None and len(items) >= max_count:
                break

        if max_count is not None and len(items) >= max_count:
            break
        if total and len(items) >= total:
            break
        if added_this_page == 0 or len(archives) < ps:
            break
        page_num += 1
        if page_num > 50:
            break

    return {
        "id": collection_id,
        "kind": kind,
        "title": title or f"collection_{collection_id}",
        "uid": resolved_uid,
        "total": total or len(items),
        "items": items,
    }


async def get_collection_videos(
    collection_id: int,
    *,
    uid: int | None = None,
    kind: str = "season",
    max_count: int | None = None,
    credential: Credential | None = None,
) -> dict[str, Any]:
    """Fetch videos belonging to a Bilibili collection (合集 season or 视频列表 series).

    When `kind == "auto"`, tries `season` first and falls back to `series`.
    """
    normalized_kind = kind.strip().lower()
    if normalized_kind not in {"season", "series", "auto"}:
        raise InvalidBvidError(f"不支持的合集类型: {kind}（可选: season / series / auto）")

    if normalized_kind != "auto":
        return await _fetch_channel_collection_once(
            collection_id,
            uid=uid,
            kind=normalized_kind,
            max_count=max_count,
            credential=credential,
        )

    last_exc: Exception | None = None
    for candidate in ("season", "series"):
        try:
            result = await _fetch_channel_collection_once(
                collection_id,
                uid=uid,
                kind=candidate,
                max_count=max_count,
                credential=credential,
            )
            if result["items"]:
                return result
        except BiliError as exc:
            last_exc = exc
            logger.debug("Collection lookup as %s failed for id=%s: %s", candidate, collection_id, exc)

    if last_exc is not None:
        raise last_exc
    return {
        "id": collection_id,
        "kind": "season",
        "title": f"collection_{collection_id}",
        "uid": uid,
        "total": 0,
        "items": [],
    }


async def get_video_collection(
    bvid: str,
    *,
    max_count: int | None = None,
    credential: Credential | None = None,
) -> dict[str, Any]:
    """Resolve the ugc_season合集 that a video belongs to and return all its episodes."""
    info = await get_video_info(bvid, credential=credential)
    ugc_season = info.get("ugc_season")
    if not isinstance(ugc_season, dict):
        raise NotFoundError(f"视频 {bvid} 不属于任何合集")

    season_id = _safe_int(ugc_season.get("id")) or 0
    title = str(ugc_season.get("title") or f"season_{season_id or bvid}")
    uid = _safe_int(ugc_season.get("mid"))

    items: list[dict[str, Any]] = []
    seen_bvids: set[str] = set()
    sections = ugc_season.get("sections")
    if isinstance(sections, list):
        for section in sections:
            if not isinstance(section, dict):
                continue
            episodes = section.get("episodes")
            if not isinstance(episodes, list):
                continue
            for ep in episodes:
                if not isinstance(ep, dict):
                    continue
                ep_bvid = str(ep.get("bvid") or "")
                if not ep_bvid or ep_bvid in seen_bvids:
                    continue
                seen_bvids.add(ep_bvid)
                arc_raw = ep.get("arc")
                arc: dict[str, Any] = arc_raw if isinstance(arc_raw, dict) else {}
                items.append(
                    {
                        "bvid": ep_bvid,
                        "aid": _safe_int(ep.get("aid") or arc.get("aid")) or 0,
                        "title": str(ep.get("title") or arc.get("title") or ""),
                        "duration": _safe_int(arc.get("duration")) or 0,
                    }
                )
                if max_count is not None and len(items) >= max_count:
                    break
            if max_count is not None and len(items) >= max_count:
                break

    if not items and season_id:
        return await get_collection_videos(
            season_id,
            uid=uid,
            kind="season",
            max_count=max_count,
            credential=credential,
        )

    total = _safe_int(ugc_season.get("ep_count")) or len(items)
    return {
        "id": season_id,
        "kind": "season",
        "title": title,
        "uid": uid,
        "total": total,
        "items": items,
    }


# ---------------------------------------------------------------------------
# Hot & Rank
# ---------------------------------------------------------------------------


async def get_hot_videos(pn: int = 1, ps: int = 20) -> dict[str, Any]:
    """Fetch popular/hot videos."""
    return await _call_api("获取热门视频", hot.get_hot_videos(pn=pn, ps=ps))


async def get_rank_videos(day: int = 3) -> dict[str, Any]:
    """Fetch ranking videos (default: 3-day rank)."""
    day_type = rank.RankDayType.THREE_DAY if day == 3 else rank.RankDayType.WEEK
    return await _call_api("获取排行榜", rank.get_rank(day=day_type))


# ---------------------------------------------------------------------------
# Video extras
# ---------------------------------------------------------------------------


async def _get_video_comments_direct(
    aid: int,
    bvid: str,
    page: int,
    credential: Credential | None = None,
) -> dict[str, Any]:
    """Fallback direct API call for video comments when SDK returns empty."""
    api_url = "https://api.bilibili.com/x/v2/reply"
    params = {
        "oid": aid,
        "type": 1,
        "pn": page,
        "ps": 20,
        "sort": 2,  # hot/popular
    }
    headers = {
        "User-Agent": _USER_AGENT,
        "Origin": "https://www.bilibili.com",
        "Referer": f"https://www.bilibili.com/video/{bvid}/",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "sec-ch-ua": '"Chromium";v="133", "Not(A:Brand";v="99", "Google Chrome";v="133"',
        "sec-ch-ua-mobile": "?0",
        "sec-ch-ua-platform": '"macOS"',
    }
    if credential and credential.sessdata:
        cookies = [f"SESSDATA={credential.sessdata}"]
        if credential.bili_jct:
            cookies.append(f"bili_jct={credential.bili_jct}")
        headers["Cookie"] = "; ".join(cookies)

    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(api_url, params=params, headers=headers) as resp:
            resp.raise_for_status()
            payload = await resp.json()
    if payload.get("code") != 0:
        raise BiliError(
            f"获取视频评论: [{payload.get('code')}] {payload.get('message', 'Unknown error')}"
        )
    data = payload.get("data")
    return data if isinstance(data, dict) else {}


async def get_video_comments(
    bvid: str, page: int = 1, credential: Credential | None = None
) -> dict[str, Any]:
    """Fetch video comments with SDK-first + direct-API fallback strategy."""
    v = video.Video(bvid=bvid, credential=credential)
    info = await _call_api("获取视频信息", v.get_info())
    aid = info.get("aid")
    if aid is None:
        raise BiliError("获取视频评论: 视频信息缺少 aid")

    sdk_result: dict[str, Any] | None = None
    try:
        sdk_result = await _call_api(
            "获取视频评论",
            comment.get_comments(
                oid=aid,
                type_=comment.CommentResourceType.VIDEO,
                page_index=page,
                order=comment.OrderType.LIKE,
                credential=credential,
            ),
        )
    except BiliError as exc:
        logger.warning("SDK comment fetch failed, fallback to direct API: %s", exc)

    if isinstance(sdk_result, dict) and sdk_result.get("replies"):
        return sdk_result

    try:
        direct_result = await _call_api(
            "获取视频评论",
            _get_video_comments_direct(aid=aid, bvid=bvid, page=page, credential=credential),
        )
        if isinstance(direct_result, dict):
            return direct_result
    except BiliError as exc:
        if isinstance(sdk_result, dict) and sdk_result.get("replies"):
            logger.warning("Direct comment fallback failed, return non-empty SDK result: %s", exc)
            return sdk_result
        logger.warning("Direct comment fallback failed after SDK empty/error: %s", exc)
        raise

    if isinstance(sdk_result, dict):
        return sdk_result
    return {}


async def get_video_ai_conclusion(
    bvid: str, credential: Credential | None = None, page: int = 1
) -> dict[str, Any]:
    """Fetch AI-generated video summary for a given 1-based page."""
    v = video.Video(bvid=bvid, credential=credential)
    cid = await _resolve_page_cid(v, bvid, page=page)
    if not cid:
        return {}
    return await _call_api("获取 AI 总结", v.get_ai_conclusion(cid=cid))


async def get_related_videos(
    bvid: str, credential: Credential | None = None
) -> list[dict[str, Any]]:
    """Fetch related/recommended videos."""
    v = video.Video(bvid=bvid, credential=credential)
    data = await _call_api("获取相关推荐", v.get_related())
    if isinstance(data, list):
        return data
    return []


# ---------------------------------------------------------------------------
# Search (video)
# ---------------------------------------------------------------------------


async def search_video(keyword: str, page: int = 1) -> list[dict[str, Any]]:
    """Search for videos by keyword."""
    res = await _call_api("搜索视频", search.search_by_type(
        keyword=keyword,
        search_type=search.SearchObjectType.VIDEO,
        page=page,
    ))
    return res.get("result", [])


# ---------------------------------------------------------------------------
# Following & Toview
# ---------------------------------------------------------------------------


async def get_followings(
    uid: int, pn: int = 1, ps: int = 20, credential: Credential | None = None
) -> dict[str, Any]:
    """Fetch user's following list."""
    u = user.User(uid=uid, credential=credential)
    return await _call_api("获取关注列表", u.get_followings(pn=pn, ps=ps))


async def modify_user_relation(
    uid: int,
    relation: user.RelationType,
    credential: Credential,
) -> dict[str, Any]:
    """Modify relation to a user (subscribe/unsubscribe/block...)."""
    u = user.User(uid=uid, credential=credential)
    return await _call_api("修改用户关系", u.modify_relation(relation=relation))


async def unfollow_user(uid: int, credential: Credential) -> dict[str, Any]:
    """Unfollow a user by UID."""
    return await modify_user_relation(
        uid=uid,
        relation=user.RelationType.UNSUBSCRIBE,
        credential=credential,
    )


async def get_watch_history(
    page: int = 1, count: int = 30, credential: Credential | None = None
) -> dict[str, Any]:
    """Fetch watch history (观看历史)."""
    if credential is None:
        raise AuthenticationError("credential is required for watch history")
    per_page = max(1, min(count, 100))
    return await _call_api(
        "获取观看历史",
        user.get_self_history(page_num=page, per_page_item=per_page, credential=credential),
    )


async def get_toview(credential: Credential) -> dict[str, Any]:
    """Fetch watch-later (稍后再看) list."""
    data = await _call_api("获取稍后再看列表", homepage.get_favorite_list_and_toview(credential))
    if not isinstance(data, list):
        logger.warning("Unexpected toview payload type: %s", type(data).__name__)
        return {"list": [], "count": 0}
    # data is a list; the item with name="稍后再看" contains toview videos
    for item in data:
        if item.get("name") == "稍后再看" or item.get("id") == 2:
            resp = item.get("mediaListResponse", {})
            return {
                "list": resp.get("list", []),
                "count": resp.get("count", 0),
            }
    return {"list": [], "count": 0}


# ---------------------------------------------------------------------------
# Dynamic Feed
# ---------------------------------------------------------------------------


async def get_dynamic_feed(
    offset: str | int | None = "", credential: Credential | None = None
) -> dict[str, Any]:
    """Fetch dynamic feed (动态时间线)."""
    if credential is None:
        raise AuthenticationError("credential is required for dynamic feed")
    if offset in ("", None):
        parsed_offset = None
    elif isinstance(offset, int):
        parsed_offset = offset
    elif isinstance(offset, str):
        try:
            parsed_offset = int(offset)
        except ValueError as e:
            raise BiliError(f"获取动态时间线: offset 非法: {offset}") from e
    else:
        raise BiliError(f"获取动态时间线: offset 类型不支持: {type(offset).__name__}")

    return await _call_api(
        "获取动态时间线",
        dynamic.get_dynamic_page_info(
            credential=credential,
            pn=1,
            offset=parsed_offset,
        ),
    )


async def post_text_dynamic(text: str, credential: Credential) -> dict[str, Any]:
    """Publish a plain-text dynamic."""
    content = text.strip()
    if not content:
        raise BiliError("发布动态: 文本不能为空")
    info = dynamic.BuildDynamic.empty().add_text(content)
    return await _call_api(
        "发布动态",
        dynamic.send_dynamic(info=info, credential=credential),
    )


async def get_user_dynamics(
    uid: int,
    offset: int = 0,
    need_top: bool = False,
    credential: Credential | None = None,
) -> dict[str, Any]:
    """Fetch a user's own dynamics timeline."""
    u = user.User(uid=uid, credential=credential)
    return await _call_api(
        "获取用户动态",
        u.get_dynamics(offset=offset, need_top=need_top),
    )


async def delete_dynamic(dynamic_id: int, credential: Credential) -> dict[str, Any]:
    """Delete a dynamic by dynamic id."""
    d = dynamic.Dynamic(dynamic_id=dynamic_id, credential=credential)
    return await _call_api("删除动态", d.delete())


# ---------------------------------------------------------------------------
# Interactions (like, coin, triple)
# ---------------------------------------------------------------------------


async def like_video(bvid: str, credential: Credential, undo: bool = False) -> dict[str, Any]:
    """Like or unlike a video."""
    v = video.Video(bvid=bvid, credential=credential)
    return await _call_api("点赞视频", v.like(status=not undo))


async def coin_video(bvid: str, credential: Credential, num: int = 1) -> dict[str, Any]:
    """Give coins to a video (1 or 2)."""
    v = video.Video(bvid=bvid, credential=credential)
    return await _call_api("投币", v.pay_coin(num=num))


async def triple_video(bvid: str, credential: Credential) -> dict[str, Any]:
    """Triple (like + coin + favorite) a video."""
    v = video.Video(bvid=bvid, credential=credential)
    return await _call_api("一键三连", v.triple())


# ---------------------------------------------------------------------------
# Audio extraction & media stream downloading
# ---------------------------------------------------------------------------

_DOWNLOAD_HEADERS = {
    "User-Agent": _USER_AGENT,
    "Referer": "https://www.bilibili.com/",
    "Origin": "https://www.bilibili.com",
    "Accept": "*/*",
}

AUDIO_QUALITY_MAP: dict[str, int | None] = {
    "64k": 30216,
    "132k": 30232,
    "192k": 30280,
    "best": None,
}

_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


@dataclass(frozen=True)
class AudioStreamInfo:
    """Selected audio stream metadata and candidate CDN mirror URLs."""

    urls: list[str]
    stream_type: str  # "dash_audio" | "flv_mp4"
    quality_id: int | None = None
    timelength_ms: int | None = None
    is_preview: bool = False


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _unwrap_download_data(download_data: dict[str, Any]) -> dict[str, Any]:
    """Unwrap nested `video_info` payload when returned by some Bilibili playurl APIs."""
    video_info = download_data.get("video_info")
    if isinstance(video_info, dict):
        return video_info
    return download_data


def _extract_record_urls(record: dict[str, Any]) -> list[str]:
    """Extract deduplicated primary + backup CDN URLs from a stream record."""
    urls: list[str] = []
    for key in ("baseUrl", "base_url", "url"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            urls.append(val.strip())
    for key in ("backupUrl", "backup_url"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            urls.append(val.strip())
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    urls.append(item.strip())

    deduped = list(dict.fromkeys(urls))
    # Deprioritize mcdn (PCDN) nodes when standard CDN mirrors exist, since mcdn
    # frequently rejects or throttles CLI requests.
    non_mcdn = [u for u in deduped if "mcdn." not in (urlparse(u).hostname or "").lower()]
    mcdn = [u for u in deduped if "mcdn." in (urlparse(u).hostname or "").lower()]
    return non_mcdn + mcdn if non_mcdn else deduped


def _select_audio_stream_from_download_data(
    download_data: dict[str, Any],
    *,
    max_quality: int | None = 30216,
) -> AudioStreamInfo | None:
    """Parse raw Bilibili playurl payload to select an audio stream and its CDN mirrors.

    Bypasses bilibili-api-python's VideoDownloadURLDataDetecter.detect_best_streams(),
    which crashes with AttributeError when video streams contain unknown codecs (#23).
    """
    if not isinstance(download_data, dict):
        return None
    data = _unwrap_download_data(download_data)
    timelength_ms = _safe_int(data.get("timelength"))
    is_preview = bool(data.get("is_preview"))

    dash = data.get("dash")
    if isinstance(dash, dict):
        # Standard AAC DASH audio tracks
        raw_audio = dash.get("audio")
        standard_tracks: list[tuple[int, int, list[str]]] = []
        if isinstance(raw_audio, list):
            for rec in raw_audio:
                if not isinstance(rec, dict):
                    continue
                urls = _extract_record_urls(rec)
                if not urls:
                    continue
                qid = _safe_int(rec.get("id")) or 0
                bw = _safe_int(rec.get("bandwidth")) or 0
                standard_tracks.append((qid, bw, urls))

        if standard_tracks:
            if max_quality is not None:
                eligible = [t for t in standard_tracks if t[0] == 0 or t[0] <= max_quality]
                if eligible:
                    chosen = max(eligible, key=lambda t: (t[0], t[1]))
                else:
                    # All available tracks exceed max_quality; pick the lightest track gracefully
                    chosen = min(standard_tracks, key=lambda t: (t[0], t[1]))
            else:
                chosen = max(standard_tracks, key=lambda t: (t[0], t[1]))
            return AudioStreamInfo(
                urls=chosen[2],
                stream_type="dash_audio",
                quality_id=chosen[0] or None,
                timelength_ms=timelength_ms,
                is_preview=is_preview,
            )

        # Last-resort fallback: flac / dolby audio blocks if standard audio list is absent
        for extra_key in ("flac", "dolby"):
            block = dash.get(extra_key)
            if not isinstance(block, dict):
                continue
            extra_audio = block.get("audio")
            candidates = [extra_audio] if isinstance(extra_audio, dict) else (
                extra_audio if isinstance(extra_audio, list) else []
            )
            for rec in candidates:
                if not isinstance(rec, dict):
                    continue
                urls = _extract_record_urls(rec)
                if urls:
                    return AudioStreamInfo(
                        urls=urls,
                        stream_type="dash_audio",
                        quality_id=_safe_int(rec.get("id")),
                        timelength_ms=timelength_ms,
                        is_preview=is_preview,
                    )

    # FLV / MP4 fallback stream (durl)
    durl = data.get("durl")
    if isinstance(durl, list):
        for rec in durl:
            if not isinstance(rec, dict):
                continue
            urls = _extract_record_urls(rec)
            if urls:
                return AudioStreamInfo(
                    urls=urls,
                    stream_type="flv_mp4",
                    quality_id=None,
                    timelength_ms=timelength_ms,
                    is_preview=is_preview,
                )

    return None


async def get_audio_stream_info(
    bvid: str,
    credential: Credential | None = None,
    *,
    page: int = 1,
    max_quality: int | None = 30216,
) -> AudioStreamInfo:
    """Get selected audio stream metadata and candidate CDN URLs for a 1-based page."""
    if page < 1:
        raise InvalidBvidError(f"分P页码必须大于等于 1，收到: {page}")

    v = video.Video(bvid=bvid, credential=credential)
    if page > 1:
        cid = await _resolve_page_cid(v, bvid, page=page)
        if not cid:
            raise BiliError(f"无法获取第 {page}P 的视频信息")
        download_data = await _call_api("获取下载地址", v.get_download_url(cid=cid))
    else:
        download_data = await _call_api("获取下载地址", v.get_download_url(page_index=0))

    stream_info = _select_audio_stream_from_download_data(download_data, max_quality=max_quality)
    if stream_info is not None:
        return stream_info

    raise BiliError("无法获取音频流（可能是会员专属视频）")


async def get_audio_urls(
    bvid: str,
    credential: Credential | None = None,
    *,
    page: int = 1,
    max_quality: int | None = 30216,
) -> list[str]:
    """Get candidate audio stream URLs (primary + CDN mirrors) for a video."""
    info = await get_audio_stream_info(bvid, credential=credential, page=page, max_quality=max_quality)
    return info.urls


async def get_audio_url(
    bvid: str,
    credential: Credential | None = None,
    *,
    page: int = 1,
    max_quality: int | None = 30216,
) -> str:
    """Get the best audio stream URL for a video (DASH preferred)."""
    urls = await get_audio_urls(bvid, credential=credential, page=page, max_quality=max_quality)
    return urls[0]


def _get_header_ci(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for key, val in headers.items():
        if key.lower() == target:
            return val
    return None


def _parse_response_range_info(
    status: int,
    headers: Mapping[str, str],
    requested_start: int,
) -> tuple[int | None, int]:
    """Return (expected_total_bytes, effective_start_offset) for a 200/206 response."""
    content_length_raw = _get_header_ci(headers, "Content-Length")
    content_length = _safe_int(content_length_raw)

    if status == 206:
        content_range = _get_header_ci(headers, "Content-Range")
        if content_range:
            match = _CONTENT_RANGE_RE.match(content_range.strip())
            if match:
                start = int(match.group(1))
                total_token = match.group(3)
                expected_total = int(total_token) if total_token.isdigit() else None
                if expected_total is None and start == 0 and content_length is not None:
                    expected_total = content_length
                return expected_total, start
        expected_total = (requested_start + content_length) if content_length is not None else None
        return expected_total, requested_start

    # HTTP 200 always starts from byte 0
    return content_length, 0


async def download_media_stream(
    media_url: str | list[str],
    output_path: str,
    *,
    label: str = "媒体",
    progress_callback: Callable[[int, int | None], None] | None = None,
) -> int:
    """Download a Bilibili media stream with Range header, CDN mirror fallback, resume & integrity check.

    Calls optional `progress_callback(downloaded_bytes, expected_total_bytes)` as chunks arrive.
    Returns total bytes written to `output_path`.
    """
    urls = [media_url] if isinstance(media_url, str) else list(dict.fromkeys(u for u in media_url if u))
    if not urls:
        raise NetworkError(f"{label}下载失败: 无可用下载地址")

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=60)
    max_rounds = 3
    max_resume_steps = 8

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    part_path = f"{output_path}.part"
    downloaded = 0
    expected_total: int | None = None
    last_error = "重试次数用尽"

    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for round_idx in range(max_rounds):
                for url in urls:
                    resume_steps = 0
                    while resume_steps < max_resume_steps:
                        resume_steps += 1
                        headers = {**_DOWNLOAD_HEADERS, "Range": f"bytes={downloaded}-"}
                        try:
                            async with session.get(url, headers=headers) as resp:
                                if resp.status == 416:
                                    if expected_total is not None and downloaded >= expected_total and os.path.exists(part_path):
                                        os.replace(part_path, output_path)
                                        if progress_callback is not None:
                                            progress_callback(downloaded, expected_total)
                                        return downloaded
                                    # Reset offset and retry from byte 0
                                    downloaded = 0
                                    expected_total = None
                                    last_error = "HTTP 416"
                                    break

                                if resp.status not in (200, 206):
                                    last_error = f"HTTP {resp.status}"
                                    logger.warning("Download HTTP %d from %s, trying fallback/retry...", resp.status, url)
                                    break

                                resp_headers = getattr(resp, "headers", None) or {}
                                resp_total, effective_start = _parse_response_range_info(
                                    resp.status, resp_headers, downloaded
                                )
                                if resp_total is not None:
                                    expected_total = resp_total

                                if effective_start == 0:
                                    downloaded = 0
                                    file_mode = "wb"
                                elif effective_start == downloaded and os.path.exists(part_path):
                                    file_mode = "ab"
                                else:
                                    # Unexpected range offset from mirror; restart cleanly on next attempt
                                    downloaded = 0
                                    expected_total = None
                                    last_error = f"不匹配的 Content-Range 起始偏移: {effective_start}"
                                    break

                                if progress_callback is not None:
                                    progress_callback(downloaded, expected_total)

                                bytes_this_resp = 0
                                with open(part_path, file_mode) as f:
                                    async for chunk in resp.content.iter_chunked(256 * 1024):
                                        if not chunk:
                                            continue
                                        f.write(chunk)
                                        chunk_len = len(chunk)
                                        downloaded += chunk_len
                                        bytes_this_resp += chunk_len
                                        if progress_callback is not None:
                                            progress_callback(downloaded, expected_total)

                                if downloaded == 0:
                                    last_error = "服务端返回空内容"
                                    break

                                if expected_total is not None and downloaded < expected_total:
                                    last_error = f"下载不完整 ({downloaded}/{expected_total} 字节)"
                                    logger.warning(
                                        "Truncated %s download (%d/%d bytes), resuming...",
                                        label,
                                        downloaded,
                                        expected_total,
                                    )
                                    if bytes_this_resp == 0:
                                        break
                                    continue

                                os.replace(part_path, output_path)
                                return downloaded
                        except (aiohttp.ClientError, asyncio.TimeoutError, TimeoutError, OSError) as exc:
                            last_error = str(exc) or type(exc).__name__
                            logger.warning("Download error from %s: %s, trying fallback/retry...", url, last_error)
                            break

                if round_idx < max_rounds - 1:
                    await asyncio.sleep(2)
    except Exception:
        if os.path.exists(part_path):
            try:
                os.unlink(part_path)
            except OSError:
                pass
        raise

    if os.path.exists(part_path):
        try:
            os.unlink(part_path)
        except OSError:
            pass
    raise NetworkError(f"{label}下载失败: {last_error}")


async def download_audio(
    audio_url: str | list[str],
    output_path: str,
    *,
    progress_callback: Callable[[int, int | None], None] | None = None,
) -> int:
    """Download audio stream to a file. Returns bytes written."""
    return await download_media_stream(
        audio_url,
        output_path,
        label="音频",
        progress_callback=progress_callback,
    )


def remux_to_m4a(input_path: str, output_path: str) -> bool:
    """Losslessly remux an audio stream (e.g., fragmented DASH .m4s or FLV) into a standard .m4a container.

    Fixes duration misreporting in media players for raw fragmented DASH .m4s files and
    strips video tracks if the source fell back to an FLV/MP4 stream.
    Returns True if remux succeeded, False if PyAV is unavailable or codec cannot be stream-copied.
    """
    try:
        import av as pyav
    except ImportError:
        return False

    tmp_out = f"{output_path}.remux.m4a"
    input_container = None
    output_container = None
    try:
        input_container = pyav.open(input_path)
        if not input_container.streams.audio:
            return False
        in_stream = input_container.streams.audio[0]

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        output_container = pyav.open(tmp_out, "w", format="ipod", options={"movflags": "+faststart"})
        out_stream = output_container.add_stream_from_template(in_stream)

        first_dts: int | None = None
        packet_count = 0
        for pkt in input_container.demux(in_stream):
            if pkt.dts is None:
                continue
            if first_dts is None:
                first_dts = pkt.dts
            pkt.dts -= first_dts
            if pkt.pts is not None:
                pkt.pts -= first_dts
            pkt.stream = out_stream
            output_container.mux(pkt)
            packet_count += 1

        if packet_count == 0:
            return False

        output_container.close()
        output_container = None
        os.replace(tmp_out, output_path)
        return True
    except Exception as exc:
        logger.debug("Lossless remux to M4A skipped (%s): %s", input_path, exc)
        return False
    finally:
        if output_container is not None:
            try:
                output_container.close()
            except Exception:
                pass
        if input_container is not None:
            try:
                input_container.close()
            except Exception:
                pass
        if os.path.exists(tmp_out):
            try:
                os.unlink(tmp_out)
            except OSError:
                pass


def split_audio(input_path: str, output_dir: str, segment_seconds: int = 25) -> list[str]:
    """Split audio into WAV segments using PyAV.

    Returns list of segment file paths.
    Each segment is 16kHz mono PCM s16le WAV — ready for ASR APIs.
    """
    try:
        import av as pyav
    except ImportError:
        raise BiliError(
            "音频切分需要 PyAV 库。请安装: pip install av\n"
            "或: uv add av"
        ) from None

    if segment_seconds <= 0:
        raise BiliError("segment_seconds 必须大于 0")

    os.makedirs(output_dir, exist_ok=True)

    def _write_segment(frames: list, seg_idx: int) -> str:
        seg_path = os.path.join(output_dir, f"seg_{seg_idx:03d}.wav")
        out = None
        try:
            out = pyav.open(seg_path, "w", format="wav")
            out_stream = out.add_stream("pcm_s16le", rate=16000, layout="mono")
            resampler = pyav.AudioResampler(format="s16", layout="mono", rate=16000)
            for fr in frames:
                fr.pts = None
                for resampled in resampler.resample(fr):
                    for pkt in out_stream.encode(resampled):
                        out.mux(pkt)
            for pkt in out_stream.encode():
                out.mux(pkt)
        finally:
            if out is not None:
                out.close()
        return seg_path

    input_container = None
    try:
        input_container = pyav.open(input_path)
        if not input_container.streams.audio:
            raise BiliError("音频解码失败: 无音频流")

        chunk_paths = []
        current_samples = 0
        segment_frames: list = []
        seg_idx = 0
        samples_per_segment = None
        decoded_any = False

        for frame in input_container.decode(audio=0):
            decoded_any = True
            if samples_per_segment is None:
                frame_rate = frame.sample_rate or 16000
                samples_per_segment = segment_seconds * frame_rate

            segment_frames.append(frame)
            current_samples += frame.samples or 0

            if samples_per_segment and current_samples >= samples_per_segment:
                chunk_paths.append(_write_segment(segment_frames, seg_idx))
                seg_idx += 1
                current_samples = 0
                segment_frames = []

        if not decoded_any:
            raise BiliError("音频解码失败: 无帧数据")

        if segment_frames:
            chunk_paths.append(_write_segment(segment_frames, seg_idx))

        return chunk_paths
    finally:
        if input_container is not None:
            input_container.close()
