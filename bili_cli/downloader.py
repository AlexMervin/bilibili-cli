"""Video download engine: stream catalog, quality/codec selection, muxing, subtitles & batch targets."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from bilibili_api import video
from bilibili_api.utils.network import Credential

from . import client
from .exceptions import BiliError, InvalidBvidError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Quality & codec tables
# ---------------------------------------------------------------------------

VIDEO_QUALITY_ALIASES: dict[str, int | None] = {
    "best": None,
    "8k": 127,
    "dolby": 126,
    "hdr": 125,
    "4k": 120,
    "1080p60": 116,
    "1080p+": 112,
    "1080p_plus": 112,
    "ai": 100,
    "1080p": 80,
    "720p60": 74,
    "720p": 64,
    "480p": 32,
    "360p": 16,
}

VIDEO_QUALITY_LABELS: dict[int, str] = {
    127: "8K",
    126: "杜比视界",
    125: "HDR",
    120: "4K",
    116: "1080P60",
    112: "1080P+",
    100: "智能修复",
    80: "1080P",
    74: "720P60",
    64: "720P",
    32: "480P",
    16: "360P",
}

AUDIO_QUALITY_LABELS: dict[int, str] = {
    30216: "64K",
    30232: "132K",
    30280: "192K",
    30250: "杜比全景声",
    30255: "杜比全景声",
    30251: "Hi-Res FLAC",
}

AUDIO_QUALITY_CHOICES = ("best", "192k", "132k", "64k", "hires", "dolby")
CODEC_CHOICES = ("auto", "avc", "hevc", "av1")
FORMAT_CHOICES = ("mp4", "mkv")
SUBTITLE_FORMAT_CHOICES = ("srt", "txt", "timeline", "json")

# Auto codec preference: maximize cross-platform player compatibility by default
_AUTO_CODEC_PRIORITY: dict[str, int] = {
    "avc": 3,
    "hevc": 2,
    "av1": 1,
}

_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VideoStreamOption:
    """Single DASH video stream candidate."""

    quality_id: int
    quality_label: str
    codec: str  # "avc" | "hevc" | "av1" | raw string
    raw_codecs: str
    width: int
    height: int
    frame_rate: str
    bandwidth: int
    urls: list[str]


@dataclass(frozen=True)
class AudioStreamOption:
    """Single DASH audio stream candidate."""

    quality_id: int
    quality_label: str
    codecs: str
    bandwidth: int
    urls: list[str]
    is_dolby: bool = False
    is_hires: bool = False


@dataclass(frozen=True)
class MediaFormatCatalog:
    """All available video/audio streams for a specific video part (cid)."""

    stream_mode: str  # "dash" | "durl"
    video_streams: list[VideoStreamOption] = field(default_factory=list)
    audio_streams: list[AudioStreamOption] = field(default_factory=list)
    durl_urls: list[str] = field(default_factory=list)
    durl_quality_id: int | None = None
    accept_qualities: list[int] = field(default_factory=list)
    accept_descriptions: list[str] = field(default_factory=list)
    timelength_ms: int | None = None
    is_preview: bool = False


@dataclass(frozen=True)
class SelectedStreams:
    """Chosen video & audio streams plus any selection warnings."""

    stream_mode: str  # "dash" | "durl"
    video: VideoStreamOption | None
    audio: AudioStreamOption | None
    durl_urls: list[str] = field(default_factory=list)
    durl_quality_id: int | None = None
    timelength_ms: int | None = None
    is_preview: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CollectionRef:
    """Parsed Bilibili collection (合集 season) or video series (视频列表) reference."""

    kind: str  # "season" | "series" | "auto"
    collection_id: int
    uid: int | None = None


@dataclass(frozen=True)
class DownloadTarget:
    """A single resolved download target (BV ID + optional page, subdir, and index prefix)."""

    bvid: str
    page_from_url: int | None = None
    source_label: str = ""
    subdir: str = ""
    index_prefix: str = ""


@dataclass
class PartDownloadResult:
    """Outcome of downloading one video part."""

    bvid: str
    page: int
    total_pages: int
    title: str
    part_title: str
    status: str  # "downloaded" | "skipped" | "failed"
    output_path: str = ""
    subtitle_path: str = ""
    quality: str = ""
    codec: str = ""
    audio_quality: str = ""
    size_bytes: int = 0
    muxer: str = ""
    warnings: list[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "bvid": self.bvid,
            "page": self.page,
            "total_pages": self.total_pages,
            "title": self.title,
            "part_title": self.part_title,
            "status": self.status,
            "output_path": self.output_path,
            "subtitle_path": self.subtitle_path,
            "quality": self.quality,
            "codec": self.codec,
            "audio_quality": self.audio_quality,
            "size_bytes": self.size_bytes,
            "muxer": self.muxer,
            "warnings": list(self.warnings),
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Helpers: filename, quality, page range, batch file parsing
# ---------------------------------------------------------------------------


def sanitize_filename(name: str, fallback: str = "video", max_len: int = 120) -> str:
    """Sanitize a string for safe cross-platform (Windows/POSIX) filenames."""
    cleaned = re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(". ")
    cleaned = cleaned[:max_len].strip(". ")
    if not cleaned:
        return fallback
    if cleaned.upper() in _WINDOWS_RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned


def normalize_codec_name(raw_codecs: str, codecid: int | None = None) -> str:
    """Map Bilibili codec strings / codecid to a stable short name."""
    lower = (raw_codecs or "").lower()
    if lower.startswith(("avc", "h264")) or codecid == 7:
        return "avc"
    if lower.startswith(("hev", "hvc", "h265")) or codecid == 12:
        return "hevc"
    if lower.startswith("av01") or lower == "av1" or codecid == 13:
        return "av1"
    return lower or "unknown"


def parse_video_quality(value: str) -> int | None:
    """Parse a user-provided quality string (e.g. 'best', '1080p', '4k', '80') into qn or None (best)."""
    normalized = value.strip().lower()
    if normalized in VIDEO_QUALITY_ALIASES:
        return VIDEO_QUALITY_ALIASES[normalized]
    if normalized.isdigit():
        qn = int(normalized)
        if qn > 0:
            return qn
    valid = ", ".join(k for k in VIDEO_QUALITY_ALIASES if k != "1080p_plus")
    raise InvalidBvidError(f"不支持的画质选项: {value}（可选: {valid} 或数字 qn）")


def parse_page_spec(spec: str | None, total_pages: int, *, default_page: int = 1) -> list[int]:
    """Parse a multi-part page specification into sorted, deduplicated 1-based page indices.

    Supported formats:
      - None / ""  -> [default_page]
      - "all"      -> [1, 2, ..., total_pages]
      - "2"        -> [2]
      - "1-5"      -> [1, 2, 3, 4, 5]
      - "1,3,5-7"  -> [1, 3, 5, 6, 7]
      - "3-"       -> [3, ..., total_pages]
      - "-3"       -> [1, 2, 3]
    """
    if total_pages < 1:
        raise InvalidBvidError("视频没有可用分P")

    if spec is None or not spec.strip():
        if default_page < 1 or default_page > total_pages:
            raise InvalidBvidError(f"视频共 {total_pages} 个分P，无法访问第 {default_page}P")
        return [default_page]

    text = spec.strip().lower()
    if text == "all":
        return list(range(1, total_pages + 1))

    selected: list[int] = []
    seen: set[int] = set()

    for token in text.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            pieces = part.split("-")
            if len(pieces) != 2:
                raise InvalidBvidError(f"分P范围格式无效: {part}")
            start_str, end_str = pieces[0].strip(), pieces[1].strip()
            if not start_str and not end_str:
                raise InvalidBvidError(f"分P范围格式无效: {part}")
            try:
                start = int(start_str) if start_str else 1
                end = int(end_str) if end_str else total_pages
            except ValueError as exc:
                raise InvalidBvidError(f"分P范围格式无效: {part}") from exc
            if start < 1 or end < start or end > total_pages:
                raise InvalidBvidError(
                    f"分P范围 {part} 超出有效范围（共 {total_pages} 个分P）"
                )
            for idx in range(start, end + 1):
                if idx not in seen:
                    seen.add(idx)
                    selected.append(idx)
        else:
            try:
                idx = int(part)
            except ValueError as exc:
                raise InvalidBvidError(f"分P页码无效: {part}") from exc
            if idx < 1 or idx > total_pages:
                raise InvalidBvidError(f"分P页码 {idx} 超出有效范围（共 {total_pages} 个分P）")
            if idx not in seen:
                seen.add(idx)
                selected.append(idx)

    if not selected:
        raise InvalidBvidError(f"分P参数为空或无效: {spec}")
    return selected


_COLLECTION_LISTS_RE = re.compile(r"/(?:space/)?(\d+)/lists/(\d+)(?:/|$)")
_COLLECTION_DETAIL_RE = re.compile(r"/(?:space/)?(\d+)/channel/(collectiondetail|seriesdetail)(?:/|$)")


def parse_collection_url(url: str) -> CollectionRef | None:
    """Parse a Bilibili space collection/series URL into a CollectionRef, or return None.

    Supported URL patterns:
      - https://space.bilibili.com/<uid>/lists/<id>?type=season
      - https://space.bilibili.com/<uid>/lists/<id>?type=series
      - https://space.bilibili.com/<uid>/lists/<id>
      - https://space.bilibili.com/<uid>/channel/collectiondetail?sid=<id>
      - https://space.bilibili.com/<uid>/channel/seriesdetail?sid=<id>
      - https://m.bilibili.com/space/<uid>/lists/<id>?type=season
    """
    text = url.strip()
    if "bilibili.com" not in text.lower():
        return None
    parsed = urlparse(text)
    if "bilibili.com" not in (parsed.hostname or "").lower():
        return None
    qs = parse_qs(parsed.query)

    m_lists = _COLLECTION_LISTS_RE.search(parsed.path)
    if m_lists:
        uid = int(m_lists.group(1))
        cid = int(m_lists.group(2))
        raw_type = (qs.get("type") or [""])[0].strip().lower()
        kind = raw_type if raw_type in {"season", "series"} else "auto"
        return CollectionRef(kind=kind, collection_id=cid, uid=uid)

    m_detail = _COLLECTION_DETAIL_RE.search(parsed.path)
    if m_detail:
        uid = int(m_detail.group(1))
        detail_type = m_detail.group(2).lower()
        sid_raw = (qs.get("sid") or [""])[0].strip()
        if sid_raw.isdigit():
            kind = "season" if detail_type == "collectiondetail" else "series"
            return CollectionRef(kind=kind, collection_id=int(sid_raw), uid=uid)

    return None


def parse_batch_file_entries(file_path: str | Path) -> list[str]:
    """Read raw non-empty, non-comment tokens line-by-line from a batch text file."""
    path = Path(file_path).expanduser()
    text = path.read_text(encoding="utf-8")
    entries: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        entries.append(stripped.split()[0])
    return entries


def parse_batch_file(file_path: str | Path) -> list[DownloadTarget]:
    """Read BV IDs or URLs line-by-line from a text file (ignoring blank lines and # comments)."""
    path = Path(file_path).expanduser()
    text = path.read_text(encoding="utf-8")
    targets: list[DownloadTarget] = []
    seen: set[tuple[str, int | None]] = set()

    for line_no, raw_line in enumerate(text.splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        token = stripped.split()[0]
        try:
            bvid = client.extract_bvid(token)
        except InvalidBvidError as exc:
            raise InvalidBvidError(f"{path}:{line_no} 无法解析 BV 号: {token}") from exc
        page = client.extract_page(token)
        key = (bvid, page)
        if key not in seen:
            seen.add(key)
            targets.append(DownloadTarget(bvid=bvid, page_from_url=page, source_label=token))

    return targets


# ---------------------------------------------------------------------------
# Stream catalog extraction & selection (100% bypasses upstream #23 crash)
# ---------------------------------------------------------------------------


def extract_media_catalog(download_data: dict[str, Any]) -> MediaFormatCatalog:
    """Parse raw Bilibili playurl payload into a structured MediaFormatCatalog."""
    if not isinstance(download_data, dict):
        return MediaFormatCatalog(stream_mode="dash")

    data = client._unwrap_download_data(download_data)
    timelength_ms = client._safe_int(data.get("timelength"))
    is_preview = bool(data.get("is_preview"))
    accept_q = [q for q in (data.get("accept_quality") or []) if isinstance(q, int)]
    accept_desc = [str(d) for d in (data.get("accept_description") or [])]

    dash = data.get("dash")
    if isinstance(dash, dict):
        videos: list[VideoStreamOption] = []
        raw_videos = dash.get("video")
        if isinstance(raw_videos, list):
            for rec in raw_videos:
                if not isinstance(rec, dict):
                    continue
                urls = client._extract_record_urls(rec)
                if not urls:
                    continue
                qid = client._safe_int(rec.get("id")) or 0
                raw_codecs = str(rec.get("codecs") or "")
                codecid = client._safe_int(rec.get("codecid"))
                codec = normalize_codec_name(raw_codecs, codecid)
                videos.append(
                    VideoStreamOption(
                        quality_id=qid,
                        quality_label=VIDEO_QUALITY_LABELS.get(qid, f"qn{qid}"),
                        codec=codec,
                        raw_codecs=raw_codecs,
                        width=client._safe_int(rec.get("width")) or 0,
                        height=client._safe_int(rec.get("height")) or 0,
                        frame_rate=str(rec.get("frameRate") or rec.get("frame_rate") or ""),
                        bandwidth=client._safe_int(rec.get("bandwidth")) or 0,
                        urls=urls,
                    )
                )

        audios: list[AudioStreamOption] = []
        raw_audios = dash.get("audio")
        if isinstance(raw_audios, list):
            for rec in raw_audios:
                if not isinstance(rec, dict):
                    continue
                urls = client._extract_record_urls(rec)
                if not urls:
                    continue
                qid = client._safe_int(rec.get("id")) or 0
                audios.append(
                    AudioStreamOption(
                        quality_id=qid,
                        quality_label=AUDIO_QUALITY_LABELS.get(qid, f"aq{qid}"),
                        codecs=str(rec.get("codecs") or ""),
                        bandwidth=client._safe_int(rec.get("bandwidth")) or 0,
                        urls=urls,
                        is_dolby=qid in (30250, 30255),
                        is_hires=qid == 30251,
                    )
                )

        # Optional Hi-Res FLAC & Dolby blocks
        for extra_key, is_hires_flag, is_dolby_flag in (("flac", True, False), ("dolby", False, True)):
            block = dash.get(extra_key)
            if not isinstance(block, dict):
                continue
            extra_audio = block.get("audio")
            records = [extra_audio] if isinstance(extra_audio, dict) else (
                extra_audio if isinstance(extra_audio, list) else []
            )
            for rec in records:
                if not isinstance(rec, dict):
                    continue
                urls = client._extract_record_urls(rec)
                if not urls:
                    continue
                qid = client._safe_int(rec.get("id")) or (30251 if is_hires_flag else 30250)
                audios.append(
                    AudioStreamOption(
                        quality_id=qid,
                        quality_label=AUDIO_QUALITY_LABELS.get(qid, extra_key.upper()),
                        codecs=str(rec.get("codecs") or ""),
                        bandwidth=client._safe_int(rec.get("bandwidth")) or 0,
                        urls=urls,
                        is_dolby=is_dolby_flag,
                        is_hires=is_hires_flag,
                    )
                )

        if videos or audios:
            videos.sort(key=lambda s: (s.quality_id, _AUTO_CODEC_PRIORITY.get(s.codec, 0), s.bandwidth), reverse=True)
            audios.sort(key=lambda s: (s.quality_id, s.bandwidth), reverse=True)
            return MediaFormatCatalog(
                stream_mode="dash",
                video_streams=videos,
                audio_streams=audios,
                accept_qualities=accept_q,
                accept_descriptions=accept_desc,
                timelength_ms=timelength_ms,
                is_preview=is_preview,
            )

    # Single-stream FLV / MP4 fallback (durl)
    durl = data.get("durl")
    if isinstance(durl, list):
        for rec in durl:
            if not isinstance(rec, dict):
                continue
            urls = client._extract_record_urls(rec)
            if urls:
                return MediaFormatCatalog(
                    stream_mode="durl",
                    durl_urls=urls,
                    durl_quality_id=client._safe_int(data.get("quality")),
                    accept_qualities=accept_q,
                    accept_descriptions=accept_desc,
                    timelength_ms=timelength_ms,
                    is_preview=is_preview,
                )

    return MediaFormatCatalog(
        stream_mode="dash",
        accept_qualities=accept_q,
        accept_descriptions=accept_desc,
        timelength_ms=timelength_ms,
        is_preview=is_preview,
    )


def select_streams(
    catalog: MediaFormatCatalog,
    *,
    quality: str = "best",
    codec: str = "auto",
    audio_quality: str = "best",
) -> SelectedStreams:
    """Select the optimal video and audio stream pair according to user preferences."""
    requested_qn = parse_video_quality(quality)
    codec_pref = codec.strip().lower()
    if codec_pref not in CODEC_CHOICES:
        raise InvalidBvidError(f"不支持的编码选项: {codec}（可选: {', '.join(CODEC_CHOICES)}）")
    audio_pref = audio_quality.strip().lower()
    if audio_pref not in AUDIO_QUALITY_CHOICES:
        raise InvalidBvidError(f"不支持的音质选项: {audio_quality}（可选: {', '.join(AUDIO_QUALITY_CHOICES)}）")

    warnings: list[str] = []

    if catalog.stream_mode == "durl":
        if not catalog.durl_urls:
            raise BiliError("无法获取视频流（可能是会员专属或地区受限视频）")
        return SelectedStreams(
            stream_mode="durl",
            video=None,
            audio=None,
            durl_urls=catalog.durl_urls,
            durl_quality_id=catalog.durl_quality_id,
            timelength_ms=catalog.timelength_ms,
            is_preview=catalog.is_preview,
            warnings=warnings,
        )

    if not catalog.video_streams:
        raise BiliError("无法获取视频流（可能是会员专属或地区受限视频）")

    # 1. Pick target video quality level
    available_qns = sorted({s.quality_id for s in catalog.video_streams}, reverse=True)
    if requested_qn is None:
        chosen_qn = available_qns[0]
    else:
        eligible_qns = [q for q in available_qns if q <= requested_qn]
        if eligible_qns:
            chosen_qn = eligible_qns[0]
            if chosen_qn < requested_qn:
                req_label = VIDEO_QUALITY_LABELS.get(requested_qn, f"qn{requested_qn}")
                got_label = VIDEO_QUALITY_LABELS.get(chosen_qn, f"qn{chosen_qn}")
                warnings.append(
                    f"请求的画质 {req_label} 不可用（可能需登录或大会员），已自动降级为 {got_label}"
                )
        else:
            chosen_qn = available_qns[-1]
            req_label = VIDEO_QUALITY_LABELS.get(requested_qn, f"qn{requested_qn}")
            got_label = VIDEO_QUALITY_LABELS.get(chosen_qn, f"qn{chosen_qn}")
            warnings.append(f"请求的画质 {req_label} 低于最低可用档位，已选择 {got_label}")

    same_q_streams = [s for s in catalog.video_streams if s.quality_id == chosen_qn]

    # 2. Pick video codec within chosen quality
    chosen_video: VideoStreamOption
    if codec_pref == "auto":
        chosen_video = max(
            same_q_streams,
            key=lambda s: (_AUTO_CODEC_PRIORITY.get(s.codec, 0), s.bandwidth),
        )
    else:
        codec_matches = [s for s in same_q_streams if s.codec == codec_pref]
        if codec_matches:
            chosen_video = max(codec_matches, key=lambda s: s.bandwidth)
        else:
            chosen_video = max(
                same_q_streams,
                key=lambda s: (_AUTO_CODEC_PRIORITY.get(s.codec, 0), s.bandwidth),
            )
            warnings.append(
                f"画质 {chosen_video.quality_label} 无 {codec_pref.upper()} 编码，已回退为 {chosen_video.codec.upper()}"
            )

    # 3. Pick audio stream
    chosen_audio: AudioStreamOption | None = None
    if catalog.audio_streams:
        standard_audios = [a for a in catalog.audio_streams if not a.is_hires and not a.is_dolby]
        hires_audios = [a for a in catalog.audio_streams if a.is_hires]
        dolby_audios = [a for a in catalog.audio_streams if a.is_dolby]

        if audio_pref == "hires":
            if hires_audios:
                chosen_audio = max(hires_audios, key=lambda a: a.bandwidth)
            else:
                warnings.append("该视频无 Hi-Res 无损音轨，已回退为最高标准音质")
        elif audio_pref == "dolby":
            if dolby_audios:
                chosen_audio = max(dolby_audios, key=lambda a: a.bandwidth)
            else:
                warnings.append("该视频无杜比全景声音轨，已回退为最高标准音质")

        if chosen_audio is None:
            pool = standard_audios or catalog.audio_streams
            max_aq = client.AUDIO_QUALITY_MAP.get(audio_pref) if audio_pref in client.AUDIO_QUALITY_MAP else None
            if max_aq is not None:
                eligible_a = [a for a in pool if a.quality_id == 0 or a.quality_id <= max_aq]
                chosen_audio = (
                    max(eligible_a, key=lambda a: (a.quality_id, a.bandwidth))
                    if eligible_a
                    else min(pool, key=lambda a: (a.quality_id, a.bandwidth))
                )
            else:
                chosen_audio = max(pool, key=lambda a: (a.quality_id, a.bandwidth))

    return SelectedStreams(
        stream_mode="dash",
        video=chosen_video,
        audio=chosen_audio,
        timelength_ms=catalog.timelength_ms,
        is_preview=catalog.is_preview,
        warnings=warnings,
    )


async def get_media_catalog(
    bvid: str,
    credential: Credential | None = None,
    *,
    cid: int | None = None,
    page: int = 1,
) -> MediaFormatCatalog:
    """Fetch playurl for a video page/cid and return its parsed MediaFormatCatalog."""
    v = video.Video(bvid=bvid, credential=credential)
    if cid is not None:
        download_data = await client._call_api("获取视频流地址", v.get_download_url(cid=cid))
    elif page > 1:
        resolved_cid = await client._resolve_page_cid(v, bvid, page=page)
        if not resolved_cid:
            raise BiliError(f"无法获取第 {page}P 的视频信息")
        download_data = await client._call_api("获取视频流地址", v.get_download_url(cid=resolved_cid))
    else:
        download_data = await client._call_api("获取视频流地址", v.get_download_url(page_index=0))
    return extract_media_catalog(download_data)


# ---------------------------------------------------------------------------
# Audio-Video Muxing (ffmpeg primary, PyAV fallback — 100% lossless)
# ---------------------------------------------------------------------------


def _mux_with_ffmpeg(
    ffmpeg_bin: str,
    video_path: str,
    audio_path: str | None,
    output_path: str,
    *,
    output_format: str = "mp4",
    subtitle_path: str | None = None,
    video_codec: str = "",
) -> None:
    """Losslessly mux video + audio (+ optional SRT subtitle) using ffmpeg stream copy."""
    tmp_out = f"{output_path}.mux.{output_format}"
    cmd: list[str] = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", video_path]
    if audio_path:
        cmd.extend(["-i", audio_path])
    if subtitle_path and os.path.exists(subtitle_path):
        cmd.extend(["-i", subtitle_path])

    cmd.extend(["-map", "0:v:0"])
    if audio_path:
        cmd.extend(["-map", "1:a:0"])
    else:
        cmd.extend(["-map", "0:a?"])

    sub_input_idx = 2 if audio_path else 1
    has_sub = bool(subtitle_path and os.path.exists(subtitle_path))
    if has_sub:
        cmd.extend(["-map", f"{sub_input_idx}:0"])

    cmd.extend(["-c:v", "copy", "-c:a", "copy"])
    if output_format == "mp4":
        if video_codec == "hevc":
            cmd.extend(["-tag:v", "hvc1"])
        if has_sub:
            cmd.extend(["-c:s", "mov_text"])
        cmd.extend(["-movflags", "+faststart"])
    else:
        if has_sub:
            cmd.extend(["-c:s", "srt"])

    cmd.append(tmp_out)

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "").strip()
            raise BiliError(f"ffmpeg 混流失败 (exit={proc.returncode}): {err_msg}")
        os.replace(tmp_out, output_path)
    finally:
        if os.path.exists(tmp_out):
            try:
                os.unlink(tmp_out)
            except OSError:
                pass


def _mux_with_pyav(
    video_path: str,
    audio_path: str | None,
    output_path: str,
    *,
    output_format: str = "mp4",
) -> None:
    """Losslessly mux video + audio streams using PyAV without external ffmpeg binary."""
    try:
        import av as pyav
    except ImportError:
        raise BiliError(
            "音视频混流需要 ffmpeg 或 PyAV。\n"
            "请安装 ffmpeg 并加入 PATH，或安装 PyAV: uv tool install 'bilibili-cli[download]'"
        ) from None

    container_fmt = "matroska" if output_format == "mkv" else "mp4"
    mux_options = {"movflags": "+faststart"} if container_fmt == "mp4" else {}
    tmp_out = f"{output_path}.mux.{output_format}"

    v_in = None
    a_in = None
    out = None
    try:
        v_in = pyav.open(video_path)
        if not v_in.streams.video:
            raise BiliError("视频混流失败: 输入文件无视频流")

        out = pyav.open(tmp_out, "w", format=container_fmt, options=mux_options)

        in_v_stream = v_in.streams.video[0]
        out_v_stream = out.add_stream_from_template(in_v_stream)

        out_a_stream = None
        in_a_stream = None
        if audio_path:
            a_in = pyav.open(audio_path)
            if a_in.streams.audio:
                in_a_stream = a_in.streams.audio[0]
                out_a_stream = out.add_stream_from_template(in_a_stream)
        elif v_in.streams.audio:
            in_a_stream = v_in.streams.audio[0]
            out_a_stream = out.add_stream_from_template(in_a_stream)

        def _iter_rebased(container: Any, src_stream: Any, dst_stream: Any):
            first_dts: int | None = None
            for pkt in container.demux(src_stream):
                if pkt.dts is None:
                    continue
                if first_dts is None:
                    first_dts = pkt.dts
                pkt.dts -= first_dts
                if pkt.pts is not None:
                    pkt.pts -= first_dts
                ts_sec = float(pkt.dts * pkt.time_base) if pkt.time_base else float(pkt.dts)
                pkt.stream = dst_stream
                yield ts_sec, pkt

        if audio_path:
            v_iter = _iter_rebased(v_in, in_v_stream, out_v_stream)
            if a_in is not None and in_a_stream is not None and out_a_stream is not None:
                a_iter = _iter_rebased(a_in, in_a_stream, out_a_stream)
                next_v = next(v_iter, None)
                next_a = next(a_iter, None)
                while next_v is not None or next_a is not None:
                    if next_a is None or (next_v is not None and next_v[0] <= next_a[0]):
                        assert next_v is not None
                        out.mux(next_v[1])
                        next_v = next(v_iter, None)
                    else:
                        out.mux(next_a[1])
                        next_a = next(a_iter, None)
            else:
                for _, pkt in v_iter:
                    out.mux(pkt)
        else:
            streams_to_copy = [in_v_stream] + ([in_a_stream] if in_a_stream is not None else [])
            first_dts_map: dict[int, int] = {}
            for pkt in v_in.demux(*streams_to_copy):
                if pkt.dts is None:
                    continue
                idx = pkt.stream.index
                if idx not in first_dts_map:
                    first_dts_map[idx] = pkt.dts
                pkt.dts -= first_dts_map[idx]
                if pkt.pts is not None:
                    pkt.pts -= first_dts_map[idx]
                dst_stream = out_v_stream if idx == in_v_stream.index else out_a_stream
                if dst_stream is None:
                    continue
                pkt.stream = dst_stream
                out.mux(pkt)

        out.close()
        out = None
        os.replace(tmp_out, output_path)
    except BiliError:
        raise
    except Exception as exc:
        raise BiliError(f"PyAV 混流失败: {exc}") from exc
    finally:
        for handle in (out, a_in, v_in):
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
        if os.path.exists(tmp_out):
            try:
                os.unlink(tmp_out)
            except OSError:
                pass


def mux_video_audio(
    video_path: str,
    audio_path: str | None,
    output_path: str,
    *,
    output_format: str = "mp4",
    subtitle_path: str | None = None,
    video_codec: str = "",
) -> str:
    """Losslessly mux video + audio streams into MP4/MKV. Returns muxer name ('ffmpeg' or 'pyav')."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            _mux_with_ffmpeg(
                ffmpeg_bin,
                video_path,
                audio_path,
                output_path,
                output_format=output_format,
                subtitle_path=subtitle_path,
                video_codec=video_codec,
            )
            return "ffmpeg"
        except BiliError as exc:
            # If subtitle embedding failed (e.g. malformed SRT), retry ffmpeg without subtitle before giving up
            if subtitle_path:
                logger.warning("ffmpeg mux with subtitle failed (%s), retrying without embedded subtitle", exc)
                _mux_with_ffmpeg(
                    ffmpeg_bin,
                    video_path,
                    audio_path,
                    output_path,
                    output_format=output_format,
                    subtitle_path=None,
                    video_codec=video_codec,
                )
                return "ffmpeg"
            raise

    _mux_with_pyav(video_path, audio_path, output_path, output_format=output_format)
    return "pyav"


# ---------------------------------------------------------------------------
# Subtitle sidecar export
# ---------------------------------------------------------------------------


async def export_subtitle_file(
    bvid: str,
    output_stem: str,
    *,
    credential: Credential | None = None,
    page: int = 1,
    subtitle_format: str = "srt",
    need_srt_for_embed: bool = False,
) -> tuple[str | None, str | None]:
    """Fetch subtitle for a video part and write sidecar file.

    Returns (exported_path, srt_path_for_embedding). Both None if no subtitle available.
    """
    text, items = await client.get_video_subtitle(bvid, credential=credential, page=page)
    if not text and not items:
        return None, None

    os.makedirs(os.path.dirname(output_stem) or ".", exist_ok=True)
    fmt = subtitle_format.lower()
    if fmt == "srt":
        content = client.format_subtitle_timeline(items, output_format="srt")
        ext = "srt"
    elif fmt == "timeline":
        content = client.format_subtitle_timeline(items, output_format="timeline")
        ext = "timeline.txt"
    elif fmt == "json":
        content = json.dumps(items, ensure_ascii=False, indent=2)
        ext = "subtitle.json"
    else:
        content = text
        ext = "txt"

    if not content:
        return None, None

    out_path = f"{output_stem}.{ext}"
    Path(out_path).write_text(content, encoding="utf-8")

    srt_path: str | None = None
    if fmt == "srt":
        srt_path = out_path
    elif need_srt_for_embed and items:
        srt_content = client.format_subtitle_timeline(items, output_format="srt")
        if srt_content:
            srt_path = f"{output_stem}._embed.srt"
            Path(srt_path).write_text(srt_content, encoding="utf-8")

    return out_path, srt_path


# ---------------------------------------------------------------------------
# End-to-end single part download orchestration
# ---------------------------------------------------------------------------


def build_part_output_stem(
    out_dir: str,
    *,
    title: str,
    page: int,
    total_pages: int,
    part_title: str = "",
    multi_part_folder: bool = False,
    subdir: str = "",
    index_prefix: str = "",
) -> str:
    """Build output file stem (without extension) for a downloaded video part."""
    base_dir = os.path.join(out_dir, sanitize_filename(subdir, fallback="collection")) if subdir else out_dir
    safe_title = sanitize_filename(title, fallback="video")
    prefixed_title = f"{index_prefix}{safe_title}" if index_prefix else safe_title
    if total_pages <= 1:
        return os.path.join(base_dir, prefixed_title)

    safe_part = sanitize_filename(part_title, fallback=f"P{page:02d}", max_len=80) if part_title else ""
    page_tag = f"P{page:02d}"
    if multi_part_folder:
        filename = f"{page_tag}_{safe_part}" if safe_part else page_tag
        return os.path.join(base_dir, prefixed_title, filename)
    filename = f"{prefixed_title}_{page_tag}_{safe_part}" if safe_part else f"{prefixed_title}_{page_tag}"
    return os.path.join(base_dir, filename)


async def download_video_part(
    bvid: str,
    *,
    title: str,
    page: int,
    total_pages: int,
    cid: int | None,
    part_title: str,
    expected_duration: int,
    out_dir: str,
    credential: Credential | None = None,
    quality: str = "best",
    codec: str = "auto",
    audio_quality: str = "best",
    output_format: str = "mp4",
    download_subtitle: bool = False,
    subtitle_format: str = "srt",
    embed_subtitle: bool = False,
    overwrite: bool = False,
    keep_temp: bool = False,
    multi_part_folder: bool = False,
    subdir: str = "",
    index_prefix: str = "",
    video_progress_cb: Callable[[int, int | None], None] | None = None,
    audio_progress_cb: Callable[[int, int | None], None] | None = None,
) -> PartDownloadResult:
    """Download, mux, and optionally save subtitles for a single video part."""
    if embed_subtitle:
        download_subtitle = True

    stem = build_part_output_stem(
        out_dir,
        title=title,
        page=page,
        total_pages=total_pages,
        part_title=part_title,
        multi_part_folder=multi_part_folder,
        subdir=subdir,
        index_prefix=index_prefix,
    )
    output_path = f"{stem}.{output_format}"
    warnings: list[str] = []

    # Skip existing unless overwrite requested
    if not overwrite and os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        sub_path = ""
        if download_subtitle:
            try:
                exported, _ = await export_subtitle_file(
                    bvid,
                    stem,
                    credential=credential,
                    page=page,
                    subtitle_format=subtitle_format,
                    need_srt_for_embed=False,
                )
                if exported:
                    sub_path = exported
            except Exception as exc:
                warnings.append(f"字幕下载失败: {exc}")
        return PartDownloadResult(
            bvid=bvid,
            page=page,
            total_pages=total_pages,
            title=title,
            part_title=part_title,
            status="skipped",
            output_path=output_path,
            subtitle_path=sub_path,
            size_bytes=os.path.getsize(output_path),
            warnings=warnings,
        )

    catalog = await get_media_catalog(bvid, credential=credential, cid=cid, page=page)
    selected = select_streams(catalog, quality=quality, codec=codec, audio_quality=audio_quality)
    warnings.extend(selected.warnings)

    # Warn if Bilibili returned a preview/trial clip significantly shorter than expected duration
    if selected.is_preview or (
        expected_duration > 60
        and selected.timelength_ms is not None
        and selected.timelength_ms > 0
        and (selected.timelength_ms / 1000.0) < expected_duration * 0.8
        and (expected_duration - selected.timelength_ms / 1000.0) > 30
    ):
        stream_sec = int((selected.timelength_ms or 0) // 1000)
        warnings.append(
            f"当前获取到的流时长（{stream_sec}s）明显短于视频时长（{expected_duration}s），"
            "可能是未登录试看流或大会员专属内容"
        )

    # If Hi-Res FLAC audio is chosen with MP4 container, warn if PyAV fallback might reject FLAC in MP4
    effective_format = output_format
    if selected.audio and selected.audio.is_hires and effective_format == "mp4" and not shutil.which("ffmpeg"):
        effective_format = "mkv"
        output_path = f"{stem}.mkv"
        warnings.append("无 ffmpeg 时 Hi-Res FLAC 音轨自动切换为 MKV 容器封装")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    tmp_video = f"{stem}.video.m4s"
    tmp_audio = f"{stem}.audio.m4s"
    subtitle_path = ""
    embed_srt_path: str | None = None

    if download_subtitle:
        try:
            exported, srt_for_embed = await export_subtitle_file(
                bvid,
                stem,
                credential=credential,
                page=page,
                subtitle_format=subtitle_format,
                need_srt_for_embed=embed_subtitle,
            )
            if exported:
                subtitle_path = exported
                embed_srt_path = srt_for_embed if embed_subtitle else None
            else:
                warnings.append("该视频暂无可用字幕（可能需要登录或视频无字幕）")
        except Exception as exc:
            warnings.append(f"字幕下载失败: {exc}")

    try:
        if selected.stream_mode == "dash":
            assert selected.video is not None
            tasks = [
                client.download_media_stream(
                    selected.video.urls,
                    tmp_video,
                    label="视频流",
                    progress_callback=video_progress_cb,
                )
            ]
            has_audio = selected.audio is not None
            if selected.audio is not None:
                tasks.append(
                    client.download_media_stream(
                        selected.audio.urls,
                        tmp_audio,
                        label="音频流",
                        progress_callback=audio_progress_cb,
                    )
                )
            await asyncio.gather(*tasks)

            if embed_srt_path and not shutil.which("ffmpeg"):
                warnings.append("当前使用 PyAV 混流，不支持内嵌字幕轨；已保留旁挂 SRT 文件")
                embed_srt_path = None

            muxer = mux_video_audio(
                tmp_video,
                tmp_audio if has_audio else None,
                output_path,
                output_format=effective_format,
                subtitle_path=embed_srt_path,
                video_codec=selected.video.codec,
            )
            quality_label = selected.video.quality_label
            codec_label = selected.video.codec.upper()
            audio_label = selected.audio.quality_label if selected.audio else ""
        else:
            # Single-stream durl fallback
            await client.download_media_stream(
                selected.durl_urls,
                tmp_video,
                label="视频流",
                progress_callback=video_progress_cb,
            )
            muxer = mux_video_audio(
                tmp_video,
                None,
                output_path,
                output_format=effective_format,
                subtitle_path=embed_srt_path if shutil.which("ffmpeg") else None,
            )
            quality_label = VIDEO_QUALITY_LABELS.get(selected.durl_quality_id or 0, "default")
            codec_label = "durl"
            audio_label = "muxed"

        final_size = os.path.getsize(output_path) if os.path.exists(output_path) else 0
        return PartDownloadResult(
            bvid=bvid,
            page=page,
            total_pages=total_pages,
            title=title,
            part_title=part_title,
            status="downloaded",
            output_path=output_path,
            subtitle_path=subtitle_path,
            quality=quality_label,
            codec=codec_label,
            audio_quality=audio_label,
            size_bytes=final_size,
            muxer=muxer,
            warnings=warnings,
        )
    finally:
        if embed_srt_path and embed_srt_path.endswith("._embed.srt") and os.path.exists(embed_srt_path):
            try:
                os.unlink(embed_srt_path)
            except OSError:
                pass
        if not keep_temp:
            for tmp_file in (tmp_video, tmp_audio):
                if os.path.exists(tmp_file):
                    try:
                        os.unlink(tmp_file)
                    except OSError:
                        pass
