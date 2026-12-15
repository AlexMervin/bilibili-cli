"""Video download command — full video with quality/codec selection, muxing, subtitles, multi-part & batch."""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any

import click
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskID,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.table import Table

from .. import downloader
from ..exceptions import BiliError, InvalidBvidError
from . import common, user_search


def _format_size(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.0f} KB"
    return f"{size_bytes} B"


def _format_bitrate(bandwidth: int) -> str:
    if bandwidth <= 0:
        return "-"
    if bandwidth >= 1_000_000:
        return f"{bandwidth / 1_000_000:.2f} Mbps"
    return f"{bandwidth / 1000:.0f} kbps"


def _expand_collection_data(
    collection_data: dict[str, Any],
    *,
    source_label: str,
    structured_fmt: str | None,
) -> list[downloader.DownloadTarget]:
    """Convert a fetched collection dict into DownloadTargets with subdir & index prefix."""
    col_title = str(collection_data.get("title") or source_label)
    items = collection_data.get("items") or []
    total = int(collection_data.get("total") or len(items))
    if structured_fmt is None:
        if len(items) < total:
            common.console.print(
                f"[cyan]📚 合集「{col_title}」：共 {total} 个视频（按 --max 选取前 {len(items)} 个）[/cyan]"
            )
        else:
            common.console.print(f"[cyan]📚 合集「{col_title}」：共 {len(items)} 个视频[/cyan]")

    width = max(2, len(str(max(len(items), 1))))
    targets: list[downloader.DownloadTarget] = []
    for idx, item in enumerate(items, 1):
        bvid = str(item.get("bvid") or "")
        if not bvid:
            continue
        targets.append(
            downloader.DownloadTarget(
                bvid=bvid,
                page_from_url=None,
                source_label=source_label,
                subdir=col_title,
                index_prefix=f"{idx:0{width}d}_",
            )
        )
    return targets


def _resolve_collection_arg(
    raw_value: str,
    *,
    default_kind: str,
    max_items: int | None,
    cred: Any,
    structured_fmt: str | None,
) -> list[downloader.DownloadTarget]:
    """Resolve a collection URL, numeric season/series ID, or member BV/URL into DownloadTargets."""
    from .. import client

    text = raw_value.strip()
    ref = downloader.parse_collection_url(text)
    if ref is not None:
        kind = default_kind if (default_kind == "series" and ref.kind == "auto") else ref.kind
        data = common.run_or_exit(
            client.get_collection_videos(
                ref.collection_id,
                uid=ref.uid,
                kind=kind,
                max_count=max_items,
                credential=cred,
            ),
            f"获取合集视频列表失败 ({text})",
        )
        return _expand_collection_data(data, source_label=f"{kind}:{ref.collection_id}", structured_fmt=structured_fmt)

    if text.isdigit():
        cid = int(text)
        data = common.run_or_exit(
            client.get_collection_videos(
                cid,
                uid=None,
                kind=default_kind,
                max_count=max_items,
                credential=cred,
            ),
            f"获取合集视频列表失败 ({cid})",
        )
        return _expand_collection_data(data, source_label=f"{default_kind}:{cid}", structured_fmt=structured_fmt)

    # Otherwise try extracting a BV ID and resolving its ugc_season合集
    bvid = common.extract_bvid_or_exit(text)
    data = common.run_or_exit(
        client.get_video_collection(bvid, max_count=max_items, credential=cred),
        f"获取视频所属合集失败 ({bvid})",
    )
    return _expand_collection_data(data, source_label=f"collection:{bvid}", structured_fmt=structured_fmt)


def _resolve_targets(
    bv_or_urls: tuple[str, ...],
    *,
    expand_video_collection: bool,
    from_file: str | None,
    from_user: str | None,
    from_fav: int | None,
    from_watch_later: bool,
    from_collection: str | None,
    from_series: str | None,
    max_items: int | None,
    cred: Any,
    structured_fmt: str | None,
) -> list[downloader.DownloadTarget]:
    """Collect and deduplicate download targets from CLI args, collections, file, user, favorites, or watch-later."""
    from .. import client

    targets: list[downloader.DownloadTarget] = []
    seen: set[tuple[str, int | None, str]] = set()
    feed_limit = max_items if max_items is not None else 20

    def _add_target(target: downloader.DownloadTarget) -> None:
        if not target.bvid:
            return
        key = (target.bvid, target.page_from_url, target.subdir)
        if key not in seen:
            seen.add(key)
            targets.append(target)

    def _add(bvid: str, page: int | None = None, label: str = "") -> None:
        _add_target(downloader.DownloadTarget(bvid=bvid, page_from_url=page, source_label=label or bvid))

    def _add_positional_or_file_token(raw: str) -> None:
        col_ref = downloader.parse_collection_url(raw)
        if col_ref is not None:
            for t in _resolve_collection_arg(
                raw,
                default_kind=col_ref.kind,
                max_items=max_items,
                cred=cred,
                structured_fmt=structured_fmt,
            ):
                _add_target(t)
            return
        bvid = common.extract_bvid_or_exit(raw)
        if expand_video_collection:
            data = common.run_or_exit(
                client.get_video_collection(bvid, max_count=max_items, credential=cred),
                f"获取视频所属合集失败 ({bvid})",
            )
            for t in _expand_collection_data(
                data, source_label=f"collection:{bvid}", structured_fmt=structured_fmt
            ):
                _add_target(t)
            return
        _add(bvid, client.extract_page(raw), raw)

    for raw in bv_or_urls:
        _add_positional_or_file_token(raw)

    if from_file:
        try:
            entries = downloader.parse_batch_file_entries(from_file)
        except OSError as exc:
            common.exit_error(f"读取批量列表失败: {exc}", code="invalid_input")
        for token in entries:
            _add_positional_or_file_token(token)

    if from_collection:
        for t in _resolve_collection_arg(
            from_collection,
            default_kind="auto",
            max_items=max_items,
            cred=cred,
            structured_fmt=structured_fmt,
        ):
            _add_target(t)

    if from_series:
        for t in _resolve_collection_arg(
            from_series,
            default_kind="series",
            max_items=max_items,
            cred=cred,
            structured_fmt=structured_fmt,
        ):
            _add_target(t)

    if from_user:
        uid = user_search._resolve_uid(from_user)
        videos = common.run_or_exit(
            client.get_user_videos(uid, count=feed_limit, credential=cred),
            "获取 UP 主视频列表失败",
        )
        for v in videos[:feed_limit]:
            bvid = str(v.get("bvid") or "")
            if bvid:
                _add(bvid, None, f"user:{uid}")

    if from_fav is not None:
        fav_cred = cred or common.require_login(message="批量下载收藏夹需要登录。使用 [bold]bili login[/bold] 登录。")
        collected = 0
        page_num = 1
        while collected < feed_limit:
            data = common.run_or_exit(
                client.get_favorite_videos(from_fav, fav_cred, page=page_num),
                "获取收藏夹内容失败",
            )
            medias = data.get("medias") or []
            if not medias:
                break
            for item in medias:
                bvid = str(item.get("bvid") or "")
                if bvid:
                    _add(bvid, None, f"fav:{from_fav}")
                    collected += 1
                    if collected >= feed_limit:
                        break
            if not data.get("has_more"):
                break
            page_num += 1

    if from_watch_later:
        wl_cred = cred or common.require_login(message="批量下载稍后再看需要登录。使用 [bold]bili login[/bold] 登录。")
        data = common.run_or_exit(client.get_toview(wl_cred), "获取稍后再看列表失败")
        for item in (data.get("list") or [])[:feed_limit]:
            bvid = str(item.get("bvid") or "")
            if bvid:
                _add(bvid, None, "watch-later")

    return targets


def _render_qualities_rich(
    bvid: str,
    title: str,
    page: int,
    total_pages: int,
    catalog: downloader.MediaFormatCatalog,
) -> None:
    page_tag = f" [P{page}/{total_pages}]" if total_pages > 1 else ""
    common.console.print(f"\n[bold]🎬 {title}{page_tag}[/bold]  [cyan]{bvid}[/cyan]")

    if catalog.stream_mode == "durl":
        q_label = downloader.VIDEO_QUALITY_LABELS.get(catalog.durl_quality_id or 0, "default")
        common.console.print(f"[dim]流模式: 单流 (FLV/MP4)  画质: {q_label}[/dim]")
        return

    if catalog.video_streams:
        vtable = Table(title="📹 可用视频轨 (DASH)", border_style="blue")
        vtable.add_column("画质", style="bold cyan", width=12)
        vtable.add_column("qn", width=5, justify="right")
        vtable.add_column("编码", width=8)
        vtable.add_column("分辨率", width=12)
        vtable.add_column("帧率", width=8)
        vtable.add_column("码率", width=12, justify="right")
        for s in catalog.video_streams:
            res = f"{s.width}x{s.height}" if s.width and s.height else "-"
            vtable.add_row(
                s.quality_label,
                str(s.quality_id),
                s.codec.upper(),
                res,
                s.frame_rate or "-",
                _format_bitrate(s.bandwidth),
            )
        common.console.print(vtable)

    if catalog.audio_streams:
        atable = Table(title="🎵 可用音轨 (DASH)", border_style="green")
        atable.add_column("音质", style="bold green", width=14)
        atable.add_column("ID", width=7, justify="right")
        atable.add_column("编码", width=16)
        atable.add_column("码率", width=12, justify="right")
        for a in catalog.audio_streams:
            atable.add_row(
                a.quality_label,
                str(a.quality_id),
                a.codecs or "-",
                _format_bitrate(a.bandwidth),
            )
        common.console.print(atable)


def _catalog_to_dict(
    bvid: str,
    title: str,
    page: int,
    total_pages: int,
    catalog: downloader.MediaFormatCatalog,
) -> dict[str, Any]:
    return {
        "bvid": bvid,
        "title": title,
        "page": page,
        "total_pages": total_pages,
        "stream_mode": catalog.stream_mode,
        "is_preview": catalog.is_preview,
        "video_streams": [
            {
                "quality": s.quality_label,
                "qn": s.quality_id,
                "codec": s.codec,
                "raw_codecs": s.raw_codecs,
                "width": s.width,
                "height": s.height,
                "frame_rate": s.frame_rate,
                "bandwidth": s.bandwidth,
            }
            for s in catalog.video_streams
        ],
        "audio_streams": [
            {
                "quality": a.quality_label,
                "id": a.quality_id,
                "codecs": a.codecs,
                "bandwidth": a.bandwidth,
                "is_hires": a.is_hires,
                "is_dolby": a.is_dolby,
            }
            for a in catalog.audio_streams
        ],
    }


@click.command()
@click.argument("bv_or_urls", nargs=-1)
@click.option(
    "--quality",
    "-q",
    default="best",
    help="画质选择：best/8k/dolby/hdr/4k/1080p60/1080p+/1080p/720p60/720p/480p/360p 或数字 qn（默认 best）。",
)
@click.option(
    "--codec",
    type=click.Choice(downloader.CODEC_CHOICES, case_sensitive=False),
    default="auto",
    help="视频编码偏好：auto/avc/hevc/av1（默认 auto，优先兼容性最好的 AVC）。",
)
@click.option(
    "--audio-quality",
    type=click.Choice(downloader.AUDIO_QUALITY_CHOICES, case_sensitive=False),
    default="best",
    help="音轨质量：best/192k/132k/64k/hires/dolby（默认 best）。",
)
@click.option(
    "--format",
    "-f",
    "output_format_ext",
    type=click.Choice(downloader.FORMAT_CHOICES, case_sensitive=False),
    default="mp4",
    help="输出容器格式：mp4 或 mkv（默认 mp4）。",
)
@click.option(
    "--page",
    "-p",
    "page_spec",
    default=None,
    help="分P选择：如 2、1-5、1,3,5-8、3-、all（默认读 URL ?p=N 或第 1P）。",
)
@click.option("--all-pages", is_flag=True, help="下载全部有效分P（等同 --page all）。")
@click.option("--subtitle", "-s", is_flag=True, help="同时下载字幕旁挂文件。")
@click.option(
    "--subtitle-format",
    type=click.Choice(downloader.SUBTITLE_FORMAT_CHOICES, case_sensitive=False),
    default="srt",
    help="字幕格式：srt/txt/timeline/json（默认 srt）。",
)
@click.option("--embed-subtitle", is_flag=True, help="将 SRT 字幕软封装进视频容器（需 ffmpeg，自动启用 --subtitle）。")
@click.option("--output", "-o", default=".", type=click.Path(), help="输出目录（默认当前目录）。")
@click.option("--overwrite", is_flag=True, help="覆盖已存在的视频文件（默认跳过已下载文件）。")
@click.option("--keep-temp", is_flag=True, help="保留临时 .m4s 音视频流文件。")
@click.option("--list-qualities", "-Q", is_flag=True, help="仅列出目标视频可用画质与音轨，不下载。")
@click.option(
    "--collection",
    "expand_video_collection",
    is_flag=True,
    help="展开位置参数中视频所属的整个合集并批量下载。",
)
@click.option(
    "--from-collection",
    "--from-season",
    "from_collection",
    default=None,
    help="批量：下载指定合集（支持合集 URL、合集 season_id 或合集内任意视频 BV 号/URL）。",
)
@click.option(
    "--from-series",
    default=None,
    help="批量：下载指定视频列表/系列（支持系列 URL 或 series_id）。",
)
@click.option(
    "--from-file",
    "-i",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="批量：从文本文件逐行读取 BV 号、视频 URL 或合集 URL（忽略空行和 # 注释）。",
)
@click.option("--from-user", default=None, help="批量：下载指定 UP 主（UID 或用户名）的最新投稿。")
@click.option("--from-fav", default=None, type=int, help="批量：下载指定收藏夹 ID 中的视频（需登录）。")
@click.option("--from-watch-later", is_flag=True, help="批量：下载稍后再看列表中的视频（需登录）。")
@click.option(
    "--max",
    "-n",
    "max_items",
    default=None,
    type=click.IntRange(1),
    help="批量来源最多拉取的视频数（合集默认全部，UP主/收藏夹/稍后再看默认 20）。",
)
@click.option("--delay", default=1.0, type=click.FloatRange(min=0.0), help="批量下载相邻任务间隔秒数（默认 1.0）。")
@click.option("--fail-fast", is_flag=True, help="批量下载遇到任一错误立即中止。")
@common.structured_output_options
def download(
    bv_or_urls: tuple[str, ...],
    quality: str,
    codec: str,
    audio_quality: str,
    output_format_ext: str,
    page_spec: str | None,
    all_pages: bool,
    subtitle: bool,
    subtitle_format: str,
    embed_subtitle: bool,
    output: str,
    overwrite: bool,
    keep_temp: bool,
    list_qualities: bool,
    expand_video_collection: bool,
    from_collection: str | None,
    from_series: str | None,
    from_file: str | None,
    from_user: str | None,
    from_fav: int | None,
    from_watch_later: bool,
    max_items: int | None,
    delay: float,
    fail_fast: bool,
    as_json: bool,
    as_yaml: bool,
):
    """下载完整 Bilibili 视频（画质/编码选择、无损音视频混流、字幕、分P、合集与批量下载）。

    \b
    示例:
      bili download BV1ABcsztEcY                             # 最高画质 MP4
      bili download BV1ABcsztEcY -q 1080p --codec avc -s     # 1080P AVC + SRT 字幕
      bili download BV1ABcsztEcY -Q                          # 查看可用画质与音轨
      bili download BV1ABcsztEcY -p 1-3,5 -o ./videos        # 下载指定分P
      bili download BV1ABcsztEcY --all-pages --subtitle      # 下载全部分P与字幕
      bili download "https://space.bilibili.com/946974/lists/2046621?type=season"  # 直接下载合集
      bili download BV1be41127ft --collection -q 1080p       # 下载该视频所属的整个合集
      bili download --from-collection 2046621 -o ./videos    # 按合集 ID 下载整个合集
      bili download -i urls.txt -q 1080p -o ./batch          # 从文件批量下载
      bili download --from-user 946974 --max 5 -q 1080p      # 批量下载 UP 主最新 5 条
      bili download --from-fav 123456 --max 10               # 批量下载收藏夹
    """
    from .. import client

    structured_fmt = common.resolve_output_format(as_json=as_json, as_yaml=as_yaml)

    # Validate quality option upfront before making network calls
    try:
        downloader.parse_video_quality(quality)
    except InvalidBvidError as exc:
        common.exit_error(str(exc), code="invalid_input")

    if all_pages:
        page_spec = "all"

    cred = common.get_credential(mode="optional")
    targets = _resolve_targets(
        bv_or_urls,
        expand_video_collection=expand_video_collection,
        from_file=from_file,
        from_user=from_user,
        from_fav=from_fav,
        from_watch_later=from_watch_later,
        from_collection=from_collection,
        from_series=from_series,
        max_items=max_items,
        cred=cred,
        structured_fmt=structured_fmt,
    )
    if not targets:
        common.exit_error(
            "请提供至少一个 BV 号/视频或合集 URL，或指定 --from-collection / --from-series / "
            "--from-file / --from-user / --from-fav / --from-watch-later。",
            code="invalid_input",
        )

    # --list-qualities mode: inspect streams without downloading
    if list_qualities:
        catalog_items: list[dict[str, Any]] = []
        for target in targets:
            info = common.run_or_exit(
                client.get_video_info(target.bvid, credential=cred),
                f"获取视频信息失败 ({target.bvid})",
            )
            title = str(info.get("title") or target.bvid)
            pages_meta = info.get("pages") or []
            total_pages = max(len(pages_meta), 1)
            try:
                selected_pages = downloader.parse_page_spec(
                    page_spec,
                    total_pages,
                    default_page=target.page_from_url or 1,
                )
            except InvalidBvidError as exc:
                common.exit_error(str(exc), code="invalid_input")

            for p in selected_pages:
                cid = pages_meta[p - 1].get("cid") if p <= len(pages_meta) else info.get("cid")
                catalog = common.run_or_exit(
                    downloader.get_media_catalog(target.bvid, credential=cred, cid=cid, page=p),
                    f"获取视频流列表失败 ({target.bvid} P{p})",
                )
                catalog_items.append(_catalog_to_dict(target.bvid, title, p, total_pages, catalog))
                if structured_fmt is None:
                    _render_qualities_rich(target.bvid, title, p, total_pages, catalog)

        if structured_fmt is not None:
            common.emit_structured({"items": catalog_items}, structured_fmt)
        return

    out_dir = os.path.expanduser(output)
    is_batch = len(targets) > 1 or bool(page_spec and (page_spec.lower() == "all" or "," in page_spec or "-" in page_spec))
    results: list[downloader.PartDownloadResult] = []
    downloaded_any = False

    async def _run_downloads() -> None:
        nonlocal downloaded_any
        for target_idx, target in enumerate(targets):
            try:
                info = await client.get_video_info(target.bvid, credential=cred)
            except Exception as exc:
                res = downloader.PartDownloadResult(
                    bvid=target.bvid,
                    page=target.page_from_url or 1,
                    total_pages=1,
                    title=target.bvid,
                    part_title="",
                    status="failed",
                    error=f"获取视频信息失败: {exc}",
                )
                results.append(res)
                if structured_fmt is None:
                    common.console.print(f"[red]❌ {target.bvid}: {res.error}[/red]")
                if fail_fast or not is_batch:
                    break
                continue

            title = str(info.get("title") or target.bvid)
            pages_meta = info.get("pages") or []
            if not pages_meta:
                pages_meta = [
                    {
                        "cid": info.get("cid"),
                        "part": "",
                        "duration": int(info.get("duration", 0) or 0),
                    }
                ]
            total_pages = len(pages_meta)

            try:
                selected_pages = downloader.parse_page_spec(
                    page_spec,
                    total_pages,
                    default_page=target.page_from_url or 1,
                )
            except InvalidBvidError as exc:
                res = downloader.PartDownloadResult(
                    bvid=target.bvid,
                    page=target.page_from_url or 1,
                    total_pages=total_pages,
                    title=title,
                    part_title="",
                    status="failed",
                    error=str(exc),
                )
                results.append(res)
                if structured_fmt is None:
                    common.console.print(f"[red]❌ {target.bvid}: {res.error}[/red]")
                if fail_fast or not is_batch:
                    break
                continue

            multi_part_folder = total_pages > 1 and len(selected_pages) > 1

            for part_idx, p in enumerate(selected_pages):
                if downloaded_any and delay > 0 and (target_idx > 0 or part_idx > 0):
                    await asyncio.sleep(delay)

                part_meta = pages_meta[p - 1]
                cid = part_meta.get("cid")
                part_title = str(part_meta.get("part") or "")
                expected_duration = int(part_meta.get("duration") or info.get("duration") or 0)

                page_label = f" [P{p}/{total_pages}]" if total_pages > 1 else ""
                if structured_fmt is None:
                    common.console.print(
                        f"\n[bold]🎬 {title}{page_label}[/bold]  "
                        f"[dim]({common.format_duration(expected_duration)})[/dim]"
                    )

                try:
                    if structured_fmt is None:
                        with Progress(
                            TextColumn("[bold blue]{task.description}"),
                            BarColumn(),
                            DownloadColumn(),
                            TransferSpeedColumn(),
                            TimeRemainingColumn(),
                            console=common.console,
                            transient=True,
                        ) as progress:
                            v_task: TaskID | None = None
                            a_task: TaskID | None = None

                            def _make_cb(kind: str):
                                def _cb(done: int, total: int | None) -> None:
                                    nonlocal v_task, a_task
                                    if kind == "video":
                                        if v_task is None:
                                            v_task = progress.add_task("视频流", total=total)
                                        progress.update(v_task, completed=done, total=total)
                                    else:
                                        if a_task is None:
                                            a_task = progress.add_task("音频流", total=total)
                                        progress.update(a_task, completed=done, total=total)

                                return _cb

                            res = await downloader.download_video_part(
                                target.bvid,
                                title=title,
                                page=p,
                                total_pages=total_pages,
                                cid=cid,
                                part_title=part_title,
                                expected_duration=expected_duration,
                                out_dir=out_dir,
                                credential=cred,
                                quality=quality,
                                codec=codec.lower(),
                                audio_quality=audio_quality.lower(),
                                output_format=output_format_ext.lower(),
                                download_subtitle=subtitle,
                                subtitle_format=subtitle_format.lower(),
                                embed_subtitle=embed_subtitle,
                                overwrite=overwrite,
                                keep_temp=keep_temp,
                                multi_part_folder=multi_part_folder,
                                subdir=target.subdir,
                                index_prefix=target.index_prefix,
                                video_progress_cb=_make_cb("video"),
                                audio_progress_cb=_make_cb("audio"),
                            )
                    else:
                        res = await downloader.download_video_part(
                            target.bvid,
                            title=title,
                            page=p,
                            total_pages=total_pages,
                            cid=cid,
                            part_title=part_title,
                            expected_duration=expected_duration,
                            out_dir=out_dir,
                            credential=cred,
                            quality=quality,
                            codec=codec.lower(),
                            audio_quality=audio_quality.lower(),
                            output_format=output_format_ext.lower(),
                            download_subtitle=subtitle,
                            subtitle_format=subtitle_format.lower(),
                            embed_subtitle=embed_subtitle,
                            overwrite=overwrite,
                            keep_temp=keep_temp,
                            multi_part_folder=multi_part_folder,
                            subdir=target.subdir,
                            index_prefix=target.index_prefix,
                        )
                except (BiliError, Exception) as exc:
                    res = downloader.PartDownloadResult(
                        bvid=target.bvid,
                        page=p,
                        total_pages=total_pages,
                        title=title,
                        part_title=part_title,
                        status="failed",
                        error=str(exc),
                    )
                    results.append(res)
                    if structured_fmt is None:
                        common.console.print(f"[red]❌ 下载失败 ({target.bvid}{page_label}): {exc}[/red]")
                    if fail_fast or not is_batch:
                        return
                    continue

                results.append(res)
                if res.status == "downloaded":
                    downloaded_any = True

                if structured_fmt is None:
                    for w in res.warnings:
                        common.console.print(f"[yellow]⚠️  {w}[/yellow]")
                    if res.status == "skipped":
                        common.console.print(
                            f"[cyan]⏭️  已存在，跳过: {res.output_path} ({_format_size(res.size_bytes)})[/cyan]"
                        )
                    else:
                        meta_bits = [bit for bit in (res.quality, res.codec, res.audio_quality) if bit]
                        meta_str = f" [{' / '.join(meta_bits)}]" if meta_bits else ""
                        common.console.print(
                            f"[green]✅ 已保存: {res.output_path} "
                            f"({_format_size(res.size_bytes)}){meta_str}[/green]"
                        )
                    if res.subtitle_path:
                        common.console.print(f"[green]📝 字幕已保存: {res.subtitle_path}[/green]")

    common.run(_run_downloads())

    summary = {
        "total": len(results),
        "downloaded": sum(1 for r in results if r.status == "downloaded"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
        "failed": sum(1 for r in results if r.status == "failed"),
    }

    if structured_fmt is not None:
        payload_data = {
            "summary": summary,
            "items": [r.to_dict() for r in results],
        }
        if summary["failed"] > 0:
            err_msg = (
                results[0].error
                if len(results) == 1 and results[0].error
                else f"批量下载存在 {summary['failed']}/{summary['total']} 项失败"
            )
            common.emit_structured(
                common.error_payload("download_failed", err_msg, details=payload_data),
                structured_fmt,
            )
            sys.exit(1)
        common.emit_structured(payload_data, structured_fmt)
        return

    if len(results) > 1:
        table = Table(title="📦 批量下载汇总", border_style="blue")
        table.add_column("BV号", style="cyan", width=14)
        table.add_column("分P", width=6)
        table.add_column("状态", width=10)
        table.add_column("画质", width=10)
        table.add_column("大小", width=10, justify="right")
        table.add_column("输出 / 错误", max_width=50)
        for r in results:
            status_cell = {
                "downloaded": "[green]✅ 完成[/green]",
                "skipped": "[cyan]⏭️ 跳过[/cyan]",
                "failed": "[red]❌ 失败[/red]",
            }.get(r.status, r.status)
            table.add_row(
                r.bvid,
                f"P{r.page}" if r.total_pages > 1 else "-",
                status_cell,
                r.quality or "-",
                _format_size(r.size_bytes) if r.size_bytes else "-",
                r.error if r.status == "failed" else os.path.basename(r.output_path),
            )
        common.console.print()
        common.console.print(table)
        common.console.print(
            f"[bold]总计 {summary['total']} 项：[/bold]"
            f"[green]完成 {summary['downloaded']}[/green] / "
            f"[cyan]跳过 {summary['skipped']}[/cyan] / "
            f"[red]失败 {summary['failed']}[/red]"
        )

    if summary["failed"] > 0:
        sys.exit(1)
