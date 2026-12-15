"""Audio extraction command — download and split video audio for ASR."""

from __future__ import annotations

import os
import re
import tempfile

import click

from .common import console, exit_error, extract_bvid_or_exit, get_credential, run_or_exit

DEFAULT_TMP_DIR = os.path.join(tempfile.gettempdir(), "bilibili-cli")


def _sanitize_filename(title: str) -> str:
    """Remove or replace characters that are unsafe in file paths."""
    title = re.sub(r'[<>:"/\\|?*]', "_", title)
    title = title.strip(". ")
    return title[:120] or "audio"


@click.command()
@click.argument("bv_or_url")
@click.option("--segment", "-s", default=25, type=click.IntRange(5, 300),
              help="每段时长（秒），默认 25。")
@click.option("--no-split", is_flag=True, help="不切分，直接保存完整音频文件。")
@click.option("--page", "-p", default=None, type=click.IntRange(1),
              help="分P页码（从 1 开始；默认读取 URL 中的 ?p=N 或第 1P）。")
@click.option(
    "--quality",
    "-q",
    type=click.Choice(["auto", "64k", "132k", "192k", "best"]),
    default="auto",
    help="音频码率上限（默认 auto：切分模式用 64k，--no-split 用 best）。",
)
@click.option("--output", "-o", default=None, type=click.Path(),
              help=f"输出目录（默认 {DEFAULT_TMP_DIR}/{{title}}/）。")
def audio(
    bv_or_url: str,
    segment: int,
    no_split: bool,
    page: int | None,
    quality: str,
    output: str | None,
):
    """下载视频音频并切分为 ASR-ready WAV 片段。

    默认输出到 /tmp/bilibili-cli/{title}/ 目录，
    每段 25 秒，16kHz mono PCM WAV 格式，可直接用于语音转文字 API。

    \b
    示例:
      bili audio BV1ABcsztEcY                  # 下载并切分
      bili audio BV1ABcsztEcY --segment 60     # 每段 60 秒
      bili audio BV1ABcsztEcY --no-split       # 保存完整 m4a
      bili audio BV1ABcsztEcY -p 2 --no-split  # 下载第 2P 完整音频
      bili audio BV1ABcsztEcY -o ~/data/       # 自定义输出目录
    """
    from .. import client

    bvid = extract_bvid_or_exit(bv_or_url)
    resolved_page = page if page is not None else (client.extract_page(bv_or_url) or 1)

    # 1. Get video info for title
    cred = get_credential(mode="optional")
    info = run_or_exit(client.get_video_info(bvid, credential=cred), "获取视频信息")
    title = info.get("title", bvid)
    expected_duration = int(info.get("duration", 0) or 0)
    pages_meta = info.get("pages")
    if isinstance(pages_meta, list) and 1 <= resolved_page <= len(pages_meta):
        part_duration = pages_meta[resolved_page - 1].get("duration")
        if isinstance(part_duration, int) and part_duration > 0:
            expected_duration = part_duration
    safe_title = _sanitize_filename(title)
    file_stem = f"{safe_title}_P{resolved_page}" if resolved_page > 1 else safe_title

    page_suffix = f" [P{resolved_page}]" if resolved_page > 1 else ""
    console.print(f"[bold]🎵 {title}{page_suffix}[/bold]  ({_format_time(expected_duration)})")

    # 2. Resolve audio quality ceiling & fetch stream URLs (with CDN mirrors)
    effective_quality = ("best" if no_split else "64k") if quality == "auto" else quality
    max_quality = client.AUDIO_QUALITY_MAP[effective_quality]

    console.print("[dim]获取音频流地址...[/dim]")
    stream_info = run_or_exit(
        client.get_audio_stream_info(bvid, credential=cred, page=resolved_page, max_quality=max_quality),
        "获取音频流",
    )

    if stream_info.is_preview or (
        expected_duration > 60
        and stream_info.timelength_ms is not None
        and stream_info.timelength_ms > 0
        and (stream_info.timelength_ms / 1000.0) < expected_duration * 0.8
        and (expected_duration - stream_info.timelength_ms / 1000.0) > 30
    ):
        stream_sec = int((stream_info.timelength_ms or 0) // 1000)
        console.print(
            f"[yellow]⚠️  当前获取到的流时长（{_format_time(stream_sec)}）明显短于视频时长"
            f"（{_format_time(expected_duration)}），可能是未登录试看流或大会员专属内容。"
            "建议先执行 bili login 登录后重试。[/yellow]"
        )

    # 3. Determine output directory
    if output:
        out_dir = os.path.expanduser(output)
    else:
        out_dir = os.path.join(DEFAULT_TMP_DIR, file_stem)

    if no_split:
        # Download full audio without splitting, then remux into standard M4A if PyAV is installed
        os.makedirs(out_dir, exist_ok=True)
        out_file = os.path.join(out_dir, f"{file_stem}.m4a")
        tmp_path = os.path.join(out_dir, f"_{file_stem}_raw.m4s")
        console.print("[dim]下载音频中...[/dim]")
        nbytes = run_or_exit(client.download_audio(stream_info.urls, tmp_path), "下载音频")

        if os.path.exists(tmp_path):
            if client.remux_to_m4a(tmp_path, out_file):
                os.unlink(tmp_path)
                nbytes = os.path.getsize(out_file)
            else:
                os.replace(tmp_path, out_file)

        size_mb = nbytes / (1024 * 1024)
        console.print(f"[green]✅ 音频已保存: {out_file} ({size_mb:.1f} MB)[/green]")
    else:
        # Download to temp file, then split
        os.makedirs(out_dir, exist_ok=True)
        tmp_path = os.path.join(out_dir, "_raw.m4s")

        console.print("[dim]下载音频中...[/dim]")
        nbytes = run_or_exit(client.download_audio(stream_info.urls, tmp_path), "下载音频")
        size_mb = nbytes / (1024 * 1024)
        console.print(f"[dim]下载完成 ({size_mb:.1f} MB)，切分中...[/dim]")

        try:
            segments = client.split_audio(tmp_path, out_dir, segment_seconds=segment)
        except Exception as e:
            exit_error(f"音频切分失败: {e}")
        finally:
            # Clean up raw download
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        console.print(f"[green]✅ 切分完成: {len(segments)} 段 (每段 ~{segment}s)[/green]")
        console.print(f"[green]   输出目录: {out_dir}[/green]")
        for _i, seg in enumerate(segments):
            basename = os.path.basename(seg)
            size_kb = os.path.getsize(seg) / 1024
            console.print(f"[dim]   {basename}  ({size_kb:.0f} KB)[/dim]")


def _format_time(seconds: int) -> str:
    """Format duration for display."""
    if seconds >= 3600:
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}"
    m, s = divmod(seconds, 60)
    return f"{m:02d}:{s:02d}"
