"""Tests for video download engine and `bili download` CLI command."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner

from bili_cli import client, downloader
from bili_cli.cli import cli
from bili_cli.exceptions import BiliError, InvalidBvidError, NotFoundError


@pytest.fixture
def runner():
    return CliRunner()


def _sample_dash_playurl() -> dict:
    return {
        "timelength": 180_000,
        "accept_quality": [120, 80, 64, 32],
        "accept_description": ["4K", "1080P", "720P", "480P"],
        "dash": {
            "video": [
                {
                    "id": 120,
                    "codecs": "hev1.1.6.L150.90",
                    "codecid": 12,
                    "width": 3840,
                    "height": 2160,
                    "frameRate": "30",
                    "bandwidth": 8_000_000,
                    "baseUrl": "https://upos-sz.bilivideo.com/4k_hevc.m4s",
                },
                {
                    "id": 80,
                    "codecs": "avc1.640032",
                    "codecid": 7,
                    "width": 1920,
                    "height": 1080,
                    "frameRate": "30",
                    "bandwidth": 3_000_000,
                    "baseUrl": "https://mcdn.bilivideo.cn/1080_avc.m4s",
                    "backupUrl": ["https://upos-sz.bilivideo.com/1080_avc.m4s"],
                },
                {
                    "id": 80,
                    "codecs": "av01.0.08M.08",
                    "codecid": 13,
                    "width": 1920,
                    "height": 1080,
                    "frameRate": "30",
                    "bandwidth": 2_000_000,
                    "baseUrl": "https://upos-sz.bilivideo.com/1080_av1.m4s",
                },
                {
                    "id": 64,
                    "codecs": "future.codec.99",
                    "codecid": 99,
                    "width": 1280,
                    "height": 720,
                    "frameRate": "30",
                    "bandwidth": 1_200_000,
                    "baseUrl": "https://upos-sz.bilivideo.com/720_new.m4s",
                },
            ],
            "audio": [
                {
                    "id": 30216,
                    "codecs": "mp4a.40.2",
                    "bandwidth": 65_000,
                    "baseUrl": "https://upos-sz.bilivideo.com/a64.m4s",
                },
                {
                    "id": 30280,
                    "codecs": "mp4a.40.2",
                    "bandwidth": 192_000,
                    "baseUrl": "https://upos-sz.bilivideo.com/a192.m4s",
                },
            ],
            "flac": {
                "audio": {
                    "id": 30251,
                    "codecs": "fLaC",
                    "bandwidth": 1_100_000,
                    "baseUrl": "https://upos-sz.bilivideo.com/flac.m4s",
                }
            },
            "dolby": {
                "audio": [
                    {
                        "id": 30250,
                        "codecs": "ec-3",
                        "bandwidth": 448_000,
                        "baseUrl": "https://upos-sz.bilivideo.com/dolby.m4s",
                    }
                ]
            },
        },
    }


# ===== Quality, page range, filename & batch file helpers =====


def test_parse_video_quality_aliases_and_numbers():
    assert downloader.parse_video_quality("best") is None
    assert downloader.parse_video_quality("4K") == 120
    assert downloader.parse_video_quality("1080p60") == 116
    assert downloader.parse_video_quality("1080p+") == 112
    assert downloader.parse_video_quality("1080p") == 80
    assert downloader.parse_video_quality("720p") == 64
    assert downloader.parse_video_quality("80") == 80

    with pytest.raises(InvalidBvidError, match="不支持的画质"):
        downloader.parse_video_quality("ultra-mega-hd")


def test_parse_page_spec_variants():
    assert downloader.parse_page_spec(None, 5) == [1]
    assert downloader.parse_page_spec(None, 5, default_page=3) == [3]
    assert downloader.parse_page_spec("all", 4) == [1, 2, 3, 4]
    assert downloader.parse_page_spec("2", 5) == [2]
    assert downloader.parse_page_spec("1-3,5", 6) == [1, 2, 3, 5]
    assert downloader.parse_page_spec("4-", 6) == [4, 5, 6]
    assert downloader.parse_page_spec("-2", 6) == [1, 2]
    assert downloader.parse_page_spec("2,1-3", 5) == [2, 1, 3]

    with pytest.raises(InvalidBvidError):
        downloader.parse_page_spec("6", 5)
    with pytest.raises(InvalidBvidError):
        downloader.parse_page_spec("4-2", 5)
    with pytest.raises(InvalidBvidError):
        downloader.parse_page_spec("abc", 5)


def test_sanitize_filename_handles_windows_edge_cases():
    assert downloader.sanitize_filename('a<b>c:d/e\\f|g?h*i') == "a_b_c_d_e_f_g_h_i"
    assert downloader.sanitize_filename("CON") == "_CON"
    assert downloader.sanitize_filename("  ...  ", fallback="vid") == "vid"


def test_parse_batch_file_reads_urls_and_ignores_comments(tmp_path):
    batch_file = tmp_path / "urls.txt"
    batch_file.write_text(
        "\n".join([
            "# comment line",
            "",
            "BV1ABcsztEcY",
            "https://www.bilibili.com/video/BV1GN796nEJ9?p=2 # inline note",
            "BV1ABcsztEcY",  # duplicate ignored
        ]),
        encoding="utf-8",
    )
    targets = downloader.parse_batch_file(batch_file)
    assert [(t.bvid, t.page_from_url) for t in targets] == [
        ("BV1ABcsztEcY", None),
        ("BV1GN796nEJ9", 2),
    ]


def test_parse_batch_file_invalid_line_reports_line_number(tmp_path):
    batch_file = tmp_path / "bad.txt"
    batch_file.write_text("BV1ABcsztEcY\nnot-a-video\n", encoding="utf-8")
    with pytest.raises(InvalidBvidError, match=":2"):
        downloader.parse_batch_file(batch_file)


# ===== Catalog extraction & stream selection =====


def test_extract_and_select_streams_quality_codec_and_audio():
    catalog = downloader.extract_media_catalog(_sample_dash_playurl())
    assert catalog.stream_mode == "dash"
    assert len(catalog.video_streams) == 4
    assert len(catalog.audio_streams) == 4

    # best quality picks 4K HEVC + best standard AAC (192K, not FLAC)
    best = downloader.select_streams(catalog, quality="best", codec="auto", audio_quality="best")
    assert best.video is not None and best.video.quality_id == 120 and best.video.codec == "hevc"
    assert best.audio is not None and best.audio.quality_id == 30280

    # 1080p + auto prefers AVC over AV1 and deprioritizes mcdn mirror
    q1080 = downloader.select_streams(catalog, quality="1080p", codec="auto", audio_quality="64k")
    assert q1080.video is not None and q1080.video.quality_id == 80 and q1080.video.codec == "avc"
    assert q1080.video.urls[0] == "https://upos-sz.bilivideo.com/1080_avc.m4s"
    assert q1080.audio is not None and q1080.audio.quality_id == 30216

    # 1080p + av1 picks AV1
    q1080_av1 = downloader.select_streams(catalog, quality="1080p", codec="av1")
    assert q1080_av1.video is not None and q1080_av1.video.codec == "av1"

    # 1080p + hevc unavailable -> falls back to AVC with warning
    q1080_hevc = downloader.select_streams(catalog, quality="1080p", codec="hevc")
    assert q1080_hevc.video is not None and q1080_hevc.video.codec == "avc"
    assert any("HEVC" in w for w in q1080_hevc.warnings)

    # hires & dolby opt-in
    hires = downloader.select_streams(catalog, quality="1080p", audio_quality="hires")
    assert hires.audio is not None and hires.audio.is_hires is True
    dolby = downloader.select_streams(catalog, quality="1080p", audio_quality="dolby")
    assert dolby.audio is not None and dolby.audio.is_dolby is True


def test_select_streams_quality_downgrade_warning():
    data = {
        "dash": {
            "video": [{"id": 64, "codecs": "avc1", "baseUrl": "https://cdn.test/720.m4s"}],
            "audio": [{"id": 30216, "baseUrl": "https://cdn.test/a64.m4s"}],
        }
    }
    catalog = downloader.extract_media_catalog(data)
    selected = downloader.select_streams(catalog, quality="4k")
    assert selected.video is not None and selected.video.quality_id == 64
    assert any("降级为 720P" in w for w in selected.warnings)


def test_extract_and_select_durl_fallback():
    data = {
        "quality": 64,
        "timelength": 60_000,
        "durl": [{"url": "https://cdn.test/video.flv", "backup_url": ["https://bak.test/video.flv"]}],
    }
    catalog = downloader.extract_media_catalog(data)
    assert catalog.stream_mode == "durl"
    selected = downloader.select_streams(catalog)
    assert selected.stream_mode == "durl"
    assert selected.durl_urls == ["https://cdn.test/video.flv", "https://bak.test/video.flv"]


# ===== Real muxing tests (PyAV + ffmpeg) =====


def _make_synthetic_video_and_audio_m4s(tmp_path: Path) -> tuple[Path, Path]:
    av = pytest.importorskip("av")
    from fractions import Fraction

    v_path = tmp_path / "video.m4s"
    a_path = tmp_path / "audio.m4s"

    # Synthetic fragmented MP4 video stream
    v_out = av.open(str(v_path), "w", format="mp4", options={"movflags": "frag_keyframe+empty_moov"})
    v_stream = v_out.add_stream("mpeg4", rate=Fraction(10, 1))
    v_stream.width = 64
    v_stream.height = 64
    v_stream.pix_fmt = "yuv420p"
    for i in range(10):
        vf = av.VideoFrame(64, 64, "yuv420p")
        vf.pts = i
        for pkt in v_stream.encode(vf):
            v_out.mux(pkt)
    for pkt in v_stream.encode(None):
        v_out.mux(pkt)
    v_out.close()

    # Synthetic fragmented MP4 AAC audio stream
    a_out = av.open(str(a_path), "w", format="mp4", options={"movflags": "frag_keyframe+empty_moov"})
    a_stream = a_out.add_stream("aac", rate=44100, layout="mono")
    af = av.AudioFrame(format="fltp", layout="mono", samples=1024)
    af.sample_rate = 44100
    af.planes[0].update(bytes(1024 * 4))
    for _ in range(20):
        for pkt in a_stream.encode(af):
            a_out.mux(pkt)
    for pkt in a_stream.encode(None):
        a_out.mux(pkt)
    a_out.close()

    return v_path, a_path


@pytest.mark.parametrize("fmt", ["mp4", "mkv"])
def test_mux_with_pyav_produces_valid_video_and_audio_container(tmp_path, fmt):
    av = pytest.importorskip("av")
    v_path, a_path = _make_synthetic_video_and_audio_m4s(tmp_path)
    out_path = tmp_path / f"muxed.{fmt}"

    downloader._mux_with_pyav(str(v_path), str(a_path), str(out_path), output_format=fmt)
    assert out_path.exists()

    probe = av.open(str(out_path))
    try:
        assert len(probe.streams.video) == 1
        assert len(probe.streams.audio) == 1
        assert probe.duration is not None and probe.duration > 0
    finally:
        probe.close()


def test_mux_with_ffmpeg_and_embedded_subtitle_if_installed(tmp_path):
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg not installed on PATH")
    av = pytest.importorskip("av")
    v_path, a_path = _make_synthetic_video_and_audio_m4s(tmp_path)
    srt_path = tmp_path / "sub.srt"
    srt_path.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello Bilibili\n\n", encoding="utf-8")
    out_path = tmp_path / "muxed_sub.mp4"

    downloader._mux_with_ffmpeg(
        ffmpeg_bin,
        str(v_path),
        str(a_path),
        str(out_path),
        output_format="mp4",
        subtitle_path=str(srt_path),
    )
    assert out_path.exists()

    probe = av.open(str(out_path))
    try:
        assert len(probe.streams.video) == 1
        assert len(probe.streams.audio) == 1
        assert len(probe.streams.subtitles) == 1
    finally:
        probe.close()


# ===== Subtitle export & part download orchestration =====


@pytest.mark.asyncio
async def test_export_subtitle_file_formats(tmp_path):
    raw_items = [{"from": 0.0, "to": 1.5, "content": "你好世界"}]
    with patch("bili_cli.client.get_video_subtitle", new_callable=AsyncMock, return_value=("你好世界", raw_items)):
        stem = str(tmp_path / "vid")
        srt_out, embed_srt = await downloader.export_subtitle_file("BV1ABcsztEcY", stem, subtitle_format="srt")
        assert srt_out is not None and srt_out.endswith(".srt")
        assert embed_srt == srt_out
        assert "00:00:00,000 --> 00:00:01,500" in Path(srt_out).read_text(encoding="utf-8")

        txt_out, embed_tmp = await downloader.export_subtitle_file(
            "BV1ABcsztEcY", stem, subtitle_format="txt", need_srt_for_embed=True
        )
        assert txt_out is not None and txt_out.endswith(".txt")
        assert embed_tmp is not None and embed_tmp.endswith("._embed.srt")


@pytest.mark.asyncio
async def test_download_video_part_skips_existing_when_not_overwrite(tmp_path):
    existing = tmp_path / "Test Video.mp4"
    existing.write_bytes(b"already-downloaded")

    res = await downloader.download_video_part(
        "BV1ABcsztEcY",
        title="Test Video",
        page=1,
        total_pages=1,
        cid=100,
        part_title="",
        expected_duration=120,
        out_dir=str(tmp_path),
        overwrite=False,
    )
    assert res.status == "skipped"
    assert res.size_bytes == len(b"already-downloaded")


@pytest.mark.asyncio
async def test_download_video_part_downloads_muxes_and_cleans_temp(tmp_path):
    catalog = downloader.extract_media_catalog(_sample_dash_playurl())

    async def fake_download(_urls, out_path, **_kwargs):
        Path(out_path).write_bytes(b"stream-bytes")
        return 12

    def fake_mux(_v, _a, out_path, **_kwargs):
        Path(out_path).write_bytes(b"muxed-mp4-bytes")
        return "ffmpeg"

    with patch("bili_cli.downloader.get_media_catalog", new_callable=AsyncMock, return_value=catalog), \
         patch("bili_cli.client.download_media_stream", side_effect=fake_download), \
         patch("bili_cli.downloader.mux_video_audio", side_effect=fake_mux):
        res = await downloader.download_video_part(
            "BV1ABcsztEcY",
            title="Demo Video",
            page=1,
            total_pages=1,
            cid=100,
            part_title="",
            expected_duration=180,
            out_dir=str(tmp_path),
            quality="1080p",
            codec="avc",
        )
        assert res.status == "downloaded"
        assert res.quality == "1080P"
        assert res.codec == "AVC"
        assert res.muxer == "ffmpeg"
        assert Path(res.output_path).exists()
        assert not (tmp_path / "Demo Video.video.m4s").exists()
        assert not (tmp_path / "Demo Video.audio.m4s").exists()


# ===== CLI tests =====


def test_download_requires_at_least_one_target(runner):
    with patch("bili_cli.commands.common.get_credential", return_value=None):
        result = runner.invoke(cli, ["download"])
        assert result.exit_code != 0
        assert "请提供至少一个" in result.output


def test_download_list_qualities_json(runner):
    catalog = downloader.extract_media_catalog(_sample_dash_playurl())
    info = {"title": "Qual Video", "duration": 180, "pages": [{"cid": 111, "part": "P1", "duration": 180}]}
    with patch("bili_cli.commands.common.get_credential", return_value=None), \
         patch("bili_cli.client.get_video_info", new_callable=AsyncMock, return_value=info), \
         patch("bili_cli.downloader.get_media_catalog", new_callable=AsyncMock, return_value=catalog):
        result = runner.invoke(cli, ["download", "BV1ABcsztEcY", "--list-qualities", "--json"])
        assert result.exit_code == 0
        payload = json.loads(result.output)
        assert payload["ok"] is True
        item = payload["data"]["items"][0]
        assert item["bvid"] == "BV1ABcsztEcY"
        assert len(item["video_streams"]) == 4
        assert len(item["audio_streams"]) == 4


def test_download_multipart_and_batch_from_file_continue_on_error(runner, tmp_path):
    batch_file = tmp_path / "list.txt"
    batch_file.write_text("BV1ABcsztEcY\nBV1GN796nEJ9\n", encoding="utf-8")

    info_ok = {
        "title": "Good Multi",
        "duration": 200,
        "pages": [
            {"cid": 1, "part": "Intro", "duration": 100},
            {"cid": 2, "part": "Main", "duration": 100},
        ],
    }

    async def fake_info(bvid, credential=None):
        if bvid == "BV1GN796nEJ9":
            raise BiliError("video deleted")
        return info_ok

    async def fake_download_part(bvid, **kwargs):
        return downloader.PartDownloadResult(
            bvid=bvid,
            page=kwargs["page"],
            total_pages=kwargs["total_pages"],
            title=kwargs["title"],
            part_title=kwargs["part_title"],
            status="downloaded",
            output_path=os.path.join(kwargs["out_dir"], f"{bvid}_P{kwargs['page']}.mp4"),
            quality="1080P",
            codec="AVC",
            size_bytes=2048,
            muxer="ffmpeg",
        )

    with patch("bili_cli.commands.common.get_credential", return_value=None), \
         patch("bili_cli.client.get_video_info", side_effect=fake_info), \
         patch("bili_cli.downloader.download_video_part", side_effect=fake_download_part):
        result = runner.invoke(
            cli,
            ["download", "-i", str(batch_file), "--all-pages", "--delay", "0", "-o", str(tmp_path), "--json"],
        )
        assert result.exit_code == 1
        payload = json.loads(result.output)
        assert payload["ok"] is False
        details = payload["error"]["details"]
        assert details["summary"] == {"total": 3, "downloaded": 2, "skipped": 0, "failed": 1}


def test_download_from_user_and_fav_targets(runner, tmp_path):
    mock_cred = MagicMock(sessdata="s")
    user_videos = [{"bvid": "BV1ABcsztEcY"}, {"bvid": "BV1GN796nEJ9"}]
    info = {"title": "Single", "duration": 60, "pages": [{"cid": 1, "part": "", "duration": 60}]}

    async def fake_download_part(bvid, **kwargs):
        return downloader.PartDownloadResult(
            bvid=bvid,
            page=1,
            total_pages=1,
            title="Single",
            part_title="",
            status="downloaded",
            output_path=os.path.join(kwargs["out_dir"], f"{bvid}.mp4"),
            quality="1080P",
            codec="AVC",
            size_bytes=1024,
            muxer="ffmpeg",
        )

    with patch("bili_cli.commands.common.get_credential", return_value=mock_cred), \
         patch("bili_cli.client.get_user_videos", new_callable=AsyncMock, return_value=user_videos) as mock_uv, \
         patch("bili_cli.client.get_video_info", new_callable=AsyncMock, return_value=info), \
         patch("bili_cli.downloader.download_video_part", side_effect=fake_download_part):
        result = runner.invoke(
            cli,
            ["download", "--from-user", "946974", "--max", "2", "--delay", "0", "-o", str(tmp_path), "--json"],
        )
        assert result.exit_code == 0
        payload = json.loads(result.output)
        assert payload["ok"] is True
        assert payload["data"]["summary"] == {"total": 2, "downloaded": 2, "skipped": 0, "failed": 0}
        mock_uv.assert_awaited_once_with(946974, count=2, credential=mock_cred)

    # Also test --from-fav pagination
    fav_page1 = {"medias": [{"bvid": "BV1ABcsztEcY"}], "has_more": True}
    fav_page2 = {"medias": [{"bvid": "BV1GN796nEJ9"}], "has_more": False}
    with patch("bili_cli.commands.common.get_credential", return_value=mock_cred), \
         patch("bili_cli.client.get_favorite_videos", new_callable=AsyncMock, side_effect=[fav_page1, fav_page2]), \
         patch("bili_cli.client.get_video_info", new_callable=AsyncMock, return_value=info), \
         patch("bili_cli.downloader.download_video_part", side_effect=fake_download_part):
        result = runner.invoke(
            cli,
            ["download", "--from-fav", "100", "--max", "5", "--delay", "0", "-o", str(tmp_path), "--json"],
        )
        assert result.exit_code == 0
        payload = json.loads(result.output)
        assert payload["data"]["summary"]["downloaded"] == 2


# ===== Collection (合集 / 视频列表) tests =====


def test_parse_collection_url_variants():
    r1 = downloader.parse_collection_url("https://space.bilibili.com/946974/lists/2046621?type=season")
    assert r1 == downloader.CollectionRef(kind="season", collection_id=2046621, uid=946974)

    r2 = downloader.parse_collection_url("https://space.bilibili.com/946974/lists/88888?type=series")
    assert r2 == downloader.CollectionRef(kind="series", collection_id=88888, uid=946974)

    r3 = downloader.parse_collection_url("https://space.bilibili.com/946974/lists/2046621")
    assert r3 == downloader.CollectionRef(kind="auto", collection_id=2046621, uid=946974)

    r4 = downloader.parse_collection_url("https://space.bilibili.com/946974/channel/collectiondetail?sid=2046621")
    assert r4 == downloader.CollectionRef(kind="season", collection_id=2046621, uid=946974)

    r5 = downloader.parse_collection_url("https://space.bilibili.com/946974/channel/seriesdetail?sid=88888")
    assert r5 == downloader.CollectionRef(kind="series", collection_id=88888, uid=946974)

    r6 = downloader.parse_collection_url("https://m.bilibili.com/space/946974/lists/2046621?type=season")
    assert r6 == downloader.CollectionRef(kind="season", collection_id=2046621, uid=946974)

    assert downloader.parse_collection_url("https://www.bilibili.com/video/BV1ABcsztEcY") is None
    assert downloader.parse_collection_url("BV1ABcsztEcY") is None


def test_build_part_output_stem_with_collection_subdir_and_prefix(tmp_path):
    stem = downloader.build_part_output_stem(
        str(tmp_path),
        title="第一集标题",
        page=1,
        total_pages=1,
        subdir="合集:样片日记",
        index_prefix="01_",
    )
    assert stem == os.path.join(str(tmp_path), "合集_样片日记", "01_第一集标题")


@pytest.mark.asyncio
async def test_get_collection_videos_paginates_and_respects_max_count():
    page1 = {
        "meta": {"title": "测试合集", "mid": 946974},
        "page": {"page_num": 1, "page_size": 100, "total": 3},
        "archives": [
            {"bvid": "BV1aaaaaaaa1", "aid": 1, "title": "Ep1", "duration": 60},
            {"bvid": "BV1aaaaaaaa2", "aid": 2, "title": "Ep2", "duration": 70},
        ],
    }
    page2 = {
        "meta": {"title": "测试合集", "mid": 946974},
        "page": {"page_num": 2, "page_size": 100, "total": 3},
        "archives": [
            {"bvid": "BV1aaaaaaaa3", "aid": 3, "title": "Ep3", "duration": 80},
        ],
    }

    with patch("bili_cli.client.channel_series.ChannelSeries") as MockCS:
        MockCS.return_value.get_meta = AsyncMock(return_value={"title": "测试合集", "mid": 946974})
        MockCS.return_value.get_videos = AsyncMock(side_effect=[page1, page2])

        res = await client.get_collection_videos(2046621, uid=946974, kind="season")
        assert res["title"] == "测试合集"
        assert [i["bvid"] for i in res["items"]] == ["BV1aaaaaaaa1", "BV1aaaaaaaa2"]

    with patch("bili_cli.client.channel_series.ChannelSeries") as MockCS:
        MockCS.return_value.get_meta = AsyncMock(return_value={"title": "测试合集", "mid": 946974})
        MockCS.return_value.get_videos = AsyncMock(return_value=page1)

        res_limited = await client.get_collection_videos(2046621, uid=None, kind="season", max_count=1)
        assert len(res_limited["items"]) == 1
        assert res_limited["items"][0]["bvid"] == "BV1aaaaaaaa1"


@pytest.mark.asyncio
async def test_get_collection_videos_auto_falls_back_to_series():
    series_page = {
        "meta": {"name": "我的系列", "mid": 123},
        "page": {"total": 1},
        "archives": [{"bvid": "BV1series001", "aid": 9, "title": "S1", "duration": 50}],
    }
    with patch("bili_cli.client.channel_series.ChannelSeries") as MockCS:
        MockCS.return_value.get_meta = AsyncMock(side_effect=[BiliError("not a season"), {"name": "我的系列", "mid": 123}])
        MockCS.return_value.get_videos = AsyncMock(return_value=series_page)

        res = await client.get_collection_videos(88888, uid=None, kind="auto")
        assert res["kind"] == "series"
        assert res["title"] == "我的系列"
        assert res["items"][0]["bvid"] == "BV1series001"


@pytest.mark.asyncio
async def test_get_video_collection_extracts_ugc_season_sections():
    info_with_season = {
        "bvid": "BV1ep1111111",
        "title": "Ep1",
        "ugc_season": {
            "id": 2046621,
            "title": "样片日记",
            "mid": 946974,
            "ep_count": 2,
            "sections": [
                {
                    "title": "正片",
                    "episodes": [
                        {"bvid": "BV1ep1111111", "title": "第一集", "arc": {"duration": 100}},
                        {"bvid": "BV1ep2222222", "title": "第二集", "arc": {"duration": 200}},
                    ],
                }
            ],
        },
    }
    with patch("bili_cli.client.get_video_info", new_callable=AsyncMock, return_value=info_with_season):
        res = await client.get_video_collection("BV1ep1111111")
        assert res["id"] == 2046621
        assert res["title"] == "样片日记"
        assert [ep["bvid"] for ep in res["items"]] == ["BV1ep1111111", "BV1ep2222222"]

    with patch("bili_cli.client.get_video_info", new_callable=AsyncMock, return_value={"title": "Solo"}):
        with pytest.raises(NotFoundError, match="不属于任何合集"):
            await client.get_video_collection("BV1solo11111")


def test_download_collection_url_and_flags(runner, tmp_path):
    col_data = {
        "id": 2046621,
        "kind": "season",
        "title": "样片日记",
        "uid": 946974,
        "total": 2,
        "items": [
            {"bvid": "BV1ABcsztEcY", "title": "Ep1", "duration": 60},
            {"bvid": "BV1GN796nEJ9", "title": "Ep2", "duration": 80},
        ],
    }
    info = {"title": "Ep", "duration": 60, "pages": [{"cid": 1, "part": "", "duration": 60}]}
    captured_calls: list[tuple[str, str, str]] = []

    async def fake_download_part(bvid, **kwargs):
        captured_calls.append((bvid, kwargs.get("subdir", ""), kwargs.get("index_prefix", "")))
        return downloader.PartDownloadResult(
            bvid=bvid,
            page=1,
            total_pages=1,
            title="Ep",
            part_title="",
            status="downloaded",
            output_path=os.path.join(kwargs["out_dir"], kwargs.get("subdir", ""), f"{kwargs.get('index_prefix', '')}{bvid}.mp4"),
            quality="1080P",
            codec="AVC",
            size_bytes=1024,
            muxer="ffmpeg",
        )

    # 1. Direct collection URL as positional argument
    with patch("bili_cli.commands.common.get_credential", return_value=None), \
         patch("bili_cli.client.get_collection_videos", new_callable=AsyncMock, return_value=col_data) as mock_col, \
         patch("bili_cli.client.get_video_info", new_callable=AsyncMock, return_value=info), \
         patch("bili_cli.downloader.download_video_part", side_effect=fake_download_part):
        result = runner.invoke(
            cli,
            [
                "download",
                "https://space.bilibili.com/946974/lists/2046621?type=season",
                "--delay",
                "0",
                "-o",
                str(tmp_path),
                "--json",
            ],
        )
        assert result.exit_code == 0
        payload = json.loads(result.output)
        assert payload["data"]["summary"] == {"total": 2, "downloaded": 2, "skipped": 0, "failed": 0}
        mock_col.assert_awaited_once_with(2046621, uid=946974, kind="season", max_count=None, credential=None)
        assert captured_calls == [
            ("BV1ABcsztEcY", "样片日记", "01_"),
            ("BV1GN796nEJ9", "样片日记", "02_"),
        ]

    # 2. BV ID + --collection flag
    captured_calls.clear()
    with patch("bili_cli.commands.common.get_credential", return_value=None), \
         patch("bili_cli.client.get_video_collection", new_callable=AsyncMock, return_value=col_data) as mock_vc, \
         patch("bili_cli.client.get_video_info", new_callable=AsyncMock, return_value=info), \
         patch("bili_cli.downloader.download_video_part", side_effect=fake_download_part):
        result = runner.invoke(
            cli,
            ["download", "BV1ABcsztEcY", "--collection", "--max", "2", "--delay", "0", "-o", str(tmp_path), "--json"],
        )
        assert result.exit_code == 0
        mock_vc.assert_awaited_once_with("BV1ABcsztEcY", max_count=2, credential=None)
        assert len(captured_calls) == 2

    # 3. --from-series numeric ID
    captured_calls.clear()
    with patch("bili_cli.commands.common.get_credential", return_value=None), \
         patch("bili_cli.client.get_collection_videos", new_callable=AsyncMock, return_value=col_data) as mock_ser, \
         patch("bili_cli.client.get_video_info", new_callable=AsyncMock, return_value=info), \
         patch("bili_cli.downloader.download_video_part", side_effect=fake_download_part):
        result = runner.invoke(
            cli,
            ["download", "--from-series", "88888", "--delay", "0", "-o", str(tmp_path), "--json"],
        )
        assert result.exit_code == 0
        mock_ser.assert_awaited_once_with(88888, uid=None, kind="series", max_count=None, credential=None)

