"""Tests for audio extraction command and client functions."""

import os
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner

from bili_cli import client
from bili_cli.cli import cli
from bili_cli.exceptions import BiliError, NetworkError


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def mock_video_info():
    return {
        "title": "Test Video",
        "duration": 120,
        "stat": {"view": 1000},
        "owner": {"name": "TestUP", "mid": 123},
    }


# ===== Client tests =====


@pytest.mark.asyncio
async def test_get_audio_url_dash():
    mock_download_data = {"dash": {"audio": [{"baseUrl": "https://example.com/audio.m4s"}]}}
    mock_stream = MagicMock()
    mock_stream.url = "https://example.com/audio.m4s"
    mock_stream.audio_quality = 30216

    with patch("bili_cli.client.video.Video") as MockVideo, \
         patch("bili_cli.client.video.VideoDownloadURLDataDetecter") as MockDetector:
        MockVideo.return_value.get_download_url = AsyncMock(return_value=mock_download_data)
        detector_instance = MockDetector.return_value
        detector_instance.check_flv_mp4_stream.return_value = False
        detector_instance.detect_best_streams.return_value = [None, mock_stream]

        url = await client.get_audio_url("BV1test12345")
        assert url == "https://example.com/audio.m4s"


@pytest.mark.asyncio
async def test_get_audio_url_no_stream_raises():
    mock_download_data = {}

    with patch("bili_cli.client.video.Video") as MockVideo, \
         patch("bili_cli.client.video.VideoDownloadURLDataDetecter") as MockDetector:
        MockVideo.return_value.get_download_url = AsyncMock(return_value=mock_download_data)
        detector_instance = MockDetector.return_value
        detector_instance.check_flv_mp4_stream.return_value = False
        detector_instance.detect_best_streams.return_value = [None, None]

        with pytest.raises(BiliError, match="无法获取音频流"):
            await client.get_audio_url("BV1test12345")


def test_split_audio_import_error():
    """split_audio should raise BiliError when PyAV is not installed."""
    import builtins

    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "av":
            raise ImportError("no av")
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=fake_import):
        with pytest.raises(BiliError, match="PyAV"):
            client.split_audio("/nonexistent", "/tmp/test_out", segment_seconds=25)


def test_split_audio_invalid_segment_seconds():
    with patch.dict("sys.modules", {"av": MagicMock()}):
        with pytest.raises(BiliError, match="segment_seconds 必须大于 0"):
            client.split_audio("/nonexistent", "/tmp/test_out", segment_seconds=0)


@pytest.mark.asyncio
async def test_download_audio_streams_chunks_to_file():
    content = [b"abc", b"defgh", b""]

    class FakeContent:
        async def iter_chunked(self, _size):
            for c in content:
                yield c

    class FakeResponse:
        status = 200
        content = FakeContent()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def get(self, _url, headers=None):
            return FakeResponse()

    with patch("bili_cli.client.aiohttp.ClientSession", FakeSession):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "a.m4a")
            n = await client.download_audio("https://example.com/audio.m4s", path)
            assert n == 8
            with open(path, "rb") as f:
                assert f.read() == b"abcdefgh"


# ===== CLI command tests =====


def test_audio_invalid_bvid(runner):
    result = runner.invoke(cli, ["audio", "invalid"])
    assert result.exit_code != 0


def test_audio_invalid_segment_range(runner):
    result = runner.invoke(cli, ["audio", "BV1test12345", "--segment", "2"])
    assert result.exit_code != 0


def test_audio_no_split_downloads_full(runner, mock_video_info):
    stream = client.AudioStreamInfo(urls=["https://example.com/audio.m4s"], stream_type="dash_audio")
    with patch("bili_cli.commands.common.get_credential", return_value=None), \
         patch("bili_cli.client.extract_bvid", return_value="BV1test12345"), \
         patch("bili_cli.client.get_video_info", new_callable=AsyncMock, return_value=mock_video_info), \
         patch("bili_cli.client.get_audio_stream_info", new_callable=AsyncMock, return_value=stream) as mock_info, \
         patch("bili_cli.client.download_audio", new_callable=AsyncMock, return_value=1024 * 1024) as mock_dl:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(cli, ["audio", "BV1test12345", "--no-split", "-o", tmpdir])
            assert result.exit_code == 0
            assert "音频已保存" in result.output
            mock_info.assert_awaited_once_with("BV1test12345", credential=None, page=1, max_quality=None)
            mock_dl.assert_awaited_once()


def test_audio_split_mode(runner, mock_video_info):
    stream = client.AudioStreamInfo(urls=["https://example.com/audio.m4s"], stream_type="dash_audio")
    with tempfile.TemporaryDirectory() as tmpdir:
        seg_paths = [os.path.join(tmpdir, "seg_000.wav"), os.path.join(tmpdir, "seg_001.wav")]
        with patch("bili_cli.commands.common.get_credential", return_value=None), \
             patch("bili_cli.client.extract_bvid", return_value="BV1test12345"), \
             patch("bili_cli.client.get_video_info", new_callable=AsyncMock, return_value=mock_video_info), \
             patch("bili_cli.client.get_audio_stream_info", new_callable=AsyncMock, return_value=stream) as mock_info, \
             patch("bili_cli.client.download_audio", new_callable=AsyncMock, return_value=5 * 1024 * 1024), \
             patch("bili_cli.client.split_audio", return_value=seg_paths) as mock_split, \
             patch("bili_cli.commands.audio.os.path.getsize", return_value=960000), \
             patch("bili_cli.commands.audio.os.path.exists", return_value=True), \
             patch("bili_cli.commands.audio.os.unlink"):
            result = runner.invoke(cli, ["audio", "BV1test12345", "--segment", "25", "-o", tmpdir])
            assert result.exit_code == 0
            assert "切分完成: 2 段" in result.output
            mock_info.assert_awaited_once_with("BV1test12345", credential=None, page=1, max_quality=30216)
            mock_split.assert_called_once()


def test_audio_api_error_returns_nonzero(runner):
    with patch("bili_cli.commands.common.get_credential", return_value=None), \
         patch("bili_cli.client.extract_bvid", return_value="BV1test12345"), \
         patch("bili_cli.client.get_video_info", new_callable=AsyncMock, side_effect=Exception("api down")):
        result = runner.invoke(cli, ["audio", "BV1test12345"])
        assert result.exit_code != 0
        assert "获取视频信息" in result.output


def test_audio_download_error_returns_nonzero(runner, mock_video_info):
    stream = client.AudioStreamInfo(urls=["https://example.com/audio.m4s"], stream_type="dash_audio")
    with patch("bili_cli.commands.common.get_credential", return_value=None), \
         patch("bili_cli.client.extract_bvid", return_value="BV1test12345"), \
         patch("bili_cli.client.get_video_info", new_callable=AsyncMock, return_value=mock_video_info), \
         patch("bili_cli.client.get_audio_stream_info", new_callable=AsyncMock, return_value=stream), \
         patch("bili_cli.client.download_audio", new_callable=AsyncMock, side_effect=NetworkError("timeout")):
        result = runner.invoke(cli, ["audio", "BV1test12345", "--no-split"])
        assert result.exit_code != 0
        assert "下载音频" in result.output


# ===== Regression tests for #23, #36, #16 =====


@pytest.mark.asyncio
async def test_get_audio_urls_ignores_unknown_video_codecs_issue_23():
    """#23: unknown video codecs in DASH must never crash audio stream selection."""
    mock_download_data = {
        "timelength": 699000,
        "dash": {
            "video": [
                {"id": 120, "codecs": "unknown.new.codec.99", "baseUrl": "https://cdn.example/v.m4s"},
            ],
            "audio": [
                {
                    "id": 30216,
                    "bandwidth": 65000,
                    "baseUrl": "https://mcdn.bilivideo.cn/audio64.m4s",
                    "backupUrl": ["https://upos-sz-mirror.bilivideo.com/audio64.m4s"],
                },
                {
                    "id": 30280,
                    "bandwidth": 192000,
                    "baseUrl": "https://upos-sz-mirror.bilivideo.com/audio192.m4s",
                },
            ],
        },
    }

    with patch("bili_cli.client.video.Video") as MockVideo:
        MockVideo.return_value.get_download_url = AsyncMock(return_value=mock_download_data)
        info_64k = await client.get_audio_stream_info("BV1GN796nEJ9", max_quality=30216)
        # Non-mcdn mirror should be prioritized before mcdn
        assert info_64k.urls == [
            "https://upos-sz-mirror.bilivideo.com/audio64.m4s",
            "https://mcdn.bilivideo.cn/audio64.m4s",
        ]
        assert info_64k.quality_id == 30216
        assert info_64k.timelength_ms == 699000

        info_best = await client.get_audio_stream_info("BV1GN796nEJ9", max_quality=None)
        assert info_best.urls == ["https://upos-sz-mirror.bilivideo.com/audio192.m4s"]
        assert info_best.quality_id == 30280


@pytest.mark.asyncio
async def test_get_audio_urls_falls_back_when_only_higher_quality_available():
    mock_download_data = {
        "dash": {
            "audio": [
                {"id": 30232, "bandwidth": 132000, "baseUrl": "https://cdn.example/132k.m4s"},
                {"id": 30280, "bandwidth": 192000, "baseUrl": "https://cdn.example/192k.m4s"},
            ]
        }
    }
    with patch("bili_cli.client.video.Video") as MockVideo:
        MockVideo.return_value.get_download_url = AsyncMock(return_value=mock_download_data)
        url = await client.get_audio_url("BV1test12345", max_quality=30216)
        assert url == "https://cdn.example/132k.m4s"


@pytest.mark.asyncio
async def test_get_audio_stream_info_supports_multipart_page():
    mock_download_data = {"dash": {"audio": [{"id": 30216, "baseUrl": "https://cdn.example/p2.m4s"}]}}
    with patch("bili_cli.client.video.Video") as MockVideo:
        MockVideo.return_value.get_pages = AsyncMock(return_value=[{"cid": 111}, {"cid": 222}])
        MockVideo.return_value.get_download_url = AsyncMock(return_value=mock_download_data)
        info = await client.get_audio_stream_info("BV1test12345", page=2)
        assert info.urls == ["https://cdn.example/p2.m4s"]
        MockVideo.return_value.get_download_url.assert_awaited_once_with(cid=222)


@pytest.mark.asyncio
async def test_download_audio_sends_range_accepts_206_and_falls_back_from_567():
    """#36: Range header + HTTP 206 support + fallback from HTTP 567 mirror."""
    seen_requests: list[tuple[str, dict]] = []

    class FakeContent:
        def __init__(self, chunks):
            self._chunks = chunks

        async def iter_chunked(self, _size):
            for c in self._chunks:
                yield c

    class FakeResponse:
        def __init__(self, status, chunks=(), headers=None):
            self.status = status
            self.content = FakeContent(chunks)
            self.headers = headers or {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def get(self, url, headers=None):
            seen_requests.append((url, dict(headers or {})))
            if "bad-cdn" in url:
                return FakeResponse(status=567)
            return FakeResponse(
                status=206,
                chunks=[b"hello", b"world"],
                headers={"Content-Range": "bytes 0-9/10", "Content-Length": "10"},
            )

    with patch("bili_cli.client.aiohttp.ClientSession", FakeSession):
        with tempfile.TemporaryDirectory() as td:
            out_path = os.path.join(td, "audio.m4a")
            total = await client.download_audio(
                ["https://bad-cdn.example/a.m4s", "https://good-cdn.example/a.m4s"],
                out_path,
            )
            assert total == 10
            with open(out_path, "rb") as f:
                assert f.read() == b"helloworld"
            assert seen_requests[0][1]["Range"] == "bytes=0-"
            assert seen_requests[1][1]["Range"] == "bytes=0-"


@pytest.mark.asyncio
async def test_download_audio_resumes_truncated_stream_issue_16():
    """#16: truncated HTTP 206 stream must resume via Range until full length is downloaded."""
    requested_ranges: list[str] = []

    class FakeContent:
        def __init__(self, chunks):
            self._chunks = chunks

        async def iter_chunked(self, _size):
            for c in self._chunks:
                yield c

    class FakeResponse:
        def __init__(self, status, chunks, headers):
            self.status = status
            self.content = FakeContent(chunks)
            self.headers = headers

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def get(self, _url, headers=None):
            rng = (headers or {}).get("Range", "")
            requested_ranges.append(rng)
            if rng == "bytes=0-":
                # Server claims 10 bytes total but cuts off after 4 bytes
                return FakeResponse(
                    status=206,
                    chunks=[b"0123"],
                    headers={"Content-Range": "bytes 0-9/10", "Content-Length": "10"},
                )
            if rng == "bytes=4-":
                return FakeResponse(
                    status=206,
                    chunks=[b"456789"],
                    headers={"Content-Range": "bytes 4-9/10", "Content-Length": "6"},
                )
            raise AssertionError(f"Unexpected range: {rng}")

    with patch("bili_cli.client.aiohttp.ClientSession", FakeSession):
        with tempfile.TemporaryDirectory() as td:
            out_path = os.path.join(td, "full.m4a")
            total = await client.download_audio("https://cdn.example/a.m4s", out_path)
            assert total == 10
            assert requested_ranges == ["bytes=0-", "bytes=4-"]
            with open(out_path, "rb") as f:
                assert f.read() == b"0123456789"


@pytest.mark.asyncio
async def test_download_audio_raises_and_cleans_up_when_permanently_truncated():
    class FakeContent:
        async def iter_chunked(self, _size):
            yield b"0123"

    class FakeResponse:
        status = 206
        content = FakeContent()
        headers = {"Content-Range": "bytes 0-9/10", "Content-Length": "10"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def get(self, _url, headers=None):
            return FakeResponse()

    with patch("bili_cli.client.aiohttp.ClientSession", FakeSession), \
         patch("bili_cli.client.asyncio.sleep", new_callable=AsyncMock):
        with tempfile.TemporaryDirectory() as td:
            out_path = os.path.join(td, "incomplete.m4a")
            with pytest.raises(NetworkError, match="下载不完整"):
                await client.download_audio("https://cdn.example/a.m4s", out_path)
            assert not os.path.exists(out_path)
            assert not os.path.exists(f"{out_path}.part")


def test_remux_to_m4a_converts_fragmented_m4s_to_valid_m4a(tmp_path):
    av = pytest.importorskip("av")
    raw_m4s = tmp_path / "raw.m4s"
    out_m4a = tmp_path / "out.m4a"

    writer = av.open(str(raw_m4s), "w", format="mp4", options={"movflags": "frag_keyframe+empty_moov"})
    stream = writer.add_stream("aac", rate=44100, layout="mono")
    frame = av.AudioFrame(format="fltp", layout="mono", samples=1024)
    frame.sample_rate = 44100
    frame.planes[0].update(bytes(1024 * 4))
    for _ in range(15):
        for pkt in stream.encode(frame):
            writer.mux(pkt)
    for pkt in stream.encode(None):
        writer.mux(pkt)
    writer.close()

    assert client.remux_to_m4a(str(raw_m4s), str(out_m4a)) is True
    assert out_m4a.exists()
    reader = av.open(str(out_m4a))
    try:
        assert len(reader.streams.audio) == 1
        assert reader.duration is not None and reader.duration > 0
    finally:
        reader.close()


def test_audio_warns_on_short_preview_stream_and_parses_url_page(runner):
    info = {
        "title": "Long Video",
        "duration": 1800,
        "pages": [{"duration": 900}, {"duration": 1200}],
    }
    stream = client.AudioStreamInfo(
        urls=["https://example.com/p2.m4s"],
        stream_type="dash_audio",
        timelength_ms=180_000,
        is_preview=True,
    )
    with patch("bili_cli.commands.common.get_credential", return_value=None), \
         patch("bili_cli.client.get_video_info", new_callable=AsyncMock, return_value=info), \
         patch("bili_cli.client.get_audio_stream_info", new_callable=AsyncMock, return_value=stream) as mock_info, \
         patch("bili_cli.client.download_audio", new_callable=AsyncMock, return_value=1024):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(
                cli,
                ["audio", "https://www.bilibili.com/video/BV1ABcsztEcY?p=2", "--no-split", "-o", tmpdir],
            )
            assert result.exit_code == 0
            assert "试看流" in result.output
            assert "[P2]" in result.output
            mock_info.assert_awaited_once_with("BV1ABcsztEcY", credential=None, page=2, max_quality=None)
