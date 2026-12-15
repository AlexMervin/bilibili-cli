"""Tests for auth module."""

import asyncio
import json
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from bilibili_api.exceptions import (
    CredentialNoSessdataException,
    NetworkException,
    ResponseCodeException,
)
from bilibili_api.login_v2 import QrCodeLoginChannel, QrCodeLoginEvents
from bilibili_api.utils.network import Credential

from bili_cli.auth import (
    _extract_browser_credential,
    _get_qr_terminal_output,
    _is_credential_stale,
    _load_saved_credential,
    _poll_web_qr_login,
    _render_compact_qr,
    _supports_unicode_half_blocks,
    _validate_credential,
    clear_credential,
    credential_from_cookies,
    get_credential,
    import_credential,
    parse_cookie_file,
    parse_cookie_string,
    parse_netscape_cookies,
    qr_login,
    save_credential,
)


def test_load_missing_file(tmp_path):
    with patch("bili_cli.auth.CREDENTIAL_FILE", tmp_path / "nope.json"):
        assert _load_saved_credential() is None


def test_save_and_load(tmp_path):
    cred_file = tmp_path / "cred.json"
    with patch("bili_cli.auth.CREDENTIAL_FILE", cred_file), \
         patch("bili_cli.auth.CONFIG_DIR", tmp_path):
        cred = Credential(
            sessdata="test_sess", bili_jct="test_jct",
            buvid3="buvid3_val", buvid4="buvid4_val", dedeuserid="12345",
        )
        save_credential(cred)

        # File should exist with correct permissions
        assert cred_file.exists()

        # Load it back
        loaded = _load_saved_credential()
        assert loaded is not None
        assert loaded.sessdata == "test_sess"
        assert loaded.bili_jct == "test_jct"
        assert loaded.buvid3 == "buvid3_val"
        assert loaded.buvid4 == "buvid4_val"
        assert loaded.dedeuserid == "12345"


def test_save_creates_directory(tmp_path):
    new_dir = tmp_path / "new_config"
    cred_file = new_dir / "cred.json"
    with patch("bili_cli.auth.CREDENTIAL_FILE", cred_file), \
         patch("bili_cli.auth.CONFIG_DIR", new_dir):
        cred = Credential(sessdata="s", bili_jct="j")
        save_credential(cred)
        assert new_dir.exists()
        assert cred_file.exists()


def test_load_corrupt_file(tmp_path):
    cred_file = tmp_path / "bad.json"
    cred_file.write_text("not json at all")
    with patch("bili_cli.auth.CREDENTIAL_FILE", cred_file):
        assert _load_saved_credential() is None


def test_load_empty_sessdata(tmp_path):
    cred_file = tmp_path / "empty.json"
    cred_file.write_text(json.dumps({"sessdata": "", "bili_jct": "x"}))
    with patch("bili_cli.auth.CREDENTIAL_FILE", cred_file):
        assert _load_saved_credential() is None


def test_clear_credential(tmp_path):
    cred_file = tmp_path / "cred.json"
    cred_file.write_text("{}")
    with patch("bili_cli.auth.CREDENTIAL_FILE", cred_file):
        clear_credential()
        assert not cred_file.exists()


def test_clear_credential_nonexistent(tmp_path):
    with patch("bili_cli.auth.CREDENTIAL_FILE", tmp_path / "nope.json"):
        # Should not raise
        clear_credential()


def test_validate_valid_credential():
    with patch("bilibili_api.user.get_self_info", new_callable=AsyncMock, return_value={"mid": 1}):
        cred = Credential(sessdata="valid")
        assert _validate_credential(cred) is True


def test_validate_expired_credential():
    with patch(
        "bilibili_api.user.get_self_info",
        new_callable=AsyncMock,
        side_effect=ResponseCodeException(-101, "账号未登录"),
    ):
        cred = Credential(sessdata="expired")
        assert _validate_credential(cred) is False


def test_validate_csrf_expired_credential():
    with patch(
        "bilibili_api.user.get_self_info",
        new_callable=AsyncMock,
        side_effect=ResponseCodeException(-111, "csrf校验失败"),
    ):
        cred = Credential(sessdata="expired")
        assert _validate_credential(cred) is False


def test_validate_missing_sessdata_exception_returns_false():
    with patch(
        "bilibili_api.user.get_self_info",
        new_callable=AsyncMock,
        side_effect=CredentialNoSessdataException(),
    ):
        cred = Credential(sessdata="expired")
        assert _validate_credential(cred) is False


def test_validate_network_error_returns_none():
    with patch("bilibili_api.user.get_self_info", new_callable=AsyncMock, side_effect=NetworkException(-1, "timeout")):
        cred = Credential(sessdata="valid")
        assert _validate_credential(cred) is None


@pytest.mark.parametrize(
    "exc",
    [
        asyncio.TimeoutError(),
        aiohttp.ClientError("tls handshake timeout"),
        ResponseCodeException(-412, "风控拦截"),
        RuntimeError("unexpected transient failure"),
    ],
)
def test_validate_indeterminate_errors_return_none_and_preserve_credential(exc):
    saved = Credential(sessdata="valid", bili_jct="jct")
    with patch("bilibili_api.user.get_self_info", new_callable=AsyncMock, side_effect=exc):
        assert _validate_credential(saved) is None

    with patch("bili_cli.auth._load_saved_credential", return_value=saved), \
         patch("bilibili_api.user.get_self_info", new_callable=AsyncMock, side_effect=exc), \
         patch("bili_cli.auth.clear_credential") as mock_clear:
        cred = get_credential()
        assert cred is saved
        mock_clear.assert_not_called()


def test_validate_credential_requires_bili_jct_for_write():
    with patch("bilibili_api.user.get_self_info", new_callable=AsyncMock, return_value={"mid": 1}):
        cred = Credential(sessdata="valid", bili_jct="")
        assert _validate_credential(cred, require_write=True) is False


def test_get_credential_uses_saved_when_valid():
    saved = Credential(sessdata="saved", bili_jct="jct")
    with patch("bili_cli.auth._load_saved_credential", return_value=saved), \
         patch("bili_cli.auth._validate_credential", return_value=True) as mock_validate, \
         patch("bili_cli.auth._extract_browser_credential") as mock_extract:
        cred = get_credential()
        assert cred is saved
        mock_validate.assert_called_once_with(saved, require_write=False)
        mock_extract.assert_not_called()


def test_get_credential_falls_back_to_browser_and_saves():
    browser = Credential(sessdata="browser", bili_jct="jct")
    with patch("bili_cli.auth._load_saved_credential", return_value=None), \
         patch("bili_cli.auth._extract_browser_credential", return_value=browser), \
         patch("bili_cli.auth._validate_credential", return_value=True), \
         patch("bili_cli.auth.save_credential") as mock_save:
        cred = get_credential()
        assert cred is browser
        mock_save.assert_called_once_with(browser)


def test_get_credential_keeps_saved_on_validation_network_error():
    saved = Credential(sessdata="saved", bili_jct="jct")
    with patch("bili_cli.auth._load_saved_credential", return_value=saved), \
         patch("bili_cli.auth._validate_credential", return_value=None), \
         patch("bili_cli.auth.clear_credential") as mock_clear, \
         patch("bili_cli.auth._extract_browser_credential") as mock_extract:
        cred = get_credential()
        assert cred is saved
        mock_clear.assert_not_called()
        mock_extract.assert_not_called()


def test_get_credential_clears_expired_saved_and_returns_none_when_browser_invalid():
    saved = Credential(sessdata="saved", bili_jct="jct")
    browser = Credential(sessdata="browser", bili_jct="jct")
    with patch("bili_cli.auth._load_saved_credential", return_value=saved), \
         patch("bili_cli.auth._extract_browser_credential", return_value=browser), \
         patch("bili_cli.auth._validate_credential", side_effect=[False, False]), \
         patch("bili_cli.auth.clear_credential") as mock_clear, \
         patch("bili_cli.auth.save_credential") as mock_save:
        cred = get_credential()
        assert cred is None
        mock_clear.assert_called_once()
        mock_save.assert_not_called()


def test_get_credential_optional_uses_saved_without_validation():
    saved = Credential(sessdata="saved", bili_jct="jct")
    with patch("bili_cli.auth._load_saved_credential", return_value=saved), \
         patch("bili_cli.auth._validate_credential") as mock_validate, \
         patch("bili_cli.auth._extract_browser_credential") as mock_extract:
        cred = get_credential(mode="optional")
        assert cred is saved
        mock_validate.assert_not_called()
        mock_extract.assert_not_called()


def test_get_credential_write_rejects_missing_bili_jct():
    saved = Credential(sessdata="saved", bili_jct="")
    with patch("bili_cli.auth._load_saved_credential", return_value=saved), \
         patch("bili_cli.auth._extract_browser_credential", return_value=None), \
         patch("bili_cli.auth.clear_credential") as mock_clear:
        cred = get_credential(mode="write")
        assert cred is None
        mock_clear.assert_not_called()


def test_extract_browser_credential_timeout_returns_none():
    with patch("bili_cli.auth.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="x", timeout=1)):
        assert _extract_browser_credential() is None


def test_extract_browser_credential_bad_json_returns_none():
    fake = SimpleNamespace(returncode=0, stdout="not-json", stderr="")
    with patch("bili_cli.auth.subprocess.run", return_value=fake):
        assert _extract_browser_credential() is None


def test_extract_browser_credential_empty_output_returns_none():
    fake = SimpleNamespace(returncode=0, stdout="   ", stderr="")
    with patch("bili_cli.auth.subprocess.run", return_value=fake):
        assert _extract_browser_credential() is None


def test_render_compact_qr_returns_multiline_text():
    with patch("bili_cli.auth.shutil.get_terminal_size", return_value=SimpleNamespace(columns=200, lines=24)):
        rendered = _render_compact_qr("https://example.com")
    assert rendered is not None
    assert "\n" in rendered
    assert any(ch in rendered for ch in "▀▄█")


def test_render_compact_qr_returns_none_when_terminal_too_narrow():
    with patch("bili_cli.auth.shutil.get_terminal_size", return_value=SimpleNamespace(columns=1, lines=24)):
        assert _render_compact_qr("https://example.com") is None


def test_supports_unicode_half_blocks_with_utf8():
    with patch("bili_cli.auth.sys.stdout", SimpleNamespace(encoding="utf-8")):
        assert _supports_unicode_half_blocks() is True


def test_supports_unicode_half_blocks_with_non_unicode_encoding():
    with patch("bili_cli.auth.sys.stdout", SimpleNamespace(encoding="cp1252")):
        assert _supports_unicode_half_blocks() is False


def test_get_qr_terminal_output_falls_back_when_private_qr_link_missing():
    class DummyLogin:
        def get_qrcode_terminal(self):
            return "DEFAULT_QR"

    assert _get_qr_terminal_output(DummyLogin()) == "DEFAULT_QR"


def test_get_qr_terminal_output_falls_back_when_unicode_not_supported():
    class DummyLogin:
        _QrCodeLogin__qr_link = "https://example.com"

        def get_qrcode_terminal(self):
            return "DEFAULT_QR"

    with patch("bili_cli.auth._supports_unicode_half_blocks", return_value=False):
        assert _get_qr_terminal_output(DummyLogin()) == "DEFAULT_QR"


def test_get_qr_terminal_output_falls_back_when_compact_render_returns_none():
    class DummyLogin:
        _QrCodeLogin__qr_link = "https://example.com"

        def get_qrcode_terminal(self):
            return "DEFAULT_QR"

    with patch("bili_cli.auth._supports_unicode_half_blocks", return_value=True), \
         patch("bili_cli.auth._render_compact_qr", return_value=None):
        assert _get_qr_terminal_output(DummyLogin()) == "DEFAULT_QR"


def test_get_qr_terminal_output_prefers_compact_rendering_when_available():
    class DummyLogin:
        _QrCodeLogin__qr_link = "https://example.com"

        def get_qrcode_terminal(self):
            return "DEFAULT_QR"

    with patch("bili_cli.auth._supports_unicode_half_blocks", return_value=True), \
         patch("bili_cli.auth._render_compact_qr", return_value="COMPACT_QR"):
        assert _get_qr_terminal_output(DummyLogin()) == "COMPACT_QR"


def test_save_credential_rejects_empty_sessdata(tmp_path):
    cred_file = tmp_path / "cred.json"
    with patch("bili_cli.auth.CREDENTIAL_FILE", cred_file), \
         patch("bili_cli.auth.CONFIG_DIR", tmp_path):
        with pytest.raises(ValueError, match="SESSDATA"):
            save_credential(Credential(sessdata="", bili_jct="jct"))
        assert not cred_file.exists()


def test_credential_ttl_can_be_disabled_via_env(tmp_path, monkeypatch):
    cred_file = tmp_path / "cred.json"
    cred_file.write_text(json.dumps({"sessdata": "s", "saved_at": time.time() - 30 * 86400}), encoding="utf-8")
    with patch("bili_cli.auth.CREDENTIAL_FILE", cred_file):
        assert _is_credential_stale() is True
        monkeypatch.setenv("BILI_CREDENTIAL_TTL_DAYS", "0")
        assert _is_credential_stale() is False
        monkeypatch.setenv("BILI_CREDENTIAL_TTL_DAYS", "60")
        assert _is_credential_stale() is False


def test_parse_cookie_string_preserves_encoded_sessdata():
    raw = "Cookie: SESSDATA=12345%2C1750000000%2Cabc*12; bili_jct=csrf123; DedeUserID=9988; buvid3=B3-VAL"
    parsed = parse_cookie_string(raw)
    cred = credential_from_cookies(parsed)
    assert cred.sessdata == "12345%2C1750000000%2Cabc*12"
    assert cred.bili_jct == "csrf123"
    assert cred.dedeuserid == "9988"
    assert cred.buvid3 == "B3-VAL"


def test_parse_netscape_cookies_and_file(tmp_path):
    content = "\n".join([
        "# Netscape HTTP Cookie File",
        ".example.com\tTRUE\t/\tTRUE\t0\tSESSDATA\twrong",
        "#HttpOnly_.bilibili.com\tTRUE\t/\tTRUE\t1999999999\tSESSDATA\tgood%2Csess",
        ".bilibili.com\tTRUE\t/\tFALSE\t1999999999\tbili_jct\tjct999",
        ".bilibili.com\tTRUE\t/\tFALSE\t1999999999\tDedeUserID\t42",
    ])
    parsed = parse_netscape_cookies(content)
    assert parsed["SESSDATA"] == "good%2Csess"
    assert parsed["bili_jct"] == "jct999"
    assert parsed["DedeUserID"] == "42"

    cookie_file = tmp_path / "cookies.txt"
    cookie_file.write_text(content, encoding="utf-8")
    from_file = parse_cookie_file(cookie_file)
    assert from_file["SESSDATA"] == "good%2Csess"


@pytest.mark.asyncio
async def test_import_credential_validates_enriches_buvid_and_saves(tmp_path):
    cred_file = tmp_path / "cred.json"
    with patch("bili_cli.auth.CREDENTIAL_FILE", cred_file), \
         patch("bili_cli.auth.CONFIG_DIR", tmp_path), \
         patch("bili_cli.auth._fetch_buvid_cookies", new_callable=AsyncMock, return_value=("B3", "B4")), \
         patch("bilibili_api.user.get_self_info", new_callable=AsyncMock, return_value={"mid": 42}):
        cred = await import_credential(cookie_str="SESSDATA=ok%2Csess; bili_jct=jct1; DedeUserID=42")
        assert cred.sessdata == "ok%2Csess"
        assert cred.buvid3 == "B3"
        assert cred.buvid4 == "B4"
        assert cred_file.exists()


@pytest.mark.asyncio
async def test_import_credential_rejects_expired_cookie(tmp_path):
    cred_file = tmp_path / "cred.json"
    with patch("bili_cli.auth.CREDENTIAL_FILE", cred_file), \
         patch("bili_cli.auth.CONFIG_DIR", tmp_path), \
         patch("bili_cli.auth._fetch_buvid_cookies", new_callable=AsyncMock, return_value=("", "")), \
         patch(
             "bilibili_api.user.get_self_info",
             new_callable=AsyncMock,
             side_effect=ResponseCodeException(-101, "账号未登录"),
         ):
        with pytest.raises(RuntimeError, match="凭证已失效"):
            await import_credential(sessdata="dead_sess")
        assert not cred_file.exists()


class _FakeHeaders:
    def __init__(self, set_cookies=None):
        self._set_cookies = list(set_cookies or [])

    def getall(self, name, default=None):
        if name.lower() == "set-cookie":
            return list(self._set_cookies)
        return default if default is not None else []


class _FakeQRResponse:
    def __init__(self, payload=None, set_cookies=None, status=200, history=None):
        self._payload = payload or {}
        self.headers = _FakeHeaders(set_cookies)
        self.cookies = {}
        self.status = status
        self.history = tuple(history or [])

    def raise_for_status(self):
        return None

    async def json(self, content_type=None):
        return self._payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


@pytest.mark.asyncio
async def test_poll_web_qr_login_follows_crossdomain_set_cookie():
    poll_resp = _FakeQRResponse(
        payload={
            "code": 0,
            "data": {
                "code": 0,
                "url": "https://passport.biligame.com/x/passport-login/web/crossDomain?ticket=abc",
                "refresh_token": "ref_tok",
            },
        }
    )
    cross_resp = _FakeQRResponse(
        set_cookies=[
            "SESSDATA=cross%2Csess; Domain=.bilibili.com; Path=/; HttpOnly",
            "bili_jct=cross_jct; Domain=.bilibili.com; Path=/",
            "DedeUserID=777; Domain=.bilibili.com; Path=/",
        ]
    )
    spi_resp = _FakeQRResponse(payload={"code": 0, "data": {"b_3": "SPI_B3", "b_4": "SPI_B4"}})

    class FakeSession:
        def __init__(self, *args, **kwargs):
            self.cookie_jar = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def get(self, url, **kwargs):
            if "qrcode/poll" in url:
                return poll_resp
            if "crossDomain" in url:
                return cross_resp
            if "finger/spi" in url:
                return spi_resp
            raise AssertionError(f"Unexpected URL: {url}")

    with patch("bili_cli.auth.aiohttp.ClientSession", FakeSession):
        state, cred = await _poll_web_qr_login("qr_key_123")
        assert state == QrCodeLoginEvents.DONE
        assert cred is not None
        assert cred.sessdata == "cross%2Csess"
        assert cred.bili_jct == "cross_jct"
        assert cred.dedeuserid == "777"
        assert cred.ac_time_value == "ref_tok"
        assert cred.buvid3 == "SPI_B3"
        assert cred.buvid4 == "SPI_B4"


@pytest.mark.asyncio
async def test_poll_web_qr_login_raises_when_sessdata_missing():
    poll_resp = _FakeQRResponse(
        payload={"code": 0, "data": {"code": 0, "url": "https://passport.biligame.com/crossDomain?t=1", "refresh_token": "r"}}
    )
    cross_resp = _FakeQRResponse(set_cookies=[])

    class FakeSession:
        def __init__(self, *args, **kwargs):
            self.cookie_jar = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def get(self, url, **kwargs):
            return poll_resp if "qrcode/poll" in url else cross_resp

    with patch("bili_cli.auth.aiohttp.ClientSession", FakeSession):
        with pytest.raises(RuntimeError, match="未能提取到 SESSDATA"):
            await _poll_web_qr_login("qr_key_empty")


@pytest.mark.asyncio
async def test_qr_login_tv_channel_rejects_empty_sessdata():
    fake_login = MagicMock()
    fake_login.generate_qrcode = AsyncMock()
    fake_login.get_qrcode_terminal.return_value = "QR"
    fake_login.check_state = AsyncMock(return_value=QrCodeLoginEvents.DONE)
    fake_login.get_credential.return_value = Credential(sessdata="")

    with patch("bili_cli.auth.QrCodeLogin", return_value=fake_login) as mock_cls:
        with pytest.raises(RuntimeError, match="有效 SESSDATA"):
            await qr_login(use_tv=True)
        mock_cls.assert_called_once_with(platform=QrCodeLoginChannel.TV)
