"""Authentication for Bilibili.

Strategy:
1. Try loading saved credential from ~/.bilibili-cli/credential.json
2. Try extracting cookies from local browsers via browser-cookie3
3. Fallback: QR code login via bilibili-api-python + terminal display
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlparse

import aiohttp
import qrcode
from bilibili_api.login_v2 import QrCodeLogin, QrCodeLoginChannel, QrCodeLoginEvents
from bilibili_api.utils.network import Credential

logger = logging.getLogger(__name__)

CONFIG_DIR = Path.home() / ".bilibili-cli"
CREDENTIAL_FILE = CONFIG_DIR / "credential.json"

# Required cookies for a valid Bilibili session
REQUIRED_COOKIES = {"SESSDATA"}

# Extra cookie fields that help bypass Bilibili's 412 anti-scraping checks
EXTRA_COOKIE_FIELDS = ("buvid3", "buvid4", "dedeuserid")

# Credential TTL: warn and attempt refresh after 7 days (override with BILI_CREDENTIAL_TTL_DAYS; <=0 disables)
CREDENTIAL_TTL_DAYS = 7
_CREDENTIAL_TTL_SECONDS = CREDENTIAL_TTL_DAYS * 86400

_QR_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/133.0.0.0 Safari/537.36"
)
_QR_HEADERS = {
    "User-Agent": _QR_USER_AGENT,
    "Referer": "https://www.bilibili.com/",
    "Origin": "https://www.bilibili.com",
}
_WEB_QR_POLL_URL = "https://passport.bilibili.com/x/passport-login/web/qrcode/poll"
_BUVID_SPI_URL = "https://api.bilibili.com/x/frontend/finger/spi"


AuthMode = Literal["optional", "read", "write"]


def _get_credential_ttl_seconds() -> int | None:
    """Return configured credential TTL in seconds, or None if TTL refresh is disabled."""
    raw = os.environ.get("BILI_CREDENTIAL_TTL_DAYS")
    if raw is None or not raw.strip():
        return CREDENTIAL_TTL_DAYS * 86400
    try:
        days = int(raw.strip())
    except ValueError:
        logger.warning("Invalid BILI_CREDENTIAL_TTL_DAYS=%r, falling back to %d", raw, CREDENTIAL_TTL_DAYS)
        return CREDENTIAL_TTL_DAYS * 86400
    if days <= 0:
        return None
    return days * 86400


def get_credential(mode: AuthMode = "read") -> Credential | None:
    """Try auth methods in order and return credential according to mode.

    - optional: only load saved credential (no network validation, no browser scan)
    - read: prefer validated credential; if validation is indeterminate (network),
      return saved/browser credential as best effort
    - write: same as read, but require bili_jct capability
    """
    require_write = mode == "write"

    # 1. Saved credential file
    cred = _load_saved_credential()
    if cred:
        # Check TTL — try to refresh from browser if stale
        if _is_credential_stale():
            logger.info("Credential older than %d days, attempting browser refresh", CREDENTIAL_TTL_DAYS)
            fresh = _extract_browser_credential()
            if fresh:
                validation = _validate_credential(fresh, require_write=require_write)
                if validation is True:
                    logger.info("Refreshed credential from browser")
                    save_credential(fresh)
                    return fresh
            # Refresh failed — validate existing credential
            logger.warning(
                "Credential is %d+ days old; browser refresh failed. Validating existing credential...",
                CREDENTIAL_TTL_DAYS,
            )

        if mode == "optional":
            return cred
        if require_write and not getattr(cred, "bili_jct", ""):
            logger.warning("Saved credential lacks bili_jct required for write operations")
        else:
            validation = _validate_credential(cred, require_write=require_write)
            if validation is True:
                logger.info("Loaded valid credential from %s", CREDENTIAL_FILE)
                return cred
            if validation is None:
                logger.warning("Credential validation failed due to network; using saved credential as best effort")
                return cred
            if validation is False:
                logger.warning("Saved credential is expired, clearing")
                clear_credential()

    if mode == "optional":
        return None

    # 2. Browser cookie extraction
    cred = _extract_browser_credential()
    if cred:
        validation = _validate_credential(cred, require_write=require_write)
        if validation is True:
            logger.info("Extracted valid credential from local browser")
            save_credential(cred)
            return cred
        if validation is None:
            logger.warning("Skipping browser credential validation due to network; using best effort")
            return cred
        if validation is False:
            logger.warning("Browser cookies are expired/invalid")

    return None


def _is_credential_stale() -> bool:
    """Check if saved credential file is older than TTL."""
    ttl_seconds = _get_credential_ttl_seconds()
    if ttl_seconds is None:
        return False
    if not CREDENTIAL_FILE.exists():
        return False
    try:
        data = json.loads(CREDENTIAL_FILE.read_text(encoding="utf-8"))
        saved_at = data.get("saved_at", 0)
        if not saved_at:
            # Legacy file without saved_at — treat as stale to add the field
            return True
        return (time.time() - saved_at) > ttl_seconds
    except (json.JSONDecodeError, OSError):
        return False


def _validate_credential(cred: Credential, require_write: bool = False) -> bool | None:
    """Check if a credential is valid.

    Returns:
      - True: credential validated by API
      - False: credential confirmed invalid or missing required fields
      - None: validation is indeterminate due to network/runtime/anti-scraping issues
    """
    from bilibili_api import user
    from bilibili_api.exceptions import (
        CredentialNoBiliJctException,
        CredentialNoSessdataException,
        NetworkException,
        ResponseCodeException,
        ResponseException,
    )

    if not getattr(cred, "sessdata", ""):
        return False
    if require_write and not getattr(cred, "bili_jct", ""):
        return False

    async def _check() -> bool | None:
        try:
            await user.get_self_info(cred)
            return True
        except (CredentialNoSessdataException, CredentialNoBiliJctException):
            return False
        except ResponseCodeException as exc:
            code = getattr(exc, "code", None)
            if code in {-101, -111}:
                return False
            logger.warning("Indeterminate credential validation API error [%s]: %s", code, exc)
            return None
        except (
            NetworkException,
            ResponseException,
            aiohttp.ClientError,
            asyncio.TimeoutError,
            TimeoutError,
            OSError,
        ) as exc:
            logger.warning("Indeterminate credential validation network error: %s", exc)
            return None
        except Exception as exc:
            logger.warning("Unexpected error during credential validation; preserving credential: %s", exc)
            return None

    try:
        return asyncio.run(_check())
    except Exception:
        return None


def _load_saved_credential() -> Credential | None:
    """Load credential from saved file."""
    if not CREDENTIAL_FILE.exists():
        return None

    try:
        data = json.loads(CREDENTIAL_FILE.read_text(encoding="utf-8"))
        sessdata = data.get("sessdata", "")
        if not sessdata:
            return None
        return Credential(
            sessdata=sessdata,
            bili_jct=data.get("bili_jct", ""),
            ac_time_value=data.get("ac_time_value", ""),
            buvid3=data.get("buvid3", ""),
            buvid4=data.get("buvid4", ""),
            dedeuserid=data.get("dedeuserid", ""),
        )
    except (json.JSONDecodeError, KeyError, OSError) as e:
        logger.warning("Failed to load saved credential: %s", e)
        return None


def _extract_browser_credential() -> Credential | None:
    """Extract Bilibili cookies from local browsers using browser-cookie3.

    Runs extraction in a subprocess with timeout to avoid hanging
    when the browser is running (Chrome DB lock issue).
    """
    extract_script = '''
import json, sys
try:
    import browser_cookie3 as bc3
except ImportError:
    print(json.dumps({"error": "not_installed"}))
    sys.exit(0)

browsers = [
    ("Chrome", bc3.chrome),
    ("Firefox", bc3.firefox),
    ("Edge", bc3.edge),
    ("Brave", bc3.brave),
]

for name, loader in browsers:
    try:
        cj = loader(domain_name=".bilibili.com")
        cookies = {c.name: c.value for c in cj if "bilibili.com" in (c.domain or "")}
        if "SESSDATA" in cookies:
            print(json.dumps({"browser": name, "cookies": cookies}))
            sys.exit(0)
    except Exception:
        pass

print(json.dumps({"error": "no_cookies"}))
'''

    try:
        result = subprocess.run(
            [sys.executable, "-c", extract_script],
            capture_output=True,
            text=True,
            timeout=15,
        )

        if result.returncode != 0:
            logger.debug("Cookie extraction subprocess failed: %s", result.stderr)
            return None

        output = result.stdout.strip()
        if not output:
            logger.debug("Cookie extraction returned empty output")
            return None

        data = json.loads(output)

        if "error" in data:
            if data["error"] == "not_installed":
                logger.debug("browser-cookie3 not installed, skipping")
            else:
                logger.debug("No valid Bilibili cookies found in any browser")
            return None

        cookies = data["cookies"]
        browser_name = data["browser"]
        if not REQUIRED_COOKIES.issubset(cookies):
            logger.debug("Browser cookies missing required keys: %s", REQUIRED_COOKIES)
            return None
        logger.info(
            "Found valid cookies in %s (%d cookies)", browser_name, len(cookies)
        )

        return Credential(
            sessdata=cookies.get("SESSDATA", ""),
            bili_jct=cookies.get("bili_jct", ""),
            ac_time_value=cookies.get("ac_time_value", ""),
            buvid3=cookies.get("buvid3", ""),
            buvid4=cookies.get("buvid4", ""),
            dedeuserid=cookies.get("DedeUserID", ""),
        )

    except subprocess.TimeoutExpired:
        logger.warning(
            "Cookie extraction timed out (browser may be running). "
            "Try closing your browser or use `bili login`."
        )
        return None
    except (json.JSONDecodeError, KeyError) as e:
        logger.warning("Cookie extraction parse error: %s", e)
        return None


def save_credential(credential: Credential):
    """Save credential to config file with timestamp for TTL tracking."""
    sessdata = (credential.sessdata or "").strip()
    if not sessdata:
        raise ValueError("凭证缺少 SESSDATA，拒绝保存空凭证")

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    data = {
        "sessdata": sessdata,
        "bili_jct": (credential.bili_jct or "").strip(),
        "ac_time_value": (credential.ac_time_value or "").strip(),
        "buvid3": (credential.buvid3 or "").strip(),
        "buvid4": (credential.buvid4 or "").strip(),
        "dedeuserid": (credential.dedeuserid or "").strip(),
        "saved_at": time.time(),
    }
    CREDENTIAL_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    CREDENTIAL_FILE.chmod(0o600)  # Owner-only read/write
    logger.info("Credential saved to %s", CREDENTIAL_FILE)


def clear_credential():
    """Remove saved credential file."""
    if CREDENTIAL_FILE.exists():
        CREDENTIAL_FILE.unlink()
        logger.info("Credential removed: %s", CREDENTIAL_FILE)


def _supports_unicode_half_blocks() -> bool:
    """Return True when stdout encoding can represent half-block glyphs."""
    encoding = getattr(sys.stdout, "encoding", None)
    if not encoding:
        return False
    try:
        "▀▄█".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def _render_compact_qr(data: str) -> str | None:
    """Render a compact QR code using Unicode half-block characters.

    Uses ▀, ▄, █, and space to encode two vertical modules per character row,
    reducing the QR code height by half compared to full-block rendering.
    Each module is 1 character wide (vs 2 in qrcode-terminal), so total area
    is ~25% of the original.
    """
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_L)
    qr.add_data(data)
    qr.make(fit=True)
    matrix = qr.get_matrix()

    # Add 1-module quiet zone
    size = len(matrix)
    padded = [[False] * (size + 2)]
    for row in matrix:
        padded.append([False] + list(row) + [False])
    padded.append([False] * (size + 2))
    matrix = padded
    rows = len(matrix)

    # Check terminal width and warn if too narrow
    term_cols = shutil.get_terminal_size(fallback=(80, 24)).columns
    qr_width = len(matrix[0])
    if qr_width > term_cols:
        logger.warning(
            "Terminal width (%d) too narrow for compact QR (%d), falling back",
            term_cols,
            qr_width,
        )
        return None

    lines: list[str] = []
    # Process two rows at a time using half-block characters
    # top=black, bottom=black → █ (full block)
    # top=black, bottom=white → ▀ (upper half)
    # top=white, bottom=black → ▄ (lower half)
    # top=white, bottom=white → ' ' (space)
    for y in range(0, rows, 2):
        line = ""
        top_row = matrix[y]
        bottom_row = matrix[y + 1] if y + 1 < rows else [False] * len(top_row)
        for x in range(len(top_row)):
            top = top_row[x]
            bottom = bottom_row[x]
            if top and bottom:
                line += "█"
            elif top and not bottom:
                line += "▀"
            elif not top and bottom:
                line += "▄"
            else:
                line += " "
        lines.append(line)
    return "\n".join(lines)


def _get_qr_terminal_output(login: QrCodeLogin) -> str:
    """Choose compact QR rendering when possible, otherwise use default output."""
    default_qr = login.get_qrcode_terminal()

    qr_link = getattr(login, "_QrCodeLogin__qr_link", None)
    if not qr_link:
        logger.warning("QR link unavailable from QrCodeLogin internals, using default renderer")
        return default_qr

    if not _supports_unicode_half_blocks():
        logger.warning("stdout encoding cannot render Unicode QR blocks, using default renderer")
        return default_qr

    compact_qr = _render_compact_qr(qr_link)
    if compact_qr is None:
        return default_qr
    return compact_qr


def parse_cookie_string(cookie_str: str) -> dict[str, str]:
    """Parse a browser Cookie header string (e.g. 'SESSDATA=...; bili_jct=...')."""
    text = cookie_str.strip()
    if text.lower().startswith("cookie:"):
        text = text.split(":", 1)[1].strip()
    cookies: dict[str, str] = {}
    for part in text.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        name, value = part.split("=", 1)
        name = name.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if name:
            cookies[name] = value
    return cookies


def parse_netscape_cookies(content: str) -> dict[str, str]:
    """Parse Netscape cookies.txt content and return bilibili.com cookies."""
    cookies: dict[str, str] = {}
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#HttpOnly_"):
            line = line[len("#HttpOnly_"):]
        elif line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        domain, _flag, _path, _secure, _expiry, name, value = parts[:7]
        if "bilibili.com" in domain.lower() and name:
            cookies[name.strip()] = value.strip()
    return cookies


def parse_cookie_file(file_path: str | Path) -> dict[str, str]:
    """Parse a cookie file in either Netscape cookies.txt or raw Cookie header format."""
    text = Path(file_path).expanduser().read_text(encoding="utf-8")
    netscape = parse_netscape_cookies(text)
    if netscape:
        return netscape
    return parse_cookie_string(text)


def _lookup_cookie_ci(cookies: dict[str, str], target: str) -> str:
    """Case-insensitive cookie value lookup."""
    target_lower = target.lower()
    for key, value in cookies.items():
        if key.lower() == target_lower and value:
            return value
    return ""


def credential_from_cookies(cookies: dict[str, str]) -> Credential:
    """Build a Credential from a cookie mapping, requiring non-empty SESSDATA."""
    sessdata = _lookup_cookie_ci(cookies, "SESSDATA")
    if not sessdata:
        raise ValueError("Cookie 中未找到有效的 SESSDATA")
    return Credential(
        sessdata=sessdata,
        bili_jct=_lookup_cookie_ci(cookies, "bili_jct"),
        ac_time_value=_lookup_cookie_ci(cookies, "ac_time_value"),
        buvid3=_lookup_cookie_ci(cookies, "buvid3"),
        buvid4=_lookup_cookie_ci(cookies, "buvid4"),
        dedeuserid=_lookup_cookie_ci(cookies, "DedeUserID"),
    )


def _extract_cookies_from_set_cookie_headers(headers: list[str]) -> dict[str, str]:
    """Extract cookie key/value pairs from HTTP Set-Cookie header lines."""
    extracted: dict[str, str] = {}
    for header in headers:
        jar = SimpleCookie()
        try:
            jar.load(header)
        except Exception:
            # Fallback for non-standard Set-Cookie lines: parse first key=value segment
            first = header.split(";", 1)[0].strip()
            if "=" in first:
                k, v = first.split("=", 1)
                if k.strip():
                    extracted[k.strip()] = v.strip()
            continue
        for name, morsel in jar.items():
            if morsel.value:
                extracted[name] = morsel.value
    return extracted


def _extract_cookies_from_url(url: str) -> dict[str, str]:
    """Extract cookie parameters from a legacy Bilibili QR redirect URL query string."""
    if not url:
        return {}
    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    extracted: dict[str, str] = {}
    for key, values in params.items():
        if values and values[0]:
            extracted[key] = values[0]
    return extracted


async def _fetch_buvid_cookies(session: aiohttp.ClientSession | None = None) -> tuple[str, str]:
    """Best-effort fetch buvid3/buvid4 from Bilibili's finger/spi endpoint."""
    owns_session = session is None
    if session is None:
        session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=10),
            headers=_QR_HEADERS,
        )
    try:
        async with session.get(_BUVID_SPI_URL, headers=_QR_HEADERS) as resp:
            if resp.status != 200:
                return "", ""
            payload = await resp.json(content_type=None)
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            return "", ""
        return str(data.get("b_3") or ""), str(data.get("b_4") or "")
    except Exception as exc:
        logger.debug("Best-effort buvid3/buvid4 fetch failed: %s", exc)
        return "", ""
    finally:
        if owns_session:
            await session.close()


async def _ensure_buvid(cred: Credential, session: aiohttp.ClientSession | None = None) -> Credential:
    """Populate missing buvid3/buvid4 on a Credential (best-effort)."""
    if cred.buvid3 and cred.buvid4:
        return cred
    b3, b4 = await _fetch_buvid_cookies(session=session)
    if b3 and not cred.buvid3:
        cred.buvid3 = b3
    if b4 and not cred.buvid4:
        cred.buvid4 = b4
    return cred


async def _poll_web_qr_login(qr_key: str) -> tuple[QrCodeLoginEvents, Credential | None]:
    """Poll Bilibili's WEB QR login endpoint and capture cookies from both Set-Cookie and URL.

    Handles Bilibili's 2026-08 crossDomain response format where SESSDATA / bili_jct /
    DedeUserID are delivered via Set-Cookie headers rather than URL query parameters.
    """
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout, headers=_QR_HEADERS) as session:
        async with session.get(
            _WEB_QR_POLL_URL,
            params={"qrcode_key": qr_key, "source": "main-fe-header"},
        ) as resp:
            resp.raise_for_status()
            payload: dict[str, Any] = await resp.json(content_type=None)
            poll_set_cookies = resp.headers.getall("Set-Cookie", [])
            poll_resp_cookies = {k: m.value for k, m in resp.cookies.items() if m.value}

        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            raise RuntimeError(f"扫码轮询响应异常: {payload}")

        code = data.get("code")
        if code == 86101:
            return QrCodeLoginEvents.SCAN, None
        if code == 86090:
            return QrCodeLoginEvents.CONF, None
        if code == 86038:
            return QrCodeLoginEvents.TIMEOUT, None
        if code != 0:
            raise RuntimeError(f"扫码登录失败: [{code}] {data.get('message', '')}")

        # Merge cookies from: (1) poll Set-Cookie headers, (2) poll response cookies,
        # (3) legacy redirect URL query params, (4) following crossDomain URL if needed.
        merged: dict[str, str] = {}
        cred_url = str(data.get("url") or "")
        merged.update(_extract_cookies_from_url(cred_url))
        merged.update(_extract_cookies_from_set_cookie_headers(poll_set_cookies))
        merged.update(poll_resp_cookies)

        if not _lookup_cookie_ci(merged, "SESSDATA") and cred_url.startswith(("http://", "https://")):
            try:
                async with session.get(cred_url, headers=_QR_HEADERS, allow_redirects=True) as cross_resp:
                    for hist_resp in (*cross_resp.history, cross_resp):
                        merged.update(
                            _extract_cookies_from_set_cookie_headers(
                                hist_resp.headers.getall("Set-Cookie", [])
                            )
                        )
                        for k, m in hist_resp.cookies.items():
                            if m.value:
                                merged[k] = m.value
                for cookie in session.cookie_jar:
                    if cookie.value:
                        merged.setdefault(cookie.key, cookie.value)
            except Exception as exc:
                logger.warning("Following crossDomain QR login URL failed: %s", exc)

        sessdata = _lookup_cookie_ci(merged, "SESSDATA")
        if not sessdata:
            raise RuntimeError(
                "扫码已完成，但未能提取到 SESSDATA（B站登录接口格式可能变更）。"
                "可尝试 `bili login --tv` 或 `bili login --cookie \"SESSDATA=...\"`。"
            )

        cred = Credential(
            sessdata=sessdata,
            bili_jct=_lookup_cookie_ci(merged, "bili_jct"),
            dedeuserid=_lookup_cookie_ci(merged, "DedeUserID"),
            ac_time_value=str(data.get("refresh_token") or ""),
            buvid3=_lookup_cookie_ci(merged, "buvid3"),
            buvid4=_lookup_cookie_ci(merged, "buvid4"),
        )
        await _ensure_buvid(cred, session=session)
        return QrCodeLoginEvents.DONE, cred


async def import_credential(
    *,
    cookie_str: str | None = None,
    cookie_file: str | None = None,
    sessdata: str | None = None,
    bili_jct: str = "",
    dedeuserid: str = "",
    buvid3: str = "",
    buvid4: str = "",
    ac_time_value: str = "",
    validate: bool = True,
) -> Credential:
    """Import, validate (best-effort), enrich buvid, and save a user-provided credential."""
    if cookie_file:
        cookies = parse_cookie_file(cookie_file)
        cred = credential_from_cookies(cookies)
    elif cookie_str:
        cookies = parse_cookie_string(cookie_str)
        cred = credential_from_cookies(cookies)
    elif sessdata and sessdata.strip():
        cred = Credential(
            sessdata=sessdata.strip(),
            bili_jct=bili_jct.strip(),
            dedeuserid=dedeuserid.strip(),
            buvid3=buvid3.strip(),
            buvid4=buvid4.strip(),
            ac_time_value=ac_time_value.strip(),
        )
    else:
        raise ValueError("请提供 --cookie、--cookie-file 或 --sessdata")

    await _ensure_buvid(cred)

    if validate:
        from bilibili_api import user
        from bilibili_api.exceptions import (
            CredentialNoSessdataException,
            NetworkException,
            ResponseCodeException,
            ResponseException,
        )

        try:
            await user.get_self_info(cred)
        except CredentialNoSessdataException as exc:
            raise RuntimeError(f"凭证无效: {exc}") from exc
        except ResponseCodeException as exc:
            if getattr(exc, "code", None) in {-101, -111}:
                raise RuntimeError(f"凭证已失效或无效（code={exc.code}），请重新获取最新 Cookie") from exc
            logger.warning("导入凭证校验遇到非认证错误 [%s]，按 best-effort 保存: %s", exc.code, exc)
        except (NetworkException, ResponseException, aiohttp.ClientError, asyncio.TimeoutError, TimeoutError, OSError) as exc:
            logger.warning("导入凭证校验时网络不可达，按 best-effort 保存: %s", exc)

    save_credential(cred)
    return cred


async def qr_login(use_tv: bool = False) -> Credential:
    """QR code login via terminal.

    Displays a QR code in the terminal, polls until login completes,
    then saves and returns the credential.
    """
    channel = QrCodeLoginChannel.TV if use_tv else QrCodeLoginChannel.WEB
    login = QrCodeLogin(platform=channel)
    await login.generate_qrcode()

    # Display QR code in terminal
    channel_label = "（TV 通道）" if use_tv else ""
    print(f"\n📱 请使用 Bilibili App 扫描以下二维码登录{channel_label}:\n")
    print(_get_qr_terminal_output(login))
    print("\n⭐ 扫码后请在手机上确认登录...")

    qr_key = getattr(login, "_QrCodeLogin__qr_key", "")
    notified_conf = False

    # Poll login state
    while True:
        if not use_tv and qr_key:
            state, credential = await _poll_web_qr_login(qr_key)
        else:
            state = await login.check_state()
            credential = login.get_credential() if state == QrCodeLoginEvents.DONE else None

        if state == QrCodeLoginEvents.DONE:
            if credential is None or not (credential.sessdata or "").strip():
                raise RuntimeError(
                    "扫码已完成，但未能获取到有效 SESSDATA。"
                    "请尝试 `bili login --tv` 或 `bili login --cookie` 导入凭证。"
                )
            await _ensure_buvid(credential)
            save_credential(credential)
            print("\n✅ 登录成功！凭证已保存")
            return credential

        elif state == QrCodeLoginEvents.TIMEOUT:
            raise RuntimeError("二维码已过期，请重试")

        elif state == QrCodeLoginEvents.CONF:
            if not notified_conf:
                print("  📲 已扫码，请在手机上确认...")
                notified_conf = True

        await asyncio.sleep(2)
