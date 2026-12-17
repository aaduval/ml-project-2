import email.utils
import http.client
import logging
import time
import urllib.error

import pytest
from helpers import FakeOpener, historic_payload

from acras_v1.api import ApiClient, AuthError, chunks, fetch_sonic


def test_429_honours_retry_after():
    op = FakeOpener([(429, {}, {"Retry-After": "7"}), (200, [{"a": 1}], {})])
    slept: list[float] = []
    c = ApiClient("SECRET", opener=op, sleep=slept.append)
    assert c.get_json("flight-data/historic", {"from": "x"}) == [{"a": 1}] and slept == [7.0]


def test_429_defaults_to_5s():
    op = FakeOpener([(429, {}, {}), (200, [], {})])
    slept: list[float] = []
    ApiClient("k", opener=op, sleep=slept.append).get_json("x", {})
    assert slept == [5.0]


def test_http_error_hides_key():
    c = ApiClient("SECRET", opener=FakeOpener([(404, {}, {})]), sleep=lambda s: None)
    with pytest.raises(RuntimeError) as e:
        c.get_json("zones", {})
    assert "SECRET" not in str(e.value) and "SECRET" not in repr(c)


def test_key_only_in_header():
    op = FakeOpener([(200, [], {})])
    ApiClient("SECRET", opener=op).get_json("zones", {"a": "b"})
    req = op.requests[0]
    assert req.get_header("X-api-key") == "SECRET" and "SECRET" not in req.full_url


def test_network_error_retries_with_backoff():
    calls = []

    def opener(req, timeout=None):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.URLError("boom")
        return FakeOpener([(200, {"ok": 1}, {})])(req)

    slept: list[float] = []
    assert ApiClient("k", opener=opener, sleep=slept.append).get_json("x", {}) == {"ok": 1}
    assert slept == [5, 10]


def test_gives_up_after_max_tries():
    op = FakeOpener([(429, {}, {"Retry-After": "1"})] * 3)
    c = ApiClient("k", opener=op, sleep=lambda s: None, max_tries=3)
    with pytest.raises(RuntimeError):
        c.get_json("x", {"from": "f"})
    assert len(op.requests) == 3


def test_chunks_end_exclusive():
    assert chunks(0, 9000, 3600) == [(0, 3600), (3600, 7200), (7200, 9000)]


def test_fetch_sonic_joins_hour_chunks():
    op = FakeOpener([(200, historic_payload(0, n=3600), {}), (200, historic_payload(3600, n=10), {})])
    b = fetch_sonic(ApiClient("k", opener=op), "ACRAS1-8", 0, 3610)
    assert len(b.t) == 3610 and "from=1970-01-01T01%3A00%3A00Z" in op.requests[1].full_url


def test_fetch_flights_and_meteo_chunking():
    from acras_v1.api import fetch_flights, fetch_meteo, iso

    class Fake:
        def __init__(self):
            self.calls = []

        def get_json(self, path, params):
            self.calls.append((path, params))
            return [{"p": path}]

    f = Fake()
    assert len(fetch_flights(f, 0, 7200)) == 2
    assert f.calls[0][0] == "flight-data/historic" and f.calls[0][1]["to"] == iso(3600)
    m = Fake()
    assert len(fetch_meteo(m, 0, 86400 + 5)) == 2
    assert m.calls[0][0] == "meteo-data/historic"


class RaisingOpener:
    """Opener replaying a script of exceptions (raised) and results (returned)."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _ok(body):
    return FakeOpener([(200, body, {})])(None)


def _client(script, **kw):
    slept: list[float] = []
    return ApiClient("SECRET", opener=RaisingOpener(script), sleep=slept.append, **kw), slept


def test_connection_reset_then_ok():
    c, slept = _client([ConnectionResetError("reset"), _ok({"ok": 1})])
    assert c.get_json("x", {}) == {"ok": 1} and slept == [5]


def test_incomplete_read_then_ok():
    c, _ = _client([http.client.IncompleteRead(b"ab"), _ok([1])])
    assert c.get_json("x", {}) == [1]


def test_remote_disconnected_then_ok():
    c, _ = _client([http.client.RemoteDisconnected("gone"), _ok([1])])
    assert c.get_json("x", {}) == [1]


def test_http_503_then_ok():
    c = ApiClient("k", opener=FakeOpener([(503, {}, {}), (200, [2], {})]), sleep=lambda s: None)
    assert c.get_json("x", {}) == [2]


def test_retry_after_http_date():
    when = email.utils.formatdate(time.time() + 30, usegmt=True)
    op = FakeOpener([(429, {}, {"Retry-After": when}), (200, [], {})])
    slept: list[float] = []
    ApiClient("k", opener=op, sleep=slept.append).get_json("x", {})
    assert 25 <= slept[0] <= 31


def test_retry_after_garbage_and_past_clamped():
    op = FakeOpener([(429, {}, {"Retry-After": "soon"}), (429, {}, {"Retry-After": "0"}), (200, [], {})])
    slept: list[float] = []
    ApiClient("k", opener=op, sleep=slept.append).get_json("x", {})
    assert slept == [5.0, 1.0]


def test_404_raises_runtime_error_without_retry():
    op = FakeOpener([(404, {}, {})])
    with pytest.raises(RuntimeError, match="HTTP 404") as e:
        ApiClient("k", opener=op, sleep=lambda s: None).get_json("x", {"from": "f"})
    assert not isinstance(e.value, AuthError) and len(op.requests) == 1


@pytest.mark.parametrize("code", [401, 403])
def test_auth_errors_abort(code):
    op = FakeOpener([(code, {}, {})])
    with pytest.raises(AuthError) as e:
        ApiClient("SECRET", opener=op, sleep=lambda s: None).get_json("x", {})
    assert isinstance(e.value, RuntimeError) and "SECRET" not in str(e.value) and len(op.requests) == 1


def test_give_up_message_names_cause():
    c, _ = _client([ConnectionResetError("reset")] * 2, max_tries=2)
    with pytest.raises(RuntimeError, match="ConnectionResetError"):
        c.get_json("x", {"from": "f"})


def test_give_up_message_names_http_cause():
    op = FakeOpener([(503, {}, {})] * 2)
    with pytest.raises(RuntimeError, match="HTTP 503"):
        ApiClient("k", opener=op, sleep=lambda s: None, max_tries=2).get_json("x", {})


def test_backoff_is_capped():
    c, slept = _client([TimeoutError()] * 70 + [_ok([])], max_tries=71)
    c.get_json("x", {})
    assert max(slept) == 300 and slept[:3] == [5, 10, 15]


def test_retry_log_has_no_key(caplog):
    caplog.set_level(logging.WARNING)
    c, _ = _client([ConnectionResetError("reset"), _ok([])])
    c.get_json("x", {"from": "f"})
    assert "ConnectionResetError" in caplog.text and "SECRET" not in caplog.text


class _RawResp:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


def test_truncated_json_retried_once():
    c, slept = _client([_RawResp(b'{"a": [1, 2'), _RawResp(b'{"a": 1}')])
    assert c.get_json("x", {}) == {"a": 1} and slept == [5]


def test_truncated_json_every_time_gives_up_naming_cause():
    c, _ = _client([_RawResp(b'{"a":')] * 3, max_tries=3)
    with pytest.raises(RuntimeError, match="JSONDecodeError"):
        c.get_json("x", {"from": "f"})
