import urllib.error

import pytest
from helpers import FakeOpener, historic_payload

from acras.api import ApiClient, chunks, fetch_sonic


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
    c = ApiClient("SECRET", opener=FakeOpener([(500, {}, {})]), sleep=lambda s: None)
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
    from acras.api import fetch_flights, fetch_meteo, iso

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
