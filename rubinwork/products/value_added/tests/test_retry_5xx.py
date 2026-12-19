"""`build_efd_db._retry_5xx` retries ConsDB 5xx errors and nothing else."""
import pytest
import requests

from rubinwork.products.value_added.builders.build_efd_db import _retry_5xx


def _http_error(code):
    r = requests.Response()
    r.status_code = code
    return requests.exceptions.HTTPError(f'{code} error', response=r)


def test_retries_502_then_succeeds():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise _http_error(502)
        return 'ok'

    assert _retry_5xx(flaky, wait_s=0.0) == 'ok'
    assert len(calls) == 2


def test_gives_up_after_tries():
    def always():
        raise _http_error(504)

    with pytest.raises(requests.exceptions.HTTPError):
        _retry_5xx(always, tries=2, wait_s=0.0)


def test_does_not_retry_4xx():
    calls = []

    def bad():
        calls.append(1)
        raise _http_error(404)

    with pytest.raises(requests.exceptions.HTTPError):
        _retry_5xx(bad, wait_s=0.0)
    assert len(calls) == 1
