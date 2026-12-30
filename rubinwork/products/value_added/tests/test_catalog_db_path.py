"""`reader.catalog_db_path` returns None only when the catalog has no such build."""
import pytest

from rubinwork.products import catalog
from rubinwork.products.value_added import reader


def test_missing_build_is_none(monkeypatch):
    def not_found(*a, **k):
        raise catalog.ProductNotFound('no build')
    monkeypatch.setattr(catalog, 'path', not_found)
    assert reader.catalog_db_path() is None


def test_other_errors_propagate(monkeypatch):
    def broken(*a, **k):
        raise PermissionError('data disk unreadable')
    monkeypatch.setattr(catalog, 'path', broken)
    with pytest.raises(PermissionError):
        reader.catalog_db_path()
