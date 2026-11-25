import requests
import pytest

from quito_scraper.common import now
from quito_scraper.crawl import Client, SourceStop
from quito_scraper.sitemaps import sitemap_urls


def test_robots_is_informative_but_access_denial_pauses(monkeypatch, project):
    c, db = project
    with db:
        db.execute("INSERT INTO search_runs VALUES('robots','geo','test',?,NULL,'running','{}')", (now(),))
    called = []

    def response(self, url, **kwargs):
        called.append(url)
        r = requests.Response()
        r.url = url
        r.status_code = 200 if url.endswith("robots.txt") else 403
        r._content = b"User-agent: *\nDisallow: /x\nSitemap: https://geopropiedadesecuador.com/sitemap.xml"
        return r

    monkeypatch.setattr(requests.Session, "get", response)
    monkeypatch.setattr("quito_scraper.crawl.time.sleep", lambda _: None)
    client = Client(c, "geo", "robots")
    try:
        client.prepare()
        assert len(client.sitemaps) == 1
        with pytest.raises(SourceStop, match="403"):
            client.fetch(client.base + "/x", "detail")
        assert len(called) == 2
        assert (
            db.execute("SELECT count(*) FROM http_events WHERE kind='robots_disallowed'").fetchone()[0] == 1
        )
        with pytest.raises(SourceStop):
            client.fetch(client.base + "/other", "detail")
        assert len(called) == 2
    finally:
        client.close()


def test_sitemap_namespace_and_entity_rejection():
    assert sitemap_urls(
        b'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://demo.invalid/ficha</loc></url></urlset>'
    ) == ("urlset", ["https://demo.invalid/ficha"])
    with pytest.raises(ValueError, match="entidades"):
        sitemap_urls(b'<!DOCTYPE root [<!ENTITY text SYSTEM "file:///c:/private">]><urlset/>')
