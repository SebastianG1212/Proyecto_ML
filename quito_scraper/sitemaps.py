"""Descubrimiento acotado de enlaces publicados en sitemaps del mismo portal."""

import gzip
import re
from collections import deque
from io import BytesIO
from urllib.parse import urlsplit
from xml.etree import ElementTree

import requests

from .common import canonical
from .storage import enqueue_query, save_page


def sitemap_urls(content):
    if content[:2] == b"\x1f\x8b":
        with gzip.GzipFile(fileobj=BytesIO(content)) as stream:
            content = stream.read(32_000_001)
    if len(content) > 32_000_000 or b"<!doctype" in content.lower() or b"<!entity" in content.lower():
        raise ValueError("Sitemap excede el tamaño admitido o declara entidades")
    root = ElementTree.fromstring(content)
    kind = root.tag.rsplit("}", 1)[-1]
    if kind not in ("sitemapindex", "urlset"):
        raise ValueError("Se esperaba sitemapindex o urlset")
    return kind, [tag.text.strip() for tag in root.iter() if tag.tag.rsplit("}", 1)[-1] == "loc" and tag.text]


def discover_sitemaps(client, db, run, spec):
    indexes = deque(u for u in client.sitemaps if re.search(spec["index"], urlsplit(u).path))
    visited = set()
    detail = re.compile(spec.get("details", r"(?!)"))
    seed = re.compile(spec.get("catalogs", r"(?!)"))
    remaining = spec.get("max_details", 0)
    while indexes and len(visited) < spec.get("max_files", 3):
        url = indexes.popleft()
        try:
            url = canonical(url, client.base)
        except ValueError:
            continue
        if url in visited:
            continue
        visited.add(url)
        try:
            response = client.fetch(url, "sitemap")
            kind, links = sitemap_urls(response.content)
        except (ValueError, OSError, ElementTree.ParseError, requests.RequestException) as exc:
            client.event(url, "sitemap_error", None, type(exc).__name__)
            continue
        if kind == "sitemapindex":
            indexes.extend(link for link in links if re.search(spec["children"], urlsplit(link).path))
            continue
        cards, branches = [], []
        for link in dict.fromkeys(links):
            if len(cards) >= remaining and len(branches) >= spec.get("max_catalogs", 0):
                break
            try:
                target = canonical(link, client.base)
            except ValueError:
                continue
            path = urlsplit(target).path
            if len(branches) < spec.get("max_catalogs", 0) and seed.fullmatch(path):
                branches.append(("sector", target))
            elif len(cards) < remaining and detail.fullmatch(path):
                cards.append((target, {}, True, "URL publicada en sitemap"))
        remaining -= len(cards)
        with db:
            enqueue_query(db, client.source, "sitemap", url)
            job = db.execute(
                "SELECT q.source,p.url,p.query_id,p.state FROM pages p JOIN search_queries q USING(query_id)"
                " WHERE q.source=? AND q.kind='sitemap' AND p.url=?",
                (client.source, url),
            ).fetchone()
            if job["state"] != "done":
                save_page(db, job, run, cards, None, branches)
            else:
                for mode, target in branches:
                    enqueue_query(db, client.source, mode, target)
