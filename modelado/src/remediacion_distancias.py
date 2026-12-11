"""Distancia haversine idéntica a quito_scraper/remediation_geo.py (copiada para no importar
dependencias de red del scraper)."""
import math


def haversine(a, b):
    lat, lon, other_lat, other_lon = map(math.radians, (*a, *b))
    arc = math.sin((other_lat - lat) / 2) ** 2 + math.cos(lat) * math.cos(other_lat) * (
        math.sin((other_lon - lon) / 2) ** 2)
    return 2 * 6371.0088 * math.asin(math.sqrt(min(1.0, arc)))
