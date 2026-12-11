"""Distancia haversine idéntica a quito_scraper/remediation_geo.py (copiada para no importar
dependencias de red del scraper)."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Copia la distancia haversine del raspador para calcular distancias a hitos sin importar las dependencias de red"
import math


def haversine(a, b):
    lat, lon, other_lat, other_lon = map(math.radians, (*a, *b))
    arc = math.sin((other_lat - lat) / 2) ** 2 + math.cos(lat) * math.cos(other_lat) * (
        math.sin((other_lon - lon) / 2) ** 2)
    return 2 * 6371.0088 * math.asin(math.sqrt(min(1.0, arc)))
