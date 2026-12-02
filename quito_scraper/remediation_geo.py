"""Prueba territorial y distancias de fichas individuales al norte de La Y."""

import json
import math
from collections import defaultdict

import yaml
from shapely.geometry import Point, shape

from .common import fold
from .growth_candidates import identity
from .remediation_evidence import PLUS_CSV
from .training_import import METRES_PER_DEGREE, Territory, csv_rows

DISTANCES = (
    "dist_intercambiador_la_y_km", "dist_bicentenario_km", "dist_borde_norte_carolina_km",
    "dist_metro_labrador_km", "dist_metro_inaquito_km", "dist_metro_jipijapa_km", "dist_north_la_y_km",
)


def haversine(a, b):
    lat, lon, other_lat, other_lon = map(math.radians, (*a, *b))
    arc = math.sin((other_lat - lat) / 2) ** 2 + math.cos(lat) * math.cos(other_lat) * (
        math.sin((other_lon - lon) / 2) ** 2
    )
    return 2 * 6371.0088 * math.asin(math.sqrt(min(1.0, arc)))


def pin_cell(point):
    return tuple(round(v, 5) for v in point)


def repeated_pins(c, observations):
    identities = defaultdict(set)
    for raw in observations:
        if point := raw["facts"]["point"]:
            identities[pin_cell(point)].add(identity(raw["source"], raw["canonical_url"]))
    # Los puntos del CSV sin acreditar solo permiten detectar un pin potencialmente genérico.
    for row in csv_rows(c["root"] / PLUS_CSV):
        try:
            point = (float(row["latitud"]), float(row["longitud"]))
        except (KeyError, ValueError):
            continue
        if all(math.isfinite(v) for v in point):
            identities[pin_cell(point)].add(identity("plusvalia", row["url"]))
    return {p for p, listings in identities.items() if len(listings) >= c["validation"]["shared_pin_min_listings"]}


class StrictGeography:
    def __init__(self, c):
        self.territory = Territory(c)
        self.geo = c["sectors"]
        folder = c["root"] / "config"
        landmark_config = yaml.safe_load((folder / "hitos_norte.yaml").read_text("utf-8"))
        la_y = shape(json.loads((folder / "la_y.geojson").read_text("utf-8"))["geometry"]).centroid
        self.landmarks = {key: tuple(val["point"]) for key, val in landmark_config.items() if isinstance(val, dict)}
        self.landmarks["dist_intercambiador_la_y_km"] = (la_y.y, la_y.x)
        self.cut = la_y.y
        self.whole_north = {
            key for key, boundary in self.territory.by_name.items()
            if boundary.bounds[1] >= self.cut
        }
        self.sector_catalog = set(self.territory.names.values()) | set(self.geo["included"]) | set(self.geo["sector_export_aliases"])

    def locate(self, facts, shared):
        """Devuelve decisión y datos de una prueba espacial con ficha propia."""
        names = self.territory.names
        blocked = {fold(v) for v in (*self.territory.blocked, "Centro Histórico", "San Antonio")}
        claims = {fold(v) for v in facts["claim"]}
        addresses = {fold(v) for v in facts["address"]}
        title = {fold(v) for v in facts["title_places"]}
        descriptive = {fold(v) for v in facts["description_places"]}
        if blocked & (claims | addresses | title):
            return None, "sector_excluido_o_valle"
        if not facts["city_ok"]:
            return None, "ciudad_en_conflicto"
        if not facts["pin_valid"]:
            return None, "pin_invalido_o_incompleto"
        declared = fold(facts["declared_zone"])
        exact = claims & self.territory.by_name.keys()
        if declared in names and not exact:
            exact.add(declared)
        address_parish = addresses & self.territory.by_name.keys()
        marker = {fold(v) for v in self.geo["southern_landmarks"]}
        if marker & (claims | addresses) and not (exact & self.whole_north):
            return None, "referencia_meridional_en_direccion"

        point = facts["point"]
        if point is None:
            fallback = exact or address_parish or (title & descriptive & self.territory.by_name.keys())
            if len(fallback) == 1 and fallback <= self.whole_north and not (address_parish - self.whole_north):
                return self.fields(names[next(iter(fallback))], facts, "parroquia_integramente_al_norte"), None
            if len(fallback) == 2 and fallback <= self.whole_north and not (address_parish - self.whole_north):
                return self.fields(None, facts, "dos_parroquias_integramente_al_norte"), None
            return None, "ubicacion_sin_pin_ni_parroquia_inequivoca"
        lat, lon = point
        p = Point(lon, lat)
        polygons = [k for k, g in self.territory.by_name.items() if g.covers(p)]
        if not polygons:
            return None, "fuera_de_quito_urbano"
        if lat < self.cut:
            return None, "al_sur_de_la_y"
        parish = next((k for k in polygons if k in address_parish or k in exact), sorted(polygons)[0])
        if marker & title and not (exact & self.whole_north or address_parish & self.whole_north):
            return None, "referencia_meridional_en_titulo"
        near = self.territory.urban.boundary.distance(p) * METRES_PER_DEGREE
        if near < self.geo["border_m"] and (parish not in self.whole_north or parish not in (exact | address_parish)):
            return None, "borde_urbano_sin_respaldo"

        declared_others = exact - set(polygons)
        conflict_address = address_parish - set(polygons)
        remote = {
            k for k in declared_others | conflict_address
            if self.territory.by_name[k].distance(p) * METRES_PER_DEGREE > 250
        }
        if remote:
            if parish in self.whole_north and remote <= self.whole_north and max(
                self.territory.by_name[k].distance(p) * METRES_PER_DEGREE for k in remote
            ) <= 1500 and (lat - self.cut) * METRES_PER_DEGREE > 1000:
                if parish in address_parish and not conflict_address:
                    return self.fields(names[parish], facts, "direccion_y_parroquia_norte"), None
                if len(address_parish) == 1 and address_parish <= remote and address_parish <= exact:
                    return self.fields(names[next(iter(address_parish))], facts, "direccion_y_parroquia_norte"), None
                if len(remote) == 1:
                    return self.fields(None, facts, "dos_parroquias_integramente_al_norte"), None
            return None, "sector_y_pin_incompatibles"
        if pin_cell(point) in shared:
            if parish in self.whole_north and parish in (exact | address_parish):
                return self.fields(names[parish], facts, "parroquia_pin_compartido"), None
            return None, "pin_compartido_sin_respaldo"
        return self.fields(names[parish], facts, "pin_urbano", point), None

    def fields(self, parish, facts, basis, point=None):
        avenues = set(self.geo["sector_avenues"])
        barrios = (set(facts["claim"]) | set(facts["address"]) | {facts["declared_zone"]}) & self.sector_catalog
        barrios -= set(self.territory.names.values()) | avenues
        sector = next(iter(barrios)) if parish and len(barrios) == 1 else parish
        values = dict.fromkeys(DISTANCES)
        if point:
            values.update({k: haversine(point, hito) for k, hito in self.landmarks.items()})
            values["dist_north_la_y_km"] = haversine(point, (self.cut, point[1]))
        return {
            "parish": parish, "sector_normalized": sector, "geo_band": "norte", "geo_basis": basis,
            "latitude": point[0] if point else None, "longitude": point[1] if point else None, **values,
        }
