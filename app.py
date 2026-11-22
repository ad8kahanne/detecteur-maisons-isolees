import copy
import html
import hashlib
import json
import os
import pickle
import tempfile
import time
import warnings
from pathlib import Path

import folium
import geopandas as gpd
import osmnx as ox
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium
import numpy as np
from branca.element import MacroElement, Template
from sklearn.neighbors import NearestNeighbors

# --- CONFIGURATION ---
warnings.filterwarnings("ignore")
st.set_page_config(page_title="HAVEN RADAR", layout="wide")

IGN_WFS_URL = "https://data.geopf.fr/wfs/ows"
IGN_WFS_PAGE_SIZE = 1000
GEO_API_COMMUNES_URL = "https://geo.api.gouv.fr/communes"
MAX_ISOLATION_RADIUS_M = 600
SEARCH_BORDER_BUFFER_M = 800
MAX_MAP_ZOOM = 22
SMALL_PATH_NATURES = {"Chemin", "Sentier", "Escalier"}
SEARCH_PROFILES = (
    ("very-isolated", "Très isolé", 100, 200),
    ("medium", "Équilibré", 50, 120),
    ("less-isolated", "Moins isolé", 25, 60),
)
PERSISTENT_SCAN_CACHE_DIR = Path(__file__).resolve().parent / "cache" / "scans"
PERSISTENT_ACTIVE_SCAN_PATH = (
    Path(__file__).resolve().parent / "cache" / "active_scan.json"
)


def persistent_scan_path(city_key):
    city_hash = hashlib.sha256(city_key.encode("utf-8")).hexdigest()
    return PERSISTENT_SCAN_CACHE_DIR / f"{city_hash}.pkl"


def load_persistent_scan_cache(city_key):
    scan_path = persistent_scan_path(city_key)
    if not scan_path.exists():
        return None

    try:
        with scan_path.open("rb") as cache_file:
            saved_scan = pickle.load(cache_file)
    except (
        OSError,
        EOFError,
        pickle.UnpicklingError,
        AttributeError,
        ImportError,
        ValueError,
        TypeError,
    ) as exc:
        st.error(f"Le cache local de cette recherche est illisible : {exc}")
        return None

    if (
        not isinstance(saved_scan, dict)
        or saved_scan.get("version") != 1
        or not isinstance(saved_scan.get("scan"), dict)
    ):
        st.error("Le cache local de cette recherche a un format non reconnu.")
        return None
    return saved_scan["scan"]


def get_cached_scan(city_key):
    cached_scan = st.session_state.scan_cache.get(city_key)
    if cached_scan is None:
        cached_scan = load_persistent_scan_cache(city_key)
        if cached_scan is not None:
            st.session_state.scan_cache[city_key] = cached_scan
    return cached_scan


def save_persistent_scan_cache(city_key, scan):
    temporary_path = None
    scan_path = persistent_scan_path(city_key)
    try:
        scan_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".scan-cache-",
            dir=scan_path.parent,
            delete=False,
        ) as cache_file:
            temporary_path = Path(cache_file.name)
            pickle.dump(
                {"version": 1, "scan": scan},
                cache_file,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        os.replace(temporary_path, scan_path)
    except (OSError, pickle.PicklingError, TypeError) as exc:
        st.error(f"Impossible d'enregistrer le cache de cette recherche : {exc}")
    finally:
        if temporary_path is not None and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError as exc:
                st.error(f"Impossible de nettoyer le fichier temporaire : {exc}")


def load_persistent_active_state():
    if not PERSISTENT_ACTIVE_SCAN_PATH.exists():
        return None

    try:
        with PERSISTENT_ACTIVE_SCAN_PATH.open(encoding="utf-8") as state_file:
            saved_state = json.load(state_file)
    except (OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
        st.error(f"L'état de la dernière recherche est illisible : {exc}")
        return None

    if (
        not isinstance(saved_state, dict)
        or saved_state.get("version") != 1
        or not isinstance(saved_state.get("active_scan_state"), dict)
    ):
        st.error("L'état de la dernière recherche a un format non reconnu.")
        return None
    return saved_state["active_scan_state"]


def save_persistent_active_state(active_scan_state):
    temporary_path = None
    try:
        PERSISTENT_ACTIVE_SCAN_PATH.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=".active-scan-",
            dir=PERSISTENT_ACTIVE_SCAN_PATH.parent,
            delete=False,
        ) as state_file:
            temporary_path = Path(state_file.name)
            json.dump(
                {"version": 1, "active_scan_state": active_scan_state},
                state_file,
                ensure_ascii=False,
            )
        os.replace(temporary_path, PERSISTENT_ACTIVE_SCAN_PATH)
    except (OSError, TypeError, ValueError) as exc:
        st.error(f"Impossible d'enregistrer l'état de la recherche : {exc}")
    finally:
        if temporary_path is not None and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError as exc:
                st.error(f"Impossible de nettoyer le fichier temporaire : {exc}")


def serialize_hidden_havens():
    return {
        city_key: sorted(int(haven_id) for haven_id in haven_ids)
        for city_key, haven_ids in st.session_state.hidden_havens.items()
        if haven_ids
    }


def persist_hidden_havens():
    active_scan_state = st.session_state.active_scan_state
    if isinstance(active_scan_state, dict):
        active_scan_state["hidden_havens"] = serialize_hidden_havens()
        save_persistent_active_state(active_scan_state)


def resolve_commune(commune_name, department_code, status=None):
    commune_name = commune_name.strip()
    department_code = department_code.strip().upper()
    params = {
        "nom": commune_name,
        "fields": "nom,code,codeDepartement,departement",
        "format": "json",
        "limit": 100,
    }
    if department_code:
        params["codeDepartement"] = department_code

    response = request_geo_api(params, status=status)
    matches = response.json()
    if not isinstance(matches, list):
        raise ValueError("Réponse invalide du service de recherche des communes.")

    exact_matches = [
        match for match in matches
        if match.get("nom", "").casefold() == commune_name.casefold()
    ]
    if len(exact_matches) > 1:
        choices = ", ".join(
            f"{match['nom']} ({match['codeDepartement']})" for match in exact_matches
        )
        raise ValueError(f"Plusieurs communes correspondent : {choices}. Précisez le département.")
    if not exact_matches:
        if department_code:
            raise ValueError(
                f"Aucune commune nommée « {commune_name} » trouvée dans le département "
                f"{department_code}."
            )
        raise ValueError(
            f"Aucune commune nommée exactement « {commune_name} » trouvée. "
            "Vérifiez l'orthographe ou précisez son code département."
        )

    match = exact_matches[0]
    department_name = match.get("departement", {}).get("nom")
    code = match.get("code")
    resolved_department_code = match.get("codeDepartement")
    if not department_name or not code or not resolved_department_code:
        raise ValueError("Les informations administratives de cette commune sont incomplètes.")
    return {
        "name": match["nom"],
        "code": code,
        "department_code": resolved_department_code,
        "department_name": department_name,
    }


def request_geo_api(params, timeout=(10, 45), status=None):
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(
                GEO_API_COMMUNES_URL,
                params=params,
                timeout=timeout,
            )
            response.raise_for_status()
            return response
        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
        ):
            if attempt == max_attempts:
                raise
            if status is not None:
                status.update(
                    label=(
                        "Le service des communes ne répond pas; "
                        f"nouvelle tentative {attempt + 1}/{max_attempts}..."
                    )
                )
            time.sleep(attempt)


def resolve_commune_query(commune_name, department_code):
    commune = resolve_commune(commune_name, department_code)
    return f"{commune['name']}, {commune['department_name']}, France"


def fetch_touching_communes(commune_name, department_code, status):
    commune_name = commune_name.strip()
    department_code = department_code.strip().upper()
    status.update(label="Recherche de la commune dans les données IGN...")
    escaped_name = commune_name.replace("'", "''")
    commune_filter = f"nom_officiel ILIKE '{escaped_name}'"
    if department_code:
        escaped_department_code = department_code.replace("'", "''")
        commune_filter += (
            " AND code_insee_du_departement = "
            f"'{escaped_department_code}'"
        )

    commune_boundaries = fetch_ign_layer(
        None,
        "ADMINEXPRESS-COG.LATEST:commune",
        "Recherche de la commune sélectionnée",
        status,
        property_names=(
            "geometrie,nom_officiel,code_insee,code_insee_du_departement"
        ),
        extra_params={"CQL_FILTER": commune_filter},
    )
    required_columns = {
        "nom_officiel",
        "code_insee",
        "code_insee_du_departement",
    }
    if commune_boundaries.empty or not required_columns.issubset(
        commune_boundaries.columns
    ):
        raise ValueError("La commune sélectionnée est introuvable dans les données IGN.")

    selected_rows = commune_boundaries[
        commune_boundaries["nom_officiel"].map(
            lambda name: isinstance(name, str)
            and name.casefold() == commune_name.casefold()
        )
    ]
    if department_code:
        selected_rows = selected_rows[
            selected_rows["code_insee_du_departement"].astype(str).str.upper()
            == department_code
        ]
    if selected_rows.empty:
        raise ValueError(
            f"Aucune commune nommée « {commune_name} » "
            "ne correspond aux données IGN."
        )
    if len(selected_rows) > 1:
        choices = ", ".join(
            f"{row['nom_officiel']} ({row['code_insee_du_departement']})"
            for _, row in selected_rows.iterrows()
        )
        raise ValueError(
            f"Plusieurs communes correspondent : {choices}. "
            "Précisez le département."
        )

    selected_row = selected_rows.iloc[0]
    selected = {
        "name": selected_row["nom_officiel"],
        "code": selected_row["code_insee"],
        "department_code": selected_row["code_insee_du_departement"],
    }
    if not all(isinstance(value, str) and value for value in selected.values()):
        raise ValueError(
            "Les informations de la commune sélectionnée sont incomplètes dans IGN."
        )
    selected_boundary = selected_rows.geometry.union_all()
    if selected_boundary.is_empty or not selected_boundary.is_valid:
        raise ValueError("Le contour de la commune sélectionnée est invalide.")

    status.update(label="Recherche des communes limitrophes...")
    nearby_communes = fetch_ign_layer(
        selected_boundary.buffer(0.002),
        "ADMINEXPRESS-COG.LATEST:commune",
        "Contours des communes",
        status,
        property_names=(
            "geometrie,nom_officiel,code_insee,code_insee_du_departement"
        ),
    )
    if nearby_communes.empty or "code_insee" not in nearby_communes.columns:
        raise ValueError("Aucun contour communal IGN n'a été reçu.")
    selected_rows = nearby_communes[
        nearby_communes["code_insee"] == selected["code"]
    ]
    if selected_rows.empty:
        raise ValueError("La commune sélectionnée est absente des contours IGN.")
    selected_boundary = selected_rows.geometry.union_all()

    touching_communes = [
        {
            "name": selected["name"],
            "department_code": selected["department_code"],
            "boundary": selected_boundary,
        }
    ]
    for _, candidate in nearby_communes.iterrows():
        if candidate.get("code_insee") == selected["code"]:
            continue
        boundary = candidate.geometry
        name = candidate.get("nom_officiel")
        candidate_department = candidate.get("code_insee_du_departement")
        if (
            boundary is not None
            and not boundary.is_empty
            and boundary.touches(selected_boundary)
            and isinstance(name, str)
            and isinstance(candidate_department, str)
        ):
            touching_communes.append(
                {
                    "name": name,
                    "department_code": candidate_department,
                    "boundary": boundary,
                }
            )

    return touching_communes


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_commune_suggestions(query):
    response = request_geo_api(
        {
            "nom": query,
            "fields": "nom,codeDepartement,departement",
            "format": "json",
            "limit": 10,
        },
        timeout=(5, 15),
    )
    matches = response.json()
    if not isinstance(matches, list):
        raise ValueError("Réponse invalide du service de suggestions des communes.")

    suggestions = []
    for match in matches:
        department_code = match.get("codeDepartement")
        name = match.get("nom")
        if isinstance(name, str) and isinstance(department_code, str):
            suggestions.append((name, department_code))
    return suggestions


def fetch_ign_layer(
    polygon,
    type_name,
    label,
    status,
    property_names="geometrie",
    extra_params=None,
):
    bbox = None
    if polygon is not None:
        minx, miny, maxx, maxy = polygon.bounds
        bbox = f"{minx},{miny},{maxx},{maxy},EPSG:4326"
    features = []
    start_index = 0
    total_features = None

    while total_features is None or start_index < total_features:
        params = {
            "SERVICE": "WFS",
            "VERSION": "2.0.0",
            "REQUEST": "GetFeature",
            "TYPENAMES": type_name,
            "PROPERTYNAME": property_names,
            "OUTPUTFORMAT": "application/json",
            "SRSNAME": "EPSG:4326",
            "COUNT": IGN_WFS_PAGE_SIZE,
            "STARTINDEX": start_index,
        }
        if bbox is not None:
            params["BBOX"] = bbox
        if extra_params:
            params.update(extra_params)

        for attempt in range(3):
            try:
                response = requests.get(IGN_WFS_URL, params=params, timeout=(10, 60))
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
                if attempt == 2:
                    raise RuntimeError(f"Connexion au service IGN impossible : {exc}") from exc
                time_to_wait = 2 ** attempt
                status.update(label=f"{label} : connexion IGN interrompue, nouvel essai dans {time_to_wait} s")
                time.sleep(time_to_wait)
                continue

            if response.status_code in {429, 500, 502, 503, 504}:
                if attempt == 2:
                    response.raise_for_status()
                time_to_wait = 2 ** attempt
                status.update(
                    label=f"{label} : service IGN momentanément indisponible, nouvel essai dans {time_to_wait} s"
                )
                time.sleep(time_to_wait)
                continue
            response.raise_for_status()
            try:
                payload = response.json()
            except requests.exceptions.JSONDecodeError as exc:
                if attempt == 2:
                    response_body = response.text.strip()[:200]
                    response_detail = response_body or "réponse vide"
                    raise RuntimeError(
                        f"Réponse invalide du service IGN pour {label} "
                        f"({type_name}, HTTP {response.status_code}) : "
                        f"{response_detail}"
                    ) from exc
                time_to_wait = 2 ** attempt
                status.update(
                    label=(
                        f"{label} : réponse IGN invalide, "
                        f"nouvel essai dans {time_to_wait} s"
                    )
                )
                time.sleep(time_to_wait)
                continue
            break
        else:
            raise RuntimeError(f"Impossible de récupérer la couche IGN {type_name}.")

        page = payload.get("features")
        if not isinstance(page, list):
            raise ValueError(f"Réponse WFS invalide pour la couche IGN {type_name}.")
        matched = payload.get("numberMatched", payload.get("totalFeatures"))
        try:
            total_features = int(matched)
        except (TypeError, ValueError):
            total_features = None

        if not page:
            if total_features is not None and start_index < total_features:
                raise RuntimeError(
                    f"Pagination WFS incomplète pour {type_name} : "
                    f"{start_index} objets reçus sur {total_features}."
                )
            break

        features.extend(page)
        start_index += len(page)
        total_label = f"{total_features:,}" if total_features is not None else "?"
        status.update(label=f"{label} : {start_index:,} / {total_label} objets reçus")
        if total_features is None and len(page) < IGN_WFS_PAGE_SIZE:
            break

    if not features:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")


def exclude_small_paths(routes):
    if "nature" not in routes.columns:
        raise ValueError("Le service IGN n'a pas fourni la nature des tronçons routiers.")
    small_paths = routes["nature"].isin(SMALL_PATH_NATURES)
    return routes.loc[~small_paths].copy(), int(small_paths.sum())


def filter_scan_data(bat_raw, routes_raw, union_zone, dist_route_val, rayon_iso_val, taille_groupe_max):
    scan_stats = {
        "Objets bâtiment reçus de l'IGN": len(bat_raw),
        "Objets voie reçus de l'IGN": len(routes_raw),
    }

    if bat_raw.empty or routes_raw.empty:
        scan_stats["Bâtiments polygonaux exploitables"] = 0
        scan_stats["Havens après filtre d'isolement"] = 0
        return gpd.GeoDataFrame(), scan_stats

    bat = bat_raw[bat_raw.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()
    routes = routes_raw[
        routes_raw.geometry.type.isin(["LineString", "MultiLineString"])
    ].copy()
    routes, ignored_paths = exclude_small_paths(routes)
    scan_stats["Chemins, sentiers et escaliers ignorés"] = ignored_paths
    scan_stats["Bâtiments polygonaux exploitables"] = len(bat)

    if bat.empty or routes.empty:
        scan_stats["Havens après filtre d'isolement"] = 0
        return gpd.GeoDataFrame(), scan_stats

    bat = bat.to_crs(epsg=2154)
    routes = routes.to_crs(epsg=2154)
    bat["geometry"] = bat["geometry"].buffer(0)
    bat = bat[
        bat.geometry.notna()
        & ~bat.geometry.is_empty
        & bat.geometry.is_valid
    ].copy()
    if bat.empty:
        scan_stats["Havens après filtre d'isolement"] = 0
        return gpd.GeoDataFrame(), scan_stats

    # Les empreintes qui se touchent (maison et garage attenant, par exemple)
    # forment une seule unité pour le calcul du nombre de voisins.
    merged_footprints = gpd.GeoSeries(
        [bat.geometry.union_all()],
        crs=bat.crs,
    ).explode(index_parts=False)
    bat = gpd.GeoDataFrame(
        geometry=merged_footprints.reset_index(drop=True),
        crs=bat.crs,
    )
    scan_stats["Bâtiments après fusion des empreintes contiguës"] = len(bat)

    centroids_gdf = gpd.GeoDataFrame(geometry=bat.geometry.centroid, crs=bat.crs)
    nearest = gpd.sjoin_nearest(centroids_gdf, routes, how="left", distance_col="d_route")
    bat["d_route"] = nearest.groupby(nearest.index)["d_route"].min()

    search_zone = union_zone.buffer(SEARCH_BORDER_BUFFER_M)
    in_search_zone = bat.geometry.intersects(search_zone)
    far_from_route = bat["d_route"] >= dist_route_val
    candidates = bat[in_search_zone & far_from_route].copy()
    scan_stats["Bâtiments dans la zone de recherche (commune + 800 m)"] = int(
        in_search_zone.sum()
    )
    scan_stats["Bâtiments assez éloignés des voies"] = int(far_from_route.sum())
    scan_stats["Bâtiments après zone et distance"] = len(candidates)

    if candidates.empty:
        scan_stats["Havens après filtre d'isolement"] = 0
        return gpd.GeoDataFrame(), scan_stats

    coords_toutes = np.column_stack([
        bat.geometry.centroid.x.to_numpy(),
        bat.geometry.centroid.y.to_numpy(),
    ])
    nn = NearestNeighbors(radius=rayon_iso_val, metric="euclidean")
    nn.fit(coords_toutes)

    candidate_positions = np.flatnonzero((in_search_zone & far_from_route).to_numpy())
    group_sizes = {}
    isolated_enough = []
    candidate_group_sizes = []
    for candidate_position in candidate_positions:
        candidate_position = int(candidate_position)
        if candidate_position not in group_sizes:
            members = {candidate_position}
            frontier = [candidate_position]
            while frontier and len(members) <= taille_groupe_max:
                current_position = frontier.pop()
                neighbors = nn.radius_neighbors(
                    coords_toutes[current_position:current_position + 1],
                    return_distance=False,
                )[0]
                for neighbor in neighbors:
                    neighbor = int(neighbor)
                    if neighbor in members:
                        continue
                    members.add(neighbor)
                    if len(members) > taille_groupe_max:
                        break
                    frontier.append(neighbor)

            group_size = min(len(members), taille_groupe_max + 1)
            for member in members:
                group_sizes[member] = group_size

        candidate_group_sizes.append(group_sizes[candidate_position])
        isolated_enough.append(group_sizes[candidate_position] <= taille_groupe_max)

    candidates["taille_hameau"] = np.asarray(candidate_group_sizes, dtype=int)
    isolated_enough = np.asarray(isolated_enough, dtype=bool)
    scan_stats["Havens après filtre d'isolement"] = int(isolated_enough.sum())
    results = candidates[isolated_enough].copy().to_crs(epsg=4326)
    return results, scan_stats


# --- INITIALISATION ÉTATS ---
if 'map_center' not in st.session_state:
    st.session_state.map_center = None
if 'last_res' not in st.session_state:
    st.session_state.last_res = None
if 'last_commune_boundary' not in st.session_state:
    st.session_state.last_commune_boundary = None
if 'hidden_havens' not in st.session_state:
    st.session_state.hidden_havens = {}
if 'last_hide_action' not in st.session_state:
    st.session_state.last_hide_action = ""
if 'highlighted_havens' not in st.session_state:
    st.session_state.highlighted_havens = {}
if 'last_highlight_action' not in st.session_state:
    st.session_state.last_highlight_action = ""
if 'reopen_haven_popup' not in st.session_state:
    st.session_state.reopen_haven_popup = None
if 'zoom_level' not in st.session_state:
    st.session_state.zoom_level = 13
if 'last_city' not in st.session_state:
    st.session_state.last_city = ""
if 'search_history' not in st.session_state:
    st.session_state.search_history = []
if 'selected_commune' not in st.session_state:
    st.session_state.selected_commune = ""
if 'scan_data' not in st.session_state:
    st.session_state.scan_data = None
if 'scan_cache' not in st.session_state:
    st.session_state.scan_cache = {}
if 'scan_filter_settings' not in st.session_state:
    st.session_state.scan_filter_settings = None
if 'scan_stats' not in st.session_state:
    st.session_state.scan_stats = None
if 'dist_route_val' not in st.session_state:
    st.session_state.dist_route_val = 50
if 'rayon_iso_val' not in st.session_state:
    st.session_state.rayon_iso_val = 120
if 'taille_groupe_max' not in st.session_state:
    st.session_state.taille_groupe_max = 3
if 'active_scan_state' not in st.session_state:
    st.session_state.active_scan_state = None

if not st.session_state.get("persistent_scan_state_loaded", False):
    active_scan_state = load_persistent_active_state()
    if active_scan_state is not None:
        saved_hidden_havens = active_scan_state.get("hidden_havens", {})
        if isinstance(saved_hidden_havens, dict):
            st.session_state.hidden_havens.update(
                {
                    city_key: {
                        haven_id
                        for haven_id in haven_ids
                        if type(haven_id) is int and haven_id >= 0
                    }
                    for city_key, haven_ids in saved_hidden_havens.items()
                    if isinstance(city_key, str) and isinstance(haven_ids, list)
                }
            )
        city_key = active_scan_state.get("city_key")
        if isinstance(city_key, str):
            cached_scan = load_persistent_scan_cache(city_key)
            if cached_scan is not None:
                st.session_state.scan_cache[city_key] = cached_scan
                scan_data = cached_scan.get("scan_data")
                if isinstance(scan_data, dict):
                    st.session_state.last_city = city_key
                    st.session_state.scan_data = scan_data
                    st.session_state.last_commune_boundary = cached_scan.get("boundary")
                    st.session_state.map_center = cached_scan.get(
                        "map_center",
                        scan_data.get("commune_center"),
                    )
                    st.session_state.last_res = cached_scan.get("last_res")
                    st.session_state.scan_filter_settings = cached_scan.get(
                        "filter_settings"
                    )
                    st.session_state.scan_stats = cached_scan.get("scan_stats")
                    st.session_state.active_scan_state = active_scan_state
                    st.session_state.selected_commune = active_scan_state.get(
                        "commune_name",
                        "",
                    )
                    st.session_state["commune_query"] = ""
                    st.session_state["department_input"] = active_scan_state.get(
                        "department_code",
                        "",
                    )
                    search_history = active_scan_state.get("search_history", [])
                    if isinstance(search_history, list):
                        st.session_state.search_history = [
                            tuple(entry)
                            for entry in search_history
                            if isinstance(entry, (list, tuple)) and len(entry) == 2
                        ]
                    filter_settings = active_scan_state.get("filter_settings")
                    if (
                        isinstance(filter_settings, list)
                        and len(filter_settings) == 3
                        and all(isinstance(value, int) for value in filter_settings)
                        and 0 <= filter_settings[0] <= 300
                        and 0 <= filter_settings[1] <= MAX_ISOLATION_RADIUS_M
                        and 1 <= filter_settings[2] <= 13
                    ):
                        st.session_state.dist_route_val = filter_settings[0]
                        st.session_state.rayon_iso_val = filter_settings[1]
                        st.session_state.taille_groupe_max = filter_settings[2]
            else:
                st.warning(
                    "La dernière recherche est mémorisée, mais ses données locales "
                    "ne sont plus disponibles. Relancez le scan pour cette commune."
                )
    st.session_state.persistent_scan_state_loaded = True


def apply_search_profile(distance_from_route, isolation_radius):
    st.session_state["dist_route_val"] = distance_from_route
    st.session_state["rayon_iso_val"] = isolation_radius


def format_commune_option(option):
    if isinstance(option, tuple):
        name, department = option
        return f"{name} ({department})" if department else name
    return option


def record_search_history():
    commune = st.session_state.get("commune_query", "")
    department = st.session_state.get("department_input", "")
    commune = commune.strip()
    if not commune:
        return
    st.session_state.selected_commune = commune
    st.session_state["commune_query"] = ""
    entry = (commune, department.strip().upper())
    st.session_state.search_history = [
        entry,
        *(previous for previous in st.session_state.search_history if previous != entry),
    ][:10]


def remove_search_history_entry(entry):
    st.session_state.search_history = [
        previous
        for previous in st.session_state.search_history
        if previous != entry
    ]
    active_scan_state = st.session_state.active_scan_state
    if isinstance(active_scan_state, dict):
        active_scan_state["search_history"] = st.session_state.search_history
        save_persistent_active_state(active_scan_state)


def apply_commune_suggestion(selection):
    st.session_state["commune_query"] = selection[0]
    st.session_state["department_input"] = selection[1]
    record_search_history()
    st.session_state["scan_requested"] = True


@st.fragment
def commune_search():
    query = st.text_input(
        "Commune :",
        placeholder="Commencez à taper un nom",
        key="commune_query",
        type="search",
        live="350ms",
    ).strip()

    recent = [
        entry for entry in st.session_state.search_history
        if not query or entry[0].casefold().startswith(query.casefold())
    ]
    suggestions = recent
    if len(query) >= 2:
        try:
            matches = fetch_commune_suggestions(query)
        except requests.exceptions.RequestException as exc:
            st.warning(f"Suggestions de communes momentanément indisponibles : {exc}")
        else:
            prefix = query.casefold()
            matches.sort(key=lambda entry: not entry[0].casefold().startswith(prefix))
            for entry in matches:
                if entry not in suggestions:
                    suggestions.append(entry)
                if len(suggestions) == 10:
                    break

    if suggestions:
        with st.container(key="commune-suggestions", border=True):
            for index, suggestion in enumerate(suggestions):
                suggestion_column, remove_column = st.columns([0.78, 0.22])
                with suggestion_column:
                    st.button(
                        format_commune_option(suggestion),
                        key=(
                            f"commune_suggestion_{suggestion[1]}_"
                            f"{suggestion[0]}_{index}"
                        ),
                        on_click=apply_commune_suggestion,
                        args=(suggestion,),
                        use_container_width=True,
                    )
                with remove_column:
                    if suggestion in st.session_state.search_history:
                        st.button(
                            "✕",
                            key=(
                                f"remove_commune_suggestion_{suggestion[1]}_"
                                f"{suggestion[0]}_{index}"
                            ),
                            help="Supprimer cette commune de l'historique",
                            on_click=remove_search_history_entry,
                            args=(suggestion,),
                            use_container_width=True,
                        )
                    else:
                        st.empty()

    if st.session_state.pop("scan_requested", False):
        st.session_state["scan_requested_for_app"] = True
        st.rerun(scope="app")


@st.fragment
def display_haven_map(map_widget):
    map_data = st_folium(
        copy.deepcopy(map_widget),
        width="100%",
        height=700,
        key="main_map",
        returned_objects=["last_object_clicked_popup"],
        center=tuple(st.session_state.map_center),
        zoom=st.session_state.zoom_level,
    )
    map_action = map_data.get("last_object_clicked_popup") if map_data else None
    hide_action_prefix = f"__HIDE_HAVEN__:{st.session_state.last_city}:"
    if (
        isinstance(map_action, str)
        and map_action.startswith(hide_action_prefix)
        and map_action != st.session_state.last_hide_action
    ):
        hidden_id_text = map_action[len(hide_action_prefix):].split(":", 1)[0]
        if hidden_id_text.isdecimal():
            hidden_id = int(hidden_id_text)
            st.session_state.last_hide_action = map_action
            city_hidden_ids = st.session_state.hidden_havens.setdefault(
                st.session_state.last_city,
                set(),
            )
            if hidden_id not in city_hidden_ids:
                city_hidden_ids.add(hidden_id)
                persist_hidden_havens()
                st.rerun(scope="app")

    for action_prefix, should_highlight in (
        (f"__HIGHLIGHT_HAVEN__:{st.session_state.last_city}:", True),
        (f"__UNHIGHLIGHT_HAVEN__:{st.session_state.last_city}:", False),
    ):
        if (
            isinstance(map_action, str)
            and map_action.startswith(action_prefix)
            and map_action != st.session_state.last_highlight_action
        ):
            haven_id_text = map_action[len(action_prefix):].split(":", 1)[0]
            if haven_id_text.isdecimal():
                haven_id = int(haven_id_text)
                st.session_state.last_highlight_action = map_action
                city_highlighted_ids = st.session_state.highlighted_havens.setdefault(
                    st.session_state.last_city,
                    set(),
                )
                if should_highlight and haven_id not in city_highlighted_ids:
                    city_highlighted_ids.add(haven_id)
                    st.session_state.reopen_haven_popup = str(haven_id)
                    st.rerun(scope="app")
                if not should_highlight and haven_id in city_highlighted_ids:
                    city_highlighted_ids.remove(haven_id)
                    st.session_state.reopen_haven_popup = str(haven_id)
                    st.rerun(scope="app")

# --- STYLE CSS ---
st.markdown("""
    <style>
    div.stButton > button:first-child { background-color: #d32f2f; color: white; border-radius: 5px; font-weight: bold; }
    .stProgress > div > div > div > div { background-color: #d32f2f; }
    div[data-testid="stTextInput"] input:focus::placeholder { color: transparent; }
    div.st-key-commune-suggestions {
        margin-top: -0.75rem;
        padding: 0.2rem;
    }
    div.st-key-commune-suggestions div[data-testid="stButton"] > button {
        justify-content: flex-start;
        text-align: left;
        background: #202124;
        color: #ffffff !important;
        border: 0;
        border-radius: 0.3rem;
        box-shadow: none;
        padding: 0.35rem 0.6rem;
    }
    div.st-key-commune-suggestions div[data-testid="stButton"] > button p {
        color: #ffffff !important;
    }
    div.st-key-commune-suggestions div[data-testid="stButton"] > button:hover {
        background: #343a40;
        color: #ffffff !important;
        box-shadow: none;
    }
    div[class*="st-key-remove_commune_suggestion_"] div[data-testid="stButton"] > button {
        display: flex;
        min-width: 2.75rem !important;
        min-height: 2.75rem !important;
        align-items: center;
        justify-content: center;
        background: transparent !important;
        color: #fca5a5 !important;
        border: 0;
        border-radius: 0.3rem;
        box-shadow: none !important;
        overflow: visible;
        padding: 0 !important;
    }
    div[class*="st-key-remove_commune_suggestion_"] div[data-testid="stButton"] > button p,
    div[class*="st-key-remove_commune_suggestion_"] div[data-testid="stButton"] > button span {
        overflow: visible;
        margin: 0;
        color: #fca5a5 !important;
        font-family: Arial, sans-serif;
        font-size: 1.4rem !important;
        font-weight: 700 !important;
        line-height: 1 !important;
        white-space: nowrap;
    }
    div[class*="st-key-remove_commune_suggestion_"] div[data-testid="stButton"] > button:hover {
        background: rgba(252, 165, 165, 0.12) !important;
    }
    div[class*="st-key-remove_commune_suggestion_"] div[data-testid="stButton"] > button:hover p,
    div[class*="st-key-remove_commune_suggestion_"] div[data-testid="stButton"] > button:hover span {
        color: #fecaca !important;
    }
    .st-key-search-profile-very-isolated button,
    .st-key-search-profile-medium button,
    .st-key-search-profile-less-isolated button {
        min-height: 2.6rem;
        padding: 0.4rem 0.65rem;
        height: auto;
        white-space: normal !important;
        text-overflow: clip;
        border: 2px solid #bbf7d0;
        border-radius: 10px;
        background: linear-gradient(115deg, #15803d, #065f46) !important;
        color: #ffffff !important;
        box-shadow: 0 3px 0 #064e3b, 0 5px 14px rgba(5, 150, 105, 0.38);
        transition: transform 150ms ease, box-shadow 150ms ease, background 150ms ease;
    }
    .st-key-search-profile-very-isolated button p,
    .st-key-search-profile-medium button p,
    .st-key-search-profile-less-isolated button p {
        color: #ffffff !important;
        font-size: 1rem;
        font-weight: 800;
        line-height: 1.15;
        margin: 0;
        overflow: visible;
        overflow-wrap: anywhere;
        text-overflow: clip;
        white-space: normal !important;
    }
    .st-key-search-profile-very-isolated button:hover,
    .st-key-search-profile-medium button:hover,
    .st-key-search-profile-less-isolated button:hover {
        background: linear-gradient(115deg, #16a34a, #047857) !important;
        transform: translateY(-2px) scale(1.025);
        box-shadow: 0 4px 0 #064e3b, 0 8px 20px rgba(5, 150, 105, 0.5);
    }
    .st-key-search-profile-very-isolated button:active,
    .st-key-search-profile-medium button:active,
    .st-key-search-profile-less-isolated button:active {
        transform: translateY(2px) scale(0.99);
        box-shadow: 0 1px 0 #064e3b, 0 3px 9px rgba(5, 150, 105, 0.35);
    }
    .st-key-search-profile-very-isolated button:focus-visible,
    .st-key-search-profile-medium button:focus-visible,
    .st-key-search-profile-less-isolated button:focus-visible {
        outline: 3px solid #86efac;
        outline-offset: 2px;
    }
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
        min-height: 3.5rem;
        border: 0;
        border-radius: 12px;
        background: linear-gradient(135deg, #f44336, #b71c1c);
        color: white;
        box-shadow: 0 6px 16px rgba(183, 28, 28, 0.35);
        transition: transform 150ms ease, box-shadow 150ms ease, filter 150ms ease;
    }
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p {
        font-size: 1.15rem;
        font-weight: 800;
    }
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {
        transform: translateY(-2px) scale(1.02);
        filter: brightness(1.08);
        box-shadow: 0 9px 22px rgba(183, 28, 28, 0.45);
    }
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:active {
        transform: translateY(0) scale(0.99);
    }
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:focus-visible {
        outline: 3px solid #ff8a80;
        outline-offset: 3px;
    }
    @media (prefers-reduced-motion: reduce) {
        .st-key-search-profile-very-isolated button,
        .st-key-search-profile-medium button,
        .st-key-search-profile-less-isolated button {
            transition: none;
        }
        .st-key-search-profile-very-isolated button:hover,
        .st-key-search-profile-medium button:hover,
        .st-key-search-profile-less-isolated button:hover,
        .st-key-search-profile-very-isolated button:active,
        .st-key-search-profile-medium button:active,
        .st-key-search-profile-less-isolated button:active {
            transform: none;
        }
        div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
            transition: none;
        }
    }
    </style>
""", unsafe_allow_html=True)

st.title("🏡 Haven Radar")
st.caption("Trouve la pépite.")

# --- BARRE LATÉRALE ---
with st.sidebar:
    st.header("Paramètres du Scan")
    lancer_scan = st.button(
        "🚀 Lancer le scan",
        use_container_width=True,
        type="primary",
        on_click=record_search_history,
    )
    commune_search()
    commune_in = (
        st.session_state.get("commune_query", "").strip()
        or st.session_state.selected_commune
    )
    department_code = st.text_input(
        "Département (code, facultatif) :",
        placeholder="Ex. 75, 2A, 971",
        key="department_input",
    )
    lancer_scan_voisins = st.button(
        "🚀 Scanner les communes limitrophes",
        help="Inclut la commune sélectionnée et toutes les communes qui la touchent.",
        use_container_width=True,
        on_click=record_search_history,
    )
    with st.container(key="search-profiles"):
        for profile_key, profile_name, distance_from_route, isolation_radius in SEARCH_PROFILES:
            st.button(
                profile_name,
                key=f"search-profile-{profile_key}",
                help=(
                    f"Distance minimale aux routes : {distance_from_route} m. "
                    f"Rayon de voisinage : {isolation_radius} m."
                ),
                on_click=apply_search_profile,
                args=(distance_from_route, isolation_radius),
                use_container_width=True,
                type="secondary",
            )
    dist_route_val = st.slider(
        "Distance Route (m) :",
        0,
        300,
        key="dist_route_val",
    )
    rayon_iso_val = st.slider(
        "Rayon Isolement (m) :",
        0,
        MAX_ISOLATION_RADIUS_M,
        key="rayon_iso_val",
    )
    taille_groupe_max = st.number_input(
        "Maisons max par groupe isolé :",
        1,
        13,
        key="taille_groupe_max",
    )
    st.caption("Yolo.")
    
# --- TÉLÉCHARGEMENT DES DONNÉES ---
scan_from_suggestion = st.session_state.pop("scan_requested_for_app", False)
filter_settings = (dist_route_val, rayon_iso_val, taille_groupe_max)
scan_communes = None
if lancer_scan or scan_from_suggestion or lancer_scan_voisins:
    if not commune_in:
        st.error("⚠️ Entrez une commune.")
    else:
        if lancer_scan_voisins:
            neighbor_city_key = (
                f"{commune_in.strip().casefold()}|"
                f"{department_code.strip().upper()}|communes-limitrophes"
            )
            cached_neighbor_scan = get_cached_scan(neighbor_city_key)
            if cached_neighbor_scan is not None:
                scan_communes = [
                    {
                        "name": commune_in.strip(),
                        "department_code": department_code.strip().upper(),
                    }
                ]
            else:
                try:
                    with st.status(
                        "Recherche des communes limitrophes...",
                        expanded=True,
                    ) as status:
                        scan_communes = fetch_touching_communes(
                            commune_in,
                            department_code,
                            status,
                        )
                except (
                    requests.exceptions.RequestException,
                    RuntimeError,
                    ValueError,
                ) as exc:
                    st.error(
                        "❌ Impossible de trouver les communes limitrophes : "
                        f"{exc}"
                    )
                    scan_communes = []
        else:
            scan_communes = [
                {
                    "name": commune_in.strip(),
                    "department_code": department_code.strip().upper(),
                }
            ]

if scan_communes:
        history_entry = (
            commune_in.strip(),
            department_code.strip().upper(),
        )
        st.session_state.search_history = [
            history_entry,
            *(
                previous
                for previous in st.session_state.search_history
                if previous != history_entry
            ),
        ][:10]
        st.session_state.selected_commune = commune_in.strip()
        city_key = f"{commune_in.strip().casefold()}|{department_code.strip().upper()}"
        if lancer_scan_voisins:
            city_key = f"{city_key}|communes-limitrophes"

        st.session_state.last_city = city_key
        cached_scan = get_cached_scan(city_key)
        if cached_scan is not None:
            st.session_state.scan_data = cached_scan["scan_data"]
            st.session_state.last_commune_boundary = cached_scan["boundary"]
            st.session_state.map_center = cached_scan.get(
                "map_center",
                cached_scan["scan_data"]["commune_center"],
            )
            has_cached_result = cached_scan["filter_settings"] == filter_settings
            st.session_state.scan_filter_settings = (
                filter_settings if has_cached_result else None
            )
            st.session_state.last_res = (
                cached_scan["last_res"] if has_cached_result else None
            )
            st.session_state.scan_stats = (
                cached_scan["scan_stats"] if has_cached_result else None
            )
            st.info("Résultats et données rechargés depuis la mémoire.")
        else:
            st.session_state.scan_data = None
            st.session_state.scan_filter_settings = None
            st.session_state.scan_stats = None
            st.session_state.last_res = None
            st.session_state.last_commune_boundary = None
            st.session_state.map_center = None

            try:
                with st.status("Exécution du Scan...", expanded=True) as status:
                    bat_layers = []
                    route_layers = []
                    commune_zones = []
                    commune_boundaries = []
                    commune_center = None
                    for index, commune in enumerate(scan_communes, start=1):
                        status.update(
                            label=(
                                f"Commune {index}/{len(scan_communes)} : "
                                f"{commune['name']}"
                            )
                        )
                        st.write(
                            f"{index}/{len(scan_communes)} - "
                            f"Localisation de {commune['name']}..."
                        )
                        if lancer_scan_voisins:
                            boundary_wgs84 = commune["boundary"]
                            union_zone = (
                                gpd.GeoSeries(
                                    [boundary_wgs84],
                                    crs=4326,
                                )
                                .to_crs(epsg=2154)
                                .union_all()
                            )
                        else:
                            geocoding_query = resolve_commune_query(
                                commune["name"],
                                commune["department_code"],
                            )
                            base = ox.geocode_to_gdf(
                                geocoding_query
                            ).to_crs(epsg=2154)
                            union_zone = base.geometry.union_all()
                            boundary_wgs84 = (
                                base.to_crs(epsg=4326).geometry.union_all()
                            )
                        commune_zones.append(union_zone)
                        commune_boundaries.append(boundary_wgs84)
                        if commune_center is None:
                            boundary_center = boundary_wgs84.centroid
                            commune_center = [
                                boundary_center.y,
                                boundary_center.x,
                            ]

                        bbox_m = union_zone.buffer(
                            SEARCH_BORDER_BUFFER_M + MAX_ISOLATION_RADIUS_M
                        )
                        bbox_wgs84 = (
                            gpd.GeoSeries([bbox_m], crs=2154)
                            .to_crs(epsg=4326)
                            .iloc[0]
                        )

                        st.write(
                            f"Téléchargement des données IGN pour "
                            f"{commune['name']}..."
                        )
                        bat_layers.append(
                            fetch_ign_layer(
                                bbox_wgs84,
                                "BDTOPO_V3:batiment",
                                f"Bâtiments ({commune['name']})",
                                status,
                            )
                        )
                        route_layers.append(
                            fetch_ign_layer(
                                bbox_wgs84,
                                "BDTOPO_V3:troncon_de_route",
                                f"Voies ({commune['name']})",
                                status,
                                property_names="geometrie,nature",
                            )
                        )

                    union_zone = gpd.GeoSeries(
                        commune_zones,
                        crs=2154,
                    ).union_all()
                    boundary_wgs84 = gpd.GeoSeries(
                        commune_boundaries,
                        crs=4326,
                    ).union_all()
                    st.session_state.last_commune_boundary = (
                        boundary_wgs84.__geo_interface__
                    )
                    st.session_state.map_center = commune_center
                    st.session_state.scan_data = {
                        "bat_raw": gpd.GeoDataFrame(
                            pd.concat(bat_layers, ignore_index=True),
                            crs="EPSG:4326",
                        ),
                        "routes_raw": gpd.GeoDataFrame(
                            pd.concat(route_layers, ignore_index=True),
                            crs="EPSG:4326",
                        ),
                        "union_zone": union_zone,
                        "commune_center": commune_center,
                    }
                    st.session_state.scan_cache[city_key] = {
                        "scan_data": st.session_state.scan_data,
                        "boundary": st.session_state.last_commune_boundary,
                        "map_center": commune_center,
                        "filter_settings": None,
                        "last_res": None,
                        "scan_stats": None,
                    }
                    save_persistent_scan_cache(
                        city_key,
                        st.session_state.scan_cache[city_key],
                    )
                    status.update(
                        label="Données téléchargées !",
                        state="complete",
                        expanded=False,
                    )
            except Exception as e:
                st.error(f"❌ Erreur lors de l'exécution : {str(e)}")

        if st.session_state.scan_data is not None:
            st.session_state.active_scan_state = {
                "city_key": city_key,
                "commune_name": commune_in.strip(),
                "department_code": department_code.strip().upper(),
                "filter_settings": list(filter_settings),
                "search_history": st.session_state.search_history,
                "hidden_havens": serialize_hidden_havens(),
            }
            save_persistent_active_state(st.session_state.active_scan_state)

            for cached_city_key, cached_city in st.session_state.scan_cache.items():
                if not persistent_scan_path(cached_city_key).exists():
                    save_persistent_scan_cache(cached_city_key, cached_city)

# --- FILTRAGE DES DONNÉES ---
scan_stats = st.session_state.scan_stats
if st.session_state.scan_data is not None:
    if filter_settings != st.session_state.scan_filter_settings:
        try:
            center_on_results = st.session_state.scan_filter_settings is None
            with st.spinner("Mise à jour des résultats selon les filtres..."):
                scan_data = st.session_state.scan_data
                results, scan_stats = filter_scan_data(
                    scan_data["bat_raw"],
                    scan_data["routes_raw"],
                    scan_data["union_zone"],
                    dist_route_val,
                    rayon_iso_val,
                    taille_groupe_max,
                )
            st.session_state.last_res = results
            st.session_state.scan_stats = scan_stats
            st.session_state.scan_filter_settings = filter_settings
            if center_on_results and not results.empty:
                st.session_state.map_center = [
                    results.geometry.centroid.y.mean(),
                    results.geometry.centroid.x.mean(),
                ]
            cached_scan = st.session_state.scan_cache.get(st.session_state.last_city)
            if cached_scan is not None:
                cached_scan["filter_settings"] = filter_settings
                cached_scan["last_res"] = results
                cached_scan["scan_stats"] = scan_stats
                cached_scan["map_center"] = st.session_state.map_center
                save_persistent_scan_cache(
                    st.session_state.last_city,
                    cached_scan,
                )
            if st.session_state.active_scan_state is not None:
                st.session_state.active_scan_state["filter_settings"] = list(
                    filter_settings
                )
                st.session_state.active_scan_state["search_history"] = (
                    st.session_state.search_history
                )
                save_persistent_active_state(st.session_state.active_scan_state)
        except Exception as e:
            st.error(f"❌ Erreur lors du filtrage : {str(e)}")
            st.session_state.last_res = gpd.GeoDataFrame()
            st.session_state.scan_stats = None
    scan_stats = st.session_state.scan_stats

if scan_stats:
    with st.expander("Détail du filtrage du scan"):
        for label, count in scan_stats.items():
            st.write(f"- {label} : {count}")

# --- AFFICHAGE RESULTATS ET CARTE ---
if st.session_state.last_res is not None:
    res = st.session_state.last_res
    hidden_haven_ids = st.session_state.hidden_havens.get(
        st.session_state.last_city,
        set(),
    )
    highlighted_haven_ids = st.session_state.highlighted_havens.get(
        st.session_state.last_city,
        set(),
    )
    visible_res = res.loc[~res.index.isin(hidden_haven_ids)]
    if not res.empty:
        st.success(
            f"✅ {len(res)} Havens détectés "
            f"({len(visible_res)} visibles sur la carte)."
        )

    if not res.empty or st.session_state.last_commune_boundary is not None:
        if res.empty:
            st.warning("⚠️ Aucun Haven trouvé avec ces critères sur cette commune.")
        st.caption("Cliquez sur un Haven pour agir depuis son info-bulle.")
        if hidden_haven_ids and st.button(
            "Réafficher tous les Havens",
            key="show-hidden-havens",
        ):
            st.session_state.hidden_havens[st.session_state.last_city] = set()
            persist_hidden_havens()
            st.rerun()

        m = folium.Map(
            location=st.session_state.scan_data["commune_center"],
            zoom_start=13,
            max_zoom=MAX_MAP_ZOOM,
            tiles=None,
        )
        
        folium.TileLayer(
            tiles='https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}', 
            attr='Google', 
            name='Satellite', 
            max_zoom=MAX_MAP_ZOOM,
            max_native_zoom=MAX_MAP_ZOOM,
            overlay=False,
            show=False,
        ).add_to(m)
        
        folium.TileLayer(
            tiles=(
                'https://data.geopf.fr/wmts?SERVICE=WMTS&VERSION=1.0.0&REQUEST=GetTile'
                '&LAYER=GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2&STYLE=normal&FORMAT=image/png'
                '&TILEMATRIXSET=PM_0_19&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}'
            ),
            attr='© IGN',
            name='Carte Standard (IGN)',
            max_zoom=MAX_MAP_ZOOM,
            max_native_zoom=19,
            overlay=False,
            show=True,
        ).add_to(m)

        folium.TileLayer(
            tiles=(
                'https://data.geopf.fr/wmts?SERVICE=WMTS&VERSION=1.0.0&REQUEST=GetTile'
                '&LAYER=ORTHOIMAGERY.ORTHOPHOTOS.1950-1965'
                '&STYLE=BDORTHOHISTORIQUE&FORMAT=image/png'
                '&TILEMATRIXSET=PM_0_18&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}'
            ),
            attr='© IGN - Photographies aériennes historiques',
            name='Photos aériennes IGN (1950-1965)',
            max_zoom=MAX_MAP_ZOOM,
            max_native_zoom=18,
            overlay=False,
            show=False,
        ).add_to(m)

        if st.session_state.last_commune_boundary is not None:
            folium.GeoJson(
                st.session_state.last_commune_boundary,
                name="Contour de la commune",
                style_function=lambda _: {
                    "color": "#d32f2f",
                    "weight": 3,
                    "fillColor": "#d32f2f",
                    "fillOpacity": 0.08,
                },
            ).add_to(m)

        result_layer = folium.FeatureGroup(name="Havens détectés")
        city_key_html = html.escape(st.session_state.last_city, quote=True)
        haven_action_onclick = (
            "event.preventDefault();event.stopPropagation();"
            "const actionName=this.dataset.havenAction.toUpperCase();"
            "const actionId=\"__\"+actionName+\"_HAVEN__:\""
            "+this.dataset.cityKey+\":\"+this.dataset.havenId+\":\"+Date.now();"
            "window.parent.postMessage({isStreamlitMessage:true,"
            "type:\"streamlit:setComponentValue\","
            "value:{last_object_clicked_popup:actionId},"
            "dataType:\"json\"},\"*\");return false;"
        )
        reopen_haven_popup = st.session_state.reopen_haven_popup
        for i, (idx, row) in enumerate(visible_res.iterrows()):
            lat, lon = row.geometry.centroid.y, row.geometry.centroid.x
            is_highlighted = idx in highlighted_haven_ids
            highlight_action = "unhighlight" if is_highlighted else "highlight"
            highlight_label = (
                "Retirer la surbrillance"
                if is_highlighted
                else "Mettre en surbrillance"
            )
            pop_html = f"""<div style='font-family:Arial; width:170px;'><b>HAVEN #{i+1}</b><br><small>{int(row['taille_hameau'])} bât.</small><hr>
            <a href='https://www.google.com/maps/search/?api=1&query={lat},{lon}' target='_blank'>🗺️ Google Maps</a><br>
            <a href='https://waze.com/ul?ll={lat},{lon}&navigate=yes' target='_blank'>🚙 Waze</a><br>
            <button type="button" onclick='{haven_action_onclick}' data-haven-action="{highlight_action}" data-haven-id="{idx}" data-city-key="{city_key_html}" style="margin-top:8px;padding:6px 10px;background:#facc15;color:#111827;border:0;border-radius:6px;cursor:pointer;font-weight:bold;width:100%;">✨ {highlight_label}</button><br>
            <button type="button" onclick='{haven_action_onclick}' data-haven-action="hide" data-haven-id="{idx}" data-city-key="{city_key_html}" style="margin-top:6px;padding:6px 10px;background:#15803d;color:white;border:0;border-radius:6px;cursor:pointer;font-weight:bold;width:100%;">Masquer ce Haven</button></div>"""

            if is_highlighted:
                icon_c = (
                    f'<div class="haven-highlight-marker" style="background:#ffeb3b;'
                    f'border:4px solid #e11d48;border-radius:50%;width:34px;height:34px;'
                    f'color:#111827;font-weight:900;font-size:14px;display:flex;'
                    f'justify-content:center;align-items:center;'
                    f'box-shadow:0 0 0 5px rgba(225,29,72,.72),'
                    f'0 0 24px 10px rgba(255,235,59,.95);">'
                    f'{i+1}</div>'
                )
                marker_size = (42, 42)
                marker_anchor = (21, 21)
            else:
                icon_c = (
                    f'<div style="background-color:red;border:2px solid white;'
                    f'border-radius:50%;width:22px;height:22px;color:white;'
                    f'font-weight:bold;font-size:10px;display:flex;'
                    f'justify-content:center;align-items:center;">{i+1}</div>'
                )
                marker_size = (26, 26)
                marker_anchor = (13, 13)
            folium.Marker(
                [lat, lon],
                popup=folium.Popup(
                    pop_html,
                    max_width=200,
                    show=str(idx) == reopen_haven_popup,
                ),
                icon=folium.DivIcon(
                    html=icon_c,
                    icon_size=marker_size,
                    icon_anchor=marker_anchor,
                ),
                zIndexOffset=1000 if is_highlighted else 0,
            ).add_to(result_layer)

        st.session_state.reopen_haven_popup = None
        result_layer.add_to(m)
        folium.LayerControl(position="topright", collapsed=False).add_to(m)
        haven_marker_style = MacroElement()
        haven_marker_style._template = Template(
            """
            {% macro script(this, kwargs) %}
            (function() {
                const markerStyle = document.createElement("style");
                markerStyle.textContent =
                    "@keyframes haven-highlight-pulse {"
                    + "0%, 100% { transform: scale(1); }"
                    + "50% { transform: scale(1.16); }"
                    + "}"
                    + ".haven-highlight-marker {"
                    + "animation: haven-highlight-pulse 1.4s ease-in-out infinite;"
                    + "transform-origin: center;"
                    + "}"
                    + "@media (prefers-reduced-motion: reduce) {"
                    + ".haven-highlight-marker { animation: none !important; }"
                    + "}";
                document.head.appendChild(markerStyle);
            })();
            {% endmacro %}
            """
        )
        m.add_child(haven_marker_style)
        display_haven_map(m)

        if not res.empty:
            csv = res[['taille_hameau', 'd_route']].assign(lat=res.geometry.centroid.y, lon=res.geometry.centroid.x).to_csv(index=False)
            st.download_button("📥 Télécharger CSV", csv, "haven_radar.csv", "text/csv")
    elif st.session_state.last_commune_boundary is None:
        st.warning("⚠️ Aucun Haven trouvé avec ces critères sur cette commune.")
