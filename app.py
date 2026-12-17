import base64
import copy
import html
import hashlib
import json
import os
import pickle
import queue
import re
import tempfile
import threading
import time
import unicodedata
import warnings
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium
import numpy as np
from folium.plugins import MeasureControl
from branca.element import MacroElement, Template
from sklearn.neighbors import NearestNeighbors

# --- CONFIGURATION ---
warnings.filterwarnings("ignore")
st.set_page_config(page_title="Haven Radar | Maisons isolées en pleine nature", layout="wide")

IS_MOBILE = "Mobi" in (st.context.headers.get("User-Agent") or "")
IGN_WFS_URL = "https://data.geopf.fr/wfs/ows"
IGN_WFS_PAGE_SIZE = 1000
IGN_MAX_PARALLEL_REQUESTS = 6
IGN_REQUEST_SLOTS = threading.BoundedSemaphore(IGN_MAX_PARALLEL_REQUESTS)
IGN_THREAD_LOCAL = threading.local()
GEO_API_COMMUNES_URL = "https://geo.api.gouv.fr/communes"
COMMUNE_INDEX_PATH = Path(__file__).resolve().parent / "cache" / "communes.json"
COMMUNE_INDEX_MAX_AGE_S = 30 * 24 * 3600
MAX_COMMUNE_SUGGESTIONS = 40
# Déposez vos propres images dans ce dossier pour remplacer celles de Wikimedia Commons.
LOCAL_PHOTOS_DIR = Path(__file__).resolve().parent / "photos"
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
COMMONS_HEADERS = {"User-Agent": "HavenRadar/1.0 (application locale de recherche)"}
COMMONS_PHOTOS = (
    "File:2017-04 Le Teilleul abandoned house 01.jpg",
    "File:Ferme Rudel, Sainte-Eulalie, Ardèche, France 01.jpg",
    "File:2017-04 Le Teilleul abandoned house 06.jpg",
    "File:Villiers-en-Bière Fortoiseau ruines de la ferme du château.jpg",
    "File:Chaumière Saint-Philbert2.jpg",
    "File:Maison-cevenole.JPG",
)
COMMONS_FALLBACK_CATEGORY = "Category:Abandoned houses in France"
PHOTO_COUNT = 5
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


def persistent_results_path(city_key):
    return persistent_scan_path(city_key).with_suffix(".results.pkl")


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

    scan = saved_scan["scan"]
    results_path = persistent_results_path(city_key)
    if results_path.exists():
        try:
            with results_path.open("rb") as results_file:
                scan.update(pickle.load(results_file))
        except Exception as exc:
            # Sans ce fichier, les résultats sont simplement recalculés.
            st.warning(f"Derniers résultats illisibles, ils seront recalculés : {exc}")
            scan.update(filter_settings=None, last_res=None, scan_stats=None)
    return scan


def get_cached_scan(city_key):
    cached_scan = st.session_state.scan_cache.get(city_key)
    if cached_scan is None:
        cached_scan = load_persistent_scan_cache(city_key)
        if cached_scan is not None:
            st.session_state.scan_cache[city_key] = cached_scan
    return cached_scan


def write_pickle_atomically(target_path, payload):
    temporary_path = None
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".scan-cache-",
            dir=target_path.parent,
            delete=False,
        ) as cache_file:
            temporary_path = Path(cache_file.name)
            pickle.dump(payload, cache_file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary_path, target_path)
    except (OSError, pickle.PicklingError, TypeError) as exc:
        st.error(f"Impossible d'enregistrer le cache de cette recherche : {exc}")
    finally:
        if temporary_path is not None and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError as exc:
                st.error(f"Impossible de nettoyer le fichier temporaire : {exc}")


def save_persistent_scan_cache(city_key, scan):
    """Enregistre le scan complet (données IGN comprises)."""
    # Un ancien fichier de résultats ne doit pas écraser ce nouveau scan.
    persistent_results_path(city_key).unlink(missing_ok=True)
    write_pickle_atomically(
        persistent_scan_path(city_key), {"version": 1, "scan": scan}
    )


def save_persistent_results(city_key, scan):
    """Après un changement de filtre, évite de réécrire toutes les données IGN."""
    write_pickle_atomically(
        persistent_results_path(city_key),
        {
            key: scan.get(key)
            for key in ("filter_settings", "last_res", "scan_stats", "map_center")
        },
    )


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


def normalize_name(text):
    """Ignore majuscules, accents, tirets et apostrophes ; « st » vaut « saint »."""
    text = text.casefold().replace("œ", "oe").replace("æ", "ae")
    text = "".join(
        char for char in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(char)
    )
    text = " ".join(re.split(r"[\s\-'’]+", text)).strip()
    text = re.sub(r"\bste (?=\w)", "sainte ", text)
    return re.sub(r"\bst (?=\w)", "saint ", text)


def read_commune_file():
    try:
        with COMMUNE_INDEX_PATH.open(encoding="utf-8") as index_file:
            return json.load(index_file)
    except (OSError, ValueError):
        return None


@st.cache_resource(ttl=24 * 3600, show_spinner="Chargement de la liste des communes...")
def load_commune_index():
    """Toutes les communes de France, chargées une fois puis cherchées en mémoire."""
    communes = read_commune_file()
    is_fresh = (
        communes is not None
        and time.time() - COMMUNE_INDEX_PATH.stat().st_mtime < COMMUNE_INDEX_MAX_AGE_S
    )
    if not is_fresh:
        try:
            downloaded = request_geo_api(
                {
                    "fields": "nom,code,codeDepartement,departement,population",
                    "format": "json",
                },
                timeout=(5, 30),
            ).json()
            if not isinstance(downloaded, list) or not downloaded:
                raise ValueError("Liste des communes vide ou invalide.")
        except (requests.exceptions.RequestException, ValueError):
            if communes is None:
                raise
        else:
            communes = downloaded
            try:
                COMMUNE_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
                temporary_path = COMMUNE_INDEX_PATH.with_suffix(".tmp")
                temporary_path.write_text(
                    json.dumps(communes, ensure_ascii=False), encoding="utf-8"
                )
                os.replace(temporary_path, COMMUNE_INDEX_PATH)
            except OSError:
                pass  # La liste reste disponible en mémoire.
    return [
        {
            "key": normalize_name(commune["nom"]),
            "name": commune["nom"],
            "code": commune["code"],
            "department_code": commune["codeDepartement"],
            "department_name": (commune.get("departement") or {}).get("nom", ""),
            "population": commune.get("population") or 0,
        }
        for commune in communes
        if commune.get("nom") and commune.get("code") and commune.get("codeDepartement")
    ]


def get_commune_index():
    try:
        return load_commune_index()
    except (requests.exceptions.RequestException, ValueError, OSError):
        return []


def search_communes(query, index):
    """Nom exact, puis début du nom, début d'un mot, et enfin n'importe où."""
    wanted = normalize_name(query)
    if not wanted:
        return []
    ranked = []
    for commune in index:
        key = commune["key"]
        if wanted not in key:
            continue
        if key == wanted:
            rank = 0
        elif key.startswith(wanted):
            rank = 1
        elif f" {wanted}" in key:
            rank = 2
        else:
            rank = 3
        ranked.append((rank, -commune["population"], key, commune["department_code"], commune))
    ranked.sort(key=lambda item: item[:4])
    return [item[4] for item in ranked]


def matching_communes(name, department_code, index):
    wanted = normalize_name(name)
    return [
        commune for commune in index
        if commune["key"] == wanted
        and (not department_code or commune["department_code"] == department_code)
    ]


def fetch_selected_commune(commune_name, department_code, status):
    """Retrouve une commune et son contour officiel dans les données IGN."""
    commune_name = commune_name.strip()
    department_code = department_code.strip().upper()
    status.update(label="Recherche de la commune dans les données IGN...")
    known = matching_communes(commune_name, department_code, get_commune_index())
    insee_code = known[0]["code"] if len(known) == 1 else None
    if insee_code:
        commune_filter = f"code_insee = '{insee_code}'"
    else:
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

    if insee_code:
        selected_rows = commune_boundaries[
            commune_boundaries["code_insee"] == insee_code
        ]
    else:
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
    return selected, selected_boundary


def fetch_touching_communes(commune_name, department_code, status):
    selected, selected_boundary = fetch_selected_commune(
        commune_name, department_code, status
    )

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


def ign_session():
    """Une connexion HTTP réutilisée par fil d'exécution."""
    if not hasattr(IGN_THREAD_LOCAL, "session"):
        IGN_THREAD_LOCAL.session = requests.Session()
    return IGN_THREAD_LOCAL.session


class QueuedStatus:
    """Streamlit n'accepte l'affichage que depuis le fil principal."""

    def __init__(self, messages):
        self.messages = messages

    def update(self, label=None, **_):
        self.messages.put(label)


def run_parallel(tasks, status):
    """Exécute des fonctions f(status) en parallèle et renvoie leurs résultats dans l'ordre."""
    messages = queue.Queue()
    queued_status = QueuedStatus(messages)
    executor = ThreadPoolExecutor(max_workers=IGN_MAX_PARALLEL_REQUESTS)
    try:
        futures = [executor.submit(task, queued_status) for task in tasks]
        pending = set(futures)
        while pending:
            done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            label = None
            while not messages.empty():
                label = messages.get()
            if label is not None:
                status.update(label=label)
            for future in done:
                future.result()  # remonte immédiatement la première erreur
        return [future.result() for future in futures]
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def request_ign_page(params, type_name, label, status):
    for attempt in range(3):
        try:
            with IGN_REQUEST_SLOTS:
                response = ign_session().get(IGN_WFS_URL, params=params, timeout=(10, 60))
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
    return page, total_features


def strip_tags(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def fetch_commons_photos():
    def query(extra):
        response = requests.get(
            COMMONS_API_URL,
            params={
                "action": "query",
                "format": "json",
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|mime",
                "iiurlwidth": 960,
                **extra,
            },
            headers=COMMONS_HEADERS,
            timeout=(3, 8),
        )
        response.raise_for_status()
        return list(response.json().get("query", {}).get("pages", {}).values())

    def to_photo(page):
        info = (page.get("imageinfo") or [{}])[0]
        if info.get("mime") != "image/jpeg" or not info.get("thumburl"):
            return None
        metadata = info.get("extmetadata", {})
        author = strip_tags(metadata.get("Artist", {}).get("value")) or "auteur non précisé"
        license_name = strip_tags(metadata.get("LicenseShortName", {}).get("value"))
        return {
            "title": page.get("title", ""),
            "src": info["thumburl"],
            "page": info.get("descriptionurl", ""),
            "credit": ", ".join(filter(None, (author[:60], license_name))),
        }

    pages = {page.get("title"): page for page in query({"titles": "|".join(COMMONS_PHOTOS)})}
    photos = [to_photo(pages[title]) for title in COMMONS_PHOTOS if title in pages]
    photos = [photo for photo in photos if photo]
    if len(photos) < PHOTO_COUNT:
        extra = query(
            {
                "generator": "categorymembers",
                "gcmtitle": COMMONS_FALLBACK_CATEGORY,
                "gcmtype": "file",
                "gcmlimit": 20,
            }
        )
        known = {photo["title"] for photo in photos}
        for page in extra:
            photo = to_photo(page)
            if photo and photo["title"] not in known:
                photos.append(photo)
    if not photos:
        raise ValueError("Aucune photo reçue.")
    return photos[:PHOTO_COUNT]


def load_local_photos():
    if not LOCAL_PHOTOS_DIR.is_dir():
        return []
    mime_types = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp"}
    photos = []
    for path in sorted(LOCAL_PHOTOS_DIR.iterdir()):
        kind = mime_types.get(path.suffix.lower())
        if kind:
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            photos.append({"src": f"data:image/{kind};base64,{data}", "page": "", "credit": ""})
        if len(photos) == PHOTO_COUNT:
            break
    return photos


def render_photo_gallery():
    """Occupe la place de la carte tant qu'aucune recherche n'a été lancée."""
    photos = load_local_photos()
    if not photos:
        try:
            photos = fetch_commons_photos()
        except (requests.exceptions.RequestException, ValueError):
            return []
    figures = "".join(
        f'<figure><img src="{html.escape(photo["src"], quote=True)}" '
        'alt="Vieille bâtisse en pierre à restaurer"></figure>'
        for photo in photos
    )
    st.markdown(
        f'<div class="haven-gallery count-{len(photos)}">{figures}</div>',
        unsafe_allow_html=True,
    )
    return photos


def render_photo_credits(photos):
    """La licence CC BY-SA impose de citer les auteurs : une ligne repliée suffit."""
    links = "".join(
        f'<li><a href="{html.escape(photo["page"], quote=True)}" target="_blank">'
        f'{html.escape(photo["credit"])}</a></li>'
        for photo in photos
        if photo["credit"]
    )
    if links:
        st.markdown(
            '<details class="haven-credits"><summary>Crédits photos (Wikimedia Commons)'
            f"</summary><ul>{links}</ul></details>",
            unsafe_allow_html=True,
        )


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
    base_params = {
        "SERVICE": "WFS",
        "VERSION": "2.0.0",
        "REQUEST": "GetFeature",
        "TYPENAMES": type_name,
        "PROPERTYNAME": property_names,
        "OUTPUTFORMAT": "application/json",
        "SRSNAME": "EPSG:4326",
        "COUNT": IGN_WFS_PAGE_SIZE,
    }
    if bbox is not None:
        base_params["BBOX"] = bbox
    if extra_params:
        base_params.update(extra_params)

    def get_page(start_index, page_status):
        params = {**base_params, "STARTINDEX": start_index}
        return request_ign_page(params, type_name, label, page_status)

    features, total_features = get_page(0, status)
    page_size = len(features)

    # La première page indique le total : les suivantes partent en parallèle.
    if total_features is not None and 0 < page_size < total_features:
        status.update(label=f"{label} : {total_features:,} objets à recevoir")
        offsets = range(page_size, total_features, page_size)
        pages = run_parallel(
            [lambda s, offset=offset: get_page(offset, s) for offset in offsets],
            status,
        )
        for offset, (page, _) in zip(offsets, pages):
            if len(features) != offset:
                break  # page incomplète : on reprend séquentiellement ci-dessous
            features.extend(page)

    last_page_size = page_size
    while (
        len(features) < total_features
        if total_features is not None
        else last_page_size == IGN_WFS_PAGE_SIZE
    ):
        page, total_features = get_page(len(features), status)
        if not page:
            if total_features is not None and len(features) < total_features:
                raise RuntimeError(
                    f"Pagination WFS incomplète pour {type_name} : "
                    f"{len(features)} objets reçus sur {total_features}."
                )
            break
        features.extend(page)
        last_page_size = len(page)
        status.update(label=f"{label} : {len(features):,} objets reçus")

    if not features:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")


def drop_duplicate_features(layer):
    """Les emprises de communes voisines se recouvrent : un objet, une seule fois."""
    if layer.empty:
        return layer
    keys = pd.DataFrame({"wkb": layer.geometry.to_wkb()}, index=layer.index)
    if "nature" in layer.columns:
        keys["nature"] = layer["nature"]
    return layer.loc[~keys.duplicated()].reset_index(drop=True)


def exclude_small_paths(routes):
    if "nature" not in routes.columns:
        raise ValueError("Le service IGN n'a pas fourni la nature des tronçons routiers.")
    small_paths = routes["nature"].isin(SMALL_PATH_NATURES)
    return routes.loc[~small_paths].copy(), int(small_paths.sum())


def prepare_footprints(bat_raw, routes_raw):
    """Partie lourde du filtrage, indépendante des curseurs."""
    scan_stats = {
        "Objets bâtiment reçus de l'IGN": len(bat_raw),
        "Objets voie reçus de l'IGN": len(routes_raw),
    }

    if bat_raw.empty or routes_raw.empty:
        scan_stats["Bâtiments polygonaux exploitables"] = 0
        return None, scan_stats

    bat = bat_raw[bat_raw.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()
    routes = routes_raw[
        routes_raw.geometry.type.isin(["LineString", "MultiLineString"])
    ].copy()
    routes, ignored_paths = exclude_small_paths(routes)
    scan_stats["Chemins, sentiers et escaliers ignorés"] = ignored_paths
    scan_stats["Bâtiments polygonaux exploitables"] = len(bat)

    if bat.empty or routes.empty:
        return None, scan_stats

    bat = bat.to_crs(epsg=2154)
    routes = routes.to_crs(epsg=2154)
    bat["geometry"] = bat["geometry"].buffer(0)
    bat = bat[
        bat.geometry.notna()
        & ~bat.geometry.is_empty
        & bat.geometry.is_valid
    ].copy()
    if bat.empty:
        return None, scan_stats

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

    return bat, scan_stats


def filter_scan_data(prepared, union_zone, dist_route_val, rayon_iso_val, taille_groupe_max):
    bat, base_stats = prepared
    scan_stats = dict(base_stats)
    if bat is None:
        scan_stats["Havens après filtre d'isolement"] = 0
        return gpd.GeoDataFrame(), scan_stats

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
    candidate_position_set = set(candidate_positions.tolist())
    neighbors_by_position = {}

    # Une seule requête groupée pour tous les candidats (bien plus rapide qu'une par une).
    for position, neighbors in zip(
        candidate_positions.tolist(),
        nn.radius_neighbors(coords_toutes[candidate_positions], return_distance=False),
    ):
        neighbors_by_position[position] = {
            int(neighbor) for neighbor in neighbors if int(neighbor) != position
        }

    def get_neighbors(position):
        if position not in neighbors_by_position:
            neighbors = nn.radius_neighbors(
                coords_toutes[position:position + 1],
                return_distance=False,
            )[0]
            neighbors_by_position[position] = {
                int(neighbor)
                for neighbor in neighbors
                if int(neighbor) != position
            }
        return neighbors_by_position[position]

    def isolated_candidate_pair(position):
        neighbors = get_neighbors(position)
        if len(neighbors) != 1:
            return None
        partner = next(iter(neighbors))
        if partner not in candidate_position_set:
            return None
        if get_neighbors(partner) != {position}:
            return None
        return partner

    group_sizes = {}
    isolated_pair_positions = set()
    isolated_enough = []
    candidate_group_sizes = []
    for candidate_position in candidate_positions:
        candidate_position = int(candidate_position)
        if candidate_position not in group_sizes:
            # Deux candidats seuls dans leur voisinage ne se pénalisent pas mutuellement.
            partner = isolated_candidate_pair(candidate_position)
            if partner is not None:
                group_sizes[candidate_position] = 1
                group_sizes[partner] = 1
                isolated_pair_positions.update((candidate_position, partner))
                candidate_group_sizes.append(1)
                isolated_enough.append(True)
                continue

            members = {candidate_position}
            frontier = [candidate_position]
            while frontier and len(members) <= taille_groupe_max:
                current_position = frontier.pop()
                for neighbor in get_neighbors(current_position):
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
        isolated_enough.append(
            candidate_position in isolated_pair_positions
            or group_sizes[candidate_position] <= taille_groupe_max
        )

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
if 'selected_department' not in st.session_state:
    st.session_state.selected_department = ""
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
        # Démarrage neutre : on garde l'historique et les Havens masqués,
        # mais aucune commune n'est rouverte automatiquement.
        search_history = active_scan_state.get("search_history", [])
        if isinstance(search_history, list):
            st.session_state.search_history = [
                tuple(entry)
                for entry in search_history
                if isinstance(entry, (list, tuple)) and len(entry) == 2
            ]
        st.session_state.active_scan_state = active_scan_state
    st.session_state.persistent_scan_state_loaded = True


def apply_search_profile(distance_from_route, isolation_radius):
    st.session_state["dist_route_val"] = distance_from_route
    st.session_state["rayon_iso_val"] = isolation_radius


def format_commune_option(option, department_names):
    name, department = option
    if not department:
        return name
    department_name = department_names.get(department, "")
    return f"{name} ({department} {department_name})".replace(" )", ")")


def select_commune(name, department):
    st.session_state.selected_commune = name
    st.session_state.selected_department = department
    st.session_state["commune_query"] = ""
    entry = (name, department)
    st.session_state.search_history = [
        entry,
        *(
            previous for previous in st.session_state.search_history
            # (nom, "") : entrée enregistrée par l'ancienne version, sans département.
            if previous not in (entry, (name, ""))
        ),
    ][:10]


def record_search_history():
    """Au clic sur un bouton : identifie la commune saisie, sans jamais deviner."""
    st.session_state.commune_error = ""
    query = st.session_state.get("commune_query", "").strip()
    if not query:
        return
    index = get_commune_index()
    if not index:
        select_commune(query, "")  # liste indisponible : le service IGN tranchera
        return
    matches = matching_communes(query, "", index)
    if not matches:
        matches = search_communes(query, index)
    if len(matches) == 1:
        select_commune(matches[0]["name"], matches[0]["department_code"])
    else:
        st.session_state.selected_commune = ""
        st.session_state.selected_department = ""
        st.session_state.commune_error = (
            "Cliquez sur la commune voulue dans la liste."
            if matches
            else f"Aucune commune ne correspond à « {query} »."
        )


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
    name, department = selection
    if not department:
        matches = matching_communes(name, "", get_commune_index())
        if len(matches) == 1:
            department = matches[0]["department_code"]
    st.session_state.commune_error = ""
    select_commune(name, department)
    st.session_state["scan_requested"] = True


@st.fragment
def commune_search():
    index = get_commune_index()
    query = st.text_input(
        "Commune",
        placeholder="Tapez les premières lettres",
        key="commune_query",
        type="search",
        live="150ms",
    ).strip()

    total = 0
    suggestions = []
    if query:
        if index:
            matches = search_communes(query, index)
            total = len(matches)
            suggestions = [
                (commune["name"], commune["department_code"])
                for commune in matches[:MAX_COMMUNE_SUGGESTIONS]
            ]
        elif len(query) >= 2:
            try:
                suggestions = fetch_commune_suggestions(query)
            except requests.exceptions.RequestException as exc:
                st.warning(f"Suggestions de communes momentanément indisponibles : {exc}")
        if not suggestions:
            st.caption("Aucune commune ne correspond.")
    else:
        suggestions = list(st.session_state.search_history)
        if suggestions:
            st.caption("Recherches récentes")

    if suggestions:
        department_names = {
            commune["department_code"]: commune["department_name"] for commune in index
        }
        with st.container(
            key="commune-suggestions",
            border=True,
            height=300 if len(suggestions) > 6 else "content",
        ):
            for position, suggestion in enumerate(suggestions):
                in_history = suggestion in st.session_state.search_history
                if in_history:
                    suggestion_column, remove_column = st.columns([0.82, 0.18])
                else:
                    suggestion_column, remove_column = st.container(), None
                with suggestion_column:
                    st.button(
                        format_commune_option(suggestion, department_names),
                        key=f"commune_suggestion_{suggestion[1]}_{suggestion[0]}_{position}",
                        on_click=apply_commune_suggestion,
                        args=(suggestion,),
                        width="stretch",
                    )
                if in_history:
                    with remove_column:
                        st.button(
                            "✕",
                            key=(
                                f"remove_commune_suggestion_{suggestion[1]}_"
                                f"{suggestion[0]}_{position}"
                            ),
                            help="Supprimer cette commune de l'historique",
                            on_click=remove_search_history_entry,
                            args=(suggestion,),
                            width="stretch",
                        )
        if total > len(suggestions):
            st.caption(f"{total:,} communes correspondent : continuez à taper.".replace(",", " "))

    if st.session_state.pop("scan_requested", False):
        st.session_state["scan_requested_for_app"] = True
        st.rerun(scope="app")


def build_haven_base_map(commune_boundary, commune_center):
    map_widget = folium.Map(
        location=commune_center,
        zoom_start=13,
        max_zoom=MAX_MAP_ZOOM,
        tiles=None,
    )
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
        attr="Google",
        name="Satellite",
        max_zoom=MAX_MAP_ZOOM,
        max_native_zoom=MAX_MAP_ZOOM,
        overlay=False,
        show=False,
    ).add_to(map_widget)
    folium.TileLayer(
        tiles=(
            "https://data.geopf.fr/wmts?SERVICE=WMTS&VERSION=1.0.0&REQUEST=GetTile"
            "&LAYER=GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2&STYLE=normal&FORMAT=image/png"
            "&TILEMATRIXSET=PM_0_19&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}"
        ),
        attr="© IGN",
        name="Carte Standard (IGN)",
        max_zoom=MAX_MAP_ZOOM,
        max_native_zoom=19,
        overlay=False,
        show=True,
    ).add_to(map_widget)
    folium.TileLayer(
        tiles=(
            "https://data.geopf.fr/wmts?SERVICE=WMTS&VERSION=1.0.0&REQUEST=GetTile"
            "&LAYER=ORTHOIMAGERY.ORTHOPHOTOS.1950-1965"
            "&STYLE=BDORTHOHISTORIQUE&FORMAT=image/png"
            "&TILEMATRIXSET=PM_0_18&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}"
        ),
        attr="© IGN - Photographies aériennes historiques",
        name="Photos aériennes IGN (1950-1965)",
        max_zoom=MAX_MAP_ZOOM,
        max_native_zoom=18,
        overlay=False,
        show=False,
    ).add_to(map_widget)
    if commune_boundary is not None:
        folium.GeoJson(
            commune_boundary,
            name="Contour de la commune",
            style_function=lambda _: {
                "color": "#d32f2f",
                "weight": 3,
                "fillColor": "#d32f2f",
                "fillOpacity": 0.08,
            },
        ).add_to(map_widget)
    MeasureControl(
        position="topleft",
        primary_length_unit="meters",
        secondary_length_unit="kilometers",
    ).add_to(map_widget)
    folium.LayerControl(position="topright", collapsed=IS_MOBILE).add_to(map_widget)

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
    map_widget.add_child(haven_marker_style)
    return map_widget


@st.fragment
def display_haven_map(res, commune_boundary, commune_center, city_key):
    hidden_haven_ids = st.session_state.hidden_havens.get(city_key, set())
    highlighted_haven_ids = st.session_state.highlighted_havens.get(city_key, set())
    visible_res = res.loc[~res.index.isin(hidden_haven_ids)]

    if not res.empty:
        st.success(
            f"{len(res)} lieux isolés (Havens) détectés, "
            f"dont {len(visible_res)} visibles sur la carte."
        )
    if res.empty:
        st.warning("Aucun Haven avec ces critères sur cette commune. Essayez le profil « Moins isolé ».")
    st.caption("Cliquez sur un point de la carte pour obtenir l'itinéraire, le mettre en surbrillance ou le masquer.")
    if hidden_haven_ids and st.button(
        "Réafficher tous les Havens",
        key="show-hidden-havens",
    ):
        st.session_state.hidden_havens[city_key] = set()
        persist_hidden_havens()

    map_base_key = (city_key, tuple(commune_center), id(commune_boundary))
    if st.session_state.get("haven_map_base_key") != map_base_key:
        st.session_state.haven_map_base = build_haven_base_map(
            commune_boundary,
            st.session_state.map_center or commune_center,
        )
        st.session_state.haven_map_base_key = map_base_key
    map_widget = copy.deepcopy(st.session_state.haven_map_base)

    result_layer = folium.FeatureGroup(name="Havens détectés")
    city_key_html = html.escape(city_key, quote=True)
    haven_action_onclick = (
        "event.preventDefault();event.stopPropagation();"
        "const actionName=this.dataset.havenAction.toUpperCase();"
        "const actionId=\"__\"+actionName+\"_HAVEN__:\""
        "+this.dataset.cityKey+\":\"+this.dataset.havenId+\":\"+Date.now();"
        "window.parent.postMessage({isStreamlitMessage:true,"
        "type:\"streamlit:setComponentValue\","
        "value:{last_geocoder_result:actionId},"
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
        <a href='https://www.google.com/maps/search/?api=1&query={lat},{lon}' target='_blank'>Ouvrir dans Google Maps</a><br>
        <a href='https://waze.com/ul?ll={lat},{lon}&navigate=yes' target='_blank'>Itinéraire Waze</a><br>
        <button type="button" onclick='{haven_action_onclick}' data-haven-action="{highlight_action}" data-haven-id="{idx}" data-city-key="{city_key_html}" style="margin-top:8px;padding:6px 10px;background:#facc15;color:#111827;border:0;border-radius:6px;cursor:pointer;font-weight:bold;width:100%;">{highlight_label}</button><br>
        <button type="button" onclick='{haven_action_onclick}' data-haven-action="hide" data-haven-id="{idx}" data-city-key="{city_key_html}" style="margin-top:6px;padding:6px 10px;background:#15803d;color:white;border:0;border-radius:6px;cursor:pointer;font-weight:bold;width:100%;">Masquer ce Haven</button></div>"""

        if is_highlighted:
            icon_html = (
                f'<div class="haven-highlight-marker" style="background:#ffeb3b;'
                f'border:4px solid #e11d48;border-radius:50%;width:34px;height:34px;'
                f'color:#111827;font-weight:900;font-size:14px;display:flex;'
                f'justify-content:center;align-items:center;'
                f'box-shadow:0 0 0 5px rgba(225,29,72,.72),'
                f'0 0 24px 10px rgba(255,235,59,.95);">{i+1}</div>'
            )
            marker_size = (42, 42)
            marker_anchor = (21, 21)
        else:
            icon_html = (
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
                html=icon_html,
                icon_size=marker_size,
                icon_anchor=marker_anchor,
            ),
            zIndexOffset=1000 if is_highlighted else 0,
        ).add_to(result_layer)

    st.session_state.reopen_haven_popup = None

    map_data = st_folium(
        map_widget,
        width="100%",
        height=460 if IS_MOBILE else 700,
        key="main_map",
        returned_objects=["last_geocoder_result"],
        feature_group_to_add=result_layer,
    )
    map_action = map_data.get("last_geocoder_result") if map_data else None
    hide_action_prefix = f"__HIDE_HAVEN__:{city_key}:"
    if (
        isinstance(map_action, str)
        and map_action.startswith(hide_action_prefix)
        and map_action != st.session_state.last_hide_action
    ):
        hidden_id_text = map_action[len(hide_action_prefix):].split(":", 1)[0]
        if hidden_id_text.isdecimal():
            hidden_id = int(hidden_id_text)
            st.session_state.last_hide_action = map_action
            city_hidden_ids = st.session_state.hidden_havens.setdefault(city_key, set())
            if hidden_id not in city_hidden_ids:
                city_hidden_ids.add(hidden_id)
                persist_hidden_havens()
                st.rerun(scope="fragment")

    for action_prefix, should_highlight in (
        (f"__HIGHLIGHT_HAVEN__:{city_key}:", True),
        (f"__UNHIGHLIGHT_HAVEN__:{city_key}:", False),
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
                    city_key,
                    set(),
                )
                if should_highlight and haven_id not in city_highlighted_ids:
                    city_highlighted_ids.add(haven_id)
                    st.session_state.reopen_haven_popup = str(haven_id)
                    st.rerun(scope="fragment")
                if not should_highlight and haven_id in city_highlighted_ids:
                    city_highlighted_ids.remove(haven_id)
                    st.session_state.reopen_haven_popup = str(haven_id)
                    st.rerun(scope="fragment")

# --- STYLE CSS ---
st.markdown("""
    <style>
    @import url("https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap");
    .block-container { padding-top: 3.5rem; max-width: 1280px; }
    .haven-hero {
        display: grid;
        grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.9fr);
        align-items: stretch;
        background: #064e3b;
        border-bottom: 4px solid #d32f2f;
        border-radius: 8px;
        overflow: hidden;
        margin-bottom: 0.5rem;
    }
    .haven-hero-text { padding: 2.4rem 2.4rem 2.2rem; color: #ffffff; }
    .haven-hero .haven-brand { font-size: 0.95rem; font-weight: 700; color: #bbf7d0; margin: 0 0 0.9rem; }
    .haven-hero .haven-title {
        font-family: "Source Serif 4", Georgia, serif;
        font-size: clamp(1.7rem, 2.7vw, 2.5rem);
        font-weight: 600;
        line-height: 1.15;
        color: #ffffff;
        padding: 0;
        margin: 0 0 1rem;
    }
    .haven-hero p { font-size: 1.02rem; line-height: 1.55; color: #e7f5ee; max-width: 36rem; margin: 0; }
    .haven-hero > svg { display: block; width: 100%; height: 100%; min-height: 210px; }
    .haven-hero.compact .haven-hero-text { padding: 1.1rem 1.6rem; }
    .haven-hero.compact .haven-title { font-size: 1.4rem; margin: 0; }
    .haven-hero.compact p { display: none; }
    .haven-hero.compact .haven-brand { margin-bottom: 0.3rem; }
    .haven-hero.compact > svg { min-height: 0; height: 100%; max-height: 130px; }
    .haven-gallery {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        grid-auto-rows: 240px;
        gap: 6px;
        margin-top: 0.6rem;
    }
    .haven-gallery figure { position: relative; margin: 0; overflow: hidden; border-radius: 6px; }
    .haven-gallery figure:first-child { grid-column: span 2; grid-row: span 2; }
    .haven-gallery.count-1 figure { grid-column: 1 / -1; }
    .haven-gallery.count-2 figure, .haven-gallery.count-3 figure:not(:first-child) { grid-column: span 2; }
    .haven-gallery.count-4 figure:last-child { grid-column: span 2; }
    .haven-gallery img { width: 100%; height: 100%; object-fit: cover; }
    .haven-credits { font-size: 0.75rem; opacity: 0.6; margin-top: 0.8rem; }
    .haven-credits summary { cursor: pointer; }
    .haven-steps {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 1.8rem;
        margin: 1.4rem 0 0.8rem;
        counter-reset: step;
    }
    .haven-steps div { border-top: 2px solid #15803d; padding-top: 0.8rem; counter-increment: step; }
    .haven-steps strong { display: block; margin-bottom: 0.25rem; }
    .haven-steps strong::before { content: counter(step) ". "; color: #d32f2f; }
    .haven-steps span { opacity: 0.8; font-size: 0.94rem; line-height: 1.5; }
    .haven-note { font-size: 0.85rem; opacity: 0.7; margin-top: 0.6rem; }
    @media (max-width: 760px) {
        .block-container { padding: 3rem 0.8rem 2rem; }
        .haven-hero, .haven-steps { grid-template-columns: minmax(0, 1fr); }
        .haven-hero-text { padding: 1.2rem 1.1rem; }
        .haven-hero .haven-title { font-size: 1.5rem; margin-bottom: 0.7rem; }
        .haven-hero p { font-size: 0.95rem; }
        .haven-hero > svg { min-height: 0; height: 140px; }
        .haven-hero.compact .haven-hero-text { padding: 0.8rem 1rem; }
        .haven-hero.compact .haven-title { font-size: 1.05rem; }
        .haven-hero.compact > svg { display: none; }
        .haven-gallery { grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-rows: auto; }
        .haven-gallery figure { height: 130px; }
        .haven-gallery figure:first-child { grid-row: span 1; height: 210px; }
        .haven-steps { gap: 0.9rem; }
        /* La croix de l'historique reste à côté du nom au lieu de passer dessous. */
        div.st-key-commune-suggestions div[data-testid="stHorizontalBlock"] { flex-wrap: nowrap; gap: 0.4rem; }
        div.st-key-commune-suggestions div[data-testid="stColumn"] { min-width: 0 !important; }
        div.st-key-commune-suggestions div[data-testid="stColumn"]:first-child { flex: 1 1 auto !important; }
        div.st-key-commune-suggestions div[data-testid="stColumn"]:last-child { flex: 0 0 3rem !important; }
        /* 16 px évite que l'iPhone zoome à la saisie. */
        div[data-testid="stTextInput"] input { font-size: 16px; }
    }
    div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"] {
        background: transparent;
        color: #d32f2f;
        border: 1.5px solid #d32f2f;
        border-radius: 6px;
        font-weight: 600;
    }
    div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover {
        background: rgba(211, 47, 47, 0.08);
    }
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
        color: #d32f2f !important;
        border: 0 !important;
        border-radius: 0.3rem;
        box-shadow: none !important;
        overflow: visible;
        padding: 0 !important;
    }
    div[class*="st-key-remove_commune_suggestion_"] div[data-testid="stButton"] > button p,
    div[class*="st-key-remove_commune_suggestion_"] div[data-testid="stButton"] > button span {
        overflow: visible;
        margin: 0;
        color: #d32f2f !important;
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
    div[class*="st-key-search-profile-"] div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"] {
        min-height: 2.5rem;
        height: auto;
        white-space: normal;
        border: 1px solid #15803d;
        border-radius: 6px;
        background: #065f46;
        color: #ffffff;
    }
    div[class*="st-key-search-profile-"] div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover {
        background: #15803d;
    }
    div[class*="st-key-search-profile-"] button p { color: #ffffff !important; font-weight: 600; }
    div[class*="st-key-search-profile-"] button:focus-visible { outline: 3px solid #86efac; outline-offset: 2px; }
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
        min-height: 3rem;
        border: 0;
        border-radius: 6px;
        background: #d32f2f;
        color: white;
    }
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p { font-size: 1.05rem; font-weight: 700; }
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover { background: #b71c1c; }
    div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:focus-visible {
        outline: 3px solid #ff8a80;
        outline-offset: 3px;
    }
    </style>
""", unsafe_allow_html=True)

HERO_ILLUSTRATION = (
    '<svg viewBox="0 0 480 300" preserveAspectRatio="xMidYMid slice" role="img" '
    'aria-label="Une maison seule au milieu des collines et des forêts">'
    '<rect width="480" height="300" fill="#d8ece2"/>'
    '<path d="M0 130 L70 82 L130 118 L215 62 L300 122 L385 78 L480 128 V300 H0Z" fill="#8fbfa8"/>'
    '<path d="M0 165 C90 122 170 140 250 168 C330 195 400 130 480 150 V300 H0Z" fill="#3f8f6c"/>'
    '<path d="M0 228 C110 172 190 188 270 205 C360 224 420 205 480 190 V300 H0Z" fill="#15803d"/>'
    '<g fill="#064e3b">'
    + "".join(
        f'<path d="M{x} {y - h} L{x + h * 0.32:.0f} {y} H{x - h * 0.32:.0f}Z"/>'
        for x, y, h in (
            (30, 244, 52), (55, 252, 40), (80, 240, 60), (108, 250, 36),
            (382, 232, 46), (408, 240, 64), (436, 230, 48), (462, 244, 56),
            (140, 172, 26), (158, 176, 20), (370, 166, 24), (392, 160, 30),
        )
    )
    + '</g>'
    '<ellipse cx="248" cy="212" rx="98" ry="36" fill="none" stroke="#facc15" '
    'stroke-width="2.5" stroke-dasharray="7 7"/>'
    '<rect x="222" y="184" width="52" height="34" fill="#ffffff"/>'
    '<path d="M214 186 L248 160 L282 186Z" fill="#d32f2f"/>'
    '<rect x="242" y="198" width="12" height="20" fill="#064e3b"/>'
    '<rect x="228" y="192" width="9" height="9" fill="#facc15"/>'
    '<rect x="259" y="192" width="9" height="9" fill="#facc15"/>'
    '</svg>'
)


def render_header(compact):
    illustration = HERO_ILLUSTRATION
    if compact:
        # Cadrage resserré sur la maison pour la version basse de la bannière.
        illustration = illustration.replace("0 0 480 300", "0 130 480 120")
    st.markdown(
        f'<div class="haven-hero{" compact" if compact else ""}">'
        '<div class="haven-hero-text">'
        '<div class="haven-brand">Haven Radar</div>'
        '<div class="haven-title" role="heading" aria-level="1">'
        'Découvrez des maisons isolées, loin des voisins et proches de la nature</div>'
        '<p>Choisissez une commune : la carte repère les habitations à l\'écart '
        'des routes et des autres maisons, pour celles et ceux qui cherchent un lieu '
        'de vie au calme, dans un environnement préservé.</p>'
        f'</div>{illustration}</div>',
        unsafe_allow_html=True,
    )


def render_welcome():
    photos = render_photo_gallery()
    st.markdown(
        '<div class="haven-steps">'
        '<div><strong>Choisissez une commune</strong><span>Tapez ses premières lettres '
        'puis cliquez sur son nom : la recherche démarre aussitôt.</span></div>'
        '<div><strong>Réglez l\'isolement</strong><span>Distance aux routes, rayon '
        'sans voisins et nombre de maisons acceptées dans un même groupe.</span></div>'
        '<div><strong>Explorez la carte</strong><span>Vue satellite, photos aériennes '
        'anciennes, itinéraire avec Google Maps ou Waze, export CSV.</span></div>'
        '</div>'
        '<div class="haven-note">Les lieux repérés sont calculés à partir des données '
        'IGN. Ce ne sont pas des annonces : leur disponibilité à la vente et leur '
        'environnement restent à vérifier.</div>',
        unsafe_allow_html=True,
    )
    render_photo_credits(photos)


# --- BARRE LATÉRALE ---
header_slot = st.container()
search_panel = st.container() if IS_MOBILE else st.sidebar
with search_panel:
    if not IS_MOBILE:
        st.header("Votre recherche")
    commune_search()
    commune_in = st.session_state.selected_commune
    if commune_in and not st.session_state.get("commune_query"):
        department = st.session_state.selected_department
        st.caption(
            f"Commune sélectionnée : {commune_in}" + (f" ({department})" if department else "")
        )
    lancer_scan = st.button(
        "Lancer la recherche",
        width="stretch",
        type="primary",
        on_click=record_search_history,
    )
    lancer_scan_voisins = st.button(
        "Inclure les communes limitrophes",
        help="Recherche dans la commune sélectionnée et dans toutes celles qui la touchent.",
        width="stretch",
        on_click=record_search_history,
    )
    if IS_MOBILE:
        settings_panel = st.expander("Réglages d'isolement")
    else:
        st.subheader("Niveau d'isolement")
        settings_panel = st.container()
    with settings_panel:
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
                    width="stretch",
                    type="secondary",
                )
        dist_route_val = st.slider(
            "Distance aux routes (m)",
            0,
            300,
            key="dist_route_val",
        )
        rayon_iso_val = st.slider(
            "Rayon sans voisins (m)",
            0,
            MAX_ISOLATION_RADIUS_M,
            key="rayon_iso_val",
        )
        taille_groupe_max = st.number_input(
            "Maisons au maximum par groupe isolé",
            1,
            13,
            key="taille_groupe_max",
        )

show_welcome = not (
    lancer_scan
    or lancer_scan_voisins
    or st.session_state.get("scan_requested_for_app")
    or st.session_state.last_res is not None
)
with header_slot:
    render_header(compact=not show_welcome)
if show_welcome:
    render_welcome()

# --- TÉLÉCHARGEMENT DES DONNÉES ---
scan_from_suggestion = st.session_state.pop("scan_requested_for_app", False)
filter_settings = (dist_route_val, rayon_iso_val, taille_groupe_max)
# Les boutons viennent d'être traités : on relit la commune retenue.
commune_in = st.session_state.selected_commune
department_code = st.session_state.selected_department
scan_communes = None
if lancer_scan or scan_from_suggestion or lancer_scan_voisins:
    if not commune_in:
        st.error(
            st.session_state.get("commune_error")
            or "Saisissez d'abord le nom d'une commune."
        )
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
                        "Impossible de trouver les communes limitrophes : "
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
                with st.status("Recherche en cours...", expanded=True) as status:
                    download_tasks = []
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
                        else:
                            _, boundary_wgs84 = fetch_selected_commune(
                                commune["name"],
                                commune["department_code"],
                                status,
                            )
                        union_zone = (
                            gpd.GeoSeries([boundary_wgs84], crs=4326)
                            .to_crs(epsg=2154)
                            .union_all()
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

                        for type_name, layer_label, fields in (
                            ("BDTOPO_V3:batiment", "Bâtiments", "geometrie"),
                            ("BDTOPO_V3:troncon_de_route", "Voies", "geometrie,nature"),
                        ):
                            download_tasks.append(
                                lambda task_status, bbox=bbox_wgs84, kind=type_name,
                                name=f"{layer_label} ({commune['name']})", fields=fields:
                                fetch_ign_layer(
                                    bbox, kind, name, task_status, property_names=fields
                                )
                            )

                    st.write("Téléchargement des données IGN (bâtiments et voies)...")
                    layers = run_parallel(download_tasks, status)
                    bat_layers = layers[0::2]
                    route_layers = layers[1::2]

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
                        "bat_raw": drop_duplicate_features(
                            gpd.GeoDataFrame(
                                pd.concat(bat_layers, ignore_index=True),
                                crs="EPSG:4326",
                            )
                        ),
                        "routes_raw": drop_duplicate_features(
                            gpd.GeoDataFrame(
                                pd.concat(route_layers, ignore_index=True),
                                crs="EPSG:4326",
                            )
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
                st.error(f"Erreur lors de l'exécution : {str(e)}")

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
                prepared_entry = st.session_state.get("prepared_scan")
                if prepared_entry is None or prepared_entry[0] is not scan_data:
                    prepared_entry = (
                        scan_data,
                        prepare_footprints(scan_data["bat_raw"], scan_data["routes_raw"]),
                    )
                    st.session_state.prepared_scan = prepared_entry
                results, scan_stats = filter_scan_data(
                    prepared_entry[1],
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
                save_persistent_results(st.session_state.last_city, cached_scan)
            if st.session_state.active_scan_state is not None:
                st.session_state.active_scan_state["filter_settings"] = list(
                    filter_settings
                )
                st.session_state.active_scan_state["search_history"] = (
                    st.session_state.search_history
                )
                save_persistent_active_state(st.session_state.active_scan_state)
        except Exception as e:
            st.error(f"Erreur lors du filtrage : {str(e)}")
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
    commune_boundary = st.session_state.last_commune_boundary
    if not res.empty or commune_boundary is not None:
        display_haven_map(
            res,
            commune_boundary,
            st.session_state.scan_data["commune_center"],
            st.session_state.last_city,
        )
        if not res.empty:
            csv = res[['taille_hameau', 'd_route']].assign(lat=res.geometry.centroid.y, lon=res.geometry.centroid.x).to_csv(index=False)
            st.download_button("Télécharger la liste (CSV)", csv, "haven_radar.csv", "text/csv")
    elif commune_boundary is None:
        st.warning("Aucun Haven avec ces critères sur cette commune. Essayez le profil « Moins isolé ».")