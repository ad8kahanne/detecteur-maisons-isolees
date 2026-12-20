import base64
import copy
import datetime
import html
import hashlib
import json
import math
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
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

import folium
import geopandas as gpd
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium
import numpy as np
from folium.plugins import MeasureControl
from branca.element import MacroElement, Template
from sklearn.neighbors import NearestNeighbors

# --- CONFIGURATION ---
warnings.filterwarnings("ignore")
st.set_page_config(page_title="Haven Radar | Maisons isolées en pleine nature", layout="wide")


def read_positive_int_env(name, default):
    """Lit un entier strictement positif dans l'environnement, sinon `default`."""
    try:
        value = int(os.environ.get(name, default))
    except ValueError:
        return default
    return value if value > 0 else default


IS_MOBILE = "Mobi" in (st.context.headers.get("User-Agent") or "")
IGN_WFS_URL = "https://data.geopf.fr/wfs/ows"
IGN_WFS_PAGE_SIZE = 1000
IGN_MAX_PARALLEL_REQUESTS = read_positive_int_env("IGN_MAX_PARALLEL_REQUESTS", 4)


@st.cache_resource(show_spinner=False)
def get_ign_shared_resources():
    """Objets de synchronisation communs à toutes les sessions du processus."""
    return {
        "request_slots": threading.BoundedSemaphore(IGN_MAX_PARALLEL_REQUESTS),
        "locks_guard": threading.Lock(),
        "commune_locks": {},  # city_key -> [verrou, nombre d'utilisateurs]
    }


IGN_SHARED = get_ign_shared_resources()
IGN_REQUEST_SLOTS = IGN_SHARED["request_slots"]
IGN_THREAD_LOCAL = threading.local()
GEO_API_COMMUNES_URL = "https://geo.api.gouv.fr/communes"
COMMUNE_INDEX_PATH = Path(__file__).resolve().parent / "cache" / "communes.json"
COMMUNE_INDEX_MAX_AGE_S = 30 * 24 * 3600
MAX_COMMUNE_SUGGESTIONS = 40
# Images affichées sur la page d'accueil.
LOCAL_PHOTOS_DIR = Path(__file__).resolve().parent / "photos"
PHOTO_COUNT = 5
MAX_ISOLATION_RADIUS_M = 600
SEARCH_BORDER_BUFFER_M = 800
MAX_MAP_ZOOM = 22
MAX_SURFACE_M2 = 500  # Curseur au maximum : aucune limite haute.
BUILDING_FIELDS = "geometrie,nature,usage_1,usage_2,etat_de_l_objet,nombre_de_logements"
# Type affiché -> (couleur du repère, pictogramme SVG).
BUILDING_STYLES = {
    "Maison": ("#d32f2f", '<path d="M3 11 12 3l9 8h-2.5v9h-5v-6h-3v6h-5v-9z"/>'),
    "Grange ou annexe": (
        "#8d5524",
        '<path d="M2 10 6 5l6-3 6 3 4 5h-2v11H4V10z"/>'
        '<path d="M8 13h8v8H8zm0 0 8 8m0-8-8 8" fill="none" stroke="#fff" stroke-width="1.6"/>',
    ),
    "Usage non précisé": (
        "#546e7a",
        '<path d="M4 21V8l8-4 8 4v13z"/>'
        '<path d="M9.5 11.5a2.5 2.5 0 1 1 3.5 2.3c-.8.4-1 .8-1 1.7m0 2v1.5" '
        'fill="none" stroke="#fff" stroke-width="1.8"/>',
    ),
}
SMALL_PATH_NATURES = {"Chemin", "Sentier", "Escalier"}
SEARCH_PROFILES = (
    ("very-isolated", "Très isolé", 100, 200),
    ("medium", "Équilibré", 50, 120),
    ("less-isolated", "Moins isolé", 25, 60),
)
PERSISTENT_SCAN_CACHE_DIR = Path(__file__).resolve().parent / "cache" / "scans"
SCAN_CACHE_VERSION = 3
SCAN_CACHE_MAX_AGE_S = 7 * 24 * 3600
SCAN_CACHE_MAX_TOTAL_MB = 500
MAP_BASE_VERSION = 5  # À incrémenter quand la carte de base change (invalide celle en session).
# Favoris : fichier JSON sur le serveur, conservé d'une visite à l'autre.
# HAVEN_FAVORITES_PATH permet de le placer sur un disque persistant.
FAVORITES_PATH = Path(
    os.environ.get("HAVEN_FAVORITES_PATH")
    or Path(__file__).resolve().parent / "data" / "favorites.json"
)
GOOGLE_MAPS_MAX_STOPS = 10  # 9 étapes + la destination par lien (à vérifier sur mobile).

# Bouton flottant (dans la page, hors de la carte) pour remonter à la recherche,
# et défilement automatique vers la carte quand une recherche vient de finir.
MOBILE_PAGE_HELPERS_JS = """
<script>
(function() {
    var doc, win;
    try { win = window.parent; doc = win.document; } catch (error) { return; }

    // Le code du bouton est injecté dans la PAGE (pas dans cette mini-fenêtre, qui est
    // détruite à chaque rafraîchissement) : le bouton reste donc utilisable à chaque fois.
    var oldScript = doc.getElementById("haven-top-script");
    if (oldScript) { oldScript.remove(); }
    var pageScript = doc.createElement("script");
    pageScript.id = "haven-top-script";
    pageScript.textContent =
        "window.havenScrollTop = function() {"
        + "var selectors = [\\"[data-testid='stMain']\\", 'section.main',"
        + " \\"[data-testid='stAppViewContainer']\\"];"
        + "selectors.forEach(function(selector) {"
        + "var element = document.querySelector(selector);"
        + "if (element && element.scrollTo) {"
        + "element.scrollTo({top: 0, behavior: 'smooth'}); }"
        + "});"
        + "window.scrollTo({top: 0, behavior: 'smooth'});"
        + "};";
    doc.head.appendChild(pageScript);

    var oldButton = doc.getElementById("haven-top-fab");
    if (oldButton) { oldButton.remove(); }
    var button = doc.createElement("button");
    button.id = "haven-top-fab";
    button.type = "button";
    button.textContent = "\\u2191 Remonter";
    button.setAttribute("onclick", "window.havenScrollTop()");
    button.style.cssText =
        "position:fixed;left:14px;bottom:18px;z-index:2147483000;"
        + "padding:12px 18px;border:0;border-radius:24px;background:#d32f2f;"
        + "color:#fff;font:700 15px Arial,sans-serif;"
        + "box-shadow:0 3px 12px rgba(0,0,0,.45);";
    doc.body.appendChild(button);

    __SCROLL_TO_MAP__
})();
</script>
"""


class NeighborLookupError(RuntimeError):
    pass


class IgnPageRejected(RuntimeError):
    """IGN refuse une page de résultats (HTTP 400)."""


def persistent_scan_path(city_key):
    city_hash = hashlib.sha256(city_key.encode("utf-8")).hexdigest()
    return PERSISTENT_SCAN_CACHE_DIR / f"{city_hash}.pkl"


def prune_scan_cache(max_age_s=SCAN_CACHE_MAX_AGE_S, max_total_mb=SCAN_CACHE_MAX_TOTAL_MB):
    """Supprime les caches expirés, puis les plus anciens au-delà de la taille maximale."""
    if not PERSISTENT_SCAN_CACHE_DIR.is_dir():
        return
    now = time.time()
    kept = []
    for path in PERSISTENT_SCAN_CACHE_DIR.iterdir():
        try:
            info = path.stat()
            if not path.is_file():
                continue
            # Les anciens .results.pkl contenaient des données propres à un utilisateur.
            if path.name.endswith(".results.pkl") or now - info.st_mtime > max_age_s:
                path.unlink(missing_ok=True)
                continue
        except OSError:
            continue  # Déjà supprimé par une autre session, ou inaccessible.
        kept.append((info.st_mtime, info.st_size, path))

    total_size = sum(size for _, size, _ in kept)
    for _, size, path in sorted(kept):
        if total_size <= max_total_mb * 1024 * 1024:
            break
        if path.name.startswith(".scan-cache-"):
            continue  # Écriture en cours dans une autre session.
        try:
            path.unlink(missing_ok=True)
        except OSError:
            continue
        total_size -= size


def load_persistent_scan_cache(city_key):
    scan_path = persistent_scan_path(city_key)
    try:
        if time.time() - scan_path.stat().st_mtime > SCAN_CACHE_MAX_AGE_S:
            return None
        with scan_path.open("rb") as cache_file:
            saved_scan = pickle.load(cache_file)
    except FileNotFoundError:
        return None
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

    # Un ancien format est simplement ignoré, puis remplacé.
    if (
        not isinstance(saved_scan, dict)
        or saved_scan.get("version") != SCAN_CACHE_VERSION
        or not isinstance(saved_scan.get("scan"), dict)
    ):
        return None

    scan = saved_scan["scan"]
    return new_session_scan(scan["scan_data"], scan["boundary"])


def new_session_scan(scan_data, boundary):
    """Construit l'entrée de session, sans résultat filtré, à partir des données IGN."""
    return {
        "scan_data": scan_data,
        "boundary": boundary,
        "map_center": scan_data["commune_center"],
        "filter_settings": None,
        "last_res": None,
        "scan_stats": None,
        "prepared": None,  # empreintes préparées : session seulement, jamais sur disque
    }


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
        prune_scan_cache()  # Un seul passage, nouveau fichier inclus.
    except (OSError, pickle.PicklingError, TypeError) as exc:
        st.error(f"Impossible d'enregistrer le cache de cette recherche : {exc}")
    finally:
        if temporary_path is not None and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError as exc:
                st.error(f"Impossible de nettoyer le fichier temporaire : {exc}")


def save_persistent_scan_cache(city_key, scan):
    """Enregistre uniquement les données IGN, identiques pour tous les utilisateurs."""
    write_pickle_atomically(
        persistent_scan_path(city_key),
        {
            "version": SCAN_CACHE_VERSION,
            "scan": {"scan_data": scan["scan_data"], "boundary": scan["boundary"]},
        },
    )


@st.cache_resource(show_spinner=False)
def get_favorites_lock():
    """Un seul écrivain à la fois pour le fichier des favoris, toutes sessions confondues."""
    return threading.Lock()


def read_favorites_file():
    """Favoris enregistrés sur le serveur. Lève OSError si le fichier est inaccessible."""
    try:
        with FAVORITES_PATH.open(encoding="utf-8") as favorites_file:
            saved = json.load(favorites_file)
    except FileNotFoundError:
        return []
    except ValueError:
        # Fichier corrompu : mis de côté pour ne pas être écrasé sans trace.
        try:
            os.replace(FAVORITES_PATH, FAVORITES_PATH.with_suffix(".corrupt"))
        except OSError:
            pass
        return []
    if not isinstance(saved, list):
        return []
    return [
        item for item in saved
        if isinstance(item, dict)
        and isinstance(item.get("id"), str)
        and isinstance(item.get("lat"), (int, float))
        and isinstance(item.get("lon"), (int, float))
    ]


def write_favorites_file(favorites):
    """Écriture atomique. Lève OSError en cas d'échec."""
    temporary_path = None
    try:
        FAVORITES_PATH.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=".favorites-",
            dir=FAVORITES_PATH.parent,
            delete=False,
        ) as favorites_file:
            temporary_path = Path(favorites_file.name)
            json.dump(favorites, favorites_file, ensure_ascii=False, indent=1)
        os.replace(temporary_path, FAVORITES_PATH)
    finally:
        if temporary_path is not None and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                pass


def load_favorites():
    """Favoris au démarrage d'une session : (liste, message d'erreur)."""
    try:
        return read_favorites_file(), ""
    except OSError as exc:
        return [], f"lecture impossible ({exc})"


def mutate_favorites(mutator):
    """Relit le fichier, applique `mutator`, réécrit. Renvoie (favoris, erreur).

    Aucun appel st.* ici : l'appelant affiche l'erreur. En cas d'échec, favoris = None.
    """
    with get_favorites_lock():
        try:
            favorites = read_favorites_file()
            mutator(favorites)
            write_favorites_file(favorites)
        except OSError as exc:
            return None, str(exc)
    return favorites, ""


def favorite_id(lat, lon):
    """Identifiant stable d'un lieu : ses coordonnées (≈ 1 m), indépendantes des filtres."""
    return f"{lat:.5f},{lon:.5f}"


def favorite_from_row(row, centroid, commune_label):
    return {
        "id": favorite_id(centroid.y, centroid.x),
        "lat": round(float(centroid.y), 6),
        "lon": round(float(centroid.x), 6),
        "commune": commune_label,
        "type": str(row["type_bati"]),
        "surface": int(row["surface_m2"]),
        "ruine": bool(row["en_ruine"]),
        "added": datetime.date.today().isoformat(),
    }


def format_added_date(iso_date):
    try:
        return datetime.date.fromisoformat(iso_date).strftime("%d/%m/%Y")
    except (TypeError, ValueError):
        return ""


def order_favorites_for_tour(favorites, start=None):
    """Ordre de visite par plus proche voisin (heuristique, pas un optimum)."""
    remaining = list(favorites)
    if not remaining:
        return []

    def distance(a, b):
        mean_latitude = math.radians((a[0] + b[0]) / 2)
        return math.hypot((b[1] - a[1]) * math.cos(mean_latitude), b[0] - a[0])

    if start is not None:
        start = (start[0], start[1])
        first = min(remaining, key=lambda fav: distance(start, (fav["lat"], fav["lon"])))
    else:
        first = remaining[0]
    remaining.remove(first)
    ordered = [first]
    while remaining:
        last = (ordered[-1]["lat"], ordered[-1]["lon"])
        nearest = min(remaining, key=lambda fav: distance(last, (fav["lat"], fav["lon"])))
        remaining.remove(nearest)
        ordered.append(nearest)
    return ordered


def google_maps_tour_urls(stops):
    """Découpe la tournée en liens Google Maps chaînés : [(url, nombre d'arrêts), ...]."""
    links = []
    origin = None
    for start in range(0, len(stops), GOOGLE_MAPS_MAX_STOPS):
        leg = stops[start:start + GOOGLE_MAPS_MAX_STOPS]
        destination = leg[-1]
        params = [
            "api=1",
            "travelmode=driving",
            f"destination={destination['lat']},{destination['lon']}",
        ]
        if origin is not None:
            params.append(f"origin={origin}")  # sinon Google Maps part de la position actuelle
        if len(leg) > 1:
            waypoints = "|".join(f"{stop['lat']},{stop['lon']}" for stop in leg[:-1])
            params.append("waypoints=" + quote(waypoints, safe=","))
        links.append(("https://www.google.com/maps/dir/?" + "&".join(params), len(leg)))
        origin = f"{destination['lat']},{destination['lon']}"
    return links


@contextmanager
def commune_scan_lock(city_key, status):
    """Un seul téléchargement à la fois par recherche, toutes sessions confondues."""
    with IGN_SHARED["locks_guard"]:
        entry = IGN_SHARED["commune_locks"].setdefault(city_key, [threading.Lock(), 0])
        entry[1] += 1
    acquired = False
    try:
        acquired = entry[0].acquire(blocking=False)
        while not acquired:
            status.update(label="Cette recherche est déjà en cours, patientez...")
            acquired = entry[0].acquire(timeout=0.5)
        yield
    finally:
        if acquired:
            entry[0].release()
        with IGN_SHARED["locks_guard"]:
            entry[1] -= 1
            if entry[1] == 0:
                IGN_SHARED["commune_locks"].pop(city_key, None)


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

        if response.status_code == 400:
            if attempt < 2:
                time.sleep(2 ** attempt)
                continue
            detail = " ".join(response.text.split())[:300] or "réponse vide"
            print(f"IGN HTTP 400 - {response.url} - {detail}", flush=True)
            error = f"Le service IGN a refusé la requête pour {label} : {detail}"
            if params.get("STARTINDEX"):
                raise IgnPageRejected(error)
            raise RuntimeError(error)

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


def load_local_photos():
    if not LOCAL_PHOTOS_DIR.is_dir():
        return []
    mime_types = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp"}
    photos = []
    for path in sorted(LOCAL_PHOTOS_DIR.iterdir()):
        kind = mime_types.get(path.suffix.lower())
        if kind:
            try:
                data = base64.b64encode(path.read_bytes()).decode("ascii")
            except OSError:
                continue
            photos.append({"src": f"data:image/{kind};base64,{data}"})
        if len(photos) == PHOTO_COUNT:
            break
    return photos


def render_photo_gallery():
    """Occupe la place de la carte tant qu'aucune recherche n'a été lancée."""
    photos = load_local_photos()
    if not photos:
        st.info(
            "Haven Radar repère, à partir des données IGN, les maisons éloignées "
            "des routes et des voisins. Choisissez une commune pour commencer."
        )
        return
    figures = "".join(
        f'<figure><img src="{html.escape(photo["src"], quote=True)}" '
        'alt="Vieille bâtisse en pierre à restaurer"></figure>'
        for photo in photos
    )
    st.markdown(
        f'<div class="haven-gallery count-{len(photos)}">{figures}</div>',
        unsafe_allow_html=True,
    )


def fetch_ign_tiles(bounds, base_params, type_name, label, status, max_depth=7):
    """Récupère une emprise par carreaux d'une seule page, sans aucune pagination."""

    def get_tile(tile, tile_status):
        bbox = ",".join(str(value) for value in tile)
        params = {**base_params, "BBOX": f"{bbox},EPSG:4326", "STARTINDEX": 0}
        return request_ign_page(params, type_name, label, tile_status)

    features = {}
    tiles = [bounds]
    for depth in range(max_depth + 1):
        results = run_parallel(
            [lambda s, tile=tile: get_tile(tile, s) for tile in tiles], status
        )
        too_dense = []
        for tile, (page, total) in zip(tiles, results):
            truncated = (
                len(page) < total if total is not None
                else len(page) >= IGN_WFS_PAGE_SIZE
            )
            if truncated:
                minx, miny, maxx, maxy = tile
                midx, midy = (minx + maxx) / 2, (miny + maxy) / 2
                too_dense += [
                    (minx, miny, midx, midy), (midx, miny, maxx, midy),
                    (minx, midy, midx, maxy), (midx, midy, maxx, maxy),
                ]
                continue
            # Un objet à cheval sur deux carreaux n'est gardé qu'une fois.
            for feature in page:
                key = feature.get("id") or json.dumps(feature, sort_keys=True)
                features[key] = feature
        status.update(label=f"{label} : {len(features):,} objets reçus")
        if not too_dense:
            return list(features.values())
        tiles = too_dense
    raise RuntimeError(f"Zone trop dense pour récupérer la couche IGN {type_name}.")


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

    try:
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
    except IgnPageRejected:
        if polygon is None:
            raise
        status.update(label=f"{label} : téléchargement par petites zones...")
        features = fetch_ign_tiles(polygon.bounds, base_params, type_name, label, status)

    if not features:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")


def drop_duplicate_features(layer):
    """Les emprises de communes voisines se recouvrent : un objet, une seule fois."""
    if layer.empty:
        return layer
    geometry = layer.geometry
    usable = geometry.notna() & ~geometry.is_empty
    if not usable.all():
        layer = layer.loc[usable]
        if layer.empty:
            return layer.reset_index(drop=True)
    wkb = layer.geometry.to_wkb()  # octets exacts : aucune collision possible
    if "nature" in layer.columns:
        duplicated = pd.DataFrame({"wkb": wkb, "nature": layer["nature"]}).duplicated()
    else:
        duplicated = wkb.duplicated()
    return layer.loc[~duplicated.to_numpy()].reset_index(drop=True)


def download_scan(commune_name, department_code, include_neighbors, status):
    """Télécharge les données IGN d'une recherche, sans appliquer aucun filtre."""
    if include_neighbors:
        try:
            scan_communes = fetch_touching_communes(commune_name, department_code, status)
        except (requests.exceptions.RequestException, RuntimeError, ValueError) as exc:
            raise NeighborLookupError(str(exc)) from exc
    else:
        scan_communes = [{"name": commune_name, "department_code": department_code}]

    download_tasks = []
    commune_zones = []
    commune_boundaries = []
    commune_center = None
    for index, commune in enumerate(scan_communes, start=1):
        status.update(
            label=f"Commune {index}/{len(scan_communes)} : {commune['name']}"
        )
        st.write(
            f"{index}/{len(scan_communes)} - "
            f"Localisation de {commune['name']}..."
        )
        if include_neighbors:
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
            ("BDTOPO_V3:batiment", "Bâtiments", BUILDING_FIELDS),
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
    scan_data = {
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
    return new_session_scan(scan_data, boundary_wgs84.__geo_interface__)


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

    # Centroïdes calculés une seule fois : réutilisés par filter_scan_data.
    centroids = bat.geometry.centroid
    bat["cx"] = centroids.x.to_numpy()
    bat["cy"] = centroids.y.to_numpy()
    centroids_gdf = gpd.GeoDataFrame(geometry=centroids, crs=bat.crs)
    nearest = gpd.sjoin_nearest(centroids_gdf, routes, how="left", distance_col="d_route")
    bat["d_route"] = nearest.groupby(nearest.index)["d_route"].min()

    return bat, scan_stats


def annotate_footprints(prepared, bat_raw):
    """Ajoute à chaque empreinte fusionnée sa surface, son type et l'état de ruine."""
    bat, scan_stats = prepared
    if bat is None:
        return prepared
    bat = bat.copy()
    bat["surface_m2"] = bat.geometry.area.round().astype(int)

    raw = bat_raw[bat_raw.geometry.type.isin(["Polygon", "MultiPolygon"])].to_crs(bat.crs)
    raw = raw.reindex(columns=["geometry", "nature", "usage_1", "usage_2",
                               "etat_de_l_objet", "nombre_de_logements"])
    usages = raw[["usage_1", "usage_2"]]
    logements = pd.to_numeric(raw["nombre_de_logements"], errors="coerce")
    flags = gpd.GeoDataFrame(
        {
            "maison": usages.eq("Résidentiel").any(axis=1) | (logements > 0),
            "grange": usages.isin(["Agricole", "Annexe"]).any(axis=1)
            | raw["nature"].isin(["Silo", "Serre"]),
            "ruine": raw["etat_de_l_objet"].eq("En ruine"),
        },
        geometry=raw.geometry.buffer(0).representative_point(),
        crs=bat.crs,
    )
    joined = gpd.sjoin(flags, bat[["geometry"]], how="inner", predicate="intersects")
    found = joined.groupby("index_right")[["maison", "grange", "ruine"]].any()
    found = found.reindex(bat.index, fill_value=False).astype(bool)
    # Une maison avec sa grange accolée reste une maison.
    bat["type_bati"] = np.select(
        [found["maison"], found["grange"]],
        ["Maison", "Grange ou annexe"],
        default="Usage non précisé",
    )
    bat["en_ruine"] = found["ruine"]
    return bat, scan_stats


def get_prepared_footprints(scan_entry, scan_data):
    """Partie lourde du filtrage, calculée une fois par jeu de données IGN.

    `scan_entry` est l'entrée de scan_cache (ou None). Aucun appel st.* ici.
    """
    owns_scan = scan_entry is not None and scan_entry.get("scan_data") is scan_data
    if owns_scan and scan_entry.get("prepared") is not None:
        return scan_entry["prepared"]
    prepared = annotate_footprints(
        prepare_footprints(scan_data["bat_raw"], scan_data["routes_raw"]),
        scan_data["bat_raw"],
    )
    if owns_scan:
        scan_entry["prepared"] = prepared  # session seulement, jamais écrit sur disque
    return prepared


def filter_by_surface(results, scan_stats, surface_range):
    """Choisit les bâtiments signalés ; le voisinage a déjà été compté avec tous."""
    minimum, maximum = surface_range
    if not results.empty:
        keep = results["surface_m2"] >= minimum
        if maximum < MAX_SURFACE_M2:
            keep &= results["surface_m2"] <= maximum
        results = results[keep].copy()
    scan_stats["Havens après filtre de surface"] = len(results)
    return results, scan_stats


def haven_icon_html(number, building_type, is_ruin, highlighted):
    """Repère décalé en haut à droite du bâtiment, relié par un court trait."""
    color, shape = BUILDING_STYLES[building_type]
    border = f"3px {'dashed' if is_ruin else 'solid'} {'#e11d48' if highlighted else '#111827' if is_ruin else '#ffffff'}"
    background = "#ffeb3b" if highlighted else "#ffffff"
    glow = "0 0 0 4px rgba(225,29,72,.7),0 0 18px 8px rgba(255,235,59,.9)" if highlighted else (
        "0 1px 5px rgba(0,0,0,.6)"
    )
    animation = ' class="haven-highlight-marker"' if highlighted else ""
    return (
        '<div style="position:relative;width:60px;height:60px;">'
        '<svg width="60" height="60" style="position:absolute;left:0;top:0;">'
        '<path d="M5 55 26 34" stroke="#000" stroke-width="4" opacity=".5"/>'
        '<path d="M5 55 26 34" stroke="#fff" stroke-width="2"/></svg>'
        f'<div{animation} style="position:absolute;right:0;top:0;width:34px;height:34px;'
        f'box-sizing:border-box;border-radius:50%;border:{border};background:{background};'
        f'box-shadow:{glow};display:flex;align-items:center;justify-content:center;">'
        f'<svg width="22" height="22" viewBox="0 0 24 24" fill="{color}">{shape}</svg></div>'
        f'<div style="position:absolute;right:-5px;top:25px;min-width:15px;padding:0 2px;'
        f'border-radius:8px;background:{color};color:#fff;font:700 10px/15px Arial;'
        f'text-align:center;">{number}</div></div>'
    )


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

    if "cx" in bat.columns and "cy" in bat.columns:
        coords_toutes = np.column_stack([bat["cx"].to_numpy(), bat["cy"].to_numpy()])
    else:  # repli : données préparées sans centroïdes précalculés
        centroids = bat.geometry.centroid
        coords_toutes = np.column_stack([centroids.x.to_numpy(), centroids.y.to_numpy()])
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
    results = results.drop(columns=["cx", "cy"], errors="ignore")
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
    st.session_state.taille_groupe_max = 4
if 'surface_range' not in st.session_state:
    st.session_state.surface_range = (0, MAX_SURFACE_M2)
if 'active_scan_state' not in st.session_state:
    st.session_state.active_scan_state = None
if 'favorites' not in st.session_state:
    _loaded_favorites, _favorites_error = load_favorites()
    st.session_state.favorites = _loaded_favorites
    st.session_state.favorites_error = _favorites_error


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


class HavenMarkerStyle(MacroElement):
    """Style des repères en surbrillance. Template au niveau de la classe :
    il n'est donc pas recopié par copy.deepcopy (comme les plugins folium)."""

    _template = Template(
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


class HavenMobileMapHelpers(MacroElement):
    """Sur téléphone, la carte est VERROUILLÉE par défaut : le doigt fait défiler la
    page. Un bouton vert « Déplacer la carte » la déverrouille, puis « Terminé »
    la reverrouille."""

    _template = Template(
        """
        {% macro script(this, kwargs) %}
        (function() {
            var map = {{ this._parent.get_name() }};
            var container = map.getContainer();

            var hint = document.createElement("div");
            hint.textContent =
                "Pour d\\u00e9placer la carte, touchez le bouton vert";
            hint.style.cssText =
                "position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);"
                + "z-index:1000;padding:10px 16px;border-radius:8px;"
                + "background:rgba(17,24,39,.85);color:#fff;font:600 14px Arial;"
                + "text-align:center;pointer-events:none;opacity:0;"
                + "transition:opacity .25s;max-width:80%;";
            container.appendChild(hint);

            var control = L.DomUtil.create("div", "haven-lock-button");
            control.setAttribute("role", "button");
            control.style.cssText =
                "padding:11px 16px;border-radius:22px;color:#fff;"
                + "font:700 15px Arial,sans-serif;"
                + "box-shadow:0 2px 8px rgba(0,0,0,.5);cursor:pointer;";

            var unlocked = false;
            function applyState() {
                if (unlocked) {
                    map.dragging.enable();
                    container.style.touchAction = "none";
                    control.textContent = "\\u2714 Termin\\u00e9";
                    control.style.background = "#d32f2f";
                } else {
                    map.dragging.disable();
                    container.style.touchAction = "pan-x pan-y";
                    control.textContent = "\\u270B D\\u00e9placer la carte";
                    control.style.background = "#15803d";
                }
            }
            applyState();

            var hideTimer = null;
            container.addEventListener("touchmove", function(event) {
                if (unlocked || event.touches.length !== 1) {
                    return;
                }
                hint.style.opacity = "1";
                clearTimeout(hideTimer);
                hideTimer = setTimeout(function() {
                    hint.style.opacity = "0";
                }, 1500);
            }, {passive: true});

            var LockControl = L.Control.extend({
                options: {position: "bottomright"},
                onAdd: function() {
                    L.DomEvent.disableClickPropagation(control);
                    control.addEventListener("click", function() {
                        unlocked = !unlocked;
                        hint.style.opacity = "0";
                        applyState();
                    });
                    return control;
                }
            });
            new LockControl().addTo(map);
        })();
        {% endmacro %}
        """
    )


def clone_base_map(base_map, shared_objects=()):
    """Copie la carte de base en partageant les objets lourds et jamais modifiés."""
    memo = {id(obj): obj for obj in shared_objects if obj is not None}
    return copy.deepcopy(base_map, memo)


def current_commune_label(city_key):
    state = st.session_state.get("active_scan_state")
    if isinstance(state, dict) and state.get("city_key") == city_key and state.get("commune_name"):
        return state["commune_name"]
    return city_key.split("|")[0].title()


def add_favorite(favorite):
    def mutator(items):
        if all(item["id"] != favorite["id"] for item in items):
            items.append(favorite)

    favorites, error = mutate_favorites(mutator)
    if favorites is not None:
        st.session_state.favorites = favorites
    st.session_state.favorites_error = error


def remove_favorite(favorite_key):
    def mutator(items):
        items[:] = [item for item in items if item["id"] != favorite_key]

    favorites, error = mutate_favorites(mutator)
    if favorites is not None:
        st.session_state.favorites = favorites
    st.session_state.favorites_error = error


def rename_favorite(favorite_key, widget_key):
    """Enregistre le nom saisi : il remplace uniquement le type (maison, grange...).

    La surface et la commune restent toujours affichées à côté. Un champ vidé
    rétablit le type d'origine.
    """
    new_name = " ".join(str(st.session_state.get(widget_key, "")).split())[:60]

    def mutator(items):
        for item in items:
            if item["id"] == favorite_key:
                if new_name:
                    item["name"] = new_name
                else:
                    item.pop("name", None)

    favorites, error = mutate_favorites(mutator)
    if favorites is not None:
        st.session_state.favorites = favorites
    st.session_state.favorites_error = error


def favorite_kind(favorite):
    """Type d'origine du lieu : seule partie que l'on peut renommer."""
    return favorite.get("type", "Bâtiment") + (" en ruine" if favorite.get("ruine") else "")


def favorite_info(favorite):
    """Surface et commune : toujours affichées, jamais renommables."""
    parts = []
    if favorite.get("surface"):
        parts.append(f"{favorite['surface']} m²")
    if favorite.get("commune"):
        parts.append(favorite["commune"])
    return " · ".join(parts)


def render_favorites_panel(scope, reference_center=None):
    """Favoris compacts et renommables, avec export de la tournée vers Google Maps et Waze."""
    favorites = st.session_state.favorites
    error = st.session_state.get("favorites_error")
    if not favorites and not error and scope == "welcome":
        return
    # Libellé fixe : s'il changeait (compteur), le panneau se refermerait à chaque ajout/retrait.
    with st.expander("★ Mes favoris", expanded=(scope == "welcome")):
        with st.container(key=f"favpanel-{scope}", border=False):
            if error:
                st.warning(f"Enregistrement des favoris impossible : {error}")
            if not favorites:
                st.caption(
                    "Mettez un Haven en surbrillance sur la carte : il est enregistré ici "
                    "et conservé d'une visite à l'autre."
                )
                return

            st.caption(
                "Le nom remplace seulement le type (maison, grange…) ; "
                "la surface et la commune restent affichées."
            )
            with st.container(key=f"favorites-{scope}", border=False):
                for favorite in reversed(favorites):
                    lat, lon = favorite["lat"], favorite["lon"]
                    maps_url = f"https://www.google.com/maps/search/?api=1&query={lat},{lon}"
                    waze_url = f"https://waze.com/ul?ll={lat},{lon}&navigate=yes"
                    key_id = re.sub(r"\W", "_", favorite["id"])
                    name_key = f"fav-name-{scope}-{key_id}"
                    name_column, info_column, links_column, remove_column = st.columns(
                        [0.36, 0.28, 0.24, 0.12], vertical_alignment="center"
                    )
                    with name_column:
                        st.text_input(
                            "Nom du favori",
                            value=favorite.get("name", ""),
                            placeholder=favorite_kind(favorite),
                            max_chars=60,
                            key=name_key,
                            label_visibility="collapsed",
                            help=None,
                            on_change=rename_favorite,
                            args=(favorite["id"], name_key),
                        )
                    with info_column:
                        info = html.escape(favorite_info(favorite))
                        st.markdown(
                            f'<div class="haven-fav-meta" title="{info}">{info}</div>',
                            unsafe_allow_html=True,
                        )
                    with links_column:
                        st.markdown(
                            '<div class="haven-fav-links">'
                            f'<a href="{maps_url}" target="_blank">Maps</a> · '
                            f'<a href="{waze_url}" target="_blank">Waze</a></div>',
                            unsafe_allow_html=True,
                        )
                    with remove_column:
                        st.button(
                            "✕",
                            key=f"fav-remove-{scope}-{key_id}",
                            help="Retirer des favoris",
                            on_click=remove_favorite,
                            args=(favorite["id"],),
                            width="stretch",
                        )

            ordered = order_favorites_for_tour(favorites, reference_center)
            legs = google_maps_tour_urls(ordered)
            buttons = []
            for number, (url, count) in enumerate(legs, start=1):
                stops = f"{count} arrêt" if count == 1 else f"{count} arrêts"
                label = (
                    f"Google Maps · {stops}"
                    if len(legs) == 1
                    else f"Maps {number}/{len(legs)} · {stops}"
                )
                buttons.append(
                    (
                        label,
                        url,
                        "Tournée ordonnée par proximité, au départ de votre position. "
                        "Au-delà de 10 arrêts, elle est découpée en plusieurs liens.",
                    )
                )
            first_stop = ordered[0]
            buttons.append(
                (
                    "Waze · 1er arrêt",
                    f"https://waze.com/ul?ll={first_stop['lat']},{first_stop['lon']}&navigate=yes",
                    "Waze n'accepte qu'une destination : utilisez le lien Waze de chaque lieu "
                    "pour les suivants.",
                )
            )
            with st.container(key=f"favtour-{scope}"):
                for row_start in range(0, len(buttons), 2):
                    row_buttons = buttons[row_start:row_start + 2]
                    for column, (label, url, tip) in zip(st.columns(2), row_buttons):
                        with column:
                            st.link_button(label, url, help=tip, width="stretch")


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

    map_widget.add_child(HavenMarkerStyle())

    if IS_MOBILE:
        map_widget.add_child(HavenMobileMapHelpers())
    return map_widget


@st.fragment
def display_haven_map(res, commune_boundary, commune_center, city_key):
    hidden_haven_ids = st.session_state.hidden_havens.get(city_key, set())
    favorite_ids = {favorite["id"] for favorite in st.session_state.favorites}
    favorite_names = {
        favorite["id"]: favorite.get("name", "") for favorite in st.session_state.favorites
    }
    visible_res = res.loc[~res.index.isin(hidden_haven_ids)]

    # Repère pour le défilement automatique vers la carte (téléphone).
    st.markdown(
        '<div class="haven-map-anchor" style="scroll-margin-top:60px;height:1px;"></div>',
        unsafe_allow_html=True,
    )
    if not res.empty and not IS_MOBILE:
        st.success(
            f"{len(res)} lieux isolés (Havens) détectés, "
            f"dont {len(visible_res)} visibles sur la carte."
        )
    if res.empty:
        st.warning("Aucun Haven avec ces critères sur cette commune. Essayez le profil « Moins isolé » ou élargissez la surface.")
    if IS_MOBILE:
        st.caption("Touchez un point pour l'itinéraire. Bouton vert : déplacer la carte.")
    else:
        st.caption("Cliquez sur un point de la carte pour obtenir l'itinéraire, le mettre en surbrillance ou le masquer.")
        st.caption(
            "Maison (rouge), grange ou annexe (brun), usage non précisé (gris). "
            "Contour en pointillés : ruine."
        )
    # Emplacement toujours présent : le bouton peut apparaître sans déplacer la carte.
    show_hidden_slot = st.container()
    if hidden_haven_ids and show_hidden_slot.button(
        "Réafficher tous les Havens",
        key="show-hidden-havens",
    ):
        st.session_state.hidden_havens[city_key] = set()
        st.rerun(scope="fragment")

    map_base_key = (
        city_key,
        tuple(commune_center),
        id(commune_boundary),
        IS_MOBILE,
        MAP_BASE_VERSION,
    )
    if st.session_state.get("haven_map_base_key") != map_base_key:
        st.session_state.haven_map_base = build_haven_base_map(
            commune_boundary,
            st.session_state.map_center or commune_center,
        )
        st.session_state.haven_map_base_key = map_base_key
    map_widget = clone_base_map(st.session_state.haven_map_base, (commune_boundary,))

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
        is_highlighted = favorite_id(lat, lon) in favorite_ids  # surbrillance = favori
        highlight_action = "unhighlight" if is_highlighted else "highlight"
        highlight_label = (
            "Retirer la surbrillance"
            if is_highlighted
            else "Mettre en surbrillance"
        )
        ruin_label = " · en ruine" if row["en_ruine"] else ""
        favorite_name = favorite_names.get(favorite_id(lat, lon), "")
        name_html = f"<br><i>★ {html.escape(favorite_name)}</i>" if favorite_name else ""
        pop_html = f"""<div style='font-family:Arial; width:170px;'><b>HAVEN #{i+1}</b><br><b>{row['type_bati']}</b>{ruin_label}{name_html}<br><small>{int(row['surface_m2'])} m² au sol · groupe de {int(row['taille_hameau'])} bât.</small><hr>
        <a href='https://www.google.com/maps/search/?api=1&query={lat},{lon}' target='_blank'>Ouvrir dans Google Maps</a><br>
        <a href='https://waze.com/ul?ll={lat},{lon}&navigate=yes' target='_blank'>Itinéraire Waze</a><br>
        <button type="button" onclick='{haven_action_onclick}' data-haven-action="{highlight_action}" data-haven-id="{idx}" data-city-key="{city_key_html}" style="margin-top:8px;padding:6px 10px;background:#facc15;color:#111827;border:0;border-radius:6px;cursor:pointer;font-weight:bold;width:100%;">{highlight_label}</button><br>
        <button type="button" onclick='{haven_action_onclick}' data-haven-action="hide" data-haven-id="{idx}" data-city-key="{city_key_html}" style="margin-top:6px;padding:6px 10px;background:#15803d;color:white;border:0;border-radius:6px;cursor:pointer;font-weight:bold;width:100%;">Masquer ce Haven</button></div>"""

        # Coin nord-est de l'empreinte : le repère reste hors du bâtiment à tout zoom.
        _, _, east, north = row.geometry.bounds
        folium.Marker(
            [north, east],
            popup=folium.Popup(
                pop_html,
                max_width=200,
                show=str(idx) == reopen_haven_popup,
            ),
            icon=folium.DivIcon(
                html=haven_icon_html(i + 1, row["type_bati"], row["en_ruine"], is_highlighted),
                icon_size=(60, 60),
                icon_anchor=(0, 60),
                popup_anchor=(43, -58),
            ),
            zIndexOffset=1000 if is_highlighted else 0,
        ).add_to(result_layer)

    st.session_state.reopen_haven_popup = None

    map_data = st_folium(
        map_widget,
        width="100%",
        height=400 if IS_MOBILE else 700,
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
                if haven_id in res.index:
                    haven_row = res.loc[haven_id]
                    haven_centroid = haven_row.geometry.centroid
                    haven_key = favorite_id(haven_centroid.y, haven_centroid.x)
                    if should_highlight and haven_key not in favorite_ids:
                        add_favorite(
                            favorite_from_row(
                                haven_row,
                                haven_centroid,
                                current_commune_label(city_key),
                            )
                        )
                        st.session_state.reopen_haven_popup = str(haven_id)
                        st.rerun(scope="fragment")
                    if not should_highlight and haven_key in favorite_ids:
                        remove_favorite(haven_key)
                        st.session_state.reopen_haven_popup = str(haven_id)
                        st.rerun(scope="fragment")

    render_favorites_panel("map", commune_center)

# --- STYLE CSS ---
st.markdown("""
    <style>
    @import url("https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap");
    .block-container { padding-top: 3.5rem; max-width: 1280px; }
    /* Espacement vertical resserré entre les éléments de la page. */
    .block-container div[data-testid="stVerticalBlock"] { gap: 0.7rem; }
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
    .haven-hero-text { padding: 1.9rem 2.2rem 1.8rem; color: #ffffff; }
    .haven-hero .haven-brand { font-size: 0.95rem; font-weight: 700; color: #bbf7d0; margin: 0 0 0.7rem; }
    .haven-hero .haven-title {
        font-family: "Source Serif 4", Georgia, serif;
        font-size: clamp(1.7rem, 2.7vw, 2.5rem);
        font-weight: 600;
        line-height: 1.15;
        color: #ffffff;
        padding: 0;
        margin: 0 0 0.8rem;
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
    .haven-steps {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 1.4rem;
        margin: 1rem 0 0.6rem;
        counter-reset: step;
    }
    .haven-steps div { border-top: 2px solid #15803d; padding-top: 0.8rem; counter-increment: step; }
    .haven-steps strong { display: block; margin-bottom: 0.25rem; }
    .haven-steps strong::before { content: counter(step) ". "; color: #d32f2f; }
    .haven-steps span { opacity: 0.8; font-size: 0.94rem; line-height: 1.5; }
    .haven-note { font-size: 0.85rem; opacity: 0.7; margin-top: 0.6rem; }
    /* Barre de chargement : l'animation tourne côté navigateur, donc reste fluide
       même quand le serveur est occupé à télécharger les données. */
    .haven-progress-label { font-size: 0.85rem; font-weight: 600; color: #15803d; margin: 0.1rem 0 0.25rem; }
    .haven-progress { height: 10px; border-radius: 6px; background: #d1fae5; overflow: hidden; margin-bottom: 0.2rem; }
    .haven-progress > div {
        height: 100%;
        width: 2%;
        border-radius: 6px;
        background: linear-gradient(90deg, #15803d, #22c55e);
        animation: haven-progress-fill 60s cubic-bezier(0.15, 0.55, 0.3, 1) forwards;
    }
    @keyframes haven-progress-fill { from { width: 2%; } to { width: 94%; } }
    @media (max-width: 760px) {
        .block-container { padding: 2.6rem 0.8rem 2rem; }
        .haven-hero, .haven-steps { grid-template-columns: minmax(0, 1fr); }
        .haven-hero-text { padding: 1.2rem 1.1rem; }
        .haven-hero .haven-title { font-size: 1.5rem; margin-bottom: 0.7rem; }
        .haven-hero p { font-size: 0.95rem; }
        .haven-hero > svg { min-height: 0; height: 140px; }
        .haven-hero.compact .haven-hero-text { padding: 0.8rem 1rem; }
        .haven-hero.compact .haven-title { font-size: 1.05rem; }
        .haven-hero.compact > svg { display: none; }
        .haven-steps, .haven-note { display: none; }
        .haven-gallery { grid-template-columns: minmax(0, 1fr); grid-auto-rows: auto; }
        .haven-gallery figure { height: 160px; }
        .haven-gallery figure:first-child { grid-column: 1 / -1; grid-row: span 1; height: 160px; }
        .haven-gallery figure:not(:first-child) { display: none; }
        /* La croix de l'historique reste à côté du nom au lieu de passer dessous. */
        div.st-key-commune-suggestions div[data-testid="stHorizontalBlock"] { flex-wrap: nowrap; gap: 0.4rem; }
        div.st-key-commune-suggestions div[data-testid="stColumn"] { min-width: 0 !important; }
        div.st-key-commune-suggestions div[data-testid="stColumn"]:first-child { flex: 1 1 auto !important; }
        div.st-key-commune-suggestions div[data-testid="stColumn"]:last-child { flex: 0 0 3rem !important; }
        /* Favoris : la croix reste à côté du nom. */
        div[class*="st-key-favorites-"] div[data-testid="stHorizontalBlock"] { flex-wrap: nowrap; gap: 0.3rem; }
        div[class*="st-key-favorites-"] div[data-testid="stColumn"] { min-width: 0 !important; }
        div[class*="st-key-favorites-"] div[data-testid="stColumn"]:first-child { flex: 1 1 0 !important; min-width: 5rem !important; }
        div[class*="st-key-favorites-"] div[data-testid="stColumn"]:nth-child(2) { flex: 0 1 auto !important; }
        div[class*="st-key-favorites-"] div[data-testid="stColumn"]:nth-child(3) { flex: 0 0 auto !important; }
        div[class*="st-key-favorites-"] div[data-testid="stColumn"]:last-child { flex: 0 0 2rem !important; }
        .haven-fav-meta, .haven-fav-links { font-size: 0.72rem; }
        div[class*="st-key-favorites-"] div[data-testid="stTextInput"] input { font-size: 16px; }
        div[class*="st-key-favtour-"] div[data-testid="stHorizontalBlock"] { flex-wrap: nowrap; gap: 0.4rem; }
        div[class*="st-key-favtour-"] div[data-testid="stColumn"] { min-width: 0 !important; }
        /* Les trois niveaux d'isolement restent sur une seule ligne. */
        div.st-key-search-profiles div[data-testid="stHorizontalBlock"] { flex-wrap: nowrap; gap: 0.3rem; }
        div.st-key-search-profiles div[data-testid="stColumn"] { min-width: 0 !important; flex: 1 1 0 !important; }
        div.st-key-search-profiles button p { font-size: 0.82rem; }
        /* Boutons larges et espacés : faciles à toucher. */
        div[data-testid="stButton"] button { min-height: 2.8rem; }
        div[data-testid="stVerticalBlock"] { gap: 0.7rem; }
        div[data-testid="stCaptionContainer"] { line-height: 1.3; }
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
        min-height: 2.2rem;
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
        min-height: 2.6rem;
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
    /* --- Panneau latéral compact --- */
    section[data-testid="stSidebar"] div[data-testid="stSidebarHeader"] {
        height: auto; min-height: 0; padding: 0.6rem 1rem 0;
    }
    section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
        padding: 0.25rem 1rem 1rem;
    }
    section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] { gap: 0.65rem; }
    section[data-testid="stSidebar"] h2 {
        font-size: 1.35rem; padding: 0 0 0.1rem; margin: 0;
    }
    section[data-testid="stSidebar"] h3 {
        font-size: 1.05rem; padding: 0.3rem 0 0; margin: 0;
    }
    section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] { line-height: 1.3; }
    section[data-testid="stSidebar"] div.st-key-search-profiles div[data-testid="stVerticalBlock"] {
        gap: 0.3rem;
    }
    section[data-testid="stSidebar"] div.st-key-commune-suggestions { margin-top: -0.4rem; }
    section[data-testid="stSidebar"] div.st-key-commune-suggestions div[data-testid="stVerticalBlock"] {
        gap: 0.2rem;
    }
    /* Plus d'air entre « Niveau d'isolement » et les trois boutons verts (ordinateur seulement). */
    @media (min-width: 761px) {
        section[data-testid="stSidebar"] div.st-key-search-profiles { margin-top: 0.8rem; }
    }
    /* --- Favoris : très compacts (ces règles priment sur l'espacement général) --- */
    div[class*="st-key-favpanel-"][data-testid="stVerticalBlock"],
    div[class*="st-key-favpanel-"] div[data-testid="stVerticalBlock"],
    div[class*="st-key-favorites-"][data-testid="stVerticalBlock"],
    div[class*="st-key-favorites-"] div[data-testid="stVerticalBlock"] { gap: 0 !important; }
    div[class*="st-key-favpanel-"][data-testid="stVerticalBlock"] { gap: 0.35rem !important; }
    div[class*="st-key-favorites-"][data-testid="stVerticalBlock"] { gap: 0.2rem !important; }
    div[class*="st-key-favorites-"] div[data-testid="stHorizontalBlock"] {
        gap: 0.4rem !important; align-items: center;
    }
    div[class*="st-key-favorites-"] div[data-testid="stElementContainer"],
    div[class*="st-key-favorites-"] div[data-testid="stColumn"] { margin: 0; padding: 0; }
    div[class*="st-key-favorites-"] div[data-baseweb="input"] { min-height: 1.8rem; }
    div[class*="st-key-favorites-"] input { padding: 0.15rem 0.5rem; font-size: 0.85rem; }
    .haven-fav-meta, .haven-fav-links {
        font-size: 0.82rem;
        line-height: 1.2;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .haven-fav-meta { opacity: 0.85; }
    div[class*="st-key-favtour-"] div[data-testid="stVerticalBlock"] { gap: 0.3rem; }
    div[class*="st-key-favtour-"] { margin-top: 0.35rem; }
    div[class*="st-key-favtour-"] a[data-testid="stBaseLinkButton-secondary"] { min-height: 2rem; padding: 0.2rem 0.5rem; }
    div[class*="st-key-favtour-"] a[data-testid="stBaseLinkButton-secondary"] p { font-size: 0.85rem; }
    div[class*="st-key-fav-remove-"] div[data-testid="stButton"] > button {
        min-width: 2.2rem !important;
        min-height: 1.8rem !important;
        height: 1.8rem !important;
        background: transparent !important;
        color: #d32f2f !important;
        border: 0 !important;
        box-shadow: none !important;
        padding: 0 !important;
    }
    div[class*="st-key-fav-remove-"] div[data-testid="stButton"] > button p {
        color: #d32f2f !important;
        font-size: 1.2rem !important;
        font-weight: 700 !important;
        line-height: 1 !important;
    }
    div[class*="st-key-fav-remove-"] div[data-testid="stButton"] > button:hover {
        background: rgba(252, 165, 165, 0.12) !important;
    }
    a[data-testid="stBaseLinkButton-secondary"] {
        border: 1.5px solid #15803d;
        border-radius: 6px;
        font-weight: 600;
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
    render_photo_gallery()
    st.markdown(
        '<div class="haven-steps">'
        '<div><strong>Choisissez une commune</strong><span>Tapez ses premières lettres '
        'puis cliquez sur son nom : la recherche démarre aussitôt.</span></div>'
        '<div><strong>Réglez l\'isolement</strong><span>Distance aux routes, rayon '
        'sans voisins et nombre de maisons acceptées dans un même groupe.</span></div>'
        '<div><strong>Explorez la carte</strong><span>Vue satellite, photos aériennes '
        'anciennes, itinéraire avec Google Maps ou Waze.</span></div>'
        '</div>'
        '<div class="haven-note">Les lieux repérés sont calculés à partir des données '
        'IGN. Ce ne sont pas des annonces : leur disponibilité à la vente et leur '
        'environnement restent à vérifier.</div>',
        unsafe_allow_html=True,
    )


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
    # Téléphone : barre de chargement verte, juste sous la commune sélectionnée.
    progress_slot = st.empty()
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
            # Sur téléphone, les trois niveaux tiennent sur une seule ligne.
            if IS_MOBILE:
                profile_slots = st.columns(len(SEARCH_PROFILES))
            else:
                profile_slots = [st.container() for _ in SEARCH_PROFILES]
            for profile_slot, (
                profile_key,
                profile_name,
                distance_from_route,
                isolation_radius,
            ) in zip(profile_slots, SEARCH_PROFILES):
                with profile_slot:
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
        surface_range = st.slider(
            "Surface au sol du bâtiment (m²)",
            0,
            MAX_SURFACE_M2,
            step=10,
            key="surface_range",
            help=(
                "Des bâtiments accolés forment une seule surface. "
                "500 = 500 m² et +."
            ),
        )

show_welcome = not (
    lancer_scan
    or lancer_scan_voisins
    or st.session_state.get("scan_requested_for_app")
    or st.session_state.last_res is not None
)
with header_slot:
    render_header(compact=not show_welcome)
# Emplacements fixes : ce qui apparaît ou disparaît avant la carte ne doit jamais
# déplacer la carte dans la page, sinon elle se recharge (clignotement).
welcome_slot = st.container()
messages_slot = st.container()
map_slot = st.container()
with welcome_slot:
    if show_welcome:
        render_welcome()
        render_favorites_panel("welcome")

# --- TÉLÉCHARGEMENT DES DONNÉES ---
scan_from_suggestion = st.session_state.pop("scan_requested_for_app", False)
filter_settings = (dist_route_val, rayon_iso_val, taille_groupe_max, surface_range)
# Les boutons viennent d'être traités : on relit la commune retenue.
commune_in = st.session_state.selected_commune
department_code = st.session_state.selected_department
progress_shown = False


def show_progress(label):
    """Téléphone : barre verte sous la commune sélectionnée (animée par le navigateur)."""
    global progress_shown
    if IS_MOBILE and not progress_shown:
        progress_slot.markdown(
            f'<div class="haven-progress-label">{html.escape(label)}</div>'
            '<div class="haven-progress"><div></div></div>',
            unsafe_allow_html=True,
        )
        progress_shown = True


if lancer_scan or scan_from_suggestion or lancer_scan_voisins:
    if not commune_in:
        messages_slot.error(
            st.session_state.get("commune_error")
            or "Saisissez d'abord le nom d'une commune."
        )
    else:
        show_progress("Recherche en cours...")
        commune_name = commune_in.strip()
        department = department_code.strip().upper()
        city_key = f"{commune_in.strip().casefold()}|{department}"
        if lancer_scan_voisins:
            city_key = f"{city_key}|communes-limitrophes"

        cached_scan = get_cached_scan(city_key)
        from_cache = cached_scan is not None
        neighbor_lookup_failed = False
        if cached_scan is None:
            try:
                with messages_slot.status("Recherche en cours...", expanded=True) as status:
                    with commune_scan_lock(city_key, status):
                        # Une autre session a pu remplir le cache pendant l'attente.
                        cached_scan = get_cached_scan(city_key)
                        from_cache = cached_scan is not None
                        if cached_scan is None:
                            cached_scan = download_scan(
                                commune_name,
                                department,
                                lancer_scan_voisins,
                                status,
                            )
                            st.session_state.scan_cache[city_key] = cached_scan
                            save_persistent_scan_cache(city_key, cached_scan)
                    status.update(
                        label="Données prêtes !",
                        state="complete",
                        expanded=False,
                    )
            except NeighborLookupError as exc:
                neighbor_lookup_failed = True
                messages_slot.error(f"Impossible de trouver les communes limitrophes : {exc}")
            except Exception as e:
                messages_slot.error(f"Erreur lors de l'exécution : {str(e)}")

        if not neighbor_lookup_failed:
            history_entry = (commune_name, department)
            st.session_state.search_history = [
                history_entry,
                *(
                    previous
                    for previous in st.session_state.search_history
                    if previous != history_entry
                ),
            ][:10]
            st.session_state.selected_commune = commune_name
            st.session_state.last_city = city_key

            if cached_scan is not None:
                st.session_state.scan_data = cached_scan["scan_data"]
                st.session_state.last_commune_boundary = cached_scan["boundary"]
                st.session_state.map_center = cached_scan["map_center"]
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
                if from_cache and not IS_MOBILE:
                    messages_slot.info("Données rechargées depuis le cache.")
            else:
                st.session_state.scan_data = None
                st.session_state.scan_filter_settings = None
                st.session_state.scan_stats = None
                st.session_state.last_res = None
                st.session_state.last_commune_boundary = None
                st.session_state.map_center = None

            if st.session_state.scan_data is not None:
                st.session_state.scroll_to_map = True
                st.session_state.active_scan_state = {
                    "city_key": city_key,
                    "commune_name": commune_name,
                    "department_code": department,
                    "filter_settings": list(filter_settings),
                    "search_history": st.session_state.search_history,
                }

# --- FILTRAGE DES DONNÉES ---
scan_stats = st.session_state.scan_stats
if st.session_state.scan_data is not None:
    if filter_settings != st.session_state.scan_filter_settings:
        show_progress("Mise à jour des résultats...")
        try:
            center_on_results = st.session_state.scan_filter_settings is None
            with messages_slot, st.spinner("Mise à jour des résultats selon les filtres..."):
                scan_data = st.session_state.scan_data
                prepared = get_prepared_footprints(
                    st.session_state.scan_cache.get(st.session_state.last_city),
                    scan_data,
                )
                results, scan_stats = filter_scan_data(
                    prepared,
                    scan_data["union_zone"],
                    dist_route_val,
                    rayon_iso_val,
                    taille_groupe_max,
                )
                results, scan_stats = filter_by_surface(results, scan_stats, surface_range)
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
            if st.session_state.active_scan_state is not None:
                st.session_state.active_scan_state["filter_settings"] = list(
                    filter_settings
                )
                st.session_state.active_scan_state["search_history"] = (
                    st.session_state.search_history
                )
        except Exception as e:
            messages_slot.error(f"Erreur lors du filtrage : {str(e)}")
            st.session_state.last_res = gpd.GeoDataFrame()
            st.session_state.scan_stats = None
    scan_stats = st.session_state.scan_stats

if progress_shown:
    progress_slot.empty()

if scan_stats and not IS_MOBILE:
    with messages_slot.expander("Détail du filtrage du scan"):
        for label, count in scan_stats.items():
            st.write(f"- {label} : {count}")

# --- AFFICHAGE RESULTATS ET CARTE ---
if st.session_state.last_res is not None:
    res = st.session_state.last_res
    commune_boundary = st.session_state.last_commune_boundary
    if not res.empty or commune_boundary is not None:
        with map_slot:
            display_haven_map(
                res,
                commune_boundary,
                st.session_state.scan_data["commune_center"],
                st.session_state.last_city,
            )
            if IS_MOBILE:
                # Bouton flottant « ↑ Remonter » ; après une nouvelle recherche, la page
                # défile d'elle-même jusqu'à la carte. Le commentaire horodaté force
                # l'exécution du script à chaque nouvelle recherche.
                scroll_script = ""
                if st.session_state.pop("scroll_to_map", False):
                    # On attend que la carte existe vraiment, on la centre à l'écran pour
                    # qu'elle soit entièrement visible, puis on corrige deux fois : la
                    # page se réorganise encore un peu juste après le chargement.
                    scroll_script = (
                        f"/* {time.time()} */"
                        "var tries = 0;"
                        "function findMapFrame() {"
                        'var frames = doc.querySelectorAll("iframe");'
                        "for (var i = 0; i < frames.length; i++) {"
                        'var label = (frames[i].title || "") + (frames[i].src || "");'
                        'if (label.indexOf("folium") !== -1) { return frames[i]; }'
                        "}"
                        "return null;"
                        "}"
                        "function showMap() {"
                        'var target = findMapFrame() || doc.querySelector(".haven-map-anchor");'
                        "if (!target) { return; }"
                        "var fits = target.getBoundingClientRect().height < win.innerHeight - 90;"
                        'target.scrollIntoView({behavior: "smooth", block: fits ? "center" : "start"});'
                        "}"
                        "var timer = setInterval(function() {"
                        "tries += 1;"
                        "if (findMapFrame() || tries > 30) {"
                        "clearInterval(timer);"
                        "showMap();"
                        "setTimeout(showMap, 900);"
                        "setTimeout(showMap, 2200);"
                        "}"
                        "}, 150);"
                    )
                components.html(
                    MOBILE_PAGE_HELPERS_JS.replace("__SCROLL_TO_MAP__", scroll_script),
                    height=0,
                )
    elif commune_boundary is None:
        map_slot.warning("Aucun Haven avec ces critères sur cette commune. Essayez le profil « Moins isolé ».")