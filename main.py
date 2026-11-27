import os

import geopandas as gpd
import pandas as pd
from flask import Flask, jsonify, send_file

BASE = os.path.dirname(os.path.abspath(__file__))
MONTHS = range(1, 13)
MONTHLY = ("TN", "TMM", "TX", "RR")  # monthly min temp, mean temp, max temp, rainfall


def none_if_nan(x):  # NaN is not valid JSON
    return None if pd.isna(x) else x


def read_geo(filename):
    """Données fixes (contours, échelle, années) : chargées une seule fois par la page."""
    return gpd.read_file(os.path.join(BASE, filename)).to_crs(4326)


def load_data(districts):
    """Returns (stations, data), restricted to stations located in a district."""
    cols = ["NUM_POSTE", "NOM_USUEL", "ALTI", "AAAAMM", *MONTHLY, "geometry"]
    gdf = gpd.read_file(os.path.join(BASE, "data.geojson"))[cols]
    gdf = gdf.set_crs(4326) if gdf.crs is None else gdf.to_crs(4326)

    # discards stations outside Côte-d'Or
    unique = gdf.drop_duplicates("NUM_POSTE")[["NUM_POSTE", "geometry"]]
    stations = gpd.sjoin(unique, districts[["district", "geometry"]], predicate="within")
    if stations.empty:
        raise SystemExit("No station of data.geojson is in Côte-d'Or (check its CRS).")
    stations = stations.assign(lon=stations.geometry.x, lat=stations.geometry.y)
    stations = stations.set_index("NUM_POSTE")[["district", "lon", "lat"]]

    data = pd.DataFrame(gdf.drop(columns="geometry"))
    data = data[data["NUM_POSTE"].isin(stations.index)].copy()
    numeric = ["ALTI", "AAAAMM", *MONTHLY]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    data["year"] = (data["AAAAMM"] // 100).astype(int)
    data["month"] = (data["AAAAMM"] % 100).astype(int)
    return stations, data


def district_temperatures(data, stations):
    """Per (year, district): mean of the yearly mean temperatures of its stations."""
    per_station = data.groupby(["year", "NUM_POSTE"])["TMM"].mean().reset_index()
    per_station["district"] = per_station["NUM_POSTE"].map(stations["district"])
    return per_station.groupby(["year", "district"])["TMM"].agg(["mean", "count"])


def district_precipitation(data, stations):
    """Per (year, district): mean of the yearly rainfall totals of its stations, and their number.
    Only stations with all 12 months count, otherwise a missing month would lower the total."""
    monthly = data.dropna(subset=["RR"]).groupby(["year", "NUM_POSTE"]).agg(total=("RR", "sum"), months=("month", "nunique"))
    per_station = monthly[monthly["months"] == 12]["total"].reset_index()
    per_station["district"] = per_station["NUM_POSTE"].map(stations["district"])
    return per_station.groupby(["year", "district"])["total"].agg(["mean", "count"])


def find_yield_file():
    """Cherche le fichier de rendements : rendements.csv, sinon tout .csv dont le nom contient « rendement » ou « blé »."""
    exact = os.path.join(BASE, "rendements.csv")
    if os.path.exists(exact):
        return exact
    for name in sorted(os.listdir(BASE)):
        low = name.lower()
        if low.endswith(".csv") and low != "rendement.csv" and ("rendement" in low or "bl" in low):  # rendement.csv = vigne
            return os.path.join(BASE, name)
    return None


def read_yields(path):
    """Rendements par année depuis un CSV. Colonnes repérées par leur nom (« Année », « Rendement »),
    séparateur « ; », « , » ou tabulation, encodage UTF-8 ou Windows-1252, nombres du type « 66,5 » ou « 108 000 »."""
    if path is None or not os.path.exists(path):
        print(f"[rendements] fichier introuvable : {path}")
        return {}
    print(f"[rendements] fichier lu : {path}")
    df = None
    for enc in ("utf-8-sig", "cp1252"):
        for sep in (";", ",", "\t"):
            try:
                d = pd.read_csv(path, sep=sep, dtype=str, encoding=enc)
            except Exception:
                continue
            names = [str(c).strip().lower() for c in d.columns]
            if len(names) > 1 and any(n.startswith("ann") for n in names) and any("rendement" in n for n in names):
                df = d
                break
        if df is not None:
            break
    if df is None:
        print("[rendements] colonnes « Année » et « Rendement » introuvables : vérifiez la ligne d'en-tête")
        return {}
    cols = {c: str(c).strip().lower() for c in df.columns}
    year_col = next(c for c, n in cols.items() if n.startswith("ann"))
    yield_col = next(c for c, n in cols.items() if "rendement" in n and "liss" not in n)
    print(f"[rendements] colonnes utilisées : « {year_col} » et « {yield_col} »")

    def num(series):  # "108 000" / "66,5" -> nombre
        return pd.to_numeric(series.str.replace(r"[\s\u00a0]", "", regex=True).str.replace(",", ".", regex=False), errors="coerce")

    out = pd.DataFrame({"year": num(df[year_col]), "yield": num(df[yield_col])}).dropna()
    return {int(y): float(v) for y, v in zip(out["year"], out["yield"])}


def load_yields():
    """Rendements du blé (qt/ha)."""
    path = find_yield_file()
    if path is None:
        print(f"[rendements] AUCUN fichier trouvé dans {BASE} (attendu : rendements.csv)")
    return read_yields(path)


def find_vine_file():
    """Fichier de la vigne : Valeurprécipitationvrai.csv. On cherche tout .csv dont le nom commence par
    « valeurpr » et contient « vrai », pour ne pas dépendre de l'accent du « é » (codé différemment selon le système)."""
    for name in sorted(os.listdir(BASE)):
        low = name.lower()
        if low.endswith(".csv") and low.startswith("valeurpr") and "vrai" in low:
            return os.path.join(BASE, name)
    print(f"[rendements] AUCUN fichier Valeurprécipitationvrai.csv trouvé dans {BASE}")
    return None


def load_vine_yields():
    """Rendements de la vigne (hl/ha), 1975 -> 2016 : seule la colonne « Rendement » est utilisée
    (les colonnes Surface, Température et Précipitation du fichier sont ignorées)."""
    return read_yields(find_vine_file())


def gauge_scale(values):
    """Échelle de jauge : 0 -> maximum arrondi à la dizaine supérieure."""
    return [0, int(-(-max(values) // 10) * 10)] if values else None


DEPARTMENT = read_geo("cote_dor_departement.geojson")
DISTRICTS = read_geo("cote_dor_arrondissements.geojson").rename(columns={"nom": "district"})
STATIONS, DATA = load_data(DISTRICTS)
BY_YEAR = dict(tuple(DATA.groupby("year")))
TEMPS = district_temperatures(DATA, STATIONS)
YEARS = [int(y) for y in sorted(BY_YEAR)]
# one color scale for all years, so that years are comparable
SCALE = [none_if_nan(TEMPS["mean"].min()), none_if_nan(TEMPS["mean"].max())]
RAIN = district_precipitation(DATA, STATIONS)
RAIN_SCALE = [none_if_nan(RAIN["mean"].min()), none_if_nan(RAIN["mean"].max())] if len(RAIN) else None  # idem pour les précipitations (mm)
YIELDS = load_yields()
# échelle de la jauge commune à toutes les années (0 -> maximum arrondi à la dizaine)
YIELD_SCALE = gauge_scale(YIELDS.values())
VINE_YIELDS = load_vine_yields()
VINE_SCALE = gauge_scale(VINE_YIELDS.values())
print(f"{len(STATIONS)} stations in Côte-d'Or, years {YEARS[0]} -> {YEARS[-1]}")
common = sorted(set(YEARS) & set(YIELDS))
print(f"Rendements : {len(YIELDS)} années lues, {len(common)} en commun avec les données météo"
      + (f" ({common[0]} -> {common[-1]})" if common else " : AUCUNE, vérifiez rendements.csv"))


def year_districts(year):
    try:
        t = TEMPS.xs(year, level="year")
    except KeyError:  # no data for this year
        return {}
    try:
        rain = RAIN.xs(year, level="year")
    except KeyError:
        rain = RAIN.iloc[:0].droplevel("year")
    # n_stations / n_rain : nombre de stations utilisées pour la température / la pluie (affiché dans l'infobulle)
    return {
        name: {
            "temp": none_if_nan(r["mean"]),
            "n_stations": int(r["count"]),
            "rain": none_if_nan(rain["mean"].get(name)),
            "n_rain": int(rain["count"].get(name, 0)),
        }
        for name, r in t.iterrows()
    }


def year_stations(year):
    d = BY_YEAR.get(year)
    if d is None:
        return []
    summary = d.groupby("NUM_POSTE").agg(
        name=("NOM_USUEL", "first"),
        alt=("ALTI", "first"),
        temp=("TMM", "mean"),
        rain=("RR", lambda s: s.sum(min_count=1)),  # NaN instead of 0 when there is no data
        n_temp=("TMM", "count"),  # nombre de mois mesurés : la page signale une valeur calculée sur moins de 12 mois
        n_rain=("RR", "count"),
    ).join(STATIONS)
    # reindex: pivot_table drops the stations/months without any value
    monthly = {
        m: d.pivot_table(index="NUM_POSTE", columns="month", values=m).reindex(
            index=summary.index, columns=MONTHS
        )
        for m in MONTHLY
    }
    return [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
            "properties": {
                "id": str(num),
                "name": none_if_nan(r["name"]),
                "alt": none_if_nan(r["alt"]),
                "district": r["district"],
                "temp": none_if_nan(r["temp"]),
                "rain": none_if_nan(r["rain"]),
                "n_temp": int(r["n_temp"]),
                "n_rain": int(r["n_rain"]),
                "monthly": {m: [none_if_nan(v) for v in t.loc[num]] for m, t in monthly.items()},
            },
        }
        for num, r in summary.iterrows()
    ]


app = Flask(__name__)


@app.route("/")
def index():
    return send_file(os.path.join(BASE,"index.html"))
@app.route("/styles.css")
def styles():
    return send_file(os.path.join(BASE,"styles.css"))
@app.route("/logo-agro-dijon.png")
def logo():
    return send_file(os.path.join(BASE, "logo-agro-dijon.png"))
@app.route("/logo-odu.png")
def logo_odu():
    return send_file(os.path.join(BASE, "logo-odu.png"))


@app.route("/api/init")
def api_init():
    """Data that never changes with the year: loaded once by the page."""
    return jsonify(
        department=DEPARTMENT.__geo_interface__,
        districts=DISTRICTS.__geo_interface__,
        scale=SCALE,
        rain_scale=RAIN_SCALE,
        years=YEARS,
        yield_scale=YIELD_SCALE,
        yields={str(k): v for k, v in YIELDS.items()},  # toutes les années : la jauge suit le curseur en direct
        vine_scale=VINE_SCALE,
        vine_yields={str(k): v for k, v in VINE_YIELDS.items()},
    )


@app.route("/api/<int:year>")
def api_year(year):
    return jsonify(
        districts=year_districts(year),
        stations={"type": "FeatureCollection", "features": year_stations(year)},
        wheat_yield=YIELDS.get(year),
        vine_yield=VINE_YIELDS.get(year),
    )


if __name__ == "__main__":
    app.run(debug=True)