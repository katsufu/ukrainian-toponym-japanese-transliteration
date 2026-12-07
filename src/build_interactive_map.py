"""
Interactive Ukraine Toponym Evaluation Map Builder (GitHub Pages: docs/index.html)
==================================================================================
Generates a standalone, responsive, general-audience Plotly interactive map of
Ukrainian settlements (N=5,548 valid in-border records from the 5,554-row evaluation
dataset) with official dashed 27-oblast borders and dynamic JavaScript hover cards.

Features aligned with the final TACL manuscript:
  - Unified metrics: nFED, Mora PPL (MKN 3-gram), AD (Meta MMS-1B Layer 35 + Exact DTW)
  - 4 Russian-style spelling patterns & 5-run LLM consistency (GPT-4o-mini / Gemini 3.5 Flash-Lite)
  - Single-hue sequential advantage comparison mode (selected system wins vs. gray tie/other)
  - 15 non-overlapping phonological/orthographic feature filters from Table 2
  - Preserves CSV `oblast` directly (Kyiv City = 1, never overwritten by GeoJSON polygons)
  - Removes Box/Lasso selection tools from Plotly modebar to prevent sticky selection state

Usage:
    python src/build_interactive_map.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
import numpy as np
import pandas as pd


KNEE_PV = 533.8

# Cabinet Notification No. 2 (1991) Tables 1 & 2 official digraphs
CABINET_T1_T2_DIGRAPHS = frozenset({
    "キャ", "キュ", "キョ", "シャ", "シュ", "ショ", "チャ", "チュ", "チョ",
    "ニャ", "ニュ", "ニョ", "ヒャ", "ヒュ", "ヒョ", "ミャ", "ミュ", "ミョ",
    "リャ", "リュ", "リョ", "ギャ", "ギュ", "ギョ", "ジャ", "ジュ", "ジョ",
    "ビャ", "ビュ", "ビョ", "ピャ", "ピュ", "ピョ",
    "シェ", "チェ", "ツァ", "ツェ", "ツォ", "ティ", "ファ", "フィ", "フェ", "フォ", "ジェ", "ディ", "デュ",
    "イェ", "ウィ", "ウェ", "ウォ", "クァ", "クィ", "クェ", "クォ", "ツィ",
    "トゥ", "グァ", "ドゥ", "ヴァ", "ヴィ", "ヴェ", "ヴォ", "テュ", "フュ", "ヴュ",
})
HARD_Y_DIGRAPHS_RE = r"ルィ|ムィ|ヌィ|クィ|グィ|プィ|ブィ|トィ|ドィ|スィ|ズィ"

# Exact CSV oblast string -> (English display label, Macro-Region)
OBLAST_META: dict[str, tuple[str, str]] = {
    "Львівська область": ("Lviv Oblast", "West"),
    "Івано-Франківська область": ("Ivano-Frankivsk Oblast", "West"),
    "Тернопільська область": ("Ternopil Oblast", "West"),
    "Закарпатська область": ("Zakarpattia Oblast", "West"),
    "Чернівецька область": ("Chernivtsi Oblast", "West"),
    "Волинська область": ("Volyn Oblast", "West"),
    "Рівненська область": ("Rivne Oblast", "West"),
    "Хмельницька область": ("Khmelnytskyi Oblast", "West"),
    "Київ": ("Kyiv City", "Center / North"),
    "Київська область": ("Kyiv Oblast", "Center / North"),
    "Вінницька область": ("Vinnytsia Oblast", "Center / North"),
    "Житомирська область": ("Zhytomyr Oblast", "Center / North"),
    "Черкаська область": ("Cherkasy Oblast", "Center / North"),
    "Чернігівська область": ("Chernihiv Oblast", "Center / North"),
    "Полтавська область": ("Poltava Oblast", "Center / North"),
    "Сумська область": ("Sumy Oblast", "Center / North"),
    "Кіровоградська область": ("Kirovohrad Oblast", "Center / North"),
    "Харківська область": ("Kharkiv Oblast", "East"),
    "Дніпропетровська область": ("Dnipropetrovsk Oblast", "East"),
    "Донецька область": ("Donetsk Oblast", "East"),
    "Луганська область": ("Luhansk Oblast", "East"),
    "Запорізька область": ("Zaporizhzhia Oblast", "East"),
    "Одеська область": ("Odesa Oblast", "South / Crimea"),
    "Миколаївська область": ("Mykolaiv Oblast", "South / Crimea"),
    "Херсонська область": ("Kherson Oblast", "South / Crimea"),
    "Автономна Республіка Крим": ("Crimea", "South / Crimea"),
    "Севастополь": ("Sevastopol", "South / Crimea"),
}

# Hand-tuned visual label coordinates (lon, lat) inside each oblast polygon
# to prevent overlap with borders, Rivne/Volyn/Zhytomyr crowding, Sumy/Chernihiv, or Kyiv City.
OBLAST_LABEL_COORDS: dict[str, tuple[str, float, float]] = {
    "Volyn Oblast": ("Volyn", 24.85, 51.20),
    "Rivne Oblast": ("Rivne", 26.42, 51.08),
    "Zhytomyr Oblast": ("Zhytomyr", 28.48, 50.68),
    "Kyiv Oblast": ("Kyiv Obl.", 30.28, 49.85),
    "Chernihiv Oblast": ("Chernihiv", 32.02, 51.42),
    "Sumy Oblast": ("Sumy", 34.12, 51.08),
    "Kharkiv Oblast": ("Kharkiv", 36.42, 49.55),
    "Luhansk Oblast": ("Luhansk", 39.02, 49.02),
    "Donetsk Oblast": ("Donetsk", 37.65, 48.05),
    "Zaporizhia Oblast": ("Zaporizhzhia", 35.65, 47.22),
    "Kherson Oblast": ("Kherson", 33.42, 46.72),
    "Autonomous Republic of Crimea": ("Crimea", 34.35, 45.28),
    "Mykolaiv Oblast": ("Mykolaiv", 31.78, 47.42),
    "Odessa Oblast": ("Odesa", 30.08, 47.08),
    "Lviv Oblast": ("Lviv", 24.02, 49.75),
    "Zakarpattia Oblast": ("Zakarpattia", 23.22, 48.42),
    "Ivano-Frankivsk Oblast": ("Ivano-\nFrankivsk", 24.68, 48.72),
    "Ternopil Oblast": ("Ternopil", 25.60, 49.42),
    "Chernivtsi Oblast": ("Chernivtsi", 26.10, 48.18),
    "Khmelnytskyi Oblast": ("Khmelnytskyi", 27.00, 49.55),
    "Vinnytsia Oblast": ("Vinnytsia", 28.68, 48.95),
    "Cherkasy Oblast": ("Cherkasy", 31.22, 49.28),
    "Kirovohrad Oblast": ("Kirovohrad", 32.05, 48.46),
    "Poltava Oblast": ("Poltava", 33.82, 49.68),
    "Dnipropetrovsk Oblast": ("Dnipropetrovsk", 34.92, 48.42),
}

SETTLEMENT_EN = {
    "місто": "City",
    "селище": "Town",
    "село": "Village",
}

# 15 non-overlapping phonological/orthographic categories from Table 2
# (excludes `г [ɦ]` and `Coda/final в [w]`, which are dedicated Russian-style patterns)
PHONO_CATEGORIES = [
    ("stress", "Lexical stress (long vowel in UA IPA)"),
    ("unstressed", "Unstressed / monosyllabic"),
    ("yi", "Iotated ї [ji] (イィ)"),
    ("hard_y", "Non-palatalized и [ɪ] (e.g., ルィ)"),
    ("soft_coronal", "Soft ті / ді / ці"),
    ("palatal_tya", "Palatalized тя / дя / ця"),
    ("std_kana", "Standard Japanese kana only (1991 Guidelines)"),
    ("velar_x", "Velar fricative х [x]"),
    ("onset_v", "Onset в [ʋ] (ヴ-row)"),
    ("shch", "Sibilant cluster щ [ʃt͡ʃ] (シチ)"),
    ("affricates", "Affricates ц / ч / дж / дз"),
    ("gemination", "Geminated consonants (ッ)"),
    ("apostrophe", "Apostrophe hard sign (')"),
    ("hyphen", "Hyphenated compound (- → ＝)"),
    ("multiword", "Multi-word spaced (space → ・)"),
]

RUSSIAN_PATTERNS = [
    ("g_row", "UA г [ɦ] → Japanese g-row (ガ行)", r"[ガギグゲゴ]"),
    ("coda_v", "Coda / word-final в [w] → fu (フ)", "フ"),
    ("iv_suffix", "Suffix -ів / -їв → fu / ofu (フ・オフ)", r"(?:イフ|ーフ|ィフ|オフ|エフ)"),
    ("single_s", "Intervocalic single с [s] → ssu (ッ)", r"ッ[サシスセソ]"),
]


def _is_standard_cabinet_kana(s) -> bool:
    text = "" if pd.isna(s) else str(s)
    if re.search(r"[ヰヱヲヂヅヮヵヶ]", text):
        return False
    for m in re.finditer(r"[ァィゥェォャュョ]", text):
        idx = m.start()
        if idx == 0 or text[idx - 1 : idx + 1] not in CABINET_T1_T2_DIGRAPHS:
            return False
    return True


def _count_ipa_segments(ipa_str: str) -> int:
    s = (
        str(ipa_str)
        .replace("͡s", "").replace("͡z", "").replace("͡ʃ", "")
        .replace("͡ʒ", "").replace("͡ɕ", "").replace("͡ʑ", "")
        .replace("ʲ", "").replace("ː", "").replace(" ", "")
        .replace("ˈ", "").replace("'", "")
    )
    return max(len(s), 1)


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", str(s)) if unicodedata.category(c) != "Mn")


def _clean_wiki(title) -> str:
    if pd.isna(title):
        return ""
    return re.sub(r"\s*\(.*?\)\s*", "", str(title)).strip()


def _pt_in_ring(x: float, y: float, ring: list[list[float]]) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def _pt_in_geom(lon: float, lat: float, geom: dict) -> bool:
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for poly in polys:
        if _pt_in_ring(lon, lat, poly[0]):
            if not any(_pt_in_ring(lon, lat, hole) for hole in poly[1:]):
                return True
    return False


def _geom_to_lonlat(geom: dict, precision: int = 3) -> tuple[list, list]:
    lons: list = []
    lats: list = []
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for poly in polys:
        for ring in poly:
            for pt in ring:
                lons.append(round(float(pt[0]), precision))
                lats.append(round(float(pt[1]), precision))
            lons.append(None)
            lats.append(None)
    return lons, lats


def build_records(csv_path: str, adm0_path: str, adm1_path: str):
    df = pd.read_csv(csv_path, low_memory=False)
    adm0 = json.load(open(adm0_path, encoding="utf-8"))
    adm1 = json.load(open(adm1_path, encoding="utf-8"))
    adm0_geom = adm0["features"][0]["geometry"]

    # Keep only rows with valid coordinates inside Ukraine's official ADM0 border
    # (CSV oblast is preserved verbatim — NEVER overwritten by GeoJSON polygons)
    lon_col = "longtitude" if "longtitude" in df.columns else "longitude"
    valid_coords = df["latitude"].notna() & df[lon_col].notna()
    df = df[valid_coords].copy()
    in_ukraine = df.apply(
        lambda r: _pt_in_geom(float(r[lon_col]), float(r["latitude"]), adm0_geom),
        axis=1,
    )
    df = df[in_ukraine].copy().reset_index(drop=True)

    # Length-normalized FED (identical to paper & export_appendix_tables.py)
    gt_len = df["ground_truth_ipa"].apply(_count_ipa_segments)
    for m in ("a", "b", "c"):
        df[f"nfed_{m}"] = df[f"transliteration_{m}_fed"] / gt_len

    # Established / Tier detection
    pv = df["avg_monthly_pv_2y"].fillna(0.0)
    has_wiki = df["has_ja_wiki"].fillna(False).astype(bool)
    wiki_clean = df["ja_wiki_title"].apply(_clean_wiki)
    is_est = (pv >= KNEE_PV) & has_wiki & (wiki_clean != "")
    pure_rule = df["japanese_transliteration_by_accent"].fillna("").astype(str).str.strip()
    kana_a = df["transliteration_a_kana"].fillna("").astype(str).str.strip()
    tier_code = np.where(~is_est, 2, np.where(kana_a == pure_rule, 1, 0))  # 0=Tier1a, 1=Tier1b, 2=Tier2

    # 15 non-overlapping phonological category masks (bit 0..14)
    phono_masks = [
        df["ground_truth_ipa"].str.contains("ː", na=False),
        ~df["ground_truth_ipa"].str.contains("ː", na=False),
        df["transliteration_a_kana"].str.contains("イィ", na=False),
        df["transliteration_a_kana"].str.contains(HARD_Y_DIGRAPHS_RE, na=False),
        df["transliteration_a_kana"].str.contains("ティ|ディ|ツィ", na=False),
        df["transliteration_a_kana"].str.contains("テャ|デャ|ツャ", na=False),
        df["transliteration_a_kana"].apply(_is_standard_cabinet_kana),
        df["toponym"].str.contains(r"[хХ]", na=False),
        df["transliteration_a_kana"].str.contains("ヴ", na=False),
        df["toponym"].str.contains(r"[щЩ]", na=False),
        df["ground_truth_ipa"].str.contains("͡", na=False),
        df["transliteration_a_kana"].str.contains("ッ", na=False),
        df["toponym"].str.contains("'", na=False),
        df["toponym"].str.contains("-", na=False),
        df["toponym"].str.contains(" ", na=False),
    ]
    phono_bits = np.zeros(len(df), dtype=np.int32)
    for bit_idx, mask in enumerate(phono_masks):
        phono_bits |= (mask.to_numpy(dtype=np.int32) << bit_idx)

    # 4 Russian interference eligibility & violation masks (bits 0..3)
    m_h = df["toponym"].str.contains(r"[гГ]", na=False) & (~df["toponym"].str.contains(r"[ґҐ]", na=False))
    m_v = (
        df["toponym"].apply(lambda x: bool(re.search(r"[вВ](?:$|[- бвгґджзклмнпрстфхцчшщ])", str(x))))
        & (~df["toponym"].str.contains(r"[фФхХгГ]", na=False))
    )
    m_iv = df["toponym"].apply(lambda x: bool(re.search(r"(?:ів|їв)(?:$|[- ])", str(x), flags=re.IGNORECASE)))
    m_s = (
        df["toponym"].str.contains(r"[аеєиіїоуюяАЕЄИІЇОУЮЯ]с[аеєиіїоуюя]", na=False)
        & (~df["toponym"].str.contains("сс", flags=re.IGNORECASE, na=False))
    )
    ru_elig_masks = [m_h, m_v, m_iv, m_s]
    ru_elig_bits = np.zeros(len(df), dtype=np.int32)
    ru_hit = {"a": np.zeros(len(df), dtype=np.int32), "b": np.zeros(len(df), dtype=np.int32), "c": np.zeros(len(df), dtype=np.int32)}
    kana_cols = {"a": "transliteration_a_kana", "b": "transliteration_b", "c": "transliteration_c"}

    for bit_idx, ((_, _, pat), emask) in enumerate(zip(RUSSIAN_PATTERNS, ru_elig_masks)):
        em_arr = emask.to_numpy(dtype=np.int32)
        ru_elig_bits |= (em_arr << bit_idx)
        for m_key, col in kana_cols.items():
            hit = df[col].fillna("").astype(str).str.contains(pat, regex=True).to_numpy(dtype=np.int32)
            ru_hit[m_key] |= ((em_arr & hit) << bit_idx)

    # Build compact JSON records (no pre-baked tooltip HTML -> ~3x smaller & dynamic)
    records = []
    for i, row in df.iterrows():
        ob_uk = str(row["oblast"]).strip()
        ob_en, region = OBLAST_META.get(ob_uk, (ob_uk, "Other"))
        stype_en = SETTLEMENT_EN.get(str(row["settlement_type"]).strip(), "Village")
        top_raw = str(row["toponym"]).strip()
        top_acc = str(row["toponym_with_accent"]).strip() if pd.notna(row["toponym_with_accent"]) else top_raw
        ka = "" if pd.isna(row["transliteration_a_kana"]) else str(row["transliteration_a_kana"]).strip()
        kb = "" if pd.isna(row["transliteration_b"]) else str(row["transliteration_b"]).strip()
        kc = "" if pd.isna(row["transliteration_c"]) else str(row["transliteration_c"]).strip()

        rec = {
            "t": top_acc,
            "tr": top_raw,
            "lat": round(float(row["latitude"]), 4),
            "lon": round(float(row[lon_col]), 4),
            "ob": ob_en,
            "rg": region,
            "st": stype_en,
            "pv": round(float(row["avg_monthly_pv_2y"]), 1) if (bool(row["has_ja_wiki"]) and pd.notna(row["avg_monthly_pv_2y"])) else None,
            "ti": int(tier_code[i]),
            "ka": ka,
            "kb": kb,
            "kc": kc,
            "fa": round(float(row["nfed_a"]), 4),
            "fb": round(float(row["nfed_b"]), 4),
            "fc": round(float(row["nfed_c"]), 4),
            "pa": round(float(row["transliteration_a_ppl"]), 1),
            "pb": round(float(row["transliteration_b_ppl"]), 1),
            "pc": round(float(row["transliteration_c_ppl"]), 1),
            "aa": round(float(row["transliteration_a_acoustic"]), 4),
            "ab": round(float(row["transliteration_b_acoustic"]), 4),
            "ac": round(float(row["transliteration_c_acoustic"]), 4),
            "eb": int(round(float(row["transliteration_b_exact_match"]))) if pd.notna(row["transliteration_b_exact_match"]) else 0,
            "ec": int(round(float(row["transliteration_c_exact_match"]))) if pd.notna(row["transliteration_c_exact_match"]) else 0,
            "ub": int(row["transliteration_b_num_unique"]) if pd.notna(row["transliteration_b_num_unique"]) else 1,
            "uc": int(row["transliteration_c_num_unique"]) if pd.notna(row["transliteration_c_num_unique"]) else 1,
            "pf": int(phono_bits[i]),
            "re": int(ru_elig_bits[i]),
            "ra": int(ru_hit["a"][i]),
            "rb": int(ru_hit["b"][i]),
            "rc": int(ru_hit["c"][i]),
        }
        records.append(rec)

    # Border geometry
    adm0_lon, adm0_lat = _geom_to_lonlat(adm0_geom, precision=3)
    adm1_borders = []
    adm1_labels = []
    for feat in adm1["features"]:
        sname = feat["properties"]["shapeName"]
        lons, lats = _geom_to_lonlat(feat["geometry"], precision=3)
        adm1_borders.append({"lon": lons, "lat": lats})
        if sname in OBLAST_LABEL_COORDS:
            lbl, cx, cy = OBLAST_LABEL_COORDS[sname]
            adm1_labels.append({"text": lbl, "lon": cx, "lat": cy})

    return records, adm0_lon, adm0_lat, adm1_borders, adm1_labels


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Ukrainian Place Names in Japanese Katakana — Interactive Evaluation Map</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --ink: #0f172a;
      --muted: #475569;
      --border: #cbd5e1;
      --soft: #f8fafc;
      --panel: #ffffff;
      --teal: #144653;
      --accent: #0f766e;
      --amber: #d9820b;
      --crimson: #b83227;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Hiragino Sans", "Noto Sans JP", sans-serif;
      background: var(--soft);
      color: var(--ink);
      display: flex;
      height: 100vh;
      overflow: hidden;
    }
    #sidebar {
      width: 336px;
      min-width: 300px;
      background: var(--panel);
      border-right: 1px solid var(--border);
      padding: 14px 16px 18px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      overflow-y: auto;
    }
    #main {
      flex: 1;
      display: flex;
      flex-direction: column;
      min-width: 0;
    }
    #header {
      padding: 12px 18px;
      background: var(--panel);
      border-bottom: 1px solid #e2e8f0;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      flex-wrap: wrap;
    }
    #header h1 {
      margin: 0;
      font-size: 16.5px;
      font-weight: 700;
      color: var(--ink);
      letter-spacing: -0.01em;
    }
    #header p {
      margin: 3px 0 0;
      font-size: 12.2px;
      color: var(--muted);
    }
    .header-links {
      display: flex;
      gap: 8px;
      align-items: center;
      flex-shrink: 0;
    }
    .header-link {
      font-size: 12px;
      font-weight: 600;
      color: var(--teal);
      text-decoration: none;
      border: 1px solid var(--border);
      background: #f8fafc;
      padding: 5px 10px;
      border-radius: 6px;
      transition: background 0.15s ease;
    }
    .header-link:hover { background: #e2e8f0; }

    #stats-bar {
      display: flex;
      gap: 8px;
      padding: 8px 18px;
      background: #f1f5f9;
      border-bottom: 1px solid #e2e8f0;
      font-size: 12px;
      flex-wrap: wrap;
      align-items: center;
    }
    .stat-pill {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px 10px;
      font-weight: 600;
      color: var(--ink);
    }
    .stat-pill.highlight {
      border-color: #99f6e4;
      background: #f0fdfa;
      color: #115e59;
    }
    #map {
      flex: 1;
      width: 100%;
      min-height: 0;
    }
    /* Crisp white halo behind SVG oblast labels for high readability */
    #map .scatterlayer g.textpoint text {
      paint-order: stroke fill;
      stroke: rgba(255, 255, 255, 0.94);
      stroke-width: 3.4px;
      stroke-linejoin: round;
      font-weight: 600;
    }

    .ctrl-group {
      display: flex;
      flex-direction: column;
      gap: 5px;
    }
    .ctrl-group.hidden { display: none; }
    .ctrl-card {
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 10px 11px;
      display: flex;
      flex-direction: column;
      gap: 7px;
    }
    .ctrl-card.hidden { display: none; }
    label.sec-title {
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #334155;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    select, input[type="text"] {
      width: 100%;
      padding: 7px 9px;
      border: 1px solid var(--border);
      border-radius: 6px;
      font-size: 12.5px;
      background: var(--panel);
      color: var(--ink);
      outline: none;
    }
    select:focus, input[type="text"]:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px rgba(15, 118, 110, 0.14);
    }
    .search-wrap {
      position: relative;
      display: flex;
      align-items: center;
    }
    .search-wrap input { padding-right: 28px; }
    #search-clear {
      position: absolute;
      right: 6px;
      border: none;
      background: transparent;
      color: #64748b;
      font-size: 15px;
      cursor: pointer;
      display: none;
      line-height: 1;
      padding: 2px 5px;
    }
    #search-clear:hover { color: var(--ink); }

    .region-grid {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
    }
    .region-btn {
      padding: 5px 9px;
      font-size: 11.8px;
      border: 1px solid var(--border);
      background: #f8fafc;
      border-radius: 6px;
      cursor: pointer;
      font-weight: 600;
      color: #334155;
      transition: all 0.12s ease;
    }
    .region-btn:hover { background: #e2e8f0; }
    .region-btn.active {
      background: var(--teal);
      border-color: var(--teal);
      color: #ffffff;
    }

    .check-row {
      display: flex;
      align-items: center;
      gap: 7px;
      font-size: 12.5px;
      font-weight: 600;
      color: var(--ink);
      cursor: pointer;
      user-select: none;
    }
    .check-row input[type="checkbox"] {
      width: 15px;
      height: 15px;
      accent-color: var(--teal);
      cursor: pointer;
    }
    .hint {
      font-size: 11.3px;
      color: var(--muted);
      line-height: 1.42;
      margin: 0;
    }
    .divider {
      height: 1px;
      background: #e2e8f0;
      margin: 2px 0;
    }
    .reset-btn {
      width: 100%;
      padding: 7px 10px;
      font-size: 12px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: #ffffff;
      color: #334155;
      border-radius: 6px;
      cursor: pointer;
      margin-top: auto;
    }
    .reset-btn:hover { background: #f1f5f9; }

    @media (max-width: 860px) {
      body { flex-direction: column; height: auto; overflow: auto; }
      #sidebar { width: 100%; border-right: none; border-bottom: 1px solid var(--border); }
      #map { height: 70vh; }
    }
  </style>
</head>
<body>
  <aside id="sidebar">
    <div class="ctrl-group">
      <label class="sec-title" for="search-input">
        <span>Search Place Name</span>
        <span id="search-badge" style="font-weight:500; text-transform:none; color:#64748b;"></span>
      </label>
      <div class="search-wrap">
        <input id="search-input" type="text" placeholder="Ukrainian, Katakana, or Oblast (e.g., Київ, キーウ, Lviv)" autocomplete="off" />
        <button id="search-clear" type="button" title="Clear search">&times;</button>
      </div>
    </div>

    <div class="ctrl-group">
      <label class="sec-title">Macro-Region</label>
      <div class="region-grid" id="region-buttons">
        <button type="button" class="region-btn active" data-region="ALL">All Ukraine</button>
        <button type="button" class="region-btn" data-region="West">West</button>
        <button type="button" class="region-btn" data-region="Center / North">Center / North</button>
        <button type="button" class="region-btn" data-region="East">East</button>
        <button type="button" class="region-btn" data-region="South / Crimea">South / Crimea</button>
      </div>
    </div>

    <div class="divider"></div>

    <div class="ctrl-group">
      <label class="sec-title" for="method-select">Transliteration System</label>
      <select id="method-select">
        <option value="a">Hybrid Rule-Based</option>
        <option value="b">GPT-4o-mini</option>
        <option value="c">Gemini 3.5 Flash-Lite</option>
      </select>
    </div>

    <div class="ctrl-group">
      <label class="sec-title" for="mode-select">Display Metric / View Mode</label>
      <select id="mode-select">
        <option value="browse">Browse Only (Settlement Types)</option>
        <option value="nfed" selected>Pronunciation Feature Error (nFED)</option>
        <option value="ppl">Japanese Naturalness (Mora PPL)</option>
        <option value="ad">Spoken-Audio Similarity (AD)</option>
        <option value="russian">Russian-Style Spelling Patterns</option>
        <option value="consistency">Output Consistency (Same Across All 5 Runs)</option>
      </select>
    </div>

    <div class="ctrl-card hidden" id="russian-panel">
      <label class="sec-title" for="russian-select">Russian-Style Pattern</label>
      <select id="russian-select"></select>
      <p class="hint">Shows only settlements containing the relevant Ukrainian sound/spelling context. Red marks Russian-influenced Katakana.</p>
    </div>

    <div class="ctrl-card" id="compare-panel">
      <label class="check-row">
        <input type="checkbox" id="compare-toggle" />
        <span>Compare against another system</span>
      </label>
      <div class="ctrl-group hidden" id="compare-target-wrap">
        <label class="sec-title" for="compare-select">Compare With</label>
        <select id="compare-select"></select>
        <p class="hint">Colored points show where the selected system scores better (lower value); light gray shows ties or where the other system scores better.</p>
      </div>
    </div>

    <div class="divider"></div>

    <div class="ctrl-group">
      <label class="sec-title" for="phono-select">Phonological Feature Filter</label>
      <select id="phono-select">
        <option value="-1">All Toponyms</option>
      </select>
    </div>

    <div class="ctrl-card">
      <label class="check-row">
        <input type="checkbox" id="details-toggle" />
        <span>Show Details in Hover Card</span>
      </label>
      <p class="hint">OFF: shows only the active system and metric. ON: compares all 3 systems across nFED, Mora PPL, and AD (best score in <b>bold</b>).</p>
    </div>

    <button type="button" class="reset-btn" id="reset-btn">Reset All Filters</button>
  </aside>

  <main id="main">
    <header id="header">
      <div>
        <h1>Ukrainian Place Names in Japanese Katakana — Interactive Map</h1>
        <p>Compare Hybrid Rule-Based, GPT-4o-mini, and Gemini 3.5 Flash-Lite across 5,548 Ukrainian settlements (lower nFED, Mora PPL, and AD = better).</p>
      </div>
      <div class="header-links">
        <a class="header-link" href="https://github.com/katsufu/ukrainian-toponym-japanese-transliteration/blob/main/docs/GLOSSARY.md" target="_blank" rel="noopener">Glossary</a>
        <a class="header-link" href="https://github.com/katsufu/ukrainian-toponym-japanese-transliteration" target="_blank" rel="noopener">GitHub Repo</a>
      </div>
    </header>

    <section id="stats-bar">
      <span class="stat-pill" id="stat-n">Settlements: —</span>
      <span class="stat-pill highlight" id="stat-primary">—</span>
      <span class="stat-pill" id="stat-secondary">—</span>
    </section>

    <div id="map"></div>
  </main>

  <script>
    const RECORDS = __RECORDS_JSON__;
    const ADM0_LON = __ADM0_LON_JSON__;
    const ADM0_LAT = __ADM0_LAT_JSON__;
    const ADM1_BORDERS = __ADM1_BORDERS_JSON__;
    const ADM1_LABELS = __ADM1_LABELS_JSON__;
    const PHONO_CATEGORIES = __PHONO_JSON__;
    const RUSSIAN_PATTERNS = __RUSSIAN_JSON__;

    const METHODS = {
      a: { name: 'Hybrid Rule-Based', short: 'Rule-Based', kana: 'ka', nfed: 'fa', ppl: 'pa', ad: 'aa', ru: 'ra', color: '#144653' },
      b: { name: 'GPT-4o-mini', short: 'GPT-4o-mini', kana: 'kb', nfed: 'fb', ppl: 'pb', ad: 'ab', ru: 'rb', exact: 'eb', uniq: 'ub', color: '#d9820b' },
      c: { name: 'Gemini 3.5 Flash-Lite', short: 'Gemini 3.5 Flash-Lite', kana: 'kc', nfed: 'fc', ppl: 'pc', ad: 'ac', ru: 'rc', exact: 'ec', uniq: 'uc', color: '#2e7d5b' }
    };

    const METRIC_META = {
      nfed: { label: 'Pronunciation Feature Error (nFED)', short: 'nFED', decimals: 3, cmin: 0.0, cmax: 0.35, colorscale: 'YlGnBu', reverse: false },
      ppl:  { label: 'Japanese Naturalness (Mora PPL)', short: 'Mora PPL', decimals: 1, log: true, cmin: 1.3, cmax: 3.2, colorscale: 'YlOrRd', reverse: false },
      ad:   { label: 'Spoken-Audio Similarity (AD)', short: 'AD', decimals: 3, cmin: 0.50, cmax: 0.72, colorscale: 'YlGnBu', reverse: false }
    };

    // State
    let activeRegion = 'ALL';
    const searchInput = document.getElementById('search-input');
    const searchClear = document.getElementById('search-clear');
    const searchBadge = document.getElementById('search-badge');
    const methodSel = document.getElementById('method-select');
    const modeSel = document.getElementById('mode-select');
    const russianPanel = document.getElementById('russian-panel');
    const russianSel = document.getElementById('russian-select');
    const comparePanel = document.getElementById('compare-panel');
    const compareToggle = document.getElementById('compare-toggle');
    const compareTargetWrap = document.getElementById('compare-target-wrap');
    const compareSel = document.getElementById('compare-select');
    const phonoSel = document.getElementById('phono-select');
    const detailsToggle = document.getElementById('details-toggle');
    const resetBtn = document.getElementById('reset-btn');

    // Populate dropdowns
    RUSSIAN_PATTERNS.forEach((p, idx) => {
      const opt = document.createElement('option');
      opt.value = String(idx);
      opt.textContent = p.label;
      russianSel.appendChild(opt);
    });
    PHONO_CATEGORIES.forEach((c, idx) => {
      const opt = document.createElement('option');
      opt.value = String(idx);
      opt.textContent = c.label;
      phonoSel.appendChild(opt);
    });

    // Normalize Ukrainian text for accent-insensitive search
    function stripAccents(str) {
      return (str || '').normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
    }
    // Precompute lowercase searchable string per record
    const SEARCH_INDEX = RECORDS.map(r => (
      stripAccents(r.t) + ' ' + r.tr.toLowerCase() + ' ' + r.ob.toLowerCase() + ' ' + r.ka + ' ' + r.kb + ' ' + r.kc
    ));

    function syncControlVisibility() {
      const m = methodSel.value;
      // Consistency mode is only meaningful for LLMs (Rule-Based is 100% deterministic)
      const consOpt = modeSel.querySelector('option[value="consistency"]');
      if (m === 'a') {
        consOpt.hidden = true;
        consOpt.disabled = true;
        if (modeSel.value === 'consistency') {
          modeSel.value = 'nfed';
        }
      } else {
        consOpt.hidden = false;
        consOpt.disabled = false;
      }

      const mode = modeSel.value;
      russianPanel.classList.toggle('hidden', mode !== 'russian');

      const isNumeric = (mode === 'nfed' || mode === 'ppl' || mode === 'ad');
      comparePanel.classList.toggle('hidden', !isNumeric);
      if (!isNumeric) {
        compareToggle.checked = false;
      }

      // Refresh "Compare With" options to the other 2 systems
      const prevTarget = compareSel.value;
      compareSel.innerHTML = '';
      ['a', 'b', 'c'].filter(k => k !== m).forEach(k => {
        const opt = document.createElement('option');
        opt.value = k;
        opt.textContent = METHODS[k].name;
        compareSel.appendChild(opt);
      });
      if ([...compareSel.options].some(o => o.value === prevTarget)) {
        compareSel.value = prevTarget;
      }
      compareTargetWrap.classList.toggle('hidden', !(isNumeric && compareToggle.checked));
    }

    function fmtScore(val, mode) {
      if (val === null || val === undefined || Number.isNaN(val)) return '—';
      if (mode === 'ppl') return Number(val).toFixed(1);
      return Number(val).toFixed(3);
    }

    function fmtWiki(pv) {
      if (pv === null || pv === undefined) return 'JA Wikipedia: Not listed';
      return `JA Wikipedia: ${pv.toLocaleString(undefined, { maximumFractionDigits: 1 })} views/month (2-yr avg)`;
    }

    function buildTooltip(r, mKey, mode, cmpKey, ruIdx, showDetails) {
      const m = METHODS[mKey];
      const tierLabel = r.ti === 0 ? 'Established JA Wikipedia spelling' : (r.ti === 1 ? 'Rule matches JA Wikipedia' : 'Rule-based transliteration');
      const lines = [
        `<b>${r.t}</b> (${r.st})`,
        `${r.ob} · ${r.rg}`,
        fmtWiki(r.pv),
        '────────────────────'
      ];

      if (showDetails) {
        const minF = Math.min(r.fa, r.fb, r.fc);
        const minP = Math.min(r.pa, r.pb, r.pc);
        const minA = Math.min(r.aa, r.ab, r.ac);
        const fmtBold = (v, minV, key) => {
          const s = fmtScore(v, key);
          return Math.abs(v - minV) < 1e-9 ? `<b>${s}</b>` : s;
        };
        ['a', 'b', 'c'].forEach(k => {
          const mk = METHODS[k];
          const prefix = (k === mKey) ? '▸ ' : '  ';
          const fStr = fmtBold(r[mk.nfed], minF, 'nfed');
          const pStr = fmtBold(r[mk.ppl], minP, 'ppl');
          const aStr = fmtBold(r[mk.ad], minA, 'ad');
          const extra = (k === 'a') ? '' : (r[mk.exact] ? ' · 5/5' : ` · ${r[mk.uniq]} variants/5`);
          lines.push(`${prefix}<b>${mk.short}</b>: ${r[mk.kana] || '—'}${extra}`);
          lines.push(`    nFED ${fStr} | PPL ${pStr} | AD ${aStr}`);
        });
        if (mode === 'russian') {
          const pName = RUSSIAN_PATTERNS[ruIdx].label;
          const hit = ((r[m.ru] >> ruIdx) & 1) === 1;
          lines.push(`────────────────────`);
          lines.push(`Pattern (${pName}): <b>${hit ? 'Russian-style detected' : 'Ukrainian-faithful'}</b>`);
        }
        return lines.join('<br>');
      }

      // Compact mode: show only active system & active metric
      lines.push(`<b>${m.name}</b>: ${r[m.kana] || '—'}`);
      if (mode === 'browse') {
        if (mKey === 'a') lines.push(`Source: ${tierLabel}`);
      } else if (mode === 'nfed' || mode === 'ppl' || mode === 'ad') {
        const meta = METRIC_META[mode];
        const v1 = r[m[mode]];
        if (cmpKey) {
          const other = METHODS[cmpKey];
          const v2 = r[other[mode]];
          const diff = v2 - v1;
          lines.push(`<b>${other.name}</b>: ${r[other.kana] || '—'}`);
          lines.push(`${meta.short}: <b>${fmtScore(v1, mode)}</b> vs. ${fmtScore(v2, mode)}`);
          if (diff > 1e-9) {
            lines.push(`Result: <b>${m.short} better by ${fmtScore(diff, mode)}</b>`);
          } else if (diff < -1e-9) {
            lines.push(`Result: ${other.short} better by ${fmtScore(-diff, mode)}`);
          } else {
            lines.push('Result: Tie');
          }
        } else {
          lines.push(`${meta.short}: <b>${fmtScore(v1, mode)}</b>`);
        }
      } else if (mode === 'russian') {
        const hit = ((r[m.ru] >> ruIdx) & 1) === 1;
        lines.push(`Pattern: ${RUSSIAN_PATTERNS[ruIdx].label}`);
        lines.push(`Status: <b>${hit ? 'Russian-style spelling detected' : 'Ukrainian-faithful spelling'}</b>`);
      } else if (mode === 'consistency') {
        const same = r[m.exact] === 1;
        lines.push(`5-Run Consistency: <b>${same ? 'Same across all 5 runs (5/5)' : `Varied (${r[m.uniq]} unique outputs across 5 runs)`}</b>`);
      }
      return lines.join('<br>');
    }

    function percentile(arr, p) {
      if (!arr.length) return 1;
      const s = [...arr].sort((a, b) => a - b);
      const idx = Math.min(s.length - 1, Math.floor((p / 100) * s.length));
      return s[idx];
    }

    function median(arr) {
      if (!arr.length) return 0;
      const s = [...arr].sort((a, b) => a - b);
      const mid = Math.floor(s.length / 2);
      return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
    }

    function renderMap() {
      syncControlVisibility();
      const mKey = methodSel.value;
      const m = METHODS[mKey];
      const mode = modeSel.value;
      const cmpKey = ((mode === 'nfed' || mode === 'ppl' || mode === 'ad') && compareToggle.checked) ? compareSel.value : null;
      const ruIdx = parseInt(russianSel.value, 10) || 0;
      const phonoIdx = parseInt(phonoSel.value, 10);
      const showDetails = detailsToggle.checked;
      const q = stripAccents(searchInput.value.trim());

      searchClear.style.display = q ? 'block' : 'none';

      // Filter records
      const filtered = [];
      for (let i = 0; i < RECORDS.length; i++) {
        const r = RECORDS[i];
        if (activeRegion !== 'ALL' && r.rg !== activeRegion) continue;
        if (phonoIdx >= 0 && ((r.pf >> phonoIdx) & 1) === 0) continue;
        if (mode === 'russian' && ((r.re >> ruIdx) & 1) === 0) continue;
        if (q && !SEARCH_INDEX[i].includes(q)) continue;
        filtered.push(r);
      }

      searchBadge.textContent = q ? `${filtered.length.toLocaleString()} matches` : '';

      const traces = [];
      // 1. Official dashed 27-oblast internal borders
      ADM1_BORDERS.forEach(b => {
        traces.push({
          type: 'scattergeo', mode: 'lines', lon: b.lon, lat: b.lat,
          line: { width: 0.9, color: '#64748b', dash: 'dash' },
          hoverinfo: 'skip', showlegend: false
        });
      });
      // 2. Official solid outer Ukraine border
      traces.push({
        type: 'scattergeo', mode: 'lines', lon: ADM0_LON, lat: ADM0_LAT,
        line: { width: 1.85, color: '#1e293b' },
        hoverinfo: 'skip', showlegend: false
      });

      const statN = document.getElementById('stat-n');
      const statPri = document.getElementById('stat-primary');
      const statSec = document.getElementById('stat-secondary');
      const oblastSet = new Set(filtered.map(r => r.ob));
      statN.textContent = `Settlements Shown: ${filtered.length.toLocaleString()} (${oblastSet.size} oblasts/cities)`;

      // 3. Data marker traces
      if (mode === 'browse') {
        const groups = [
          { key: 'Village', label: 'Village', color: '#3b82f6', size: 4.4, op: 0.62 },
          { key: 'Town',    label: 'Town',    color: '#d9820b', size: 5.8, op: 0.80 },
          { key: 'City',    label: 'City',    color: '#144653', size: 7.4, op: 0.92 }
        ];
        let cityCnt = 0, townCnt = 0, villCnt = 0;
        groups.forEach(g => {
          const pts = filtered.filter(r => r.st === g.key);
          if (g.key === 'City') cityCnt = pts.length;
          else if (g.key === 'Town') townCnt = pts.length;
          else villCnt = pts.length;
          traces.push({
            type: 'scattergeo', mode: 'markers',
            name: `${g.label} (${pts.length.toLocaleString()})`,
            lon: pts.map(r => r.lon), lat: pts.map(r => r.lat),
            text: pts.map(r => buildTooltip(r, mKey, mode, null, ruIdx, showDetails)),
            hoverinfo: 'text',
            marker: { size: g.size, color: g.color, opacity: g.op, line: { width: 0.35, color: '#ffffff' } }
          });
        });
        statPri.textContent = `Viewing: ${m.name} (Browse Mode)`;
        statSec.textContent = `Cities: ${cityCnt.toLocaleString()} · Towns: ${townCnt.toLocaleString()} · Villages: ${villCnt.toLocaleString()}`;

      } else if (mode === 'russian') {
        const pos = filtered.filter(r => ((r[m.ru] >> ruIdx) & 1) === 1);
        const neg = filtered.filter(r => ((r[m.ru] >> ruIdx) & 1) === 0);
        traces.push({
          type: 'scattergeo', mode: 'markers',
          name: `Ukrainian-Faithful (${neg.length.toLocaleString()})`,
          lon: neg.map(r => r.lon), lat: neg.map(r => r.lat),
          text: neg.map(r => buildTooltip(r, mKey, mode, null, ruIdx, showDetails)),
          hoverinfo: 'text',
          marker: { size: 5.2, color: '#2563eb', opacity: 0.56, line: { width: 0.3, color: '#ffffff' } }
        });
        traces.push({
          type: 'scattergeo', mode: 'markers',
          name: `Russian-Style Spelling (${pos.length.toLocaleString()})`,
          lon: pos.map(r => r.lon), lat: pos.map(r => r.lat),
          text: pos.map(r => buildTooltip(r, mKey, mode, null, ruIdx, showDetails)),
          hoverinfo: 'text',
          marker: { size: 6.5, color: '#dc2626', opacity: 0.86, line: { width: 0.4, color: '#ffffff' } }
        });
        const rate = filtered.length ? (pos.length / filtered.length * 100).toFixed(1) : '0.0';
        statPri.textContent = `Russian-Style Rate (${m.short}): ${rate}% (${pos.length.toLocaleString()} / ${filtered.length.toLocaleString()})`;
        statSec.textContent = `Pattern: ${RUSSIAN_PATTERNS[ruIdx].label}`;

      } else if (mode === 'consistency') {
        const same = filtered.filter(r => r[m.exact] === 1);
        const diff = filtered.filter(r => r[m.exact] === 0);
        traces.push({
          type: 'scattergeo', mode: 'markers',
          name: `Varied Across 5 Runs (${diff.length.toLocaleString()})`,
          lon: diff.map(r => r.lon), lat: diff.map(r => r.lat),
          text: diff.map(r => buildTooltip(r, mKey, mode, null, ruIdx, showDetails)),
          hoverinfo: 'text',
          marker: { size: 5.8, color: '#dc2626', opacity: 0.78, line: { width: 0.3, color: '#ffffff' } }
        });
        traces.push({
          type: 'scattergeo', mode: 'markers',
          name: `Identical Across All 5 Runs (${same.length.toLocaleString()})`,
          lon: same.map(r => r.lon), lat: same.map(r => r.lat),
          text: same.map(r => buildTooltip(r, mKey, mode, null, ruIdx, showDetails)),
          hoverinfo: 'text',
          marker: { size: 5.0, color: '#0f766e', opacity: 0.62, line: { width: 0.25, color: '#ffffff' } }
        });
        const rate = filtered.length ? (same.length / filtered.length * 100).toFixed(1) : '0.0';
        statPri.textContent = `5/5 Identical Rate (${m.short}): ${rate}% (${same.length.toLocaleString()} / ${filtered.length.toLocaleString()})`;
        statSec.textContent = `Varied Outputs: ${diff.length.toLocaleString()} settlements`;

      } else if (cmpKey) {
        // Plan A comparison: ONLY selected-system wins are colored in single-hue teal intensity;
        // ties and opponent-better settlements are soft light gray underneath.
        const other = METHODS[cmpKey];
        const meta = METRIC_META[mode];
        const wins = [];
        const winMargins = [];
        const rest = [];
        let ties = 0, losses = 0;

        filtered.forEach(r => {
          const margin = r[other[mode]] - r[m[mode]]; // positive = selected system is strictly better (lower)
          if (margin > 1e-9) {
            wins.push(r);
            winMargins.push(margin);
          } else {
            rest.push(r);
            if (margin < -1e-9) losses++;
            else ties++;
          }
        });

        traces.push({
          type: 'scattergeo', mode: 'markers',
          name: `Tie / ${other.short} Better (${rest.length.toLocaleString()})`,
          lon: rest.map(r => r.lon), lat: rest.map(r => r.lat),
          text: rest.map(r => buildTooltip(r, mKey, mode, cmpKey, ruIdx, showDetails)),
          hoverinfo: 'text',
          marker: { size: 4.5, color: '#cbd5e1', opacity: 0.52, line: { width: 0.2, color: '#ffffff' } }
        });

        const cmax = winMargins.length ? Math.max(percentile(winMargins, 95), 1e-4) : 1;
        traces.push({
          type: 'scattergeo', mode: 'markers',
          name: `${m.short} Better (${wins.length.toLocaleString()})`,
          lon: wins.map(r => r.lon), lat: wins.map(r => r.lat),
          text: wins.map(r => buildTooltip(r, mKey, mode, cmpKey, ruIdx, showDetails)),
          hoverinfo: 'text',
          marker: {
            size: 5.8,
            color: winMargins,
            colorscale: [
              [0.0, '#bae6fd'],
              [0.35, '#38bdf8'],
              [0.7, '#0284c7'],
              [1.0, '#144653']
            ],
            cmin: 0,
            cmax: cmax,
            opacity: 0.88,
            line: { width: 0.3, color: '#ffffff' },
            colorbar: {
              title: { text: `${m.short} Advantage<br>(${meta.short})`, font: { size: 11 } },
              thickness: 14,
              len: 0.68,
              x: 1.01
            }
          }
        });

        const winRate = filtered.length ? (wins.length / filtered.length * 100).toFixed(1) : '0.0';
        const avgMargin = winMargins.length ? (winMargins.reduce((a, b) => a + b, 0) / winMargins.length) : 0;
        statPri.textContent = `${m.short} Better than ${other.short}: ${winRate}% (${wins.length.toLocaleString()} / ${filtered.length.toLocaleString()})`;
        statSec.textContent = `Avg. Advantage When Better: ${fmtScore(avgMargin, mode)} · Ties: ${ties.toLocaleString()} · ${other.short} Better: ${losses.toLocaleString()}`;

      } else {
        // Single-system continuous metric view
        const meta = METRIC_META[mode];
        const rawVals = filtered.map(r => r[m[mode]]);
        const plotVals = meta.log ? rawVals.map(v => Math.log10(Math.max(v, 1))) : rawVals;
        const meanV = rawVals.length ? (rawVals.reduce((a, b) => a + b, 0) / rawVals.length) : 0;
        const medV = median(rawVals);

        const colorbar = {
          title: { text: `${meta.short}<br>(Lower = Better)`, font: { size: 11 } },
          thickness: 14,
          len: 0.68,
          x: 1.01
        };
        if (meta.log) {
          colorbar.tickvals = [1.477, 2.0, 2.477, 3.0];
          colorbar.ticktext = ['30', '100', '300', '1,000+'];
        }

        traces.push({
          type: 'scattergeo', mode: 'markers',
          name: `${m.short} (${meta.short})`,
          lon: filtered.map(r => r.lon), lat: filtered.map(r => r.lat),
          text: filtered.map(r => buildTooltip(r, mKey, mode, null, ruIdx, showDetails)),
          hoverinfo: 'text',
          marker: {
            size: 5.4,
            color: plotVals,
            colorscale: meta.colorscale,
            cmin: meta.cmin,
            cmax: meta.cmax,
            opacity: 0.84,
            line: { width: 0.25, color: '#ffffff' },
            colorbar: colorbar
          }
        });

        statPri.textContent = `${m.short} — Mean ${meta.short}: ${fmtScore(meanV, mode)} · Median: ${fmtScore(medV, mode)}`;
        statSec.textContent = `Metric: ${meta.label}`;
      }

      // 4. Oblast labels drawn LAST on top with white halo (CSS paint-order)
      traces.push({
        type: 'scattergeo', mode: 'text',
        lon: ADM1_LABELS.map(l => l.lon),
        lat: ADM1_LABELS.map(l => l.lat),
        text: ADM1_LABELS.map(l => l.text),
        textfont: { size: 9.6, color: '#1e293b' },
        hoverinfo: 'skip',
        showlegend: false
      });

      const layout = {
        uirevision: 'ukraine-toponym-map-v2',
        dragmode: 'pan',
        geo: {
          scope: 'europe',
          resolution: 50,
          projection: { type: 'mercator' },
          lonaxis: { range: [21.6, 40.8] },
          lataxis: { range: [44.0, 52.8] },
          showland: true, landcolor: '#f8fafc',
          showocean: true, oceancolor: '#e6f1fa',
          showcountries: true, countrycolor: '#cbd5e1', countrywidth: 0.9,
          showcoastlines: true, coastlinecolor: '#94a3b8', coastlinewidth: 0.8,
          bgcolor: '#f8fafc'
        },
        legend: {
          x: 0.01, y: 0.99,
          bgcolor: 'rgba(255,255,255,0.94)',
          bordercolor: '#cbd5e1',
          borderwidth: 1,
          font: { size: 11.5 }
        },
        hoverlabel: {
          bgcolor: '#ffffff',
          bordercolor: '#94a3b8',
          font: { family: '-apple-system, BlinkMacSystemFont, "Segoe UI", "Hiragino Sans", sans-serif', size: 12, color: '#0f172a' },
          align: 'left'
        },
        margin: { l: 0, r: 10, t: 6, b: 0 }
      };

      const config = {
        responsive: true,
        displaylogo: false,
        modeBarButtonsToRemove: ['select2d', 'lasso2d'],
        toImageButtonOptions: { format: 'png', filename: 'ukraine_toponym_map', scale: 3 }
      };

      Plotly.react('map', traces, layout, config);
    }

    // Event bindings
    document.querySelectorAll('.region-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.region-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        activeRegion = btn.dataset.region;
        renderMap();
      });
    });

    let searchTimer = null;
    searchInput.addEventListener('input', () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(renderMap, 120);
    });
    searchClear.addEventListener('click', () => {
      searchInput.value = '';
      renderMap();
    });

    [methodSel, modeSel, russianSel, compareToggle, compareSel, phonoSel, detailsToggle].forEach(el => {
      el.addEventListener('change', renderMap);
    });

    resetBtn.addEventListener('click', () => {
      searchInput.value = '';
      activeRegion = 'ALL';
      document.querySelectorAll('.region-btn').forEach(b => b.classList.toggle('active', b.dataset.region === 'ALL'));
      methodSel.value = 'a';
      modeSel.value = 'nfed';
      russianSel.value = '0';
      compareToggle.checked = false;
      phonoSel.value = '-1';
      detailsToggle.checked = false;
      renderMap();
    });

    renderMap();
  </script>
</body>
</html>
"""


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(base_dir, ".."))
    parser = argparse.ArgumentParser(description="Build standalone GitHub Pages interactive Ukraine map.")
    parser.add_argument(
        "--csv",
        type=str,
        default=os.path.join(repo_root, "results", "ukrainian_toponyms_evaluation_results.csv"),
    )
    parser.add_argument(
        "--adm0",
        type=str,
        default=os.path.join(repo_root, "data", "ukraine_adm0_simplified.geojson"),
    )
    parser.add_argument(
        "--adm1",
        type=str,
        default=os.path.join(repo_root, "data", "ukraine_adm1_simplified.geojson"),
    )
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(repo_root, "docs", "index.html"),
    )
    args = parser.parse_args()

    records, adm0_lon, adm0_lat, adm1_borders, adm1_labels = build_records(args.csv, args.adm0, args.adm1)

    phono_json = [{"id": k, "label": lbl} for k, lbl in PHONO_CATEGORIES]
    russian_json = [{"id": k, "label": lbl} for k, lbl, _ in RUSSIAN_PATTERNS]

    html = HTML_TEMPLATE
    replacements = {
        "__RECORDS_JSON__": json.dumps(records, ensure_ascii=False, separators=(",", ":")),
        "__ADM0_LON_JSON__": json.dumps(adm0_lon, separators=(",", ":")),
        "__ADM0_LAT_JSON__": json.dumps(adm0_lat, separators=(",", ":")),
        "__ADM1_BORDERS_JSON__": json.dumps(adm1_borders, separators=(",", ":")),
        "__ADM1_LABELS_JSON__": json.dumps(adm1_labels, ensure_ascii=False, separators=(",", ":")),
        "__PHONO_JSON__": json.dumps(phono_json, ensure_ascii=False, separators=(",", ":")),
        "__RUSSIAN_JSON__": json.dumps(russian_json, ensure_ascii=False, separators=(",", ":")),
    }
    for token, val in replacements.items():
        html = html.replace(token, val)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)

    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    kyiv_cnt = sum(1 for r in records if r["ob"] == "Kyiv City")
    print(f"Built {args.out} ({size_mb:.2f} MB) | {len(records):,} settlements | Kyiv City count = {kyiv_cnt}")


if __name__ == "__main__":
    main()
