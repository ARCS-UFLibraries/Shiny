import json
from html import escape
from math import cos, radians
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from shiny import reactive, render, ui

from student_explorer import export_controls, image_export_script, indicator_options, spreadsheet_safe


COUNTRY_CODES = {
    "Albania": "ALB", "Austria": "AUT", "Belarus": "BLR", "Belgium": "BEL",
    "Bosnia and Herzegovina": "BIH", "Bulgaria": "BGR", "Croatia": "HRV",
    "Cyprus": "CYP", "Czechia": "CZE", "Denmark": "DNK", "Estonia": "EST",
    "Finland": "FIN", "France": "FRA", "Georgia": "GEO", "Germany": "DEU",
    "Greece": "GRC", "Hungary": "HUN", "Iceland": "ISL", "Ireland": "IRL",
    "Italy": "ITA", "Latvia": "LVA", "Lithuania": "LTU", "Luxembourg": "LUX",
    "Moldova": "MDA", "Montenegro": "MNE", "Netherlands": "NLD", "North Macedonia": "MKD",
    "Norway": "NOR", "Poland": "POL", "Portugal": "PRT", "Romania": "ROU",
    "Russia": "RUS", "Serbia": "SRB", "Slovakia": "SVK", "Slovenia": "SVN",
    "Spain": "ESP", "Sweden": "SWE", "Switzerland": "CHE", "Türkiye": "TUR",
    "Ukraine": "UKR", "United Kingdom": "GBR",
}

# Representative points placed inside the present-day country outlines.
COUNTRY_MARKERS = {
    "Albania": (41.15, 20.02), "Austria": (47.60, 13.80), "Belarus": (53.70, 28.50),
    "Belgium": (50.64, 4.67), "Bosnia and Herzegovina": (44.14, 17.77), "Bulgaria": (42.73, 25.48),
    "Croatia": (45.20, 16.42), "Cyprus": (35.09, 33.21), "Czechia": (49.80, 15.30),
    "Denmark": (56.19, 9.42), "Estonia": (58.67, 25.55), "Finland": (63.18, 26.17),
    "France": (46.61, 2.54), "Georgia": (42.15, 43.65), "Germany": (51.20, 10.60),
    "Greece": (39.06, 22.23), "Hungary": (47.00, 19.60), "Iceland": (64.93, -18.58),
    "Ireland": (53.41, -8.16), "Italy": (42.65, 12.70), "Latvia": (56.88, 24.63),
    "Lithuania": (55.19, 23.91), "Luxembourg": (49.76, 6.12), "Moldova": (47.19, 28.48),
    "Montenegro": (42.75, 19.28), "Netherlands": (52.13, 5.36), "North Macedonia": (41.60, 21.72),
    "Norway": (60.80, 8.50), "Poland": (52.06, 19.48), "Portugal": (39.40, -8.20),
    "Romania": (45.94, 24.93), "Russia": (57.50, 38.50), "Serbia": (44.00, 20.90),
    "Slovakia": (48.73, 19.35), "Slovenia": (46.15, 14.99), "Spain": (40.20, -3.50),
    "Sweden": (62.50, 16.20), "Switzerland": (46.80, 8.22), "Türkiye": (39.08, 34.50),
    "Ukraine": (48.65, 31.17), "United Kingdom": (54.12, -2.39),
    "Andorra": (42.51, 1.52), "Kosovo": (42.66, 21.16),
    "Liechtenstein": (47.14, 9.52), "Malta": (35.90, 14.51),
    "Monaco": (43.74, 7.42), "San Marino": (43.94, 12.46),
    "Vatican City": (41.90, 12.45),
}
LABEL_PRIORITY = (
    "Spain", "Sweden", "Norway", "Finland", "Iceland", "United Kingdom", "Ireland",
    "France", "Germany", "Poland", "Italy", "Ukraine", "Russia", "Türkiye",
    "Romania", "Greece", "Belarus", "Bulgaria", "Hungary", "Austria", "Czechia",
    "Portugal", "Netherlands", "Belgium", "Switzerland", "Denmark", "Serbia",
    "Croatia", "Slovakia", "Estonia", "Latvia", "Lithuania", "Cyprus", "Georgia",
    "Moldova", "Albania", "Montenegro", "Bosnia and Herzegovina", "North Macedonia", "Slovenia",
)
WORLD_LABEL_PRIORITY = (
    "United States of America", "Canada", "Mexico", "Brazil", "Argentina", "Colombia", "Peru", "Chile",
    "United Kingdom", "France", "Germany", "Spain", "Italy", "Poland", "Sweden", "Ukraine", "Russia", "Türkiye",
    "Egypt", "Algeria", "Morocco", "Nigeria", "Ethiopia", "Kenya", "Democratic Republic of the Congo", "South Africa",
    "Saudi Arabia", "Iran", "Iraq", "Pakistan", "India", "China", "Mongolia", "Kazakhstan",
    "Indonesia", "Japan", "South Korea", "Thailand", "Vietnam", "Australia", "New Zealand",
)
WORLD_ISO_NAMES = {
    "ABW": "Aruba", "AFG": "Afghanistan", "AGO": "Angola", "AIA": "Anguilla", "ALA": "Åland Islands",
    "ALB": "Albania", "AND": "Andorra", "ARE": "United Arab Emirates", "ARG": "Argentina", "ARM": "Armenia",
    "ASM": "American Samoa", "ATA": "Antarctica", "ATF": "French Southern Territories", "ATG": "Antigua and Barbuda",
    "AUS": "Australia", "AUT": "Austria", "AZE": "Azerbaijan", "BDI": "Burundi", "BEL": "Belgium",
    "BEN": "Benin", "BFA": "Burkina Faso", "BGD": "Bangladesh", "BGR": "Bulgaria", "BHR": "Bahrain",
    "BHS": "Bahamas", "BIH": "Bosnia and Herzegovina", "BLM": "Saint Barthélemy", "BLR": "Belarus", "BLZ": "Belize",
    "BMU": "Bermuda", "BOL": "Bolivia", "BRA": "Brazil", "BRB": "Barbados", "BRN": "Brunei",
    "BTN": "Bhutan", "BWA": "Botswana", "CAF": "Central African Republic", "CAN": "Canada", "CHE": "Switzerland",
    "CHL": "Chile", "CHN": "China", "CIV": "Ivory Coast", "CMR": "Cameroon",
    "COD": "Democratic Republic of the Congo", "COG": "Republic of the Congo", "COK": "Cook Islands",
    "COL": "Colombia", "COM": "Comoros", "CPV": "Cape Verde", "CRI": "Costa Rica", "CUB": "Cuba",
    "CUW": "Curaçao", "CYM": "Cayman Islands", "CYP": "Cyprus", "CZE": "Czechia", "DEU": "Germany",
    "DJI": "Djibouti", "DMA": "Dominica", "DNK": "Denmark", "DOM": "Dominican Republic", "DZA": "Algeria",
    "ECU": "Ecuador", "EGY": "Egypt", "ERI": "Eritrea", "ESH": "Western Sahara", "ESP": "Spain",
    "EST": "Estonia", "ETH": "Ethiopia", "FIN": "Finland", "FJI": "Fiji", "FLK": "Falkland Islands",
    "FRA": "France", "FRO": "Faroe Islands", "FSM": "Micronesia", "GAB": "Gabon", "GBR": "United Kingdom",
    "GEO": "Georgia", "GGY": "Guernsey", "GHA": "Ghana", "GIN": "Guinea", "GMB": "The Gambia",
    "GNB": "Guinea-Bissau", "GNQ": "Equatorial Guinea", "GRC": "Greece", "GRD": "Grenada", "GRL": "Greenland",
    "GTM": "Guatemala", "GUM": "Guam", "GUY": "Guyana", "HKG": "Hong Kong",
    "HMD": "Heard Island and McDonald Islands", "HND": "Honduras", "HRV": "Croatia", "HTI": "Haiti", "HUN": "Hungary",
    "IDN": "Indonesia", "IMN": "Isle of Man", "IND": "India", "IOT": "British Indian Ocean Territory",
    "IRL": "Ireland", "IRN": "Iran", "IRQ": "Iraq", "ISL": "Iceland", "ISR": "Israel", "ITA": "Italy",
    "JAM": "Jamaica", "JEY": "Jersey", "JOR": "Jordan", "JPN": "Japan", "KAZ": "Kazakhstan", "KEN": "Kenya",
    "KGZ": "Kyrgyzstan", "KHM": "Cambodia", "KIR": "Kiribati", "KNA": "Saint Kitts and Nevis",
    "KOR": "South Korea", "KWT": "Kuwait", "LAO": "Laos", "LBN": "Lebanon", "LBR": "Liberia", "LBY": "Libya",
    "LCA": "Saint Lucia", "LIE": "Liechtenstein", "LKA": "Sri Lanka", "LSO": "Lesotho", "LTU": "Lithuania",
    "LUX": "Luxembourg", "LVA": "Latvia", "MAC": "Macau", "MAF": "Saint Martin", "MAR": "Morocco",
    "MCO": "Monaco", "MDA": "Moldova", "MDG": "Madagascar", "MDV": "Maldives", "MEX": "Mexico",
    "MHL": "Marshall Islands", "MKD": "North Macedonia", "MLI": "Mali", "MLT": "Malta", "MMR": "Burma/Myanmar",
    "MNE": "Montenegro", "MNG": "Mongolia", "MNP": "Northern Mariana Islands", "MOZ": "Mozambique",
    "MRT": "Mauritania", "MSR": "Montserrat", "MUS": "Mauritius", "MWI": "Malawi", "MYS": "Malaysia",
    "NAM": "Namibia", "NCL": "New Caledonia", "NER": "Niger", "NFK": "Norfolk Island", "NGA": "Nigeria",
    "NIC": "Nicaragua", "NIU": "Niue", "NLD": "Netherlands", "NOR": "Norway", "NPL": "Nepal", "NRU": "Nauru",
    "NZL": "New Zealand", "OMN": "Oman", "PAK": "Pakistan", "PAN": "Panama", "PCN": "Pitcairn Islands",
    "PER": "Peru", "PHL": "Philippines", "PLW": "Palau", "PNG": "Papua New Guinea", "POL": "Poland",
    "PRI": "Puerto Rico", "PRK": "North Korea", "PRT": "Portugal", "PRY": "Paraguay",
    "PSE": "Palestine/West Bank", "PYF": "French Polynesia", "QAT": "Qatar", "ROU": "Romania",
    "RUS": "Russia", "RWA": "Rwanda", "SAU": "Saudi Arabia", "SDN": "Sudan", "SEN": "Senegal",
    "SGP": "Singapore", "SGS": "South Georgia", "SHN": "Saint Helena", "SLB": "Solomon Islands",
    "SLE": "Sierra Leone", "SLV": "El Salvador", "SMR": "San Marino", "SOM": "Somalia",
    "SPM": "Saint Pierre and Miquelon", "SRB": "Serbia", "SSD": "South Sudan", "STP": "Sao Tome and Principe",
    "SUR": "Suriname", "SVK": "Slovakia", "SVN": "Slovenia", "SWE": "Sweden", "SWZ": "Eswatini",
    "SXM": "Sint Maarten", "SYC": "Seychelles", "SYR": "Syria", "TCA": "Turks and Caicos Islands",
    "TCD": "Chad", "TGO": "Togo", "THA": "Thailand", "TJK": "Tajikistan", "TKM": "Turkmenistan",
    "TLS": "Timor-Leste", "TON": "Tonga", "TTO": "Trinidad and Tobago", "TUN": "Tunisia", "TUR": "Türkiye",
    "TWN": "Taiwan", "TZA": "Tanzania", "UGA": "Uganda", "UKR": "Ukraine", "URY": "Uruguay",
    "USA": "United States of America", "UZB": "Uzbekistan", "VAT": "Vatican City",
    "VCT": "Saint Vincent and the Grenadines", "VEN": "Venezuela", "VGB": "British Virgin Islands",
    "VIR": "U.S. Virgin Islands", "VNM": "Vietnam", "VUT": "Vanuatu", "WLF": "Wallis and Futuna",
    "WSM": "Samoa", "YEM": "Yemen", "ZAF": "South Africa", "ZMB": "Zambia", "ZWE": "Zimbabwe",
}
WORLD_CODES = {name: iso for iso, name in WORLD_ISO_NAMES.items()}
COUNTRY_ALIASES = {
    **{name.casefold(): name for name in (*WORLD_CODES, *COUNTRY_MARKERS)},
    **{iso.casefold(): name for name, iso in WORLD_CODES.items()},
    "xkx": "Kosovo",
    "turkey": "Türkiye",
    "czech republic": "Czechia",
    "uk": "United Kingdom",
    "united states": "United States of America",
    "us": "United States of America",
    "myanmar": "Burma/Myanmar",
    "burma": "Burma/Myanmar",
    "côte d'ivoire": "Ivory Coast",
    "cote d'ivoire": "Ivory Coast",
    "gambia": "The Gambia",
    "palestine": "Palestine/West Bank",
    "congo": "Republic of the Congo",
    "dr congo": "Democratic Republic of the Congo",
    "cabo verde": "Cape Verde",
    "russian federation": "Russia",
    "swaziland": "Eswatini",
    "viet nam": "Vietnam",
}


def _load_world_centroids():
    centroids = {}
    asset = Path(__file__).resolve().parent / "www" / "map-assets" / "world_50m.json"
    if asset.exists():
        topo = json.loads(asset.read_text(encoding="utf-8"))
        for geom in topo.get("objects", {}).get("countries", {}).get("geometries", []):
            iso = geom.get("id")
            ct = geom.get("properties", {}).get("ct")
            if iso in WORLD_ISO_NAMES and ct and len(ct) == 2:
                centroids[WORLD_ISO_NAMES[iso]] = (float(ct[1]), float(ct[0]))
    centroids.update(COUNTRY_MARKERS)
    centroids["India"] = (22.5, 79.0)
    return centroids


WORLD_CENTROIDS = _load_world_centroids()
EUROPE_MICROSTATES = {"Andorra", "Kosovo", "Liechtenstein", "Malta", "Monaco", "San Marino", "Vatican City"}
NO_DATA = "#b7b7a4"
MAP_MARKER = "#355070"
MAP_BACKGROUND = "#fffaf6"
CATEGORY_COLORS = (
    "#355070", "#a44200", "#6b705c", "#6d597a", "#b56576",
)
CATEGORY_SYMBOLS = (
    "circle", "square", "diamond", "triangle-up", "triangle-down",
    "triangle-left", "triangle-right", "pentagon", "hexagon", "octagon",
    "star", "cross", "x", "hourglass", "bowtie",
    "star-diamond", "star-triangle-up", "star-triangle-down", "star-square", "hexagram",
)


def map_ui(catalog):
    return ui.tags.main(
        ui.div(
            ui.h1("Map Explorer"),
            ui.p("Compare countries for one indicator in the same year."),
            class_="lab-intro",
        ),
        ui.div(
            ui.tags.aside(
                ui.div(
                    ui.input_select("map_dataset", "Dataset", {key: d.name for key, d in catalog.items()}, width="100%"),
                    ui.output_ui("map_filters"),
                    class_="lab-map-filters",
                ),
                ui.output_ui("map_values"),
                ui.div(
                    export_controls("Download map (PNG)", "download_map_values"),
                    id="map-downloads", class_="lab-map-downloads",
                ),
                class_="lab-chart-card lab-map-sidebar",
                aria_label="Map filters and country values",
            ),
            ui.tags.section(
                ui.output_ui("country_map"),
                class_="lab-chart-card lab-map-card",
                aria_label="Europe map",
            ),
            class_="lab-map-workspace",
        ),
        class_="lab-map-page",
    )


def map_figure(values, field, scale, scope_mode="europe"):
    figure = go.Figure()
    normalized_values = {}
    for country, val in values.items():
        canonical = COUNTRY_ALIASES.get(str(country).casefold(), country)
        if canonical not in normalized_values or pd.isna(normalized_values[canonical]):
            normalized_values[canonical] = val

    def tooltip(country):
        value = normalized_values.get(country)
        title = f"<b>{escape(country)}</b><br>"
        if pd.isna(value):
            return title + "No data"
        text = title + escape(field.display_value(value))
        if field.direction and not field.categories:
            text += f"<br>{escape(field.direction)}"
        return text

    point_targets = {
        c: COUNTRY_MARKERS[c]
        for c in (EUROPE_MICROSTATES if scope_mode == "europe" else {"Kosovo"})
        if c in COUNTRY_MARKERS
    }

    def add_layer(countries, colors, continuous=False, label=None, symbol="circle"):
        targets = ((WORLD_CODES, "area"), (point_targets if (continuous or field.categories) else {}, "point"))
        if field.categories and colors != NO_DATA:
            targets = ((WORLD_CODES, "area"), ({c: WORLD_CENTROIDS[c] for c in countries if c in WORLD_CENTROIDS and (scope_mode == "europe" and c in COUNTRY_MARKERS or c == "Kosovo")}, "point"))
        for locations, draw in targets:
            if draw == "point" and colors == NO_DATA and scope_mode == "world":
                locations = {c: pt for c, pt in point_targets.items() if c == "Kosovo"}
            selected = [country for country in countries if country in locations]
            if not selected:
                continue
            common = dict(
                customdata=selected, text=[tooltip(country) for country in selected],
                hovertemplate="%{text}<extra></extra>",
            )
            if draw == "area":
                figure.add_choropleth(
                    **common, locations=[locations[c] for c in selected], locationmode="ISO-3",
                    z=[float(normalized_values[c]) for c in selected] if continuous else [0] * len(selected),
                    coloraxis="coloraxis" if continuous else None,
                    colorscale=None if continuous else [[0, colors], [1, colors]],
                    showscale=False, showlegend=False,
                    marker_line_color="#ffffff", marker_line_width=0.65,
                )
            else:
                figure.add_scattergeo(
                    **common, mode="markers", name=escape(label) if label else None, showlegend=label is not None,
                    lat=[locations[c][0] for c in selected], lon=[locations[c][1] for c in selected],
                    marker=dict(
                        color=NO_DATA if colors == NO_DATA else (MAP_MARKER if continuous else colors),
                        size=9 if colors == NO_DATA else (12 if not continuous else 14),
                        symbol=symbol, line=dict(color="#ffffff", width=1.5),
                    ),
                )

    all_countries = list(dict.fromkeys([*WORLD_CODES, *EUROPE_MICROSTATES]))
    observed = [country for country in all_countries if pd.notna(normalized_values.get(country))]
    add_layer([country for country in all_countries if country not in observed], NO_DATA)
    if field.categories:
        for i, (code, label) in enumerate(field.categories.items()):
            add_layer(
                [c for c in observed if normalized_values[c] == int(code)],
                CATEGORY_COLORS[i % len(CATEGORY_COLORS)], label=label,
                symbol=CATEGORY_SYMBOLS[i % len(CATEGORY_SYMBOLS)],
            )
    else:
        add_layer(observed, None, continuous=True)
        if observed:
            low, high = scale
            if low == high:
                padding = max(abs(low) * 0.05, 0.001)
                low, high = low - padding, high + padding
            figure.update_layout(coloraxis={
                "colorscale": [[0, "#ffe8d6"], [0.45, "#e56b6f"], [0.72, "#b56576"], [1, "#6d597a"]],
                "cmin": low, "cmax": high,
                "colorbar": {"thickness": 12, "orientation": "h", "len": 0.55, "y": 0, "yanchor": "top"},
            })
    if observed:
        if scope_mode == "world":
            priority = WORLD_LABEL_PRIORITY
            pool = [c for c in observed if c in WORLD_CODES and c in WORLD_CENTROIDS]
            rx, ry = 11.0, 5.2
        else:
            priority = LABEL_PRIORITY
            pool = [c for c in observed if c in COUNTRY_CODES and c in WORLD_CENTROIDS]
            rx, ry = 2.4, 1.35
        ordered = [*[c for c in priority if c in pool], *[c for c in pool if c not in priority]]
        placed = []
        dark_lats, dark_lons, dark_texts = [], [], []
        light_lats, light_lons, light_texts = [], [], []
        low_v, high_v = scale if not field.categories else (0, 1)
        span_v = (high_v - low_v) or 1.0
        for country in ordered:
            lat, lon = WORLD_CENTROIDS[country]
            if not all(
                (((lon - olon) * cos(radians((lat + olat) / 2))) / rx) ** 2 + ((lat - olat) / ry) ** 2 >= 1.0
                for olat, olon in placed
            ):
                continue
            placed.append((lat, lon))
            val = normalized_values[country]
            label_text = escape(country) if field.categories else f"{escape(country)}<br>{escape(field.display_value(val))}"
            use_light = (not field.categories) and ((float(val) - low_v) / span_v >= 0.55)
            if use_light:
                light_lats.append(lat)
                light_lons.append(lon)
                light_texts.append(label_text)
            else:
                dark_lats.append(lat)
                dark_lons.append(lon)
                dark_texts.append(label_text)
        pos = "top center" if field.categories else "middle center"
        for lats, lons, texts, font_color in (
            (dark_lats, dark_lons, dark_texts, "#1f2430"),
            (light_lats, light_lons, light_texts, "#ffffff"),
        ):
            if texts:
                figure.add_scattergeo(
                    lat=lats, lon=lons, text=texts, textposition=pos,
                    mode="text", showlegend=False, hoverinfo="skip",
                    textfont={"size": 9, "color": font_color, "family": "Manrope, system-ui, sans-serif"},
                )
    if scope_mode == "world":
        figure.update_geos(
            scope="world", resolution=50, projection_type="natural earth",
            center={"lat": 18, "lon": 12},
            lataxis_range=[-58, 84], lonaxis_range=[-170, 180],
            bgcolor=MAP_BACKGROUND, showland=True, landcolor=NO_DATA,
            showcountries=True, countrycolor="#ffffff",
        )
    else:
        figure.update_geos(
            scope="world", resolution=50, projection_type="conic equal area",
            projection_rotation={"lon": 14}, projection_parallels=[43, 62],
            center={"lat": 52, "lon": 14},
            lataxis_range=[34, 71.5], lonaxis_range=[-25, 47],
            bgcolor=MAP_BACKGROUND, showland=True, landcolor=NO_DATA,
            showcountries=True, countrycolor="#ffffff",
        )
    figure.update_layout(
        autosize=True, margin={"l": 0, "r": 0, "t": 0, "b": 28},
        dragmode="pan",
        paper_bgcolor=MAP_BACKGROUND, font={"family": "Manrope, system-ui, sans-serif", "color": "#292a2d"},
        legend={"orientation": "h", "y": 0, "yanchor": "top", "itemclick": False, "itemdoubleclick": False},
    )
    return figure


def map_server(input, catalog, map_selection, map_preset):
    def control_id(name):
        return f"map_{name}_{input.map_dataset()}"

    @reactive.calc
    def dataset():
        entries = catalog()
        return entries.get(input.map_dataset(), next(iter(entries.values())))

    @reactive.calc
    def filter_values():
        data = dataset()
        indicator = control_id("indicator")
        year = control_id("year")
        return (
            input[indicator]() if indicator in input and input[indicator]() in data.indicators else next(iter(data.indicators)),
            int(input[year]()) if year in input and input[year]() and int(input[year]()) in data.years else data.years[-1],
        )

    @reactive.calc
    def indicator_and_year():
        preset = map_preset()
        if preset and preset[0] == input.map_dataset():
            return preset[1:]
        return filter_values()

    @reactive.effect
    def finish_map_preset():
        preset = map_preset()
        if preset and preset[0] == input.map_dataset() and all(
            control_id(name) in input
            for name in ("indicator", "year")
        ) and filter_values() == preset[1:]:
            map_preset.set(None)

    @reactive.calc
    def map_values_for_year():
        data = dataset()
        code, year = indicator_and_year()
        frame = data.values
        if data.aggregate_countries:
            frame = frame.loc[~frame["country"].isin(data.aggregate_countries)]
        return frame.loc[frame["year"].eq(year)].set_index("country")[code].to_dict()

    @reactive.calc
    def default_scope():
        data = dataset()
        non_agg = [c for c in data.countries if c not in data.aggregate_countries]
        return "world" if any(c not in COUNTRY_MARKERS for c in non_agg) else "europe"

    @reactive.calc
    def scope_mode():
        scope_id = control_id("scope")
        if scope_id in input and input[scope_id]() in {"europe", "world"}:
            return input[scope_id]()
        return default_scope()

    @render.ui
    def map_filters():
        data = dataset()
        map_preset()
        with reactive.isolate():
            code, year = indicator_and_year()
            current_scope = scope_mode()
        years = data.years
        select_id = control_id("year")
        range_id = control_id("year_slider")
        return ui.TagList(
            ui.input_select(
                control_id("scope"), "Map view",
                {"europe": "Europe", "world": "World"},
                selected=current_scope, width="100%",
            ),
            ui.input_selectize(control_id("indicator"), "Indicator", indicator_options(data), selected=code, width="100%"),
            ui.div(
                ui.tags.label("Browse available years", for_=range_id, class_="visually-hidden"),
                ui.tags.input(
                    id=range_id, type="range", min=0, max=len(years) - 1, value=years.index(year),
                    disabled=len(years) == 1, aria_valuetext=str(year), class_="lab-map-year-slider",
                ),
                ui.input_select(select_id, "Year", [str(y) for y in reversed(years)], selected=str(year), width="100%"),
                ui.tags.script(ui.HTML(f"""
                    (() => {{
                        const slider = document.getElementById({json.dumps(range_id)});
                        const select = document.getElementById({json.dumps(select_id)});
                        const years = {json.dumps([str(y) for y in years])};
                        function syncSlider() {{
                            slider.value = years.indexOf(select.value);
                            slider.setAttribute("aria-valuetext", select.value);
                        }}
                        select.addEventListener("change", syncSlider);
                        slider.addEventListener("input", () => {{
                            select.value = years[Number(slider.value)];
                            select.dispatchEvent(new Event("change", {{bubbles: true}}));
                        }});
                    }})();
                """)),
                class_="lab-map-year-picker",
            ),
        )

    @render.ui
    def country_map():
        data = dataset()
        code, year = indicator_and_year()
        field = data.indicators[code]
        values = map_values_for_year()
        view_scope = scope_mode()
        active_countries = set(WORLD_CODES) | set(COUNTRY_MARKERS) if view_scope == "world" else {*COUNTRY_CODES, *COUNTRY_MARKERS}
        series_mask = data.values["country"].isin(active_countries)
        if data.aggregate_countries:
            series_mask &= ~data.values["country"].isin(data.aggregate_countries)
        series = data.values.loc[series_mask, code]
        scale = field.scale or (series.min(), series.max())
        figure = map_figure(values, field, scale, scope_mode=view_scope)
        source = f"{data.source} ({data.status})"
        if data.source_url:
            source += f". {data.source_url}"
        region_label = "World" if view_scope == "world" else "Europe"
        title = f"{field.name} in {region_label} ({year})"
        context = json.dumps({"dataset": input.map_dataset(), "indicator": code, "year": year}).replace("<", "\\u003c")
        payload = figure.to_json().replace("<", "\\u003c")
        image_script = image_export_script(
            title, f"Source: {source}", "data-visualisation-lab-map", minimum_height=860, plot_id="europe-country-plot",
            controls_id="map-downloads",
        )
        script = f"""
            (() => {{
                const node = document.getElementById("europe-country-plot");
                const figure = {payload};
                const selection = {context};
                const tools = document.getElementById("map-downloads");
                const status = tools.querySelector(".lab-export-status");
                const button = tools.querySelector(".lab-download-image");
                button.disabled = true;
                button.onclick = null;
                status.textContent = "";
                Plotly.newPlot(node, figure.data, figure.layout, {{
                    responsive: true, scrollZoom: true, displayModeBar: true, displaylogo: false,
                    topojsonURL: "map-assets/",
                    modeBarButtons: [["zoomInGeo", "zoomOutGeo", "resetGeo"]]
                }}).then(() => {{
                    if (!node.isConnected) return;
                    {image_script}
                    for (const control of plot.querySelectorAll(".modebar-btn[data-title]")) {{
                        control.setAttribute("aria-label", control.dataset.title);
                        if (control.tagName !== "BUTTON") {{
                            control.tabIndex = 0;
                            control.setAttribute("role", "button");
                            control.addEventListener("keydown", event => {{
                                if (event.key === "Enter" || event.key === " ") {{
                                    event.preventDefault();
                                    control.click();
                                }}
                            }});
                        }}
                    }}
                    plot.on("plotly_click", event => {{
                        const country = event.points[0]?.customdata;
                        if (country) Shiny.setInputValue("map_country", {{ ...selection, country }}, {{priority: "event"}});
                    }});
                }}).catch(() => {{
                    if (node.isConnected) {{
                        status.textContent = "Map outlines could not load. You can still view or download the country values.";
                    }}
                }});
            }})();
        """
        return ui.div(
            ui.div(ui.h2(field.name), ui.p(f"{year} · {data.status}", class_="lab-caption")),
            ui.div(
                id="europe-country-plot",
                role="group", aria_label=f"{title}. Country values are available in the map controls.",
            ),
            ui.tags.script(ui.HTML(script)),
            ui.p(
                "Marker shapes identify categories. Countries shown in grey have no data."
                if field.categories else
                "Darker shading indicates a higher value. Countries shown in grey have no data.",
                class_="lab-caption",
            ),
            ui.p(field.reading_scale(), class_="lab-caption") if field.direction and not field.categories else None,
            ui.p("Scroll or use the map controls to zoom. Drag to pan. Select a country on the map or in the table to open its chart.", class_="lab-caption"),
            ui.p("The map uses present-day boundaries. Historical units appear in the table when data is available.",
                 class_="lab-caption"),
            class_="lab-chart-export",
        )

    def table_countries():
        data = dataset()
        values = map_values_for_year()
        non_agg = [c for c in data.countries if c not in data.aggregate_countries]
        if any(c not in COUNTRY_MARKERS for c in non_agg):
            return sorted(set(non_agg) | set(values))
        return sorted(set(COUNTRY_MARKERS) | set(values))

    @render.download_button(filename="lab-map-values.csv", media_type="text/csv", encoding="utf-8-sig")
    def download_map_values():
        data = dataset()
        code, year = indicator_and_year()
        field = data.indicators[code]
        values = map_values_for_year()
        frame = pd.DataFrame({"country": table_countries()})
        frame["year"] = year
        frame["value"] = frame["country"].map(values)
        if field.categories:
            frame["category"] = frame["value"].map(field.display_value)
        frame["indicator"] = field.variable_code or code
        frame["indicator_name"] = field.name
        frame["dataset"] = data.name
        frame["dataset_status"] = data.status
        frame["source"] = data.source
        frame["source_url"] = data.source_url
        if input.map_dataset().startswith("upload_"):
            frame = frame.map(spreadsheet_safe)
        yield frame.to_csv(index=False)

    @render.ui
    def map_values():
        data = dataset()
        code, year = indicator_and_year()
        field = data.indicators[code]
        values = map_values_for_year()
        countries = table_countries()
        entries = []
        for country in countries:
            value = values.get(country)
            detail = field.display_value(value) if pd.notna(value) else "No data"
            payload = json.dumps({"dataset": input.map_dataset(), "indicator": code, "year": year, "country": country})
            label = ui.tags.button(
                country, type="button", class_="lab-map-country",
                onclick=f"Shiny.setInputValue('map_country', {payload}, {{priority: 'event'}})",
            ) if pd.notna(value) else country
            entries.append(ui.tags.tr(ui.tags.th(label, scope="row"), ui.tags.td(detail)))
        return ui.div(
            ui.h2(f"Country values · {year}", id="map-values-title"),
            ui.div(
                ui.tags.table(
                    ui.tags.thead(ui.tags.tr(
                        ui.tags.th("Country", scope="col"),
                        ui.tags.th("Value", scope="col", aria_label=f"Value for {field.name}"),
                    )),
                    ui.tags.tbody(*entries),
                ),
                class_="lab-values", tabindex="0", role="region", aria_labelledby="map-values-title",
            ),
            class_="lab-map-values",
        )

    @reactive.effect
    @reactive.event(input.map_country)
    def open_country_chart():
        selected = input.map_country()
        code, year = indicator_and_year()
        key = input.map_dataset()
        if (key, code, year) != (selected.get("dataset"), selected.get("indicator"), selected.get("year")):
            return
        country = selected.get("country")
        data = dataset()
        if country not in data.countries or country in data.aggregate_countries or pd.isna(map_values_for_year().get(country)):
            return
        destination = {"country": country, "indicator": code, "compare_country": ()}
        map_selection.set((key, destination))
        ui.update_select("dataset", selected=key)
        ui.update_select("view", selected="trend")
        ui.update_navset("lab_page", selected="explorer")
