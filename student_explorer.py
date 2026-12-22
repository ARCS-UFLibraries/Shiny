import json
from dataclasses import dataclass
from html import escape
from math import gcd

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shiny import reactive, render, ui

from learning_activity import activity_ui


@dataclass(frozen=True)
class Indicator:
    name: str
    description: str
    scale: list[float] | None = None
    group: str = ""
    direction: str = ""
    categories: dict[str, str] | None = None
    variable_code: str = ""
    unit: str = ""

    def display_value(self, value):
        if pd.isna(value):
            return "Missing"
        if self.categories:
            return self.categories[str(int(value))]
        if self.unit == "%":
            return f"{value:.1f}%"
        return f"{value:.3f}".rstrip("0").rstrip(".")

    def reading_scale(self):
        if self.categories:
            codes = "; ".join(f"{code} = {label}" for code, label in self.categories.items())
            return f"{self.direction} {codes}"
        return self.direction


@dataclass(frozen=True)
class Dataset:
    name: str
    source: str
    source_url: str
    status: str
    note: str
    default_country: str
    indicators: dict[str, Indicator]
    values: pd.DataFrame
    countries: list[str]
    years: list[int]
    codebook_url: str | None = None
    reference_dictionary: pd.DataFrame | None = None
    dictionary_note: str = ""
    aggregate_countries: tuple[str, ...] = ()
    fixed_year_range: bool = False
    filter_countries_by_indicator: bool = False
    gap_note: str = ""
    eu_note: str = ""


MAX_COMPARE_COUNTRIES = 4
COLORS = ("#355070", "#a44200", "#2d6a4f", "#6d597a", "#b56576")
SERIES_SYMBOLS = ("circle", "diamond", "square", "triangle-up", "cross")
SERIES_DASHES = ("solid", "dash", "dot", "dashdot", "longdash")
SERIES_PATTERNS = ("", "/", "\\", "x", ".")
VIEWS = {
    "trend": "Line · over time", "compare": "Bar chart", "scatter": "Scatter plot",
    "histogram": "Histogram", "box": "Box plot", "heatmap": "Heatmap",
}
ALL_COUNTRY_VIEWS = {"scatter", "histogram", "box", "heatmap"}
DICTIONARY_COLUMNS = ("Level", "Variable code", "Indicator", "What it measures", "Scale and direction")


def dictionary_rows(dataset):
    return [
        (field.group, field.variable_code or code, field.name, field.description, field.reading_scale())
        for code, field in dataset.indicators.items()
    ]


def dictionary_table(dataset):
    if dataset.reference_dictionary is not None:
        return dataset.reference_dictionary
    return pd.DataFrame(dictionary_rows(dataset), columns=DICTIONARY_COLUMNS)


def spreadsheet_safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return f"'{value}"
    return value


def image_export_script(title, footer, filename, minimum_height=560, plot_id="{plot_id}", controls_id=None):
    title_js, footer_js = (
        json.dumps(escape(value)).replace("<", "\\u003c")
        for value in (title, footer)
    )
    controls = (
        f"document.getElementById({json.dumps(controls_id)})"
        if controls_id else 'plot.closest(".lab-chart-export")'
    )
    return f"""
        const plot = document.getElementById('{plot_id}');
        const tools = {controls};
        const button = tools.querySelector(".lab-download-image");
        const status = tools.querySelector(".lab-export-status");
        button.disabled = false;
        button.onclick = async () => {{
            button.disabled = true;
            status.textContent = "";
            const margin = plot.layout.margin || {{}};
            const layout = {{
                ...plot.layout,
                title: {{text: {title_js}, x: 0.04}},
                margin: {{...margin, t: Math.max(margin.t || 0, 66), b: (margin.b || 48) + 42}},
                annotations: [
                    ...(plot.layout.annotations || []),
                    {{text: {footer_js}, x: 0, y: 0, xref: "paper", yref: "paper",
                      yshift: -(margin.b || 48) - 16, xanchor: "left", showarrow: false,
                      font: {{size: 11}}}}
                ]
            }};
            try {{
                await Plotly.downloadImage({{data: plot.data, layout, config: plot._context}}, {{
                    format: "png", width: 1200, height: Math.max((layout.height || plot.clientHeight) + 120, {minimum_height}),
                    filename: "{filename}"
                }});
            }} catch {{
                status.textContent = "The image could not be saved. You can still download the values as a CSV.";
            }} finally {{
                button.disabled = false;
            }}
        }};
    """


def export_controls(image_label, values_id):
    return ui.TagList(
        ui.div(
            ui.tags.button(image_label, type="button", disabled=True, class_="btn btn-default lab-download-image"),
            ui.download_button(values_id, "Download values (CSV)"),
            class_="lab-activity-actions",
        ),
        ui.p(role="status", class_="lab-caption lab-export-status"),
    )


def load_catalog(data_dir):
    catalog = {}
    config = json.loads((data_dir / "explorer_catalog.json").read_text(encoding="utf-8-sig"))
    for key, entry in config.items():
        indicators = {
            column: Indicator(**info) for column, info in entry["indicators"].items()
        }
        country, year = entry["country_column"], entry["year_column"]
        frame = pd.read_csv(data_dir / entry["file"])[[country, year, *indicators]].copy()
        frame = frame.rename(columns={country: "country", year: "year"})
        frame["year"] = pd.to_numeric(frame["year"])
        if frame.empty or frame[["country", "year"]].isna().any().any():
            raise ValueError(f"{key}: every row needs a country and a year.")
        if not frame["year"].mod(1).eq(0).all():
            raise ValueError(f"{key}: years must be whole numbers.")
        frame["year"] = frame["year"].astype(int)
        if frame.duplicated(["country", "year"]).any():
            raise ValueError(f"{key}: provide one row per country and year.")
        for indicator in indicators:
            frame[indicator] = pd.to_numeric(frame[indicator])
            categories = indicators[indicator].categories
            if categories and not frame[indicator].dropna().isin(map(int, categories)).all():
                raise ValueError(f"{key}: add labels for all category codes in {indicator}.")
        if not indicators:
            raise ValueError(f"{key}: add at least one indicator.")
        aggregate = tuple(entry.get("aggregate_countries", ()))
        raw_countries = sorted(frame["country"].unique())
        countries = [*[c for c in aggregate if c in raw_countries], *[c for c in raw_countries if c not in aggregate]]
        default = entry.get("default_country", countries[0])
        if default not in countries:
            raise ValueError(f"{key}: default country {default!r} is missing from the data.")
        dictionary_file = entry.get("dictionary_file")
        reference = pd.read_csv(data_dir / dictionary_file, dtype=str, keep_default_na=False) if dictionary_file else None
        catalog[key] = Dataset(
            name=entry["name"], source=entry["source"], source_url=entry["source_url"],
            status=entry["status"], note=entry["note"], default_country=default,
            indicators=indicators, values=frame.sort_values("year"),
            countries=countries, years=sorted(frame["year"].unique().tolist()),
            codebook_url=entry.get("codebook_url"),
            reference_dictionary=reference, dictionary_note=entry.get("dictionary_note", ""),
            aggregate_countries=aggregate,
            fixed_year_range=bool(entry.get("fixed_year_range", False)),
            filter_countries_by_indicator=bool(entry.get("filter_countries_by_indicator", False)),
            gap_note=entry.get("gap_note", ""),
            eu_note=entry.get("eu_note", ""),
        )
    if not catalog:
        raise ValueError("Add at least one dataset to explorer_catalog.json.")
    return catalog


def indicator_options(dataset, numeric_only=False):
    groups = {}
    for code, field in dataset.indicators.items():
        if numeric_only and field.categories:
            continue
        label = f"{field.name} ({code})" if field.group and not field.variable_code else field.name
        groups.setdefault(field.group, {})[code] = label
    return groups if any(groups) else groups.get("", {})


def valid_chart_types(dataset):
    numeric_count = sum(1 for field in dataset.indicators.values() if not field.categories)
    multi_year = len(dataset.years) > 1
    choices = {}
    if multi_year:
        choices["trend"] = VIEWS["trend"]
    choices["compare"] = VIEWS["compare"]
    if numeric_count >= 2:
        choices["scatter"] = VIEWS["scatter"]
    if numeric_count >= 1:
        choices["histogram"] = VIEWS["histogram"]
        choices["box"] = VIEWS["box"]
        if multi_year:
            choices["heatmap"] = VIEWS["heatmap"]
    return choices


def compatible_x_options(dataset, y_key, years=None):
    frame = dataset.values if not years else dataset.values.loc[dataset.values["year"].isin(years)]
    if dataset.aggregate_countries:
        frame = frame.loc[~frame["country"].isin(dataset.aggregate_countries)]
    groups = {}
    for code, field in dataset.indicators.items():
        if code == y_key or field.categories:
            continue
        if frame[[y_key, code]].dropna().shape[0] < 2:
            continue
        label = f"{field.name} ({code})" if field.group and not field.variable_code else field.name
        groups.setdefault(field.group, {})[code] = label
    return groups if any(groups) else groups.get("", {})


def available_countries_for_indicator(dataset, key):
    if not dataset.filter_countries_by_indicator:
        return dataset.countries
    available = set(dataset.values.loc[dataset.values[key].notna(), "country"])
    filtered = [country for country in dataset.countries if country in available]
    return filtered or dataset.countries


def explorer_ui(catalog):
    return ui.tags.main(
        ui.div(
            ui.h1("Chart Explorer"),
            ui.p("Explore European social science data across countries and years."),
            class_="lab-intro",
        ),
        ui.div(
            ui.tags.aside(
                ui.h2("Explore data"),
                ui.input_select(
                    "dataset", "Dataset", {key: data.name for key, data in catalog.items()},
                    width="100%",
                ),
                ui.output_ui("country_indicator"),
                ui.output_ui("comparison"),
                ui.input_select("view", "Chart type", VIEWS, width="100%"),
                ui.output_ui("scatter_control"),
                ui.tags.a("Data dictionary", href="#data-dictionary"),
                class_="lab-chart-card lab-filter-panel",
                aria_label="Chart filters",
            ),
            ui.div(
                ui.tags.section(
                    ui.output_ui("chart_heading"),
                    ui.output_ui("chart"),
                    ui.output_ui("year_slider"),
                    class_="lab-chart-card lab-chart-stage",
                    aria_label="Selected chart",
                ),
                ui.output_ui("chart_guide"),
                ui.div(ui.output_ui("data_details"), id="about-data", class_="lab-chart-card lab-details"),
                class_="lab-results",
            ),
            class_="lab-explorer-grid",
        ),
        activity_ui(),
        ui.tags.section(
            ui.h2("Data dictionary", id="dictionary-title"),
            ui.input_text(
                "dictionary_search", "Search the dictionary",
                placeholder="Indicator name, code or keyword", width="100%",
            ),
            ui.output_ui("dictionary"),
            ui.download_button("download_dictionary", "Download dictionary (CSV)"),
            id="data-dictionary",
            class_="lab-chart-card lab-dictionary",
            aria_labelledby="dictionary-title",
        ),
    )


def format_country_list(countries):
    if len(countries) <= 1:
        return countries[0] if countries else ""
    if len(countries) == 2:
        return f"{countries[0]} and {countries[1]}"
    return f"{', '.join(countries[:-1])}, and {countries[-1]}"


def normalize_compare_countries(raw, primary):
    if not raw:
        return []
    items = [raw] if isinstance(raw, str) else list(raw)
    seen = {primary}
    selected = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            selected.append(item)
    return selected[:MAX_COMPARE_COUNTRIES]


def x_axis_options(dataset, y_key):
    axis = {}
    if len(dataset.years) > 1:
        axis["__year__"] = "Year (over time)"
    axis["__country__"] = "Country"
    y_field = dataset.indicators[y_key]
    if not y_field.categories:
        features = {
            code: (f"{field.name} ({code})" if field.group and not field.variable_code else field.name)
            for code, field in dataset.indicators.items()
            if code != y_key and not field.categories
        }
        if features:
            return {"Axis": axis, "Compare with another feature": features}
    return axis


def flatten_option_keys(choices):
    keys = []
    for key, value in choices.items():
        if isinstance(value, dict):
            keys.extend(value.keys())
        else:
            keys.append(key)
    return keys


def line_point_labels(values, years, indicator, series_count):
    valid = [i for i, value in enumerate(values) if pd.notna(value)]
    labels = [""] * len(values)
    if not valid:
        return labels
    if len(valid) <= 10:
        for i in valid:
            labels[i] = f"{years[i]}: {indicator.display_value(values.iloc[i])}"
        return labels
    if indicator.categories:
        chosen = [valid[0]]
        min_gap = max(2, len(valid) // 8)
        for prev, curr in zip(valid, valid[1:]):
            if values.iloc[curr] != values.iloc[prev] and curr - chosen[-1] >= min_gap:
                chosen.append(curr)
        if valid[-1] not in chosen:
            chosen.append(valid[-1])
    else:
        max_labels = 7 if series_count == 1 else (5 if series_count == 2 else 3)
        min_gap = max(3, len(valid) // (max_labels + 1))
        chosen = [valid[0]]
        if valid[-1] not in chosen:
            chosen.append(valid[-1])
        numeric = values.dropna()
        candidates = [
            values.index.get_loc(numeric.idxmax()),
            values.index.get_loc(numeric.idxmin()),
        ]
        # Include the steepest single-year shift (drop or jump) so inflection years stand out.
        diffs = numeric.diff().abs().dropna()
        if not diffs.empty:
            candidates.append(values.index.get_loc(diffs.idxmax()))
        for idx in candidates:
            if len(chosen) >= max_labels:
                break
            if all(abs(idx - existing) >= min_gap for existing in chosen):
                chosen.append(idx)
        span = years[valid[-1]] - years[valid[0]]
        step = 10 if span >= 40 else (5 if span >= 15 else 2)
        for idx in valid:
            if len(chosen) >= max_labels:
                break
            if years[idx] % step == 0 and all(abs(idx - existing) >= min_gap for existing in chosen):
                chosen.append(idx)
        if len(chosen) < max_labels:
            positions = [round(s * (len(valid) - 1) / (max_labels - 1)) for s in range(max_labels)]
            for pos in positions:
                idx = valid[pos]
                if len(chosen) >= max_labels:
                    break
                if all(abs(idx - existing) >= max(2, min_gap - 1) for existing in chosen):
                    chosen.append(idx)
    for i in chosen:
        labels[i] = f"{years[i]}: {indicator.display_value(values.iloc[i])}"
    return labels


SCATTER_SLOTS = (
    ("top center", 0.0, 0.045),
    ("bottom center", 0.0, -0.045),
    ("middle right", 0.06, 0.0),
    ("middle left", -0.06, 0.0),
    ("top right", 0.05, 0.04),
    ("bottom left", -0.05, -0.04),
)


def scatter_point_labels(data, field, second):
    if data.empty:
        return [], []
    x_vals = data["second"].to_numpy(dtype=float)
    y_vals = data["value"].to_numpy(dtype=float)
    x_span = float(x_vals.max() - x_vals.min()) or 1.0
    y_span = float(y_vals.max() - y_vals.min()) or 1.0
    nx = (x_vals - x_vals.min()) / x_span
    ny = (y_vals - y_vals.min()) / y_span
    extremes = {
        int(np.argmin(x_vals)), int(np.argmax(x_vals)),
        int(np.argmin(y_vals)), int(np.argmax(y_vals)),
    }
    order = [*extremes, *(i for i in range(len(data)) if i not in extremes)]
    rx, ry = (0.09, 0.055) if len(data) <= 20 else (0.11, 0.065)
    placed_points = [(float(nx[i]), float(ny[i])) for i in range(len(data))]
    placed_labels = []
    labels = [""] * len(data)
    positions = ["top center"] * len(data)
    for idx in order:
        px, py = float(nx[idx]), float(ny[idx])
        value_text = f"{second.display_value(x_vals[idx])}, {field.display_value(y_vals[idx])}"
        for slot_name, dx, dy in SCATTER_SLOTS:
            lx, ly = px + dx, py + dy
            clear_labels = all(((lx - ox) / rx) ** 2 + ((ly - oy) / ry) ** 2 >= 1.0 for ox, oy in placed_labels)
            clear_dots = all(
                j == idx or ((lx - ox) / 0.045) ** 2 + ((ly - oy) / 0.035) ** 2 >= 1.0
                for j, (ox, oy) in enumerate(placed_points)
            )
            if clear_labels and clear_dots:
                placed_labels.append((lx, ly))
                labels[idx] = value_text
                positions[idx] = slot_name
                break
    return labels, positions


TEXT_POSITIONS = ("top center", "bottom center", "top right", "bottom left", "middle right")


def format_signed(value):
    if abs(value) < 0.0005:
        return "0"
    return f"{value:+.3f}".rstrip("0").rstrip(".")


def chart_zoom_script(plot_id, view):
    return f"""
        (() => {{
            const chartPlot = document.getElementById('{plot_id}');
            if (!chartPlot || !chartPlot.data) return;
            const viewType = {json.dumps(view)};
            const baseTexts = chartPlot.data.map(trace => Array.isArray(trace.text) ? [...trace.text] : null);
            const baseSizes = chartPlot.data.map(trace => {{
                const sz = trace.marker && trace.marker.size;
                return Array.isArray(sz) ? [...sz] : sz;
            }});
            function restoreLabels() {{
                const indices = [];
                const texts = [];
                const sizes = [];
                let updateSize = false;
                chartPlot.data.forEach((trace, idx) => {{
                    if (baseTexts[idx] !== null) {{
                        indices.push(idx);
                        texts.push(baseTexts[idx]);
                        if (baseSizes[idx] !== undefined) {{
                            sizes.push(baseSizes[idx]);
                            updateSize = true;
                        }}
                    }}
                }});
                if (!indices.length) return;
                const payload = updateSize ? {{text: texts, "marker.size": sizes}} : {{text: texts}};
                Plotly.restyle(chartPlot, payload, indices);
            }}
            chartPlot.on("plotly_relayout", ev => {{
                if (!ev) return;
                if (ev["xaxis.autorange"] || ev["yaxis.autorange"]) {{
                    restoreLabels();
                    return;
                }}
                const xr = chartPlot.layout.xaxis && chartPlot.layout.xaxis.range;
                const yr = chartPlot.layout.yaxis && chartPlot.layout.yaxis.range;
                if (!xr || xr.length !== 2) return;
                const [x0, x1] = xr[0] <= xr[1] ? [xr[0], xr[1]] : [xr[1], xr[0]];
                const [y0, y1] = yr && yr.length === 2 ? (yr[0] <= yr[1] ? [yr[0], yr[1]] : [yr[1], yr[0]]) : [-Infinity, Infinity];
                if (viewType === "scatter") {{
                    const t = chartPlot.data[0];
                    if (!t || !Array.isArray(t.x) || !Array.isArray(t.customdata)) return;
                    const visible = [];
                    for (let i = 0; i < t.x.length; i++) {{
                        const xv = Number(t.x[i]), yv = Number(t.y[i]);
                        if (xv >= x0 && xv <= x1 && yv >= y0 && yv <= y1) visible.push(i);
                    }}
                    if (visible.length > 0 && visible.length <= 24) {{
                        const nextText = t.x.map((_, i) => visible.includes(i) ? t.customdata[i] : "");
                        Plotly.restyle(chartPlot, {{text: [nextText]}}, [0]);
                    }} else {{
                        restoreLabels();
                    }}
                }} else if (viewType === "box") {{
                    const t = chartPlot.data[1];
                    if (!t || !Array.isArray(t.x) || !Array.isArray(t.customdata)) return;
                    const visible = [];
                    for (let i = 0; i < t.x.length; i++) {{
                        const xv = Number(t.x[i]), yv = Number(t.y[i]);
                        if (xv >= x0 && xv <= x1 && yv >= y0 && yv <= y1) visible.push(i);
                    }}
                    if (visible.length > 0 && visible.length <= 20) {{
                        const nextText = t.x.map((_, i) => visible.includes(i) ? t.customdata[i] : "");
                        Plotly.restyle(chartPlot, {{text: [nextText]}}, [1]);
                    }} else {{
                        restoreLabels();
                    }}
                }} else if (viewType === "trend") {{
                    const indices = [];
                    const texts = [];
                    const sizes = [];
                    chartPlot.data.forEach((trace, idx) => {{
                        if (!Array.isArray(trace.x) || !Array.isArray(trace.customdata) || trace.name === "Europe average") return;
                        const visible = [];
                        for (let i = 0; i < trace.x.length; i++) {{
                            const xv = Number(trace.x[i]), yv = trace.y[i] === null ? NaN : Number(trace.y[i]);
                            if (xv >= x0 && xv <= x1 && Number.isFinite(yv) && yv >= y0 && yv <= y1) visible.push(i);
                        }}
                        if (visible.length > 0 && visible.length <= 14) {{
                            indices.push(idx);
                            texts.push(trace.x.map((_, i) => visible.includes(i) ? trace.customdata[i] : ""));
                            sizes.push(trace.x.map((_, i) => visible.includes(i) ? 8 : 4));
                        }} else if (baseTexts[idx] !== null) {{
                            indices.push(idx);
                            texts.push(baseTexts[idx]);
                            sizes.push(baseSizes[idx]);
                        }}
                    }});
                    if (indices.length) Plotly.restyle(chartPlot, {{text: texts, "marker.size": sizes}}, indices);
                }}
            }});
        }})();
    """


def build_chart(rows, countries, years, indicator, trend, bar_x="country", fixed_year_range=False):
    fig = go.Figure()
    series_count = len(countries)
    grouped_bars = (not trend) and (bar_x == "year") and (not indicator.categories)
    is_pct = indicator.unit == "%"
    for index, country in enumerate(countries):
        color = COLORS[index % len(COLORS)]
        symbol = SERIES_SYMBOLS[index % len(SERIES_SYMBOLS)]
        dash = SERIES_DASHES[index % len(SERIES_DASHES)]
        pattern = SERIES_PATTERNS[index % len(SERIES_PATTERNS)]
        textpos = TEXT_POSITIONS[index % len(TEXT_POSITIONS)]
        values = rows.loc[rows["country"] == country, ["year", "value"]].set_index("year")
        values = values.reindex(years)["value"]
        numbers = [None if pd.isna(value) else value for value in values]
        labels = (
            line_point_labels(values, years, indicator, series_count)
            if trend else
            [indicator.display_value(value) if pd.notna(value) else "" for value in values]
        )
        all_labels = [
            f"{years[i]}: {indicator.display_value(values.iloc[i])}" if pd.notna(values.iloc[i]) else ""
            for i in range(len(years))
        ]
        marker_sizes = [9 if text else 4 for text in labels] if len(years) > 10 else 7
        if indicator.categories:
            fig.add_scatter(
                x=years if trend else [country], y=numbers, name=country,
                mode="markers+text",
                marker={"color": color, "size": marker_sizes if trend else 9, "symbol": symbol},
                text=labels, textposition=textpos,
                textfont={"size": 10, "color": color},
                cliponaxis=False,
                customdata=[indicator.display_value(value) for value in values],
                hovertemplate="%{x}: %{customdata}<extra>%{fullData.name}</extra>",
            )
        elif trend:
            fig.add_scatter(
                x=years, y=numbers, name=country, mode="lines+markers+text",
                connectgaps=False,
                line={"color": color, "width": 3, "dash": dash},
                marker={"size": marker_sizes, "symbol": symbol},
                text=labels, textposition=textpos,
                textfont={"size": 11, "color": color},
                cliponaxis=False,
                customdata=all_labels,
                hovertemplate=(
                    "%{fullData.name}<br>%{x}: %{y:.1f}%<extra></extra>"
                    if is_pct else
                    "%{x}: %{y:.3f}<extra>%{fullData.name}</extra>"
                ),
            )
        else:
            fig.add_bar(
                x=[str(y) for y in years] if grouped_bars else [country], y=numbers, name=country,
                text=labels, textposition="outside",
                textfont={"size": 11 if grouped_bars and (series_count > 2 or len(years) > 5) else 12, "color": "#292a2d"},
                cliponaxis=False,
                marker={"color": color, "pattern": {"shape": pattern, "fgcolor": "#ffffff"}},
                hovertemplate=(
                    ("%{fullData.name}<br>%{x}: %{y:.1f}%<extra></extra>" if is_pct else "%{x}: %{y:.3f}<extra>%{fullData.name}</extra>")
                    if grouped_bars else
                    ("%{x}: %{y:.1f}%<extra></extra>" if is_pct else "%{x}: %{y:.3f}<extra></extra>")
                ),
            )
            if not grouped_bars and numbers and numbers[0] is None:
                fig.add_scatter(
                    x=[country], y=[0], mode="text", text=["No data"],
                    textposition="top center", textfont={"size": 11, "color": "#6b705c"},
                    cliponaxis=False, showlegend=False,
                    hovertext=f"{country}: No data", hovertemplate="%{hovertext}<extra></extra>",
                )
    if trend:
        if fixed_year_range and years:
            fig.update_xaxes(tickformat="d", dtick=2, tick0=years[0], range=[years[0] - 0.5, years[-1] + 0.5])
        elif len(years) <= 8:
            fig.update_xaxes(tickmode="array", tickvals=years)
        else:
            fig.update_xaxes(tickformat="d", nticks=6)
    fig.update_xaxes(
        title="Year" if (trend or grouped_bars) else "Country",
        automargin=True, showline=True, linecolor="#ddbea9",
        type="category" if grouped_bars else None,
    )
    scale = indicator.scale
    if scale and not trend:
        scale = [min(0, scale[0]), max(0, scale[1])]
    yaxis = {
        "title": "% of respondents" if is_pct else indicator.name,
        "gridcolor": "#eee3db", "zerolinecolor": "#ddbea9", "showline": True, "linecolor": "#ddbea9",
        "automargin": True, "range": scale, "rangemode": None if trend else "tozero",
    }
    if is_pct:
        yaxis["ticksuffix"] = "%"
    if scale and not indicator.categories:
        span = scale[1] - scale[0]
        if span in (1, 10, 100):
            yaxis.update(tickmode="linear", tick0=scale[0], dtick=span / 5)
    fig.update_yaxes(**yaxis)
    if indicator.categories:
        labels = indicator.categories
        fig.update_yaxes(
            tickmode="array", tickvals=[int(code) for code in labels],
            ticktext=[label.replace(" (", "<br>(") for label in labels.values()],
            range=[-0.5, len(labels) - 0.5], tickfont={"size": 11},
        )
    many_series = series_count > 2
    show_legend = (trend or grouped_bars) and series_count > 1
    fig.update_layout(
        template="plotly_white", height=420 if indicator.categories else 400,
        barmode="group" if grouped_bars else "relative",
        dragmode="zoom" if (trend or grouped_bars) else False,
        margin={"l": 48, "r": 36, "b": 68 if show_legend and many_series else 52, "t": 34},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font={"family": "Manrope, system-ui, sans-serif", "size": 13, "color": "#292a2d"},
        showlegend=show_legend,
        legend={"orientation": "h", "y": -0.24 if many_series else -0.19},
    )
    return fig


@dataclass(frozen=True)
class LinearFit:
    slope: float
    r_squared: float | None
    x_range: list[float]
    fitted: list[float]


def fit_linear_regression(data):
    if len(data) < 3 or data["second"].nunique() < 2:
        return None
    x, y = (data[column].to_numpy(dtype=float) for column in ("second", "value"))
    # Scale first so squaring large or small uploaded values stays numerically stable.
    x_scale = max(abs(x.min()), abs(x.max()))
    y_scale = max(abs(y.min()), abs(y.max())) or 1.0
    x_scaled, y_scaled = x / x_scale, y / y_scale
    x_centered, y_centered = x_scaled - x_scaled.mean(), y_scaled - y_scaled.mean()
    x_sum_squares = float(x_centered @ x_centered)
    y_sum_squares = float(y_centered @ y_centered)
    if x_sum_squares == 0:
        return None
    cross_product = float(x_centered @ y_centered)
    scaled_slope = cross_product / x_sum_squares
    x_range = [float(x.min()), float(x.max())]
    with np.errstate(over="ignore", invalid="ignore"):
        slope = float(np.longdouble(scaled_slope) * np.longdouble(y_scale) / np.longdouble(x_scale))
        endpoints = (y_scaled.mean() + scaled_slope * (np.array(x_range) / x_scale - x_scaled.mean())) * y_scale
    if not np.isfinite(slope) or not np.isfinite(endpoints).all():
        return None
    r_squared = None if y_sum_squares == 0 else min(1.0, (cross_product / x_sum_squares) * (cross_product / y_sum_squares))
    return LinearFit(slope, r_squared, x_range, endpoints.tolist())


def build_comparison_chart(data, field, view, second=None, fit=None, years=None, fixed_year_range=False):
    figure = go.Figure()
    is_pct = field.unit == "%"
    if view == "scatter":
        labels, positions = scatter_point_labels(data, field, second)
        point_details = [
            f"{country}: {second.display_value(xv)}, {field.display_value(yv)}"
            for country, xv, yv in zip(data["country"], data["second"], data["value"])
        ]
        figure.add_scatter(
            x=data["second"], y=data["value"], customdata=point_details,
            text=labels, mode="markers+text", textposition=positions,
            textfont={"size": 10, "color": "#292a2d"}, cliponaxis=False,
            name="Country", hovertemplate="%{customdata}<extra></extra>",
            marker={"color": COLORS[0], "size": 9},
        )
        if len(data) >= 2:
            x_mean, y_mean = float(data["second"].mean()), float(data["value"].mean())
            figure.add_vline(
                x=x_mean, line_dash="dot", line_color="#6b705c", line_width=1.5,
                annotation_text=f"Avg: {second.display_value(x_mean)}", annotation_position="top",
                annotation_font={"size": 10, "color": "#585123"},
            )
            figure.add_hline(
                y=y_mean, line_dash="dot", line_color="#6b705c", line_width=1.5,
                annotation_text=f"Avg: {field.display_value(y_mean)}", annotation_position="right",
                annotation_font={"size": 10, "color": "#585123"},
            )
        if fit:
            figure.add_scatter(
                x=fit.x_range, y=fit.fitted, name="Linear fit", mode="lines", hoverinfo="skip",
                line={"color": "#6d597a", "width": 3, "dash": "dash"},
            )
        second_pct = bool(second and second.unit == "%")
        figure.update_xaxes(
            title=f"{second.name} (%)" if second_pct else second.name,
            range=second.scale if second else None,
            ticksuffix="%" if second_pct else "",
        )
        figure.update_yaxes(
            title=f"{field.name} (%)" if is_pct else field.name,
            range=field.scale,
            ticksuffix="%" if is_pct else "",
        )
    elif view == "heatmap":
        grid = data.pivot(index="country", columns="year", values="value")
        if fixed_year_range and years:
            grid = grid.reindex(columns=years)
        small_grid = grid.shape[0] <= 20 and grid.shape[1] <= 12
        figure.add_heatmap(
            x=grid.columns.tolist(), y=grid.index.tolist(), z=grid.to_numpy(),
            colorscale=[[0, "#eaac8b"], [0.45, "#e56b6f"], [0.72, "#b56576"], [1, "#6d597a"]],
            colorbar={"title": "% of respondents" if is_pct else field.name, "ticksuffix": "%" if is_pct else ""},
            texttemplate=("%{z:.1f}%" if is_pct else "%{z:.2f}") if small_grid else None,
            textfont={"size": 10} if small_grid else None,
            hoverongaps=False,
            hovertemplate="%{y}<br>%{x}: %{z:.1f}%<extra></extra>" if is_pct else "%{y}<br>%{x}: %{z}<extra></extra>",
        )
        if fixed_year_range and years:
            figure.update_xaxes(title="Year", tickformat="d", dtick=2, tick0=years[0], range=[years[0] - 0.5, years[-1] + 0.5])
        else:
            figure.update_xaxes(title="Year", tickformat="d")
        figure.update_yaxes(autorange="reversed")
    elif view == "histogram":
        figure.add_histogram(
            x=data["value"], marker_color=COLORS[0],
            texttemplate="%{y}", textposition="outside", cliponaxis=False,
        )
        vals = data["value"].dropna()
        if not vals.empty:
            med = float(vals.median())
            figure.add_vline(
                x=med, line_dash="dash", line_color="#a44200", line_width=2,
                annotation_text=f"Median: {field.display_value(med)}", annotation_position="top right",
                annotation_font={"size": 11, "color": "#a44200"},
            )
        figure.update_xaxes(
            title=f"{field.name} (%)" if is_pct else field.name,
            range=field.scale, ticksuffix="%" if is_pct else "",
            showline=True, linecolor="#ddbea9",
        )
        figure.update_yaxes(title="Number of countries")
    else:
        figure.add_box(
            x=data["value"], y=[0] * len(data), name=field.name,
            orientation="h", boxpoints=False, marker_color=COLORS[0],
            hoverinfo="skip", showlegend=False,
        )
        jitter_y = [(((i * 0.61803398875) % 1.0) - 0.5) * 0.44 for i in range(len(data))]
        dot_details = [
            f"{country}: {field.display_value(val)}"
            for country, val in zip(data["country"], data["value"])
        ]
        figure.add_scatter(
            x=data["value"], y=jitter_y, mode="markers+text",
            marker={"color": COLORS[0], "size": 7, "opacity": 0.78},
            text=[""] * len(data), textposition="top center",
            textfont={"size": 10, "color": "#292a2d"}, cliponaxis=False,
            customdata=dot_details, hovertemplate="%{customdata}<extra></extra>",
            showlegend=False,
        )
        vals = data["value"].dropna()
        if not vals.empty:
            q_vals = [float(vals.min()), float(vals.quantile(0.25)), float(vals.median()), float(vals.quantile(0.75)), float(vals.max())]
            span = (q_vals[-1] - q_vals[0]) or 1.0
            placed_x = {"top center": [], "bottom center": []}
            box_labels = []
            box_pos = []
            for idx, qv in enumerate(q_vals):
                side = "top center" if idx % 2 == 0 else "bottom center"
                if all(abs(qv - ox) >= 0.08 * span for ox in placed_x[side]):
                    placed_x[side].append(qv)
                    box_labels.append(field.display_value(qv))
                else:
                    box_labels.append("")
                box_pos.append(side)
            figure.add_scatter(
                x=q_vals, y=[0] * len(q_vals), mode="markers+text",
                marker={"color": "#a44200", "size": 9, "symbol": "diamond"},
                text=box_labels, textposition=box_pos,
                textfont={"size": 11, "color": "#a44200"},
                cliponaxis=False, showlegend=False, hoverinfo="skip",
            )
        figure.update_xaxes(
            title=f"{field.name} (%)" if is_pct else field.name,
            range=field.scale, ticksuffix="%" if is_pct else "",
            showline=True, linecolor="#ddbea9",
        )
        figure.update_yaxes(showticklabels=False, range=[-0.65, 0.65])
    figure.update_layout(
        template="plotly_white",
        height=min(760, 130 + 16 * data["country"].nunique()) if view == "heatmap" else (460 if view == "scatter" else 390),
        bargap=0.06, dragmode="zoom",
        margin={"l": 48, "r": 36, "b": 54, "t": 34},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", showlegend=fit is not None,
        font={"family": "Manrope, system-ui, sans-serif", "size": 13, "color": "#292a2d"},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"},
    )
    figure.update_xaxes(automargin=True)
    figure.update_yaxes(automargin=True)
    return figure


def explorer_server(input, catalog, map_selection):
    @reactive.calc
    def active_key():
        entries = catalog()
        selected = input.dataset()
        return selected if selected in entries else next(iter(entries))

    @reactive.calc
    def active():
        return catalog()[active_key()]

    def input_id(field):
        return f"{field}_{active_key()}"

    def handoff():
        request = map_selection()
        return request[1] if request and request[0] == active_key() else {}

    def value(field, default):
        requested = handoff()
        if field in requested:
            return requested[field]
        name = input_id(field)
        return input[name]() if name in input else default

    @reactive.effect
    def finish_map_handoff():
        requested = handoff()
        if requested and all(
            input_id(field) in input and (
                tuple(input[input_id(field)]() or ())
                if field in {"years", "compare_country"}
                else input[input_id(field)]()
            ) == (tuple(expected) if field in {"years", "compare_country"} and not isinstance(expected, str) else (
                (expected,) if field == "compare_country" and expected else (() if field == "compare_country" else expected)
            ))
            for field, expected in requested.items()
        ) and ("years" not in requested or input.view() == "trend"):
            map_selection.set(None)

    @reactive.calc
    def countries():
        dataset = active()
        key, _ = indicator()
        allowed = available_countries_for_indicator(dataset, key)
        fallback = dataset.default_country if dataset.default_country in allowed else allowed[0]
        primary = value("country", fallback)
        if primary not in allowed:
            primary = fallback
        compared = [c for c in normalize_compare_countries(value("compare_country", ()), primary) if c in allowed]
        return [primary, *compared]

    @reactive.calc
    def indicator():
        available = active().indicators
        key = value("indicator", next(iter(available)))
        if key not in available:
            key = next(iter(available))
        if chart_view() in ALL_COUNTRY_VIEWS and available[key].categories:
            key = next((code for code, field in available.items() if not field.categories), key)
        return key, available[key]

    @reactive.calc
    def bounds():
        years = active().years
        return tuple(map(int, value("years", (years[0], years[-1]))))

    @reactive.calc
    def chart_view():
        choices = valid_chart_types(active())
        selected = "trend" if "years" in handoff() else (input.view() if "view" in input else next(iter(choices)))
        return selected if selected in choices else next(iter(choices))

    @reactive.effect
    def update_chart_types():
        choices = valid_chart_types(active())
        with reactive.isolate():
            selected = chart_view() if "view" in input else next(iter(choices))
        ui.update_select("view", choices=choices, selected=selected if selected in choices else next(iter(choices)))

    @reactive.calc
    def bar_x_mode():
        if chart_view() != "compare" or len(active().years) <= 1 or indicator()[1].categories:
            return "country"
        x_id = input_id("x_axis")
        return "year" if (x_id in input and input[x_id]() == "__year__") else "country"

    @reactive.calc
    def shown_years():
        start, end = bounds()
        years = [year for year in active().years if start <= year <= end]
        view = chart_view()
        if view in {"trend", "heatmap"}:
            return years
        if view == "compare" and bar_x_mode() == "year":
            return years[-10:] if len(years) > 12 else years
        return years[-1:]

    @reactive.calc
    def second_choices():
        key, _ = indicator()
        return flatten_option_keys(compatible_x_options(active(), key, shown_years()))

    @reactive.calc
    def second_indicator():
        choices = second_choices()
        x_id = input_id("x_axis")
        selected = input[x_id]() if x_id in input else value("scatter_x", None)
        return selected if selected in choices else (choices[0] if choices else None)

    @reactive.calc
    def rows():
        dataset_obj = active()
        dataset = dataset_obj.values
        key, _ = indicator()
        selected = dataset["year"].isin(shown_years())
        view = chart_view()
        if view in ALL_COUNTRY_VIEWS:
            if dataset_obj.aggregate_countries:
                selected &= ~dataset["country"].isin(dataset_obj.aggregate_countries)
        else:
            selected &= dataset["country"].isin(countries())
        columns = {key: "value"}
        if view == "scatter" and second_indicator():
            columns[second_indicator()] = "second"
        return dataset.loc[selected, ["country", "year", *columns]].rename(columns=columns)

    @reactive.effect
    def sync_countries_for_indicator():
        dataset = active()
        if not dataset.filter_countries_by_indicator or chart_view() in ALL_COUNTRY_VIEWS:
            return
        key, _ = indicator()
        allowed = available_countries_for_indicator(dataset, key)
        country_id = input_id("country")
        compare_id = input_id("compare_country")
        fallback = dataset.default_country if dataset.default_country in allowed else allowed[0]
        if country_id in input:
            with reactive.isolate():
                current = input[country_id]()
            selected = current if current in allowed else fallback
            ui.update_selectize(country_id, choices=allowed, selected=selected)
        else:
            selected = fallback
        if compare_id in input:
            with reactive.isolate():
                current_compare = input[compare_id]()
            compare_selected = [c for c in normalize_compare_countries(current_compare, selected) if c in allowed]
            ui.update_selectize(
                compare_id,
                choices=[c for c in allowed if c != selected],
                selected=compare_selected,
            )

    @reactive.effect
    def sync_x_for_scatter():
        if chart_view() != "scatter":
            return
        dataset = active()
        y_key, _ = indicator()
        x_id = input_id("x_axis")
        if x_id not in input:
            return
        choices = compatible_x_options(dataset, y_key, shown_years())
        valid = flatten_option_keys(choices)
        with reactive.isolate():
            current_x = input[x_id]()
        selected = current_x if current_x in valid else (valid[0] if valid else None)
        ui.update_selectize(x_id, choices=choices, selected=selected)

    @reactive.effect
    def sync_x_for_compare():
        if chart_view() != "compare":
            return
        dataset = active()
        _, y_field = indicator()
        x_id = input_id("x_axis")
        if x_id not in input:
            return
        x_choices = (
            {"__country__": "Country (one year)", "__year__": "Year (across years)"}
            if len(dataset.years) > 1 and not y_field.categories
            else {"__country__": "Country"}
        )
        with reactive.isolate():
            current_x = input[x_id]()
        selected = current_x if current_x in x_choices else "__country__"
        ui.update_select(x_id, choices=x_choices, selected=selected)

    @render.ui
    def scatter_control():
        if chart_view() != "scatter" or indicator()[1].categories or not second_choices():
            return None
        with reactive.isolate():
            regression_selected = bool(value("regression", False))
        return ui.input_checkbox(input_id("regression"), "Show linear regression", value=regression_selected)

    @render.ui
    def country_indicator():
        dataset = active()
        handoff()
        view = chart_view()
        with reactive.isolate():
            country = countries()[0]
            key, field = indicator()
            x_selected = second_indicator() if view == "scatter" else None
            bar_selected = bar_x_mode()
        allowed_countries = available_countries_for_indicator(dataset, key)
        controls = []
        if view in {"trend", "compare"}:
            controls.append(
                ui.input_selectize(input_id("country"), "Country", allowed_countries, selected=country, width="100%")
            )
        if view in {"trend", "heatmap"}:
            controls.extend([
                ui.input_select(input_id("x_axis"), "X axis", {"__year__": "Year"}, selected="__year__", width="100%"),
                ui.input_selectize(
                    input_id("indicator"), "Y axis",
                    indicator_options(dataset, numeric_only=(view == "heatmap")), selected=key, width="100%",
                ),
            ])
        elif view == "compare":
            bar_x_choices = (
                {"__country__": "Country (one year)", "__year__": "Year (across years)"}
                if len(dataset.years) > 1 and not field.categories
                else {"__country__": "Country"}
            )
            bar_default = "__year__" if bar_selected == "year" and "__year__" in bar_x_choices else "__country__"
            controls.extend([
                ui.input_select(input_id("x_axis"), "X axis", bar_x_choices, selected=bar_default, width="100%"),
                ui.input_selectize(
                    input_id("indicator"), "Y axis",
                    indicator_options(dataset), selected=key, width="100%",
                ),
            ])
        elif view == "scatter":
            x_choices = compatible_x_options(dataset, key, shown_years())
            valid_x = flatten_option_keys(x_choices)
            if x_selected not in valid_x:
                x_selected = valid_x[0] if valid_x else None
            controls.extend([
                ui.input_selectize(
                    input_id("x_axis"), "X axis",
                    x_choices, selected=x_selected, width="100%",
                ),
                ui.input_selectize(
                    input_id("indicator"), "Y axis",
                    indicator_options(dataset, numeric_only=True), selected=key, width="100%",
                ),
            ])
        else:
            y_label = {"__count__": "Number of countries"} if view == "histogram" else {"__distribution__": "Countries (distribution)"}
            controls.extend([
                ui.input_selectize(
                    input_id("indicator"), "X axis",
                    indicator_options(dataset, numeric_only=True), selected=key, width="100%",
                ),
                ui.input_select(input_id("y_static"), "Y axis", y_label, selected=next(iter(y_label)), width="100%"),
            ])
        return ui.div(*controls, class_="lab-filter-fields")

    @render.ui
    def comparison():
        dataset = active()
        if chart_view() in ALL_COUNTRY_VIEWS:
            return ui.p("All countries with data", class_="lab-caption")
        handoff()
        primary = countries()[0]
        allowed_countries = available_countries_for_indicator(dataset, indicator()[0])
        with reactive.isolate():
            selected = [c for c in normalize_compare_countries(value("compare_country", ()), primary) if c in allowed_countries]
        return ui.tags.details(
            ui.tags.summary(
                f"Comparing {len(selected) + 1} countries"
                if selected else
                "Compare countries (up to 5)"
            ),
            ui.input_selectize(
                input_id("compare_country"),
                "Compare with",
                [country for country in allowed_countries if country != primary],
                selected=selected,
                multiple=True,
                remove_button=True,
                options={"maxItems": MAX_COMPARE_COUNTRIES, "placeholder": "Select up to 4 more countries"},
                width="100%",
            ),
            open=True,
            class_="lab-compare",
        )

    @render.ui
    def year_slider():
        years = active().years
        handoff()
        if len(years) == 1:
            return ui.div(
                ui.tags.label("Year range", for_=input_id("years")),
                ui.tags.input(id=input_id("years"), type="range", min=years[0], max=years[0], disabled=True),
                ui.span(f"{years[0]} (the only year available)"),
                class_="lab-single-year",
            )
        step = gcd(*(year - years[0] for year in years[1:]))
        with reactive.isolate():
            selected = bounds()
        return ui.input_slider(
            input_id("years"), "Year range", years[0], years[-1], selected,
            step=step, sep="", width="100%",
        )

    @render.ui
    def chart_heading():
        _, field = indicator()
        years = shown_years()
        selected = countries()
        view = chart_view()
        second_key = second_indicator() if view == "scatter" else None
        if second_key:
            heading = f"{field.name} vs. {active().indicators[second_key].name}"
        elif view in ALL_COUNTRY_VIEWS:
            heading = field.name
        else:
            heading = f"{field.name} in {format_country_list(selected)}"
        year_label = f"{years[0]} to {years[-1]}" if len(years) > 1 else str(years[0]) if years else ""
        return ui.div(
            ui.h2(heading),
            ui.p(f"{year_label} · {active().status}" if years else active().status, class_="lab-caption"),
        )

    @render.ui
    def chart():
        data = rows()
        code, field = indicator()
        view = chart_view()
        second_key = second_indicator() if view == "scatter" else None
        if view in ALL_COUNTRY_VIEWS and (field.categories or (view == "scatter" and not second_key)):
            message = "Choose a numeric indicator for this chart."
            if view == "scatter":
                message = "A scatter plot needs two different numeric indicators. Choose a numeric indicator in a dataset with at least two."
            return ui.p(message, role="status", class_="lab-empty")
        plotted = data.dropna(subset=["value", "second"] if second_key else ["value"])
        if plotted.empty:
            return ui.p("No values for this selection. Try widening the year range or changing the country or indicator.",
                        role="status", class_="lab-empty")
        missing = []
        show_regression = bool(second_key and value("regression", False))
        fit = fit_linear_regression(plotted) if show_regression else None
        years = shown_years()
        bar_mode = bar_x_mode()
        dataset_obj = active()
        if view in ALL_COUNTRY_VIEWS:
            fig = build_comparison_chart(
                data if view == "heatmap" else plotted, field, view,
                dataset_obj.indicators[second_key] if second_key else None, fit=fit,
                years=years, fixed_year_range=dataset_obj.fixed_year_range,
            )
            has_gaps = (
                view == "heatmap" and (
                    data["value"].isna().any() or len(plotted) < (data["country"].nunique() * len(years))
                )
            )
        else:
            fig = build_chart(
                data, countries(), years, field, view == "trend",
                bar_x=bar_mode, fixed_year_range=dataset_obj.fixed_year_range,
            )
            missing = [country for country in countries() if country not in set(plotted["country"])]
            present_cells = len(plotted.loc[plotted["country"].isin(countries()) & plotted["year"].isin(years)])
            has_gaps = present_cells < (len(countries()) * len(years))
        has_eu = bool(dataset_obj.eu_note and view not in ALL_COUNTRY_VIEWS and (set(countries()) & set(dataset_obj.aggregate_countries)))
        period = str(years[0]) if years[0] == years[-1] else f"{years[0]} to {years[-1]}"
        title = (
            f"{field.name} vs. {active().indicators[second_key].name}" if second_key
            else field.name if view in ALL_COUNTRY_VIEWS
            else f"{field.name} in {format_country_list(countries())}"
        )
        export_title = f"{title} ({period})"
        if second_key:
            second_field = active().indicators[second_key]
            measure_line = (
                f"What it measures — Y axis ({field.name}): {field.description} "
                f"· X axis ({second_field.name}): {second_field.description}"
            )
        else:
            measure_line = f"What it measures: {field.description}"
            if field.direction and not field.categories:
                measure_line += f" Scale: {field.direction}"
        footer_parts = [measure_line]
        if has_gaps and dataset_obj.gap_note:
            footer_parts.append(dataset_obj.gap_note)
        if has_eu:
            footer_parts.append(dataset_obj.eu_note)
        image_script = image_export_script(export_title, " · ".join(footer_parts), "data-visualisation-lab-chart")
        zoom_script = chart_zoom_script("{plot_id}", view)
        regression_context = None
        if fit:
            r_squared = (
                "R² is undefined because the vertical indicator has the same value for all included countries."
                if fit.r_squared is None else
                f"R² = {fit.r_squared:.3f}. The line accounts for {fit.r_squared:.1%} of the "
                "variation in the vertical indicator across the countries shown."
            )
            regression_context = ui.div(
                ui.h3("Reading the regression line"),
                ui.p(f"{len(plotted)} countries have values for both indicators in {period}."),
                ui.p(
                    f"Slope = {fit.slope:.3g}. For every 1-unit increase on the horizontal axis, "
                    f"the fitted value on the vertical axis changes by {fit.slope:.3g} units."
                ),
                ui.p(r_squared),
                ui.p("This describes an association across countries in one year. A strong fit alone cannot establish causation."),
                class_="lab-regression",
            )
        elif show_regression:
            regression_context = ui.p(
                "A regression line needs at least three countries with values for both indicators "
                "and variation on the horizontal axis.", role="status", class_="lab-caption",
            )
        zoomable = view != "compare" or bar_mode == "year"
        return ui.TagList(
            ui.div(
                export_controls("Download chart (PNG)", "download_chart_values"),
                ui.div(
                    ui.HTML(fig.to_html(
                        include_plotlyjs=False, full_html=False,
                        config={
                            "displayModeBar": zoomable,
                            "displaylogo": False,
                            "responsive": True,
                            "scrollZoom": zoomable,
                            "modeBarButtons": [["zoom2d", "pan2d", "zoomIn2d", "zoomOut2d", "resetScale2d"]],
                        },
                        post_script=image_script + zoom_script,
                    )),
                    role="group",
                    aria_label=f"{export_title}. Exact values are available under See the chart values.",
                ),
                regression_context,
                ui.p(
                    "Drag a box or scroll to zoom into clustered points; double-click or press Reset axes to zoom out.",
                    class_="lab-caption",
                ) if zoomable else None,
                ui.p(dataset_obj.gap_note, class_="lab-caption") if (has_gaps and dataset_obj.gap_note) else None,
                ui.p(dataset_obj.eu_note, class_="lab-caption") if has_eu else None,
                ui.p(measure_line, class_="lab-caption"),
                class_="lab-chart-export",
            ),
            ui.p(f"No values for {', '.join(missing)} in this selection.", role="status") if missing else None,
        )

    @render.download_button(filename="lab-chart-values.csv", media_type="text/csv", encoding="utf-8-sig")
    def download_chart_values():
        code, field = indicator()
        dataset = active()
        data = rows().copy()
        if field.categories:
            data["category"] = data["value"].map(field.display_value)
        data["indicator"] = field.variable_code or code
        data["indicator_name"] = field.name
        if "second" in data:
            second = second_indicator()
            second_field = dataset.indicators[second]
            data["second_indicator"] = second_field.variable_code or second
            data["second_indicator_name"] = second_field.name
        data["dataset"] = dataset.name
        data["dataset_status"] = dataset.status
        data["source"] = dataset.source
        data["source_url"] = dataset.source_url
        if active_key().startswith("upload_"):
            data = data.map(spreadsheet_safe)
        yield data.to_csv(index=False)

    @render.ui
    def chart_guide():
        _, field = indicator()
        view = chart_view()
        if field.categories and view in ALL_COUNTRY_VIEWS:
            title = "Choose a chart for categories"
            reading = "This indicator assigns each country to a category."
            use = "Choose the line view to follow category changes over time or the one-year view to compare countries."
        elif view in ALL_COUNTRY_VIEWS:
            title, reading, use = {
                "scatter": ("How to read this scatter plot", "Each dot represents a country with both indicator values in the selected year.",
                            "Use it to see whether two indicators vary together across countries. Turn on linear regression to see how well a straight line describes the pattern."),
                "histogram": ("How to read this histogram", "Each bar counts how many countries fall within a range of values in the selected year.",
                              "Use it to see where values cluster and how spread out they are."),
                "box": ("How to read this box plot", "The box covers the middle half of the values, and the line marks the median.",
                        "Use it to see the typical value, spread, and unusually high or low observations."),
                "heatmap": ("How to read this heatmap", "Rows are countries, columns are years, and darker cells mark higher values.",
                            "Use it to spot patterns across countries and years. Blank cells have no observation."),
            }[view]
        elif field.categories:
            title = "How to read this category chart"
            reading = "Each dot marks a country's category. Read the category labels on the vertical axis."
            use = "Use Over time to see when classifications changed, or One year to compare countries in the same year."
        elif view == "trend":
            title = "How to read this line chart"
            reading = "Read left to right to follow each country's score. Markers show the recorded years. When comparing countries, each country has its own color, line style, and marker shape."
            use = "Use a line chart to see changes over time and compare how trends move."
        else:
            title = "How to read this bar chart"
            if bar_x_mode() == "year":
                reading = "Each group of bars shows up to 10 recent years from your selected range so you can compare countries year by year."
                use = "Use the Year range slider to focus on earlier or narrower years, or switch X axis to Country (one year)."
            else:
                reading = "Each bar shows one country's score in the latest available year within your selected range."
                use = "Use a bar chart to compare values from the same year, or switch X axis to Year (across years) in multi-year datasets."
        return ui.div(
            ui.tags.section(
                ui.h3(f"What does {field.name.lower()} measure?"),
                ui.p(field.description),
                ui.div(
                    ui.tags.strong("How to interpret the values"),
                    ui.p(field.direction),
                    class_="lab-guide-note",
                ) if field.direction else None,
                class_="lab-guide-card lab-guide-indicator",
            ),
            ui.tags.section(
                ui.h3(title),
                ui.p(reading),
                ui.div(
                    ui.tags.strong("When to use it"),
                    ui.p(use),
                    class_="lab-guide-note",
                ),
                class_="lab-guide-card lab-guide-chart",
            ),
            class_="lab-guide",
        )

    @render.ui
    def data_details():
        dataset = active()
        _, field = indicator()
        data = rows()
        columns = ["Country", "Year", field.name]
        if "second" in data:
            columns.append(dataset.indicators[second_indicator()].name)
        return ui.TagList(
            ui.tags.details(
                ui.tags.summary("About the data"),
                ui.p(dataset.source),
                ui.p(dataset.note),
                ui.p(ui.tags.a("Visit the original source", href=dataset.source_url)) if dataset.source_url else None,
                ui.p(ui.tags.a("Read the official codebook", href=dataset.codebook_url)) if dataset.codebook_url else None,
            ),
            ui.tags.details(
                ui.tags.summary("See the chart values"),
                ui.div(
                    ui.tags.table(
                        ui.tags.thead(ui.tags.tr(*(ui.tags.th(col, scope="col") for col in columns))),
                        ui.tags.tbody(*(
                            ui.tags.tr(
                                ui.tags.td(country), ui.tags.td(year), ui.tags.td(field.display_value(score)),
                                *(ui.tags.td(dataset.indicators[second_indicator()].display_value(v)) for v in extra),
                            )
                            for country, year, score, *extra in data.itertuples(index=False, name=None)
                        )),
                    ),
                    class_="lab-values", tabindex="0", role="region", aria_label="Chart values table",
                ) if not data.empty else ui.p("No rows in this selection."),
            ),
        )

    @render.ui
    def dictionary():
        dataset = active()
        search_terms = (input.dictionary_search() if "dictionary_search" in input else "").casefold().split()
        table = dictionary_table(dataset)
        if dataset.reference_dictionary is None and not any(field.group for field in dataset.indicators.values()):
            table = table.loc[:, list(DICTIONARY_COLUMNS[1:4])]
        entries = list(table.itertuples(index=False, name=None))
        matches = [row for row in entries if all(term in " ".join(row).casefold() for term in search_terms)]
        entry_type = "entries" if dataset.reference_dictionary is not None else "indicators"
        return ui.TagList(
            ui.p(dataset.dictionary_note, class_="lab-caption") if dataset.dictionary_note else None,
            ui.p(
                f"{len(matches)} of {len(entries)} {entry_type} in {dataset.name}",
                role="status", class_="lab-caption",
            ),
            ui.div(
                ui.tags.table(
                    ui.tags.thead(ui.tags.tr(*(ui.tags.th(column, scope="col") for column in table.columns))),
                    ui.tags.tbody(*(
                        ui.tags.tr(*(ui.tags.td(cell) for cell in row))
                        for row in matches
                    )),
                ),
                class_="lab-dictionary-table", tabindex="0", role="region",
                aria_label="Indicator definitions",
            ) if matches else ui.p("No matching indicators."),
        )

    @render.download_button(
        filename=lambda: f"{input.dataset()}_data_dictionary.csv",
        media_type="text/csv",
        encoding="utf-8-sig",
    )
    def download_dictionary():
        table = dictionary_table(active())
        if active_key().startswith("upload_"):
            table = table.map(spreadsheet_safe)
        yield table.to_csv(index=False)
