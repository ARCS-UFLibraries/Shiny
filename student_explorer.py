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

    def display_value(self, value):
        if pd.isna(value):
            return "Missing"
        if self.categories:
            return self.categories[str(int(value))]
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


COLORS = ("#355070", "#a44200")
SERIES_SYMBOLS = ("circle", "diamond")
SERIES_DASHES = ("solid", "dash")
SERIES_PATTERNS = ("", "/")
VIEWS = {
    "trend": "Line · over time", "compare": "Bar · one year", "scatter": "Scatter plot",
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


def image_export_script(title, source, filename, minimum_height=560, plot_id="{plot_id}", controls_id=None):
    title_js, source_js = (
        json.dumps(escape(value)).replace("<", "\\u003c")
        for value in (title, f"Source: {source}")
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
                    {{text: {source_js}, x: 0, y: 0, xref: "paper", yref: "paper",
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
        countries = sorted(frame["country"].unique())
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
        )
    if not catalog:
        raise ValueError("Add at least one dataset to explorer_catalog.json.")
    return catalog


def indicator_options(dataset):
    groups = {}
    for code, field in dataset.indicators.items():
        label = f"{field.name} ({code})" if field.group and not field.variable_code else field.name
        groups.setdefault(field.group, {})[code] = label
    return groups if any(groups) else groups[""]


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


def build_chart(rows, countries, years, indicator, trend):
    fig = go.Figure()
    for country, color, symbol, dash, pattern in zip(countries, COLORS, SERIES_SYMBOLS, SERIES_DASHES, SERIES_PATTERNS):
        values = rows.loc[rows["country"] == country, ["year", "value"]].set_index("year")
        values = values.reindex(years)["value"]
        numbers = [None if pd.isna(value) else value for value in values]
        if indicator.categories:
            fig.add_scatter(
                x=years if trend else [country], y=numbers, name=country,
                mode="markers", marker={"color": color, "size": 8, "symbol": symbol},
                text=[indicator.display_value(value) for value in values],
                hovertemplate="%{x}: %{text}<extra>%{fullData.name}</extra>",
            )
        elif trend:
            fig.add_scatter(
                x=years, y=numbers, name=country, mode="lines+markers",
                line={"color": color, "width": 3, "dash": dash},
                marker={"size": 6, "symbol": symbol},
                hovertemplate="%{x}: %{y:.3f}<extra>%{fullData.name}</extra>",
            )
        else:
            fig.add_bar(
                x=[country], y=numbers, name=country,
                marker={"color": color, "pattern": {"shape": pattern, "fgcolor": "#ffffff"}},
                hovertemplate="%{x}: %{y:.3f}<extra></extra>",
            )
    if trend:
        if len(years) <= 8:
            fig.update_xaxes(tickmode="array", tickvals=years)
        else:
            fig.update_xaxes(tickformat="d", nticks=6)
    fig.update_xaxes(automargin=True, fixedrange=True)
    scale = indicator.scale
    if scale and not trend:
        scale = [min(0, scale[0]), max(0, scale[1])]
    fig.update_yaxes(
        gridcolor="#eee3db", zerolinecolor="#eee3db", automargin=True,
        fixedrange=True, range=scale, rangemode=None if trend else "tozero",
    )
    if indicator.categories:
        labels = indicator.categories
        fig.update_yaxes(
            tickmode="array", tickvals=[int(code) for code in labels],
            ticktext=[label.replace(" (", "<br>(") for label in labels.values()],
            range=[-0.5, len(labels) - 0.5], tickfont={"size": 11},
        )
    fig.update_layout(
        template="plotly_white", height=420 if indicator.categories else 370,
        margin={"l": 44, "r": 27, "b": 48, "t": 8},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font={"family": "Manrope, system-ui, sans-serif", "size": 13, "color": "#292a2d"},
        showlegend=trend and len(countries) > 1,
        legend={"orientation": "h", "y": -0.17},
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


def build_comparison_chart(data, field, view, second=None, fit=None):
    figure = go.Figure()
    hover = "%{text}<br>%{x}: %{y}<extra></extra>"
    if view == "scatter":
        figure.add_scatter(
            x=data["second"], y=data["value"], text=data["country"], mode="markers",
            name="Country", hovertemplate=hover, marker={"color": COLORS[0], "size": 9},
        )
        if fit:
            figure.add_scatter(
                x=fit.x_range, y=fit.fitted, name="Linear fit", mode="lines", hoverinfo="skip",
                line={"color": "#6d597a", "width": 3, "dash": "dash"},
            )
        figure.update_xaxes(title=second.name)
        figure.update_yaxes(title=field.name)
    elif view == "heatmap":
        grid = data.pivot(index="country", columns="year", values="value")
        figure.add_heatmap(
            x=grid.columns.tolist(), y=grid.index.tolist(), z=grid.to_numpy(),
            colorscale=[[0, "#eaac8b"], [0.45, "#e56b6f"], [0.72, "#b56576"], [1, "#6d597a"]],
            colorbar={"title": field.name},
            hoverongaps=False, hovertemplate="%{y}<br>%{x}: %{z}<extra></extra>",
        )
        figure.update_xaxes(title="Year", tickformat="d")
        figure.update_yaxes(autorange="reversed")
    elif view == "histogram":
        figure.add_histogram(x=data["value"], marker_color=COLORS[0])
        figure.update_xaxes(title=field.name)
        figure.update_yaxes(title="Number of countries")
    else:
        figure.add_box(
            x=data["value"], text=data["country"], name=field.name,
            boxpoints="all", jitter=0.28, marker_color=COLORS[0],
            hovertemplate="%{text}<br>%{x}<extra></extra>",
        )
        figure.update_xaxes(title=field.name)
        figure.update_yaxes(showticklabels=False)
    figure.update_layout(
        template="plotly_white", height=min(760, 130 + 16 * data["country"].nunique()) if view == "heatmap" else 360,
        margin={"l": 44, "r": 27, "b": 54, "t": 10},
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
                tuple(input[input_id(field)]() or ()) if field == "years" else input[input_id(field)]()
            ) == expected
            for field, expected in requested.items()
        ) and ("years" not in requested or input.view() == "trend"):
            map_selection.set(None)

    @reactive.calc
    def countries():
        primary = value("country", active().default_country)
        second = value("compare_country", "")
        return [primary, second] if second and second != primary else [primary]

    @reactive.calc
    def indicator():
        available = active().indicators
        key = value("indicator", next(iter(available)))
        return key, available[key]

    @reactive.calc
    def bounds():
        years = active().years
        return tuple(map(int, value("years", (years[0], years[-1]))))

    @reactive.calc
    def chart_view():
        selected = "trend" if "years" in handoff() else input.view()
        return "compare" if selected == "trend" and len(active().years) == 1 else selected

    @reactive.effect
    def update_chart_types():
        choices = dict(VIEWS)
        if len(active().years) == 1:
            choices.pop("trend")
        with reactive.isolate():
            selected = chart_view() if "view" in input else next(iter(choices))
        ui.update_select("view", choices=choices, selected=selected if selected in choices else next(iter(choices)))

    @reactive.calc
    def shown_years():
        start, end = bounds()
        years = [year for year in active().years if start <= year <= end]
        return years if chart_view() in {"trend", "heatmap"} else years[-1:]

    @reactive.calc
    def second_choices():
        key, _ = indicator()
        return {code: field.name for code, field in active().indicators.items() if code != key and not field.categories}

    @reactive.calc
    def second_indicator():
        choices = second_choices()
        selected = value("scatter_x", None)
        return selected if selected in choices else next(iter(choices), None)

    @reactive.calc
    def rows():
        dataset = active().values
        key, _ = indicator()
        selected = dataset["year"].isin(shown_years())
        view = chart_view()
        if view not in ALL_COUNTRY_VIEWS:
            selected &= dataset["country"].isin(countries())
        columns = {key: "value"}
        if view == "scatter" and second_indicator():
            columns[second_indicator()] = "second"
        return dataset.loc[selected, ["country", "year", *columns]].rename(columns=columns)

    @render.ui
    def scatter_control():
        if chart_view() != "scatter" or indicator()[1].categories or not second_choices():
            return None
        with reactive.isolate():
            selected = second_indicator()
        with reactive.isolate():
            regression_selected = bool(value("regression", False))
        return ui.TagList(
            ui.input_selectize(
                input_id("scatter_x"), "Horizontal axis indicator", second_choices(),
                selected=selected, width="100%",
            ),
            ui.input_checkbox(input_id("regression"), "Show linear regression", value=regression_selected),
        )

    @render.ui
    def country_indicator():
        dataset = active()
        handoff()
        with reactive.isolate():
            country = countries()[0]
            key, _ = indicator()
        return ui.div(
            ui.panel_conditional(
                "input.view === 'trend' || input.view === 'compare'",
                ui.input_selectize(input_id("country"), "Country", dataset.countries, selected=country, width="100%"),
            ),
            ui.input_selectize(
                input_id("indicator"), "Indicators",
                indicator_options(dataset), selected=key, width="100%",
            ),
            class_="lab-filter-fields",
        )

    @render.ui
    def comparison():
        dataset = active()
        if chart_view() in ALL_COUNTRY_VIEWS:
            return ui.p("All countries with data", class_="lab-caption")
        handoff()
        primary = value("country", dataset.default_country)
        with reactive.isolate():
            selected = value("compare_country", "")
        if selected == primary:
            selected = ""
        return ui.tags.details(
            ui.tags.summary("Change comparison" if selected else "+ Add a country"),
            ui.input_select(
                input_id("compare_country"), "Compare with",
                {"": "No comparison", **{
                    country: country for country in dataset.countries if country != primary
                }},
                selected=selected, width="100%",
            ),
            open=True if selected else None,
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
        heading = field.name if chart_view() in ALL_COUNTRY_VIEWS else f"{field.name} in {' and '.join(selected)}"
        year_label = f"{years[0]} to {years[-1]}" if len(years) > 1 else str(years[0]) if years else ""
        return ui.div(
            ui.h2(heading),
            ui.p(f"{year_label} · {active().status}" if years else active().status, class_="lab-caption"),
        )

    @render.ui
    def chart():
        data = rows()
        _, field = indicator()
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
        if view in ALL_COUNTRY_VIEWS:
            fig = build_comparison_chart(
                data if view == "heatmap" else plotted, field, view,
                active().indicators[second_key] if second_key else None, fit=fit,
            )
        else:
            fig = build_chart(data, countries(), shown_years(), field, view == "trend")
            missing = [country for country in countries() if country not in set(plotted["country"])]
        years = shown_years()
        period = str(years[0]) if years[0] == years[-1] else f"{years[0]} to {years[-1]}"
        title = field.name if view in ALL_COUNTRY_VIEWS else f"{field.name} in {' and '.join(countries())}"
        source = f"{active().source} ({active().status})"
        if active().source_url:
            source += f". {active().source_url}"
        export_title = f"{title} ({period})"
        image_script = image_export_script(export_title, source, "data-visualisation-lab-chart")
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
        return ui.TagList(
            ui.div(
                export_controls("Download chart (PNG)", "download_chart_values"),
                ui.div(
                    ui.HTML(fig.to_html(
                        include_plotlyjs=False, full_html=False,
                        config={"displayModeBar": False, "responsive": True, "scrollZoom": False},
                        post_script=image_script,
                    )),
                    role="group",
                    aria_label=f"{export_title}. Exact values are available under See the chart values.",
                ),
                regression_context,
                ui.p(f"Source: {source}", class_="lab-caption"),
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
            reading = "Read left to right to follow each country's score. Markers show the recorded years. When comparing countries, each country has its own line style and marker shape."
            use = "Use a line chart to see changes over time and compare how trends move."
        else:
            title = "How to read this bar chart"
            reading = "Each bar shows one country's score in the latest available year within your selected range."
            use = "Use a bar chart to compare values from the same year. Move the year slider to change that year."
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
