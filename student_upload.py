"""Session-scoped CSV uploads for the lab."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from shiny import reactive, render, ui

from europe_map import COUNTRY_CODES, COUNTRY_MARKERS
from student_explorer import Dataset, Indicator


MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 20000
MAX_COLUMNS = 60
MAX_CATEGORIES = 20


def read_upload(file, upload_root):
    if not isinstance(file, dict) or not isinstance(file.get("datapath"), str):
        raise ValueError("Choose a CSV using the file picker.")
    path = Path(file["datapath"]).resolve()
    if not path.is_relative_to(upload_root) or path.suffix.lower() != ".csv":
        raise ValueError("Choose a CSV using the file picker.")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Use a CSV file that is 5 MB or smaller.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        headers = [heading.strip() for heading in next(csv.reader(stream), [])]
        if not 2 <= len(headers) <= MAX_COLUMNS or "" in headers or len(set(headers)) != len(headers):
            raise ValueError("Use 2 to 60 unique, nonblank column headers.")
        stream.seek(0)
        frame = pd.read_csv(stream, dtype=str, nrows=MAX_ROWS + 1)
    if frame.empty or len(frame) > MAX_ROWS:
        raise ValueError("Use a CSV with 1 to 20,000 data rows.")
    frame.columns = headers
    frame = frame.apply(lambda column: column.str.strip().replace("", pd.NA))
    return frame


def build_upload(frame, country_column, year_column, name, dictionary=None):
    if country_column == year_column:
        raise ValueError("Choose different columns for Country and Year.")
    country = frame[country_column].astype("string")
    year = pd.to_numeric(frame[year_column], errors="coerce")
    if country.isna().any() or year.isna().any() or not (year.between(1, 9999) & year.mod(1).eq(0)).all():
        raise ValueError("Every row needs a country name and a whole-number year from 1 to 9999.")
    # Reuse the map's country labels when the upload uses an ISO code or a case variant.
    aliases = {country.casefold(): country for country in (*COUNTRY_CODES, *COUNTRY_MARKERS)}
    aliases.update({code.casefold(): country for country, code in COUNTRY_CODES.items()})
    aliases.update({"xkx": "Kosovo", "mlt": "Malta", "and": "Andorra", "lie": "Liechtenstein",
                    "mco": "Monaco", "smr": "San Marino", "vat": "Vatican City",
                    "turkey": "Türkiye", "czech republic": "Czechia", "uk": "United Kingdom"})
    country = country.map(lambda value: aliases.get(value.casefold(), value))
    values = pd.DataFrame({"country": country, "year": year.astype(int)})
    if values.duplicated(["country", "year"]).any():
        raise ValueError("Use one row per country and year. Combine repeated observations before uploading.")
    descriptions = {}
    if dictionary is not None:
        if not {"column_name", "description"}.issubset(dictionary.columns):
            raise ValueError("The optional dictionary needs column_name and description columns.")
        descriptions = dictionary.dropna(subset=["column_name", "description"]).set_index("column_name")["description"].to_dict()
    fields = {}
    skipped = []
    for column in frame.drop(columns=[country_column, year_column]):
        series = frame[column]
        present = series.dropna()
        if present.empty:
            skipped.append(column)
            continue
        numeric = pd.to_numeric(series, errors="coerce")
        clean = present.unique().tolist()
        code = f"indicator_{len(fields) + 1}"
        if numeric.notna().sum() == len(present) and np.isfinite(numeric.dropna()).all():
            categories = None
            data = numeric
        elif numeric.notna().any() or len(clean) > MAX_CATEGORIES:
            skipped.append(column)
            continue
        else:
            labels = sorted(clean)
            data = series.map({label: i for i, label in enumerate(labels)})
            categories = {str(i): label for i, label in enumerate(labels)}
        values[code] = data
        fields[code] = Indicator(
            name=column, description=descriptions.get(column, "No description was supplied."),
            group="Uploaded indicators", categories=categories, variable_code=column,
        )
    if not fields:
        raise ValueError("Include at least one numeric or categorical indicator column.")
    countries = sorted(values["country"].unique())
    return Dataset(
        name=name, source="Student CSV upload", source_url="", status="Uploaded data",
        note="Country-year data provided in this session.",
        default_country=countries[0], indicators=fields, values=values.sort_values("year"),
        countries=countries, years=sorted(values["year"].unique().tolist()),
    ), skipped


def upload_ui():
    return ui.tags.main(
        ui.div(
            ui.h1("Upload Data"),
            ui.p("Explore your own data in Chart Explorer and Europe Map. Both views can download a PNG and a CSV of the values."),
            class_="lab-intro",
        ),
        ui.div(
            ui.p("Upload a CSV with one row per country and year. Put each indicator in its own column."),
            ui.input_file("student_file", "Dataset CSV", accept=[".csv"], multiple=False),
            ui.input_file("student_dictionary", "Data dictionary CSV (optional)", accept=[".csv"], multiple=False),
            ui.tags.a("Download dictionary template", href="data_dictionary_template.csv", download=True),
            ui.output_ui("upload_columns"),
            ui.input_action_button("load_student_data", "Use this dataset", class_="btn-primary"),
            ui.output_ui("upload_status"),
            ui.p("The upload is available in this session. Europe Map uses European country names and supported three-letter codes.",
                 class_="lab-caption"),
            class_="lab-chart-card lab-upload",
        ),
    )


def upload_server(input, built_in, uploaded, session):
    # Shiny creates a private temporary upload directory for each session.
    upload_root = Path(session._file_upload_manager._basedir).resolve()
    status = reactive.Value(None)
    version = 0

    @reactive.calc
    def data_file():
        files = input.student_file()
        if not files:
            return None, None, None
        try:
            return read_upload(files[0], upload_root), Path(files[0].get("name") or "My dataset").stem, None
        except (ValueError, OSError) as error:
            return None, None, str(error)

    @render.ui
    def upload_columns():
        frame, _, error = data_file()
        if error:
            return ui.p(error, role="alert")
        if frame is None:
            return None
        headers = list(frame.columns)
        canonical = {header.casefold(): header for header in headers}
        country = next((canonical[name] for name in ("country", "country_name", "nation", "geo") if name in canonical), headers[0])
        year = next((canonical[name] for name in ("year", "time", "date") if name in canonical), headers[1])
        return ui.div(
            ui.input_select("upload_country", "Country column", headers, selected=country),
            ui.input_select("upload_year", "Year column", headers, selected=year),
            class_="lab-controls",
        )

    @reactive.effect
    @reactive.event(input.load_student_data)
    def load():
        nonlocal version
        frame, name, error = data_file()
        if frame is None:
            status.set((False, error or "Choose a dataset CSV first."))
            return
        if "upload_country" not in input or "upload_year" not in input:
            return
        files = input.student_dictionary()
        try:
            dictionary = read_upload(files[0], upload_root) if files else None
            dataset, skipped = build_upload(frame, input.upload_country(), input.upload_year(), name, dictionary)
        except (ValueError, OSError, KeyError) as error:
            status.set((False, str(error)))
            return
        old = uploaded()
        version += 1
        key = f"upload_{version}"
        uploaded.set((key, dataset))
        choices = {name: item.name for name, item in built_in.items()}
        choices[key] = f"My data: {dataset.name}"
        ui.update_select("dataset", choices=choices, selected=key)
        map_choice = input.map_dataset()
        if old and map_choice == old[0]:
            map_choice = key
        ui.update_select("map_dataset", choices=choices, selected=map_choice)
        message = f"Loaded {len(dataset.values):,} rows, {len(dataset.countries)} countries and {len(dataset.indicators)} indicators."
        if skipped:
            message += f" Skipped empty, mixed-type or high-cardinality columns: {', '.join(skipped)}."
        status.set((True, message))
        ui.update_navset("lab_page", selected="explorer")

    @reactive.effect
    @reactive.event(input.open_uploaded_charts)
    def open_uploaded_charts():
        current = uploaded()
        if current:
            ui.update_select("dataset", selected=current[0])
            ui.update_navset("lab_page", selected="explorer")

    @render.ui
    def upload_status():
        result = status()
        return ui.TagList(
            ui.p(result[1], role="status" if result[0] else "alert") if result else None,
            ui.input_action_button("open_uploaded_charts", "Open my charts and downloads") if uploaded() else None,
        )
