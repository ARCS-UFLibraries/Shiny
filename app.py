from pathlib import Path

import plotly
from htmltools import HTMLDependency
from shiny import App, reactive, ui

from europe_map import map_server, map_ui
from learning_activity import activity_server
from student_explorer import explorer_server, explorer_ui, load_catalog
from student_upload import upload_server, upload_ui

BASE_DIR = Path(__file__).resolve().parent
catalog = load_catalog(BASE_DIR / "data")

app_ui = ui.page_fluid(
    HTMLDependency(
        "plotly",
        plotly.__version__,
        source={"package": "plotly", "subdir": "package_data"},
        script={"src": "plotly.min.js"},
    ),
    ui.head_content(
        ui.tags.title("Data Visualisation Lab"),
        ui.tags.link(rel="stylesheet", href="student-explorer.css"),
    ),
    ui.div(
        ui.tags.header(
            ui.div(
                ui.span("UF", class_="lab-mark", aria_label="University of Florida"),
                ui.span("Data Visualisation Lab", class_="lab-name"),
                class_="lab-brand",
            ),
            class_="lab-header",
        ),
        ui.navset_tab(
            ui.nav_panel("Chart Explorer", explorer_ui(catalog), value="explorer"),
            ui.nav_panel("Europe Map", map_ui(catalog), value="map"),
            ui.nav_panel("Upload Data", upload_ui(), value="upload"),
            id="lab_page",
        ),
        class_="lab-page",
    ),
    class_="px-0",
)


def server(input, output, session):
    map_selection = reactive.Value(None)
    map_preset = reactive.Value(None)
    uploaded = reactive.Value(None)

    @reactive.calc
    def datasets():
        current = uploaded()
        return {**catalog, current[0]: current[1]} if current else catalog

    explorer_server(input, datasets, map_selection)
    map_server(input, datasets, map_selection, map_preset)
    activity_server(input, map_selection, map_preset)
    upload_server(input, catalog, uploaded, session)


app = App(app_ui, server, static_assets=BASE_DIR / "www")
