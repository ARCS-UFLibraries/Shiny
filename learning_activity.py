"""The lab's first guided classroom activity."""
from shiny import reactive, ui

DATASET = "vdem"
INDICATOR = "v2x_libdem"
COUNTRIES = ("Poland", "Hungary")
YEARS = (1989, 2025)


def activity_ui():
    return ui.tags.details(
        ui.tags.summary("Guided activity: Liberal democracy in Poland and Hungary"),
        ui.p("How did liberal democracy change in Poland and Hungary between 1989 and 2025?"),
        ui.tags.ol(
            ui.tags.li("Load the chart and read the indicator definition below it. Hover over each line to find values in 1989, around peak democratization, and in 2025."),
            ui.tags.li("Open the map to compare both countries with the rest of Europe in 2025. Change the year to 1989 or 2010 and check what looks different."),
            ui.tags.li("Write a claim about how the trends differed—including court capture, media constraints, and rule-of-law shifts. Support it with values from both countries and identify one limitation."),
        ),
        ui.p("Why might liberal democracy shift earlier or more sharply than electoral democracy alone?", class_="lab-caption"),
        ui.div(
            ui.input_action_button("launch_activity_chart", "Load activity chart", class_="btn-primary"),
            ui.input_action_button("launch_activity_map", "Compare on Europe Map"),
            class_="lab-activity-actions",
        ),
        class_="lab-activity",
    )


def activity_server(input, chart_preset, map_preset):
    @reactive.effect
    @reactive.event(input.launch_activity_chart)
    def open_chart():
        chart_preset.set((DATASET, {
            "country": COUNTRIES[0],
            "compare_country": (COUNTRIES[1],),
            "indicator": INDICATOR,
            "years": YEARS,
        }))
        ui.update_select("dataset", selected=DATASET)
        ui.update_select("view", selected="trend")

    @reactive.effect
    @reactive.event(input.launch_activity_map)
    def open_map():
        map_preset.set((DATASET, INDICATOR, YEARS[-1]))
        ui.update_select("map_dataset", selected=DATASET)
        ui.update_navset("lab_page", selected="map")
