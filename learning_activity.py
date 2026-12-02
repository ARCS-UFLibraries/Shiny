"""The lab's first guided classroom activity."""
from shiny import reactive, ui

DATASET = "vdem"
INDICATOR = "v2x_polyarchy"
COUNTRIES = ("Poland", "Hungary")
YEARS = (2010, 2024)


def activity_ui():
    return ui.tags.details(
        ui.tags.summary("Guided activity: Electoral democracy in Poland and Hungary"),
        ui.p("How did electoral democracy change in Poland and Hungary between 2010 and 2024?"),
        ui.tags.ol(
            ui.tags.li("Load the chart and read the indicator definition below it. Hover over each line to find values in 2010 and 2024."),
            ui.tags.li("Open the map to compare both countries with the rest of Europe in 2024. Change the year to 2010 and check what looks different."),
            ui.tags.li("Write a claim about how the trends differed. Support it with values from both countries and identify one limitation."),
        ),
        ui.p("What other evidence would you need to explain why the scores changed?", class_="lab-caption"),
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
            "compare_country": COUNTRIES[1],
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
