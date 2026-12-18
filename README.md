---
title: Data Visualisation Lab
colorFrom: blue
colorTo: orange
sdk: docker
app_port: 7860
pinned: false
---

# Data Visualisation Lab

Explore how indicators change across European countries. The lab opens with Sweden's electoral democracy trend. Switch among the V-Dem, ESS, EIGE, UNDP, and Eurostat datasets, choose an indicator, and optionally compare up to five countries together. The year slider stays visible, including in datasets with a single comparison year. Open **Data dictionary** to search definitions by indicator name, code, or keyword, or download the dictionary as a CSV.

Open **Guided activity** in Chart Explorer to investigate liberal democracy in Poland and Hungary from 1989 to 2025. The activity loads the selected chart and the 2025 Europe Map inside the lab. Use **Download chart (PNG)** for an image with its source citation and **Download values (CSV)** for readings, indicator names, and dataset provenance.

## Run locally

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m shiny run --reload --launch-browser app.py
```

On Windows with the existing virtual environment, run `./.venv/Scripts/python.exe -m shiny run --launch-browser app.py`.

Use **Over time** to see the pattern within the selected years. **One year** compares the countries in the latest available year within that range. Regime classification indicators use labelled dots to show their categories. Indicator definitions, source information, and chart values appear below the visualisation.

Use **Europe Map** to compare an indicator across countries in a single dataset year. Each country with data has a dot. Hover for the value or select the dot to open its chart. Scroll or use the map controls to zoom, and drag to pan. Browse available years with the slider or choose a specific year from the dropdown. Country values and downloads are beside the map on desktop and below it on narrow screens. The app serves a local copy of Plotly's [Europe boundary geometry](https://cdn.plot.ly/europe_50m.json).

Use **Upload Data** to open a CSV with one row per country and year and one column per indicator. Select the country and year columns and optionally add a dictionary with `column_name` and `description` columns. Uploads are available in Chart Explorer and Europe Map for the current session. The file limit is 5 MB, with up to 20,000 rows and 60 columns.

Scatter plots compare two numeric indicators across countries in one year. Histograms and box plots show the spread of an indicator in one year. Heatmaps show an indicator across countries and years in the selected range.

## V-Dem data

`data/vdem_v16_europe_1900_2025.csv` contains 31 indicators and 4,188 country-year records across 44 coding units. It includes the EU countries, other European and historical units covered by V-Dem, and Georgia and Türkiye for the worksheet comparisons. It retains the V-Dem country name, country code, and calendar year. The dates and indicators were selected from the official file, and missing values remain blank.

Source citation is Coppedge, Michael, et al. (2026). *V-Dem Country-Year Dataset v16*. Varieties of Democracy Project. [Dataset DOI](https://doi.org/10.23696/vdemds26) · [Official codebook](https://www.v-dem.net/documents/70/codebook_v16.pdf) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Additional European datasets

- **EIGE Gender Equality Index.** The 2026 edition covers all 27 EU countries. It has the overall index, six domain scores, and the default published values of the 27 underlying indicators. The edition year can differ from the observation year of the underlying data. Source tables are [index and domain scores](https://dgs-p.eige.europa.eu/data/view?code=index__index_scores) and [underlying indicators](https://dgs-p.eige.europa.eu/data/view?code=index__index_indics).
- **UNDP Human Development Index.** The Europe subset includes 45 countries and eight published observation years from 1990 to 2025. Blank values preserve gaps in the source. Figures come from [Human Development Report 2026, Statistical Annex Table 2](https://hdr.undp.org/sites/default/files/2026_HDR/HDR26_Statistical_Annex_HDI_Trends_Table.pdf), under [CC BY 3.0 IGO](https://hdr.undp.org/copyright-and-terms-use).
- **Eurostat Employment and Unemployment.** The 2025 comparison covers the 27 EU countries, Norway and Switzerland. The rates come from [Key figures on Europe, 2026 edition](https://ec.europa.eu/eurostat/documents/15216629/23964567/KS-01-26-035-EN-N.pdf/f922271a-da8c-3d8e-30a0-daa5843b6a75?t=1786446379795). Employment is a share of the population aged 20–64. Unemployment is a share of the labour force aged 15–74.

## Add or replace a dataset

The ESS dictionary lists the workbook's survey questions, modules and controls. The bundled ESS charts use a separate four-indicator practice CSV.

Put the CSV in `data/` and add or update an entry in `data/explorer_catalog.json`. Each entry supplies the file, country and year column names, a default country, source information, and the numeric indicator columns to expose with their display names and descriptions. The optional `group` and `direction` fields populate the dictionary. Use `scale` for chart bounds or `categories` to map category codes to labels.

Use one row per country and year, with whole-number calendar years and numeric indicator values. Leave unavailable indicator values blank. The explorer reads the countries and year range from the file at startup, so restart the app after changing the catalog or data.

## Previous workspace

The earlier workspace, including its advanced tools, CSV upload, and StoryMaps, is available locally through `python -m shiny run legacy_app.py`. The default app and existing deployment commands serve the Europe explorer.
