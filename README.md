# Seattle Airbnb Spatial Price Analysis

**For the full analysis, detailed results and executable code, please see the main notebook: [seattle_airbnb_spatial_price_analysis.ipynb](notebooks/seattle_airbnb_spatial_price_analysis.ipynb).**

This project analyses Seattle Airbnb nightly prices using spatial statistics, natural language processing, and machine learning. It asks whether prices are spatially clustered, compares predictive models for log nightly price, uses SHAP to interpret the selected model, and tests whether spatial autocorrelation remains in out-of-fold residuals. The analysis is predictive and associational: it describes price patterns and model behaviour, but it does not estimate causal effects.

![Spatial distribution of Seattle Airbnb log price](outputs/figures/spatial_log_price_labels.png)

The map shows listing-level log prices across Seattle and gives a first view of where higher and lower nightly prices are concentrated.

## Overview

Short-term rental prices are shaped by property characteristics, host behaviour, reviews, neighbourhood context and location. This notebook combines descriptive analysis, spatial autocorrelation statistics, predictive modelling and residual diagnostics to examine these factors in the Seattle Airbnb Open Data dataset.

The final analysis sample contains **3,818 listings** across **87 neighbourhoods**. Prices are analysed as nightly price in USD and as `log(price)` for modelling.

## Research Questions

1. How are Seattle Airbnb prices distributed across listings and neighbourhoods?
2. Do listing prices show global and local spatial clustering?
3. Which listing, review and location features provide the strongest predictive information?
4. Does spatial autocorrelation remain in out-of-fold model residuals?

## Key Findings

- The mean nightly price is **127.98 USD** and the median is **100.00 USD**, showing a right-skewed price distribution.
- Prices show statistically significant but moderate positive spatial autocorrelation: Global Moran's I is **0.183** with a permutation p-value of **0.001**.
- Local Moran's I highlights High-High clusters in central areas, especially **Belltown** and **Central Business District**.
- **XGBoost** gives the strongest predictive performance. Under neighbourhood GroupKFold it reaches RMSE **0.296** and R^2 **0.716** on log price.
- SHAP highlights review timing, listing capacity, bedrooms, bathrooms and coordinates as important predictors in the selected model.
- Residual Moran's I falls to **0.062** for GroupKFold out-of-fold residuals, but remains statistically significant, so some spatial structure is still not captured by the current predictors.

## Key Visualisations

<p align="center">
  <img src="outputs/figures/lisa_cluster_map_labels.png" width="48%" alt="LISA cluster map">
  <img src="outputs/figures/model_cv_comparison.png" width="48%" alt="Model comparison by validation design">
</p>

The LISA map identifies local price clusters and spatial outliers. The model comparison plot shows how predictive performance changes between shuffled KFold and neighbourhood GroupKFold validation.

<p align="center">
  <img src="outputs/figures/shap_beeswarm_selected_model.png" width="48%" alt="SHAP beeswarm for the selected model">
  <img src="outputs/figures/residual_spatial_map.png" width="48%" alt="GroupKFold out-of-fold residual map">
</p>

The SHAP plot summarises how the selected model uses its features. The residual map shows where prediction errors remain spatially patterned.

Interactive map files are also generated locally:

- [Interactive price map](outputs/maps/interactive_price_map.html)
- [Interactive LISA cluster map](outputs/maps/interactive_lisa_cluster_map.html)

## Methods

The workflow follows this sequence:

```text
Data preparation
-> Descriptive and spatial exploration
-> Predictive modelling
-> SHAP interpretation
-> Spatial residual diagnostics
-> Exploratory local modelling
```

Main methods include:

- price cleaning and `log(price)` transformation;
- descriptive price comparisons by room type, property type and neighbourhood;
- VADER review sentiment and a small keyword summary;
- 8-nearest-neighbour spatial weights;
- Global Moran's I and Local Moran's I / LISA;
- Linear Regression, Ridge, Random Forest and XGBoost;
- shuffled KFold and neighbourhood GroupKFold validation;
- SHAP interpretation for the selected model;
- Moran's I on GroupKFold out-of-fold residuals;
- exploratory geographically weighted regression (GWR).

## Repository Structure

```text
.
|-- data/
|   `-- raw/
|       |-- calendar.csv
|       |-- data_columns.txt
|       |-- listings.csv
|       `-- reviews.csv
|-- notebooks/
|   `-- seattle_airbnb_spatial_price_analysis.ipynb
|-- outputs/
|   |-- figures/
|   |-- maps/
|   |-- tables/
|   `-- seattle_airbnb_spatial_price_analysis.html
|-- src/
|   `-- seattle_airbnb_analysis.py
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## How to Run

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

Install packages:

```bash
pip install -r requirements.txt
```

Place the Kaggle source files in `data/raw/`:

```text
data/raw/listings.csv
data/raw/reviews.csv
data/raw/calendar.csv
```

Then launch Jupyter and run the notebook from top to bottom:

```bash
jupyter notebook notebooks/seattle_airbnb_spatial_price_analysis.ipynb
```

The notebook creates the `outputs/figures/`, `outputs/tables/` and `outputs/maps/` files used by the analysis.

## Data Source and Licence

The analysis uses the [Seattle Airbnb Open Data](https://www.kaggle.com/datasets/airbnb/seattle) dataset available on Kaggle. The dataset page labels the data as **CC0: Public Domain**.

The raw CSV files are currently stored in `data/raw/` for local reproducibility. 

The CC0 data licence applies to the dataset. 

## Limitations

- The analysis is cross-sectional and does not support causal claims.
- Listing, review and calendar variables may not refer to exactly the same time window.
- Neighbourhood GroupKFold reduces one form of spatial leakage but is not full spatial cross-validation.
- LISA uses multiple local tests, so local cluster labels should be interpreted cautiously.
- SHAP values explain model predictions, not causal effects.
- GWR is exploratory and sensitive to bandwidth choice, collinearity and sample design.
- The analysis does not include external transport, point-of-interest, accessibility or event-demand variables.

## References and Acknowledgements

Academic references are listed in the notebook. The project uses open-source Python packages including pandas, GeoPandas, PySAL, scikit-learn, XGBoost, SHAP, Folium and mgwr.
