"""Reusable functions for the Seattle Airbnb spatial price notebook.

The module keeps repeated data cleaning, spatial statistics, model evaluation
and plotting logic in one place. The notebook remains the main analysis record:
it calls these functions step by step and saves all derived outputs.
"""

from __future__ import annotations

import ast
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import folium
import geopandas as gpd
import libpysal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from esda.moran import Moran, Moran_Local
from libpysal.weights import lag_spatial
from matplotlib.axes import Axes
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.multitest import fdrcorrection
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover - optional dependency in other machines
    XGBRegressor = None


TARGET_COLUMN = "log_price"
PROJECTED_CRS = "EPSG:32610"  # UTM zone 10N; suitable for Seattle distance work.


@dataclass
class SpatialWeightsResult:
    """Container for KNN weights and diagnostics."""

    weights: libpysal.weights.W
    coordinates: np.ndarray
    duplicate_coordinate_count: int


def ensure_directories(paths: Iterable[Path]) -> None:
    """Create output directories if they do not already exist."""

    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def save_table(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Save a table and return it for display in the notebook."""

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Save a figure with consistent resolution and tight bounding boxes."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")


def clean_price(value: Any) -> float:
    """Convert Airbnb currency strings such as '$1,000.00' to floats."""

    if pd.isna(value):
        return np.nan
    return float(re.sub(r"[$,]", "", str(value)))


def parse_percent(value: Any) -> float:
    """Convert strings such as '95%' to 0.95."""

    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if text == "":
        return np.nan
    return float(text.replace("%", "")) / 100.0


def load_data(raw_data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load source CSV files and validate that the expected files exist."""

    required_files = {
        "listings": raw_data_dir / "listings.csv",
        "reviews": raw_data_dir / "reviews.csv",
        "calendar": raw_data_dir / "calendar.csv",
    }
    missing = [str(path) for path in required_files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing source data files. Expected these files: " + ", ".join(missing)
        )

    listings = pd.read_csv(required_files["listings"])
    reviews = pd.read_csv(required_files["reviews"])
    calendar = pd.read_csv(required_files["calendar"])
    return listings, reviews, calendar


def validate_columns(df: pd.DataFrame, required_columns: Iterable[str], table_name: str) -> None:
    """Raise a clear error when a required field is not present."""

    missing = sorted(set(required_columns) - set(df.columns))
    if missing:
        raise KeyError(f"{table_name} is missing required columns: {missing}")


def summarise_sample_step(
    rows: list[dict[str, Any]], step: str, before: int, after: int
) -> None:
    """Append one row to the sample construction summary table."""

    rows.append(
        {
            "Step": step,
            "Records removed": before - after,
            "Records remaining": after,
        }
    )


def aggregate_review_features(
    reviews: pd.DataFrame, reference_date: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Aggregate VADER sentiment and review timing to listing level.

    VADER is used because Airbnb reviews are short user-written texts. Missing
    comments are excluded from sentiment scoring but listings without reviews are
    kept later through feature imputation.
    """

    validate_columns(reviews, ["listing_id", "date", "comments"], "reviews.csv")
    reviews_work = reviews.copy()
    reviews_work["date"] = pd.to_datetime(reviews_work["date"], errors="coerce")
    if reference_date is None:
        reference_date = reviews_work["date"].max()

    comments = reviews_work["comments"].fillna("").astype(str)
    analyser = SentimentIntensityAnalyzer()
    reviews_work["vader_compound"] = comments.map(
        lambda text: analyser.polarity_scores(text)["compound"] if text.strip() else np.nan
    )
    reviews_work["comment_length"] = comments.map(lambda text: len(text.split()) if text.strip() else np.nan)

    grouped = (
        reviews_work.groupby("listing_id")
        .agg(
            vader_mean=("vader_compound", "mean"),
            vader_median=("vader_compound", "median"),
            comment_length_mean=("comment_length", "mean"),
            review_count_from_reviews=("listing_id", "size"),
            first_review_from_reviews=("date", "min"),
            last_review_from_reviews=("date", "max"),
        )
        .reset_index()
    )
    grouped["days_since_last_review"] = (
        reference_date - grouped["last_review_from_reviews"]
    ).dt.days
    return grouped


def aggregate_calendar_features(calendar: pd.DataFrame) -> pd.DataFrame:
    """Create simple availability and weekend price features from calendar.csv."""

    validate_columns(calendar, ["listing_id", "date", "available", "price"], "calendar.csv")
    cal = calendar.copy()
    cal["date"] = pd.to_datetime(cal["date"], errors="coerce")
    cal["calendar_price"] = cal["price"].map(clean_price)
    cal["is_available"] = cal["available"].eq("t").astype(float)
    cal["is_weekend"] = cal["date"].dt.dayofweek.isin([4, 5]).astype(bool)

    grouped = cal.groupby("listing_id").agg(
        calendar_days=("date", "size"),
        availability_rate=("is_available", "mean"),
        calendar_price_mean=("calendar_price", "mean"),
    )
    weekend = cal[cal["is_weekend"]].groupby("listing_id")["calendar_price"].mean()
    weekday = cal[~cal["is_weekend"]].groupby("listing_id")["calendar_price"].mean()
    grouped["weekend_price_premium"] = (weekend - weekday).reindex(grouped.index)
    return grouped.reset_index()


def parse_amenities(value: Any) -> list[str]:
    """Parse the original Airbnb amenities field into a clean list."""

    if pd.isna(value):
        return []
    text = str(value).replace("{", "[").replace("}", "]")
    # The Kaggle file stores quoted comma-separated values in braces.
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(item).strip().strip('"') for item in parsed if str(item).strip()]
    except Exception:
        pass
    return [item.strip().strip('"') for item in str(value).strip("{}").split(",") if item.strip()]


def add_amenity_features(df: pd.DataFrame, selected_amenities: list[str]) -> pd.DataFrame:
    """Add amenity count and selected amenity indicator variables."""

    out = df.copy()
    amenity_lists = out["amenities"].map(parse_amenities)
    out["amenity_count"] = amenity_lists.map(len)
    normalised = amenity_lists.map(lambda items: {item.lower() for item in items})
    for amenity in selected_amenities:
        column = "amenity_" + re.sub(r"[^a-z0-9]+", "_", amenity.lower()).strip("_")
        out[column] = normalised.map(lambda items, a=amenity.lower(): int(a in items))
    return out


def construct_analysis_sample(
    listings: pd.DataFrame,
    review_features: pd.DataFrame,
    calendar_features: pd.DataFrame,
    selected_amenities: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the final listing-level analysis dataset from source tables."""

    required = [
        "id",
        "price",
        "latitude",
        "longitude",
        "room_type",
        "property_type",
        "neighbourhood_cleansed",
        "host_is_superhost",
        "host_identity_verified",
        "instant_bookable",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "amenities",
        "availability_365",
        "number_of_reviews",
        "review_scores_rating",
        "reviews_per_month",
    ]
    validate_columns(listings, required, "listings.csv")

    df = listings.copy()
    rows: list[dict[str, Any]] = []
    summarise_sample_step(rows, "Raw listings", len(df), len(df))

    before = len(df)
    df = df.drop_duplicates(subset=["id"])
    summarise_sample_step(rows, "Drop duplicate listing IDs", before, len(df))

    df["price_numeric"] = df["price"].map(clean_price)
    before = len(df)
    df = df[df["price_numeric"].notna()]
    summarise_sample_step(rows, "Drop missing price", before, len(df))

    before = len(df)
    df = df[df["price_numeric"] > 0]
    summarise_sample_step(rows, "Drop price <= 0", before, len(df))

    before = len(df)
    df = df[df["latitude"].between(-90, 90) & df["longitude"].between(-180, 180)]
    summarise_sample_step(rows, "Drop invalid coordinates", before, len(df))

    before = len(df)
    df = df[df["neighbourhood_cleansed"].notna() & df["room_type"].notna()]
    summarise_sample_step(rows, "Drop missing core categorical fields", before, len(df))

    # Do not remove high prices by default. The log target and robust models are
    # used instead, so the sample table makes this modelling choice explicit.
    summarise_sample_step(rows, "No high-price trimming applied", len(df), len(df))

    df = df.merge(review_features, how="left", left_on="id", right_on="listing_id")
    df = df.merge(calendar_features, how="left", left_on="id", right_on="listing_id", suffixes=("", "_calendar"))
    df = add_amenity_features(df, selected_amenities)

    df["log_price"] = np.log(df["price_numeric"])
    df["host_response_rate_numeric"] = df["host_response_rate"].map(parse_percent)
    df["host_acceptance_rate_numeric"] = df["host_acceptance_rate"].map(parse_percent)
    df["review_scores_rating_100"] = df["review_scores_rating"]
    df["availability_rate"] = df["availability_rate"].fillna(df["availability_365"] / 365.0)
    df["weekend_price_premium"] = df["weekend_price_premium"].fillna(0.0)

    reference_fill = df["days_since_last_review"].max()
    if pd.isna(reference_fill):
        reference_fill = 9999
    df["days_since_last_review"] = df["days_since_last_review"].fillna(reference_fill + 1)
    df["vader_mean"] = df["vader_mean"].fillna(0.0)
    df["vader_median"] = df["vader_median"].fillna(0.0)
    df["comment_length_mean"] = df["comment_length_mean"].fillna(0.0)
    df["review_count_from_reviews"] = df["review_count_from_reviews"].fillna(0)

    sample_table = pd.DataFrame(rows)
    assert (df["price_numeric"] > 0).all(), "All valid prices must be positive when using log(price)."
    return df.reset_index(drop=True), sample_table


def build_variable_dictionary(
    numeric_features: list[str],
    categorical_features: list[str],
    amenity_features: list[str],
) -> pd.DataFrame:
    """Create a compact variable dictionary for the notebook."""

    rows = [
        ("price_numeric", "Target source", "numeric", "Listing nightly price in USD", "Currency string converted to float", "Rows with missing or non-positive price removed"),
        ("log_price", "Target", "numeric", "Natural log of nightly price", "np.log(price_numeric)", "Requires price > 0"),
    ]
    for col in numeric_features:
        role = "Predictor"
        if col in {"latitude", "longitude"}:
            role = "Geographic predictor"
        elif col in {"vader_mean", "comment_length_mean"}:
            role = "Review text predictor"
        rows.append((col, role, "numeric", "Feature used in the prediction pipeline", "Imputed inside CV pipeline", "Median imputation"))
    for col in categorical_features:
        rows.append((col, "Categorical predictor", "category", "Categorical listing or host field", "One-hot encoded inside CV pipeline", "Most frequent imputation"))
    for col in amenity_features:
        rows.append((col, "Amenity predictor", "binary", "Indicator derived from amenities text", "Parsed from amenities list", "0 if absent"))
    return pd.DataFrame(
        rows,
        columns=[
            "Variable",
            "Analysis role",
            "Data type",
            "Definition",
            "Transformation",
            "Missing value handling",
        ],
    )


def build_geodataframe(df: pd.DataFrame) -> gpd.GeoDataFrame:
    """Create a WGS84 GeoDataFrame from listing coordinates."""

    gdf = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    )
    if not gdf.geometry.is_valid.all():
        raise ValueError("Invalid geometries detected in listing point data.")
    return gdf


def create_spatial_weights(gdf_projected: gpd.GeoDataFrame, k: int) -> SpatialWeightsResult:
    """Create row-standardised KNN weights from projected coordinates."""

    coords = np.column_stack([gdf_projected.geometry.x.to_numpy(), gdf_projected.geometry.y.to_numpy()])
    duplicated = pd.DataFrame(coords).duplicated().sum()
    # Deterministic tiny jitter avoids unstable neighbour ties for exact duplicate points.
    if duplicated:
        rng = np.random.default_rng(42)
        coords = coords + rng.normal(0, 0.01, size=coords.shape)
    weights = libpysal.weights.KNN.from_array(coords, k=k)
    weights.transform = "R"
    return SpatialWeightsResult(weights=weights, coordinates=coords, duplicate_coordinate_count=int(duplicated))


def calculate_global_moran(
    values: pd.Series | np.ndarray,
    weights: libpysal.weights.W,
    permutations: int,
    random_state: int,
) -> tuple[Moran, pd.DataFrame]:
    """Calculate Global Moran's I and return a one-row summary table."""

    np.random.seed(random_state)
    moran = Moran(np.asarray(values), weights, permutations=permutations)
    summary = pd.DataFrame(
        [
            {
                "moran_i": moran.I,
                "expected_i": moran.EI,
                "p_sim": moran.p_sim,
                "z_sim": moran.z_sim,
                "permutations": permutations,
            }
        ]
    )
    return moran, summary


def plot_moran_scatter(
    values: pd.Series | np.ndarray,
    weights: libpysal.weights.W,
    title: str,
    xlabel: str,
) -> plt.Figure:
    """Create a Moran scatterplot for a variable and its spatial lag."""

    y = np.asarray(values)
    y_std = (y - y.mean()) / y.std()
    lag = lag_spatial(weights, y_std)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.regplot(x=y_std, y=lag, scatter_kws={"s": 16, "alpha": 0.45}, line_kws={"color": "#c0392b"}, ax=ax)
    ax.axhline(0, color="0.45", linewidth=0.8)
    ax.axvline(0, color="0.45", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel(f"Standardised {xlabel}")
    ax.set_ylabel(f"Spatial lag of {xlabel}")
    return fig


def calculate_lisa(
    gdf: gpd.GeoDataFrame,
    values: pd.Series | np.ndarray,
    weights: libpysal.weights.W,
    permutations: int,
    alpha: float,
    random_state: int,
) -> gpd.GeoDataFrame:
    """Calculate Local Moran's I and add LISA cluster labels to the GeoDataFrame."""

    try:
        lisa = Moran_Local(np.asarray(values), weights, permutations=permutations, seed=random_state)
    except TypeError:
        np.random.seed(random_state)
        lisa = Moran_Local(np.asarray(values), weights, permutations=permutations)

    out = gdf.copy()
    out["local_moran_i"] = lisa.Is
    out["local_moran_p"] = lisa.p_sim
    out["lisa_quadrant"] = lisa.q
    rejected, p_fdr = fdrcorrection(out["local_moran_p"].to_numpy(), alpha=alpha)
    out["local_moran_p_fdr"] = p_fdr
    out["lisa_significant"] = out["local_moran_p"] < alpha
    out["lisa_significant_fdr"] = rejected

    labels = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}
    out["lisa_cluster"] = np.where(
        out["lisa_significant"], out["lisa_quadrant"].map(labels), "Not significant"
    )
    out["lisa_cluster_fdr"] = np.where(
        out["lisa_significant_fdr"], out["lisa_quadrant"].map(labels), "Not significant"
    )
    return out


def summarise_lisa_by_neighbourhood(lisa_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Summarise LISA cluster counts and proportions by neighbourhood."""

    cluster_counts = (
        lisa_gdf.groupby(["neighbourhood_cleansed", "lisa_cluster"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in ["High-High", "Low-Low", "High-Low", "Low-High", "Not significant"]:
        if col not in cluster_counts.columns:
            cluster_counts[col] = 0
    totals = lisa_gdf.groupby("neighbourhood_cleansed").agg(
        listing_count=("id", "size"),
        median_price=("price_numeric", "median"),
    )
    summary = cluster_counts.merge(totals, left_on="neighbourhood_cleansed", right_index=True)
    for col in ["High-High", "Low-Low", "High-Low", "Low-High"]:
        summary[f"{col}_share"] = summary[col] / summary["listing_count"]
    return summary.sort_values(["High-High", "listing_count"], ascending=False).reset_index(drop=True)


def format_lon_lat_axes(ax: Axes) -> None:
    """Make longitude/latitude tick labels readable on compact map figures."""

    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.tick_params(axis="x", labelrotation=25, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Longitude (decimal degrees)", labelpad=8)
    ax.set_ylabel("Latitude (decimal degrees)", labelpad=8)


def plot_lisa_cluster_map(lisa_gdf: gpd.GeoDataFrame, title: str) -> plt.Figure:
    """Plot point-level LISA clusters with neighbourhood labels."""

    colours = {
        "High-High": "#d73027",
        "Low-Low": "#4575b4",
        "High-Low": "#fdae61",
        "Low-High": "#74add1",
        "Not significant": "#d9d9d9",
    }
    fig, ax = plt.subplots(figsize=(10, 8.5))
    for cluster, group in lisa_gdf.groupby("lisa_cluster"):
        ax.scatter(
            group["longitude"],
            group["latitude"],
            s=22 if cluster != "Not significant" else 8,
            alpha=0.8 if cluster != "Not significant" else 0.25,
            c=colours.get(cluster, "grey"),
            label=cluster,
            linewidth=0,
        )
    centroids = (
        lisa_gdf.groupby("neighbourhood_cleansed")
        .agg(longitude=("longitude", "mean"), latitude=("latitude", "mean"), n=("id", "size"))
        .query("n >= 20")
        .reset_index()
    )
    for _, row in centroids.iterrows():
        ax.text(row["longitude"], row["latitude"], row["neighbourhood_cleansed"], fontsize=7, alpha=0.75)
    ax.set_title(title)
    ax.legend(loc="best", frameon=True, fontsize=8)
    ax.set_aspect("equal", adjustable="box")
    format_lon_lat_axes(ax)
    fig.subplots_adjust(bottom=0.14)
    return fig


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Build a leakage-safe preprocessing object for sklearn pipelines."""

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )


def build_model_pipelines(
    numeric_features: list[str],
    categorical_features: list[str],
    simple_numeric_features: list[str],
    simple_categorical_features: list[str],
    random_state: int,
) -> dict[str, Pipeline]:
    """Create benchmark model pipelines with pre-specified parameters."""

    full_preprocessor = build_preprocessor(numeric_features, categorical_features)
    simple_preprocessor = build_preprocessor(simple_numeric_features, simple_categorical_features)
    models: dict[str, Pipeline] = {
        "Naive mean": Pipeline([("model", DummyRegressor(strategy="mean"))]),
        "Simple Ridge baseline": Pipeline(
            [("preprocess", simple_preprocessor), ("model", Ridge(alpha=1.0))]
        ),
        "Linear Regression": Pipeline(
            [("preprocess", full_preprocessor), ("model", LinearRegression())]
        ),
        "Ridge": Pipeline(
            [("preprocess", full_preprocessor), ("model", Ridge(alpha=10.0))]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocess", full_preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=120,
                        min_samples_leaf=3,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    if XGBRegressor is not None:
        models["XGBoost"] = Pipeline(
            [
                ("preprocess", full_preprocessor),
                (
                    "model",
                    XGBRegressor(
                        objective="reg:squarederror",
                        n_estimators=350,
                        learning_rate=0.04,
                        max_depth=4,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=1.0,
                        random_state=random_state,
                        n_jobs=1,
                        verbosity=0,
                    ),
                ),
            ]
        )
    return models


def rmse_scorer(estimator: Pipeline, x_eval: pd.DataFrame, y_eval: pd.Series) -> float:
    """Negative RMSE scorer for sklearn cross_validate."""

    pred = estimator.predict(x_eval)
    return -math.sqrt(mean_squared_error(y_eval, pred))


def dollar_mae_scorer(estimator: Pipeline, x_eval: pd.DataFrame, y_eval: pd.Series) -> float:
    """Approximate dollar-scale MAE after exp back-transformation."""

    pred = estimator.predict(x_eval)
    return -mean_absolute_error(np.exp(y_eval), np.exp(pred))


def evaluate_model_cv(
    models: dict[str, Pipeline],
    x: pd.DataFrame,
    y: pd.Series,
    cv: Any,
    validation_label: str,
    groups: pd.Series | None = None,
) -> pd.DataFrame:
    """Evaluate model pipelines with cross-validation and return mean/std metrics."""

    scoring = {
        "mae_log": "neg_mean_absolute_error",
        "rmse_log": rmse_scorer,
        "r2": "r2",
        "mae_usd_uncorrected": dollar_mae_scorer,
    }
    rows: list[dict[str, Any]] = []
    for name, model in models.items():
        result = cross_validate(
            model,
            x,
            y,
            cv=cv,
            groups=groups,
            scoring=scoring,
            n_jobs=-1 if name not in {"XGBoost"} else 1,
            error_score="raise",
            return_train_score=False,
        )
        rows.append(
            {
                "validation": validation_label,
                "model": name,
                "MAE_log_mean": -result["test_mae_log"].mean(),
                "MAE_log_std": result["test_mae_log"].std(),
                "RMSE_log_mean": -result["test_rmse_log"].mean(),
                "RMSE_log_std": result["test_rmse_log"].std(),
                "R2_mean": result["test_r2"].mean(),
                "R2_std": result["test_r2"].std(),
                "MAE_USD_uncorrected_mean": -result["test_mae_usd_uncorrected"].mean(),
                "MAE_USD_uncorrected_std": result["test_mae_usd_uncorrected"].std(),
            }
        )
    return pd.DataFrame(rows)


def calculate_fold_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate common prediction metrics."""

    return {
        "MAE_log": mean_absolute_error(y_true, y_pred),
        "RMSE_log": math.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "MAE_USD_uncorrected": mean_absolute_error(np.exp(y_true), np.exp(y_pred)),
    }


def plot_model_comparison(results: pd.DataFrame) -> plt.Figure:
    """Plot model RMSE by validation design."""

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=results, x="model", y="RMSE_log_mean", hue="validation", ax=ax)
    ax.set_title("Model comparison by validation design")
    ax.set_xlabel("Model")
    ax.set_ylabel("Mean RMSE on log(price)")
    ax.tick_params(axis="x", rotation=30)
    return fig


def plot_observed_vs_predicted(y_true: pd.Series, y_pred: np.ndarray, title: str) -> plt.Figure:
    """Plot observed versus predicted log prices."""

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=18, alpha=0.45)
    low = min(y_true.min(), y_pred.min())
    high = max(y_true.max(), y_pred.max())
    ax.plot([low, high], [low, high], color="#c0392b", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Observed log(price)")
    ax.set_ylabel("Predicted log(price)")
    return fig


def create_interactive_price_map(gdf: gpd.GeoDataFrame, output_path: Path, sample_size: int = 1500) -> Path:
    """Create a Folium listing price map with an OpenStreetMap background."""

    map_df = gdf.copy()
    if len(map_df) > sample_size:
        map_df = map_df.sample(sample_size, random_state=42)
    m = folium.Map(
        location=[gdf["latitude"].mean(), gdf["longitude"].mean()],
        zoom_start=11,
        tiles="cartodbpositron",
    )
    for _, row in map_df.iterrows():
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=3,
            color="#2b8cbe",
            fill=True,
            fill_opacity=0.55,
            tooltip=(
                f"{row['neighbourhood_cleansed']} | {row['price_numeric']:.0f} USD | "
                f"{row['room_type']}"
            ),
        ).add_to(m)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(output_path)
    return output_path


def create_interactive_lisa_map(lisa_gdf: gpd.GeoDataFrame, output_path: Path) -> Path:
    """Create an interactive LISA cluster map with a basemap."""

    colours = {
        "High-High": "#d73027",
        "Low-Low": "#4575b4",
        "High-Low": "#fdae61",
        "Low-High": "#74add1",
        "Not significant": "#bdbdbd",
    }
    m = folium.Map(
        location=[lisa_gdf["latitude"].mean(), lisa_gdf["longitude"].mean()],
        zoom_start=11,
        tiles="cartodbpositron",
    )
    for _, row in lisa_gdf.iterrows():
        cluster = row["lisa_cluster"]
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=4 if cluster != "Not significant" else 2,
            color=colours.get(cluster, "grey"),
            fill=True,
            fill_opacity=0.75 if cluster != "Not significant" else 0.25,
            tooltip=(
                f"{row['neighbourhood_cleansed']} | {cluster} | "
                f"{row['price_numeric']:.0f} USD | p={row['local_moran_p']:.3f}"
            ),
        ).add_to(m)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(output_path)
    return output_path


def run_exploratory_gwr(
    gdf_projected: gpd.GeoDataFrame,
    variables: list[str],
    target: str,
    sample_size: int,
    random_state: int,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame | None, str]:
    """Run a bounded exploratory GWR analysis.

    GWR is computationally expensive and sensitive to collinearity. This helper
    returns a note if mgwr cannot complete, allowing the notebook to remain
    reproducible while clearly marking the limitation.
    """

    try:
        from mgwr.gwr import GWR
        from mgwr.sel_bw import Sel_BW
        from statsmodels.stats.outliers_influence import variance_inflation_factor
    except Exception as exc:  # pragma: no cover
        return pd.DataFrame(), None, f"GWR skipped because mgwr dependencies are unavailable: {exc}"

    work = gdf_projected.dropna(subset=[target] + variables).copy()
    if len(work) > sample_size:
        work = work.sample(sample_size, random_state=random_state)

    x_raw = work[variables].astype(float)
    x_scaled = (x_raw - x_raw.mean()) / x_raw.std(ddof=0)
    x_scaled = x_scaled.replace([np.inf, -np.inf], np.nan).dropna()
    work = work.loc[x_scaled.index].copy()
    y = work[[target]].to_numpy()
    x = x_scaled.to_numpy()
    coords = np.column_stack([work.geometry.x.to_numpy(), work.geometry.y.to_numpy()])

    vif_rows = []
    if x.shape[1] >= 2:
        for idx, name in enumerate(variables):
            vif_rows.append({"variable": name, "vif": variance_inflation_factor(x, idx)})
    vif = pd.DataFrame(vif_rows)

    note = (
        f"Exploratory GWR fitted on {len(work)} reproducibly sampled listings. "
        "Adaptive bisquare bandwidth was selected by AICc."
    )
    try:
        selector = Sel_BW(coords, y, x, fixed=False, kernel="bisquare")
        bw = selector.search(bw_min=40, bw_max=min(180, max(45, len(work) - 1)), criterion="AICc")
        model = GWR(coords, y, x, bw=bw, fixed=False, kernel="bisquare").fit()
        param_names = ["Intercept"] + variables
        params = pd.DataFrame(model.params, columns=param_names, index=work.index)
        for name in param_names:
            work[f"gwr_{name}_coef"] = params[name]
        summary = (
            params.describe(percentiles=[0.05, 0.5, 0.95])
            .T[["mean", "std", "min", "5%", "50%", "95%", "max"]]
            .reset_index()
            .rename(columns={"index": "coefficient"})
        )
        summary["bandwidth"] = bw
        summary["sample_size"] = len(work)
        if not vif.empty:
            summary = summary.merge(vif, left_on="coefficient", right_on="variable", how="left").drop(columns=["variable"])
        return summary, work, note
    except Exception as exc:
        return (
            pd.DataFrame(
                {
                    "coefficient": variables,
                    "sample_size": len(work),
                    "note": f"GWR did not complete: {type(exc).__name__}: {exc}",
                }
            ),
            None,
            f"GWR did not complete: {type(exc).__name__}: {exc}",
        )


def plot_gwr_coefficient_map(
    gwr_gdf: gpd.GeoDataFrame,
    coefficient_column: str,
    title: str,
) -> plt.Figure:
    """Plot one exploratory GWR coefficient on listing points."""

    fig, ax = plt.subplots(figsize=(9, 7.5))
    points = ax.scatter(
        gwr_gdf["longitude"],
        gwr_gdf["latitude"],
        c=gwr_gdf[coefficient_column],
        cmap="coolwarm",
        s=28,
        alpha=0.85,
    )
    fig.colorbar(points, ax=ax, label="Local coefficient")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    format_lon_lat_axes(ax)
    fig.subplots_adjust(bottom=0.14)
    return fig


def warn_if_small_neighbourhoods(summary: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """Mark neighbourhood rows where sample size is too small for strong claims."""

    out = summary.copy()
    out["small_sample_warning"] = out["listing_count"] < threshold
    return out


warnings.filterwarnings("ignore", category=FutureWarning)
