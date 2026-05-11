# ============================================================
# CodeAlpha Internship Project
# COVID-19 Exploratory Data Analysis
# Dataset : Our World in Data COVID Dataset
# ============================================================


# ============================================================
# IMPORT LIBRARIES
# ============================================================

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")


# ============================================================
# PLOT SETTINGS
# ============================================================

sns.set_style("darkgrid")

plt.rcParams["figure.figsize"] = (12, 6)


# ============================================================
# PROJECT HEADER
# ============================================================

print("=" * 70)
print("COVID-19 EXPLORATORY DATA ANALYSIS")
print("CodeAlpha Internship Project")
print("=" * 70)


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv("data/covid.csv")

print("\nDataset Loaded Successfully")


# ============================================================
# STEP 1 — DATA UNDERSTANDING
# ============================================================

print("\n" + "=" * 70)
print("STEP 1 — DATA UNDERSTANDING")
print("=" * 70)

print(f"\nRows    : {df.shape[0]:,}")
print(f"Columns : {df.shape[1]}")

print("\nFirst 5 Rows:\n")

print(df.head())

print("\nColumn Names:\n")

for i, col in enumerate(df.columns, start=1):
    print(f"{i:02}. {col}")

print("\nMissing Values:\n")

missing = df.isnull().sum().sort_values(ascending=False)

print(missing.head(15))

print("\nDataset Understanding Completed")


# ============================================================
# STEP 2 — DATA CLEANING
# ============================================================

print("\n" + "=" * 70)
print("STEP 2 — DATA CLEANING")
print("=" * 70)


# ============================================================
# DATE CONVERSION
# ============================================================

df["date"] = pd.to_datetime(df["date"])


# ============================================================
# REMOVE AGGREGATED ROWS
# ============================================================

remove_locations = [
    "World",
    "Asia",
    "Europe",
    "Africa",
    "North America",
    "South America",
    "Oceania",
    "European Union",
    "High income",
    "Low income",
    "Upper middle income",
    "Lower middle income",
    "International"
]

df = df[~df["location"].isin(remove_locations)].copy()


# ============================================================
# KEEP IMPORTANT COLUMNS
# ============================================================

required_columns = [
    "continent",
    "location",
    "date",
    "total_cases",
    "new_cases",
    "total_deaths",
    "new_deaths",
    "people_vaccinated",
    "population",
    "median_age",
    "gdp_per_capita"
]

df = df[required_columns].copy()


# ============================================================
# HANDLE MISSING VALUES
# ============================================================

numeric_columns = df.select_dtypes(include=np.number).columns

df[numeric_columns] = df[numeric_columns].fillna(0)

df["continent"] = df["continent"].fillna("Unknown")


# ============================================================
# CREATE NEW FEATURES
# ============================================================

df["death_rate"] = np.where(
    df["total_cases"] > 0,
    (df["total_deaths"] / df["total_cases"]) * 100,
    0
)

df["vaccination_rate"] = np.where(
    df["population"] > 0,
    (df["people_vaccinated"] / df["population"]) * 100,
    0
)

print("\nData Cleaning Completed")


# ============================================================
# STEP 3 — LATEST COUNTRY DATA
# ============================================================

print("\n" + "=" * 70)
print("STEP 3 — PREPARING LATEST COUNTRY DATA")
print("=" * 70)

df_latest = (
    df.sort_values("date")
    .groupby("location")
    .last()
    .reset_index()
)

print("\nLatest Country Data Prepared")


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

os.makedirs("output", exist_ok=True)


# ============================================================
# STEP 4 — TOP 10 COUNTRIES BY TOTAL CASES
# ============================================================

print("\n" + "=" * 70)
print("STEP 4 — TOP 10 COUNTRIES BY TOTAL CASES")
print("=" * 70)

top_cases = df_latest.nlargest(10, "total_cases")

plt.figure(figsize=(12, 6))

sns.barplot(
    data=top_cases,
    x="total_cases",
    y="location",
    palette="Reds_r"
)

plt.title(
    "Top 10 Countries by Total COVID-19 Cases",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Total Cases")
plt.ylabel("Country")

plt.tight_layout()

plt.savefig(
    "output/01_top10_total_cases.png",
    dpi=150
)

plt.show()

print("Graph Saved Successfully")


# ============================================================
# STEP 5 — TOP 10 COUNTRIES BY TOTAL DEATHS
# ============================================================

print("\n" + "=" * 70)
print("STEP 5 — TOP 10 COUNTRIES BY TOTAL DEATHS")
print("=" * 70)

top_deaths = df_latest.nlargest(10, "total_deaths")

plt.figure(figsize=(12, 6))

sns.barplot(
    data=top_deaths,
    x="total_deaths",
    y="location",
    palette="Purples_r"
)

plt.title(
    "Top 10 Countries by Total Deaths",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Total Deaths")
plt.ylabel("Country")

plt.tight_layout()

plt.savefig(
    "output/02_top10_total_deaths.png",
    dpi=150
)

plt.show()

print("Graph Saved Successfully")


# ============================================================
# STEP 6 — CASES BY CONTINENT
# ============================================================

print("\n" + "=" * 70)
print("STEP 6 — CONTINENT ANALYSIS")
print("=" * 70)

continent_data = (
    df_latest
    .groupby("continent")["total_cases"]
    .sum()
    .reset_index()
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=continent_data,
    x="continent",
    y="total_cases",
    palette="Set2"
)

plt.title(
    "Total COVID-19 Cases by Continent",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Continent")
plt.ylabel("Total Cases")

plt.tight_layout()

plt.savefig(
    "output/03_cases_by_continent.png",
    dpi=150
)

plt.show()

print("Graph Saved Successfully")



# ============================================================
# REMOVE INVALID VALUES
# ============================================================

vaccination_data = df_latest[
    (df_latest["vaccination_rate"] > 0) &
    (df_latest["death_rate"] > 0)
].copy()


# ============================================================
# LIMIT EXTREME VALUES
# ============================================================

vaccination_data = vaccination_data[
    vaccination_data["vaccination_rate"] <= 100
]


# ============================================================
# SCATTERPLOT
# ============================================================

plt.figure(figsize=(12, 6))

sns.scatterplot(
    data=vaccination_data,
    x="vaccination_rate",
    y="death_rate",
    hue="continent",
    alpha=0.7,
    s=100
)

sns.regplot(
    data=vaccination_data,
    x="vaccination_rate",
    y="death_rate",
    scatter=False,
    color="black"
)

plt.title(
    "Vaccination Rate vs Death Rate",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Vaccination Rate (%)")
plt.ylabel("Death Rate (%)")

plt.tight_layout()

plt.savefig(
    "output/04_vaccination_vs_death_rate.png",
    dpi=150
)

plt.show()

print("Graph Saved Successfully")


# ============================================================
# STEP 8 — GLOBAL CASE TREND
# ============================================================

print("\n" + "=" * 70)
print("STEP 8 — GLOBAL COVID TREND")
print("=" * 70)

world_df = pd.read_csv("data/covid.csv")

world_df = world_df[
    world_df["location"] == "World"
].copy()

world_df["date"] = pd.to_datetime(world_df["date"])

world_df["new_cases"] = (
    pd.to_numeric(
        world_df["new_cases"],
        errors="coerce"
    )
)

world_df["new_cases"] = (
    world_df["new_cases"]
    .fillna(0)
)

world_df["rolling_cases"] = (
    world_df["new_cases"]
    .rolling(window=7)
    .mean()
)

plt.figure(figsize=(14, 6))

plt.plot(
    world_df["date"],
    world_df["rolling_cases"],
    linewidth=2
)

plt.title(
    "Global COVID-19 Cases Trend",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Date")
plt.ylabel("7-Day Average Cases")

plt.tight_layout()

plt.savefig(
    "output/05_global_trend.png",
    dpi=150
)

plt.show()

print("Graph Saved Successfully")


# ============================================================
# STEP 9 — CORRELATION HEATMAP
# ============================================================

print("\n" + "=" * 70)
print("STEP 9 — CORRELATION HEATMAP")
print("=" * 70)

heatmap_columns = [
    "total_cases",
    "total_deaths",
    "vaccination_rate",
    "death_rate",
    "population",
    "median_age",
    "gdp_per_capita"
]

heatmap_data = (
    df_latest[heatmap_columns]
    .replace([np.inf, -np.inf], np.nan)
    .dropna()
)

plt.figure(figsize=(10, 8))

correlation_matrix = heatmap_data.corr()

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title(
    "Correlation Heatmap",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "output/06_correlation_heatmap.png",
    dpi=150
)

plt.show()

print("Graph Saved Successfully")


# ============================================================
# STEP 10 — HYPOTHESIS TESTING
# ============================================================

print("\n" + "=" * 70)
print("STEP 10 — HYPOTHESIS TESTING")
print("=" * 70)


# ============================================================
# CLEAN DATA FOR TESTING
# ============================================================

test_data = df_latest[
    (df_latest["vaccination_rate"] > 0) &
    (df_latest["death_rate"] > 0)
].copy()

test_data = test_data.replace(
    [np.inf, -np.inf],
    np.nan
).dropna()


# ============================================================
# SPLIT GROUPS
# ============================================================

median_vaccination = (
    test_data["vaccination_rate"]
    .median()
)

high_vaccination = test_data[
    test_data["vaccination_rate"] >= median_vaccination
]["death_rate"]

low_vaccination = test_data[
    test_data["vaccination_rate"] < median_vaccination
]["death_rate"]


# ============================================================
# T-TEST
# ============================================================

t_statistic, p_value = stats.ttest_ind(
    high_vaccination,
    low_vaccination
)

print("\nHypothesis Test Result")

print(f"T-Statistic : {t_statistic:.4f}")

print(f"P-Value     : {p_value:.4f}")

if p_value < 0.05:
    print(
        "\nResult: Vaccination rate significantly "
        "affects death rate."
    )
else:
    print(
        "\nResult: No significant relationship found."
    )


# ============================================================
# STEP 11 — FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("STEP 11 — FINAL SUMMARY")
print("=" * 70)

print("""
Key Findings

1. USA, India, and Brazil reported the highest cases.

2. Clear global COVID waves were observed over time.

3. Higher vaccination rates generally showed
   lower death rates.

4. Europe and North America reported high
   overall case counts.

5. Strong positive correlation exists between
   total cases and total deaths.
""")


# ============================================================
# LIST GENERATED FILES
# ============================================================

print("\nGenerated Output Files:\n")

for file in sorted(os.listdir("output")):
    print(file)

print("\nCOVID-19 EDA Project Completed Successfully")

print("=" * 70)