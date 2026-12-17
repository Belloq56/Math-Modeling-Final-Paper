#!/usr/bin/env python3
"""
Estimate vehicle asking price from mileage and vehicle characteristics,
then score each listing by how its asking price compares with the estimate.

Example:
  python mileage_price_value_model.py cars_com_camry_listings_48197.csv \
      cars_com_corolla_listings_48197.csv cars_com_corolla_listings_90210.csv \
      cars_com_focus_listings_48197.csv cars_com_fusion_listings_48197.csv

Outputs:
  mileage_vs_price.png       Asking price vs. mileage curves by model
  depreciation_by_age.png    Estimated depreciation curves by vehicle model
  vehicle_value_scores.csv   Each listing with estimated price and value score
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = ["Mileage", "Vehicle Age"]
CATEGORICAL_FEATURES = [
    "Car Base Model", "Trim Level", "Query Location Zip", "Certified Pre-Owned"
]
REQUIRED_COLUMNS = ["Mileage", "Year", "Price", "Car Base Model"]


def make_model():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
    ])
    regressor = RandomForestRegressor(
        n_estimators=120,
        min_samples_leaf=4,
        max_features=0.9,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", preprocess), ("regressor", regressor)])


def load_listings(paths):
    frames = []
    for path in paths:
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            print(f"Skipping {path}: {exc}", file=sys.stderr)
            continue

        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            print(
                f"Skipping {path}: missing columns {sorted(missing)}",
                file=sys.stderr,
            )
            continue
        frames.append(df)

    if not frames:
        raise ValueError("No input CSV contained the required vehicle columns.")

    data = pd.concat(frames, ignore_index=True)

    if "Listing ID" in data.columns:
        data = data.drop_duplicates(subset=["Listing ID"], keep="first")

    for column in ["Mileage", "Year", "Price"]:
        data[column] = pd.to_numeric(
            data[column].astype(str).str.replace(r"[$,]", "", regex=True),
            errors="coerce",
        )

    data = data.dropna(subset=["Mileage", "Year", "Price", "Car Base Model"])
    data = data[
        (data["Mileage"] >= 0)
        & (data["Year"] >= 1980)
        & (data["Price"] > 0)
    ].copy()

    # Estimate vehicle age at the time the listing data was extracted.
    # Use each row's extraction date when available; otherwise use 2026-09-20,
    # the extraction date represented in the supplied Cars.com files.
    if "Date Extracted" in data.columns:
        extracted = pd.to_datetime(data["Date Extracted"], errors="coerce")
    else:
        extracted = pd.Series(pd.NaT, index=data.index)
    extracted = extracted.fillna(pd.Timestamp("2026-09-20"))
    model_year_start = pd.to_datetime(
        data["Year"].astype(int).astype(str) + "-01-01",
        errors="coerce"
    )
    data["Vehicle Age"] = (
        (extracted - model_year_start).dt.days / 365.25
    ).clip(lower=0)

    # Normalize categorical fields and provide stable missing-value labels.
    for column in CATEGORICAL_FEATURES:
        if column not in data.columns:
            data[column] = "Unknown"
        data[column] = data[column].fillna("Unknown").astype(str).str.strip()
        data.loc[data[column] == "", column] = "Unknown"

    if len(data) < 30:
        raise ValueError(
            f"Only {len(data)} usable listings. At least 30 are recommended."
        )
    return data.reset_index(drop=True)



def run_vehicle_calculator(model, data, features):
    """Prompt for one vehicle and estimate its fair asking price."""
    print("\nSINGLE-VEHICLE VALUE CALCULATOR")
    print("--------------------------------")
    print("Enter the vehicle details. Press Enter to use a suggested default.")

    available_models = sorted(data["Car Base Model"].unique())
    print("Available models: " + ", ".join(available_models))
    model_name = input("Vehicle model: ").strip()
    if not model_name:
        model_name = available_models[0]
    if model_name not in available_models:
        print(
            f"'{model_name}' was not in the training data. "
            "The model can still estimate it, but the result may be less reliable."
        )

    def ask_number(prompt, default, cast=float):
        while True:
            raw = input(f"{prompt} [{default}]: ").strip()
            if not raw:
                return cast(default)
            try:
                value = cast(raw.replace(",", "").replace("$", ""))
                if value < 0:
                    raise ValueError
                return value
            except ValueError:
                print("Please enter a valid non-negative number.")

    year = ask_number("Model year", int(data["Year"].median()), int)
    mileage = ask_number("Mileage", int(data["Mileage"].median()), float)

    matching = data[data["Car Base Model"] == model_name]
    if matching.empty:
        matching = data
    default_trim = matching["Trim Level"].mode().iloc[0]
    trim = input(f"Trim level [{default_trim}]: ").strip() or default_trim
    default_zip = matching["Query Location Zip"].mode().iloc[0]
    zip_code = input(f"Search ZIP code [{default_zip}]: ").strip() or str(default_zip)
    default_cpo = matching["Certified Pre-Owned"].mode().iloc[0]
    cpo = input(
        f"Certified pre-owned? (Yes/No) [{default_cpo}]: "
    ).strip() or str(default_cpo)

    asking_price = ask_number("Asking price ($)", 0, float)

    if "Date Extracted" in data.columns:
        reference_date = pd.to_datetime(
            data["Date Extracted"], errors="coerce"
        ).max()
    else:
        reference_date = pd.NaT
    if pd.isna(reference_date):
        reference_date = pd.Timestamp("2026-09-20")

    vehicle_age = max(
        0.0, (reference_date - pd.Timestamp(year=int(year), month=1, day=1)).days / 365.25
    )
    vehicle = pd.DataFrame([{
        "Mileage": mileage,
        "Vehicle Age": vehicle_age,
        "Car Base Model": model_name,
        "Trim Level": trim,
        "Query Location Zip": str(zip_code),
        "Certified Pre-Owned": cpo,
    }])[features]

    estimated_price = float(model.predict(vehicle)[0])
    print("\nVALUATION RESULT")
    print("----------------")
    print(f"Vehicle: {int(year)} {model_name} {trim}")
    print(f"Age at reference date ({reference_date.date()}): {vehicle_age:.1f} years")
    print(f"Mileage: {mileage:,.0f}")
    print(f"Estimated fair asking price: ${estimated_price:,.0f}")

    if asking_price > 0:
        difference = estimated_price - asking_price
        percentage = 100 * difference / estimated_price if estimated_price else 0
        if percentage >= 10:
            category = "Strong value"
        elif percentage >= 5:
            category = "Potential value"
        elif percentage > -5:
            category = "Near estimated value"
        elif percentage > -10:
            category = "Potentially overpriced"
        else:
            category = "Overpriced"

        print(f"Your asking price: ${asking_price:,.0f}")
        print(f"Below/above estimated price: ${difference:,.0f}")
        print(f"Value difference: {percentage:+.1f}%")
        print(f"Classification: {category}")
    else:
        print("No asking price entered; price comparison was skipped.")

    print(
        "\nNote: This is a statistical estimate based on the supplied listings, "
        "not an inspection or guarantee of market value. Condition, accident "
        "history, title status, options, and local market changes are not fully "
        "captured by this dataset."
    )

def main():
    parser = argparse.ArgumentParser(
        description="Model vehicle price as a function of mileage and vehicle details."
    )
    parser.add_argument("csv_files", nargs="+", help="Cars.com listing CSV files.")
    parser.add_argument(
        "--graph", default="mileage_vs_price.png",
        help="Output graph filename."
    )
    parser.add_argument(
        "--output", default="vehicle_value_scores.csv",
        help="Output CSV containing estimated prices and value scores."
    )
    parser.add_argument(
        "--depreciation-graph", default="depreciation_by_age.png",
        help="Output graph showing estimated price depreciation by vehicle age."
    )
    parser.add_argument(
        "--reference-mileage", type=float, default=60000,
        help="Mileage held constant when estimating age-related depreciation."
    )
    parser.add_argument(
        "--calculator", action="store_true",
        help="Launch the interactive single-vehicle valuation calculator after training."
    )
    args = parser.parse_args()

    data = load_listings(args.csv_files)
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = data[features]
    y = data["Price"]

    # Held-out test set gives a more honest estimate of prediction accuracy.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    evaluation_model = make_model()
    evaluation_model.fit(X_train, y_train)
    test_predictions = evaluation_model.predict(X_test)

    mae = mean_absolute_error(y_test, test_predictions)
    rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
    r2 = r2_score(y_test, test_predictions)

    print("\nDATA SUMMARY")
    print("------------")
    print(f"Usable unique listings: {len(data):,}")
    print(f"Vehicle models: {data['Car Base Model'].nunique()}")
    print(f"Mileage range: {data['Mileage'].min():,.0f}–{data['Mileage'].max():,.0f}")
    print(f"Vehicle age range: {data['Vehicle Age'].min():.1f}–{data['Vehicle Age'].max():.1f} years")
    print(f"Price range: ${data['Price'].min():,.0f}–${data['Price'].max():,.0f}")

    print("\nPRICE MODEL EVALUATION (held-out 20% of listings)")
    print("-------------------------------------------------")
    print(f"Mean absolute error: ${mae:,.0f}")
    print(f"Root mean squared error: ${rmse:,.0f}")
    print(f"R-squared: {r2:.3f}")
    print(
        "\nThe model uses mileage, vehicle age, model, trim, search ZIP, and "
        "certified-pre-owned status. Deal Indicator is deliberately NOT used "
        "as an input feature."
    )

    # Out-of-fold estimates give each listing a price estimate from a model
    # that was not trained on that listing.
    folds = min(3, len(data))
    cv = KFold(n_splits=folds, shuffle=True, random_state=42)
    oof_estimates = cross_val_predict(make_model(), X, y, cv=cv, n_jobs=1)

    scored = data.copy()
    scored["Estimated Fair Price"] = np.round(oof_estimates, 2)
    scored["Price Difference"] = (
        scored["Estimated Fair Price"] - scored["Price"]
    ).round(2)
    scored["Value Difference (%)"] = (
        100 * scored["Price Difference"] / scored["Estimated Fair Price"]
    ).round(1)

    # Positive means asking price is below the model estimate (better value).
    def classify(pct):
        if pct >= 10:
            return "Strong value"
        if pct >= 5:
            return "Potential value"
        if pct > -5:
            return "Near estimated value"
        if pct > -10:
            return "Potentially overpriced"
        return "Overpriced"

    scored["Value Category"] = scored["Value Difference (%)"].apply(classify)
    scored.to_csv(args.output, index=False)

    # Refit on all listings for smooth model curves.
    final_model = make_model()
    final_model.fit(X, y)

    # Show actual prices and one adjusted price curve per model. For each
    # model, hold year/trim/ZIP/CPO at representative values from that model.
    fig, ax = plt.subplots(figsize=(12, 8))
    models = sorted(data["Car Base Model"].unique())
    for model_name in models:
        subset = data[data["Car Base Model"] == model_name]
        ax.scatter(
            subset["Mileage"], subset["Price"],
            alpha=0.38, s=22, label=f"{model_name} listings"
        )

        representative = {
            "Vehicle Age": 5.0,
            "Car Base Model": model_name,
            "Trim Level": subset["Trim Level"].mode().iloc[0],
            "Query Location Zip": subset["Query Location Zip"].mode().iloc[0],
            "Certified Pre-Owned": subset["Certified Pre-Owned"].mode().iloc[0],
        }
        mileage_grid = np.linspace(
            max(0, subset["Mileage"].quantile(0.02)),
            subset["Mileage"].quantile(0.98),
            160,
        )
        curve_data = pd.DataFrame({
            "Mileage": mileage_grid,
            "Vehicle Age": representative["Vehicle Age"],
            "Car Base Model": representative["Car Base Model"],
            "Trim Level": representative["Trim Level"],
            "Query Location Zip": representative["Query Location Zip"],
            "Certified Pre-Owned": representative["Certified Pre-Owned"],
        })
        curve_price = final_model.predict(curve_data[features])
        ax.plot(
            mileage_grid, curve_price, linewidth=2.6,
            label=f"{model_name} estimated price"
        )

    ax.set_title("Vehicle Asking Price vs. Mileage")
    ax.set_xlabel("Mileage (miles)")
    ax.set_ylabel("Asking price ($)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(args.graph, dpi=200)
    plt.close(fig)

    # Depreciation curves: estimate price at a fixed mileage while vehicle age
    # increases. Other characteristics are held at representative values for
    # each model, so this isolates the model's age-related price relationship.
    fig, ax = plt.subplots(figsize=(11, 7))
    age_grid = np.linspace(0.5, 20, 160)
    depreciation_summary = []

    for model_name in models:
        subset = data[data["Car Base Model"] == model_name]
        representative = {
            "Car Base Model": model_name,
            "Trim Level": subset["Trim Level"].mode().iloc[0],
            "Query Location Zip": subset["Query Location Zip"].mode().iloc[0],
            "Certified Pre-Owned": subset["Certified Pre-Owned"].mode().iloc[0],
        }
        age_data = pd.DataFrame({
            "Mileage": args.reference_mileage,
            "Vehicle Age": age_grid,
            "Car Base Model": representative["Car Base Model"],
            "Trim Level": representative["Trim Level"],
            "Query Location Zip": representative["Query Location Zip"],
            "Certified Pre-Owned": representative["Certified Pre-Owned"],
        })
        age_prices = final_model.predict(age_data[features])
        ax.plot(age_grid, age_prices, linewidth=2.8, label=model_name)

        # Annualized change between age 1 and age 10 at the fixed mileage.
        at_1_and_10 = pd.DataFrame({
            "Mileage": [args.reference_mileage, args.reference_mileage],
            "Vehicle Age": [1.0, 10.0],
            "Car Base Model": [model_name, model_name],
            "Trim Level": [representative["Trim Level"]] * 2,
            "Query Location Zip": [representative["Query Location Zip"]] * 2,
            "Certified Pre-Owned": [representative["Certified Pre-Owned"]] * 2,
        })
        price_1, price_10 = final_model.predict(at_1_and_10[features])
        if price_1 > 0 and price_10 > 0:
            annual_rate = (1 - (price_10 / price_1) ** (1 / 9)) * 100
        else:
            annual_rate = float("nan")
        depreciation_summary.append((model_name, price_1, price_10, annual_rate))

    ax.set_title(
        f"Estimated Vehicle Depreciation by Age "
        f"(holding mileage at {args.reference_mileage:,.0f} miles)"
    )
    ax.set_xlabel("Vehicle age (years)")
    ax.set_ylabel("Estimated asking price ($)")
    ax.grid(True, alpha=0.25)
    ax.legend(title="Vehicle model")
    fig.tight_layout()
    fig.savefig(args.depreciation_graph, dpi=200)
    plt.close(fig)

    print(f"\nMileage graph saved to: {Path(args.graph).resolve()}")
    print(f"Depreciation graph saved to: {Path(args.depreciation_graph).resolve()}")
    print(f"Scored listings saved to: {Path(args.output).resolve()}")

    print("\nESTIMATED DEPRECIATION (at fixed mileage)")
    print("-----------------------------------------")
    print(f"Reference mileage: {args.reference_mileage:,.0f}")
    print("Model             Age-1 price   Age-10 price   Annualized change")
    for model_name, price_1, price_10, annual_rate in depreciation_summary:
        print(
            f"{model_name:<16} ${price_1:>10,.0f}   "
            f"${price_10:>10,.0f}   {annual_rate:>8.2f}%"
        )

    print("\nVALUE CATEGORY COUNTS (out-of-fold estimates)")
    print("----------------------------------------------")
    print(scored["Value Category"].value_counts().to_string())

    print("\nBEST 10 VALUE SCORES")
    print("--------------------")
    columns = [
        "Car Base Model", "Year", "Mileage", "Price",
        "Estimated Fair Price", "Value Difference (%)", "Value Category"
    ]
    print(
        scored.sort_values("Value Difference (%)", ascending=False)[columns]
        .head(10).to_string(index=False)
    )

    if args.calculator:
        run_vehicle_calculator(final_model, data, features)


if __name__ == "__main__":
    main()
