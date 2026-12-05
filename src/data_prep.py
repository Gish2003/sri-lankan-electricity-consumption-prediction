"""Build the household-month modelling dataset from the raw RECON-SL files.

Usage:  python -m src.data_prep            (from the repository root)

Output: data/processed/household_monthly.csv  - one row per household per month with
        the cleaned target (``kwh``) and static Wave-1 survey features.
Smart-meter files are intentionally not used (see README / report).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Appliances kept as individual count features (the rest only feed n_appliances_total).
KEY_APPLIANCES = {
    "Refrigerator": "n_refrigerator",
    "Washing Machine": "n_washing_machine",
    "Geyser / Hot water systems for bathrooms which operate from electricity": "n_geyser",
    "Electric Oven": "n_electric_oven",
    "Microwave": "n_microwave",
    "Electric Water pump": "n_water_pump",
    "Electric Iron including electric steam iron": "n_iron",
    "Rice cooker": "n_rice_cooker",
    "TV": "n_tv",
    "Laptops": "n_laptop",
    "Computers": "n_computer",
    "Electric Kettle": "n_kettle",
    "CCTV camera systems": "n_cctv",
    "Routers": "n_router",
}


def load_params(path: str | Path = ROOT / "params.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------- target
def clean_target(monthly: pd.DataFrame, cap_quantile: float = 0.999,
                 drop_zeros: bool = True) -> pd.DataFrame:
    """Clean the monthly consumption table.

    * strips thousands separators ("1,159" -> 1159) before numeric conversion
    * drops missing (and, optionally, zero / negative) months
    * caps extreme values at ``cap_quantile``
    Returns columns: household_ID, month (datetime), kwh.
    """
    df = monthly.copy()
    raw = df["consumption"].astype("string").str.replace(",", "", regex=False)
    df["kwh"] = pd.to_numeric(raw, errors="coerce").astype("float64")
    df["month"] = pd.to_datetime(df["month"])
    df = df.dropna(subset=["kwh"])
    df = df[df["kwh"] >= 0]
    if drop_zeros:
        df = df[df["kwh"] > 0]
    cap = df["kwh"].quantile(cap_quantile)
    df["kwh"] = df["kwh"].clip(upper=cap)
    return df[["household_ID", "month", "kwh"]].drop_duplicates(["household_ID", "month"]).reset_index(drop=True)


# ----------------------------------------------------------------- household features
def _water_heating(text: str) -> str:
    t = str(text).lower()
    if t.startswith("none"):
        return "none"
    if "solar and the grid" in t:
        return "solar_and_grid"
    if "solely by the grid" in t:
        return "grid"
    if "solely by solar" in t:
        return "solar"
    if "electric kettle" in t:
        return "kettle_or_heater"
    if "gas, firewood" in t:
        return "gas_or_firewood"
    return "other"


def household_info_features(h: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"household_ID": h["household_ID"]})
    out["csc_area"] = h["electricity_provider_csc_area"].str.title()
    out["house_type"] = h["type_of_house"]
    out["floor_area_sqft"] = h["floor_area"]
    out["n_members"] = h["no_of_household_members"]
    out["socio_economic_class"] = h["socio_economic_class"]
    out["monthly_expenditure_lkr"] = h["total_monthly_expenditure_of_last_month"]
    out["owns_house"] = h["own_the_house_or_living_on_rent"].str.startswith("Yes").map({True: "Yes", False: "No"})
    out["has_business"] = h["is_there_business_carried_out_in_the_household"]
    out["house_built_period"] = h["built_year_of_the_house"]
    out["n_electricity_meters"] = h["no_of_electricity_meters"].clip(upper=3)
    return out


def energy_features(g: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"household_ID": g["household_ID"]})
    out["has_solar"] = g["generate_electicity_using_solar_energy"]
    out["has_backup_generator"] = g["have_backup_generator"]
    out["water_heating"] = g["water_heating_method_for_bathing"].map(_water_heating)
    out["cooks_with_grid_electricity"] = g["electricity_from_national_grid_used_for_cooking"]
    out["cooks_with_gas"] = g["gas_used_for_cooking"]
    return out


def appliance_features(a: pd.DataFrame) -> pd.DataFrame:
    counts = pd.crosstab(a["household_ID"], a["appliance_type"])
    out = pd.DataFrame(index=counts.index)
    for raw_name, col in KEY_APPLIANCES.items():
        out[col] = counts[raw_name] if raw_name in counts else 0
    out["n_appliances_total"] = counts.sum(axis=1)
    return out.reset_index()


def roster_features(ac: pd.DataFrame, fan: pd.DataFrame, light: pd.DataFrame) -> pd.DataFrame:
    ac_hours = (ac["no_of_hours_ac_was_on_during_daytime_last_week"].fillna(0)
                + ac["no_of_hours_ac_was_on_during_night_last_week"].fillna(0))
    ac_agg = pd.DataFrame({"household_ID": ac["household_ID"], "ac_hours": ac_hours}) \
        .groupby("household_ID").agg(n_ac=("ac_hours", "size"), ac_hours_per_week=("ac_hours", "sum"))
    fans = fan.groupby("household_ID").size().rename("n_fans")
    bulbs = light.groupby("household_ID").size().rename("n_bulbs")
    return pd.concat([ac_agg, fans, bulbs], axis=1).reset_index()


def demographic_features(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("household_ID")
    out = pd.DataFrame({
        "n_children": g["age"].apply(lambda s: int((s < 15).sum())),
        "n_elderly": g["age"].apply(lambda s: int((s >= 60).sum())),
        "avg_hours_home_per_week": g["no_of_hours_stayed_at_home_during_last_week"].mean().round(1),
    })
    return out.reset_index()


def build_household_features(raw_dir: str | Path) -> pd.DataFrame:
    w1 = Path(raw_dir) / "survey_data" / "wave_1"
    rd = lambda name: pd.read_csv(w1 / name)  # noqa: E731
    feats = household_info_features(rd("w1_household_information_and_history.csv"))
    parts = [
        energy_features(rd("w1_electricity_generation_water_heating_cooking.csv")),
        appliance_features(rd("w1_appliances.csv")),
        roster_features(rd("w1_ac_roster.csv"), rd("w1_fan_roster.csv"), rd("w1_light_roster.csv")),
        demographic_features(rd("w1_demographics.csv")),
    ]
    for p in parts:
        feats = feats.merge(p, on="household_ID", how="left")
    # households absent from a roster/appliance table own none of that item -> 0, not missing
    zero_cols = ["n_ac", "ac_hours_per_week", "n_fans", "n_bulbs", "n_appliances_total", *KEY_APPLIANCES.values()]
    feats[zero_cols] = feats[zero_cols].fillna(0).astype(int, errors="ignore")
    return feats


# ----------------------------------------------------------------------------- main
def build_dataset(raw_dir: str | Path, cap_quantile: float = 0.999, drop_zeros: bool = True) -> pd.DataFrame:
    monthly = pd.read_csv(Path(raw_dir) / "consumption_data" / "non_smart_meter" / "monthly_consumption.csv")
    target = clean_target(monthly, cap_quantile, drop_zeros)
    feats = build_household_features(raw_dir)
    df = target.merge(feats, on="household_ID", how="inner", validate="many_to_one")
    df["month_of_year"] = df["month"].dt.month
    df["year"] = df["month"].dt.year
    df["month"] = df["month"].dt.strftime("%Y-%m")
    return df.sort_values(["household_ID", "month"]).reset_index(drop=True)


def main() -> None:
    params = load_params()
    raw_dir = ROOT / params["paths"]["raw_dir"]
    out_path = ROOT / params["paths"]["processed_csv"]
    df = build_dataset(raw_dir, params["data"]["cap_quantile"], params["data"].get("drop_zeros", True))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path.relative_to(ROOT)}: {df.shape[0]:,} rows x {df.shape[1]} cols, "
          f"{df.household_ID.nunique():,} households, kwh median={df.kwh.median():.0f}, max={df.kwh.max():.0f}")


if __name__ == "__main__":
    main()
