"""Streamlit app: predict a Sri Lankan household's monthly electricity use (kWh).

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import calendar

import plotly.graph_objects as go
import streamlit as st

from src.predict import feature_contributions, load_artifacts, predict_kwh, predict_year_profile

st.set_page_config(page_title="Household Electricity Predictor", page_icon="⚡", layout="wide")

MODEL, SCHEMA = load_artifacts()
D, N, C, META = SCHEMA["defaults"], SCHEMA["numeric"], SCHEMA["categorical"], SCHEMA["meta"]

NICE = {  # readable names for the explanation panel
    "csc_area": "LECO service area", "house_type": "House type", "socio_economic_class": "Socio-economic class",
    "owns_house": "Owns house", "has_business": "Business at home", "house_built_period": "House age",
    "has_solar": "Solar panels", "has_backup_generator": "Backup generator", "water_heating": "Water heating",
    "cooks_with_grid_electricity": "Cooks with electricity", "cooks_with_gas": "Cooks with gas",
    "floor_area_sqft": "Floor area", "n_members": "Household members", "monthly_expenditure_lkr": "Monthly expenditure",
    "n_electricity_meters": "Electricity meters", "n_refrigerator": "Refrigerators", "n_washing_machine": "Washing machines",
    "n_geyser": "Water heaters (geysers)", "n_electric_oven": "Electric ovens", "n_microwave": "Microwaves",
    "n_water_pump": "Water pumps", "n_iron": "Irons", "n_rice_cooker": "Rice cookers", "n_tv": "TVs",
    "n_laptop": "Laptops", "n_computer": "Desktop computers", "n_kettle": "Electric kettles", "n_cctv": "CCTV cameras",
    "n_router": "Wi-Fi routers", "n_appliances_total": "Total appliances", "n_ac": "Air conditioners",
    "ac_hours_per_week": "AC hours per week", "n_fans": "Fans", "n_bulbs": "Light bulbs", "n_children": "Children (<15)",
    "n_elderly": "Elderly (60+)", "avg_hours_home_per_week": "Hours at home per week", "month_of_year": "Month",
}
WATER = {"grid": "Electric (grid) heater", "kettle_or_heater": "Kettle / immersion heater", "none": "No water heating",
         "other": "Other", "solar": "Solar water heater", "solar_and_grid": "Solar + electric"}
MONTHS = list(calendar.month_name)[1:]


def num(label: str, key: str, step: int = 1, help: str | None = None) -> int:
    """Integer input bounded by the range seen in the training data, defaulting to a typical household."""
    return int(st.number_input(label, min_value=0, max_value=int(N[key]["max"]), value=int(D[key]), step=step, help=help))


def pick(label: str, key: str, fmt=str) -> str:
    opts = C[key]
    return st.selectbox(label, opts, index=opts.index(D[key]), format_func=fmt)


# ------------------------------------------------------------------ header
st.title("⚡ Household Electricity Consumption Predictor")
st.caption("Estimate monthly electricity use (kWh) for a Lankan household from simple facts about the home. "
           "Trained on RECON-SL data from LECO customers in Western and Southern Sri Lanka.")

# ------------------------------------------------------------------ inputs
with st.sidebar:
    st.header("Describe the household")
    with st.expander("🏠 Home & family", expanded=True):
        csc = pick("LECO service area", "csc_area")
        house = pick("House type", "house_type")
        sec = pick("Socio-economic class", "socio_economic_class", fmt=lambda s: s.replace("SEC ", "Class "))
        members = num("Household members", "n_members")
        children = num("Children under 15", "n_children")
        elderly = num("Adults aged 60+", "n_elderly")
        hours_home = st.slider("Hours at home per week", 0, 168, int(D["avg_hours_home_per_week"]))
        area = st.number_input("Floor area (sq ft)", 100, int(N["floor_area_sqft"]["max"]), int(D["floor_area_sqft"]), step=50)
        built = pick("When was the house built?", "house_built_period")
        owns = pick("Owns the house", "owns_house")
        business = pick("Business run from home", "has_business")
        spend = st.number_input("Monthly household expenditure (LKR)", 5000, int(N["monthly_expenditure_lkr"]["max"]),
                                int(D["monthly_expenditure_lkr"]), step=5000)

    with st.expander("🔌 Appliances", expanded=True):
        ac = num("Air conditioners", "n_ac")
        ac_hours = num("Total AC hours per week (all units)", "ac_hours_per_week", step=5) if ac else 0
        fans = num("Fans", "n_fans")
        bulbs = num("Light bulbs", "n_bulbs")
        fridge = num("Refrigerators", "n_refrigerator")
        washer = num("Washing machines", "n_washing_machine")
        geyser = num("Electric water heaters (geysers)", "n_geyser")
        tv = num("TVs", "n_tv")
        laptop = num("Laptops", "n_laptop")
        computer = num("Desktop computers", "n_computer")
        oven = num("Electric ovens", "n_electric_oven")
        microwave = num("Microwaves", "n_microwave")
        pump = num("Water pumps", "n_water_pump")
        iron = num("Irons", "n_iron")
        rice = num("Rice cookers", "n_rice_cooker")
        kettle = num("Electric kettles", "n_kettle")
        cctv = num("CCTV cameras", "n_cctv")
        router = num("Wi-Fi routers", "n_router")
        listed = ac + fans + fridge + washer + geyser + tv + laptop + computer + oven + microwave + pump + iron + rice + kettle + router
        total_app = num("Total appliances in the home (all kinds)", "n_appliances_total",
                        help="Include everything, even items not listed above.")

    with st.expander("☀️ Energy & cooking"):
        solar = pick("Solar panels", "has_solar")
        gen = pick("Backup generator", "has_backup_generator")
        water = pick("Water heating", "water_heating", fmt=lambda k: WATER.get(k, k))
        cook_e = pick("Cooks with electricity", "cooks_with_grid_electricity")
        cook_g = pick("Cooks with gas", "cooks_with_gas")
        meters = num("Electricity meters", "n_electricity_meters")

    month_name = st.selectbox("Month to predict", MONTHS, index=int(D["month_of_year"]) - 1)

inputs = {
    "csc_area": csc, "house_type": house, "socio_economic_class": sec, "owns_house": owns, "has_business": business,
    "house_built_period": built, "has_solar": solar, "has_backup_generator": gen, "water_heating": water,
    "cooks_with_grid_electricity": cook_e, "cooks_with_gas": cook_g,
    "floor_area_sqft": area, "n_members": members, "monthly_expenditure_lkr": spend, "n_electricity_meters": meters,
    "n_refrigerator": fridge, "n_washing_machine": washer, "n_geyser": geyser, "n_electric_oven": oven,
    "n_microwave": microwave, "n_water_pump": pump, "n_iron": iron, "n_rice_cooker": rice, "n_tv": tv,
    "n_laptop": laptop, "n_computer": computer, "n_kettle": kettle, "n_cctv": cctv, "n_router": router,
    "n_appliances_total": max(total_app, listed), "n_ac": ac, "ac_hours_per_week": ac_hours, "n_fans": fans,
    "n_bulbs": bulbs, "n_children": children, "n_elderly": elderly, "avg_hours_home_per_week": hours_home,
}
month = MONTHS.index(month_name) + 1

# input sanity checks (soft warnings: the model still answers)
if children + elderly > members:
    st.warning("Children + elderly exceed the number of household members; please check these values.")
if total_app < listed:
    st.info(f"Total appliances raised to {listed} to match the items listed.")
if ac and ac_hours == 0:
    st.info("You have AC units but 0 AC hours - set the weekly hours for a better estimate.")

# ------------------------------------------------------------------ prediction
try:
    pred = predict_kwh(inputs, month)
    profile = predict_year_profile(inputs)
    contrib = feature_contributions(inputs, month)
except ValueError as e:  # invalid input rejected by the inference module
    st.error(f"Could not make a prediction: {e}")
    st.stop()

median, mae = META["train_median_kwh"], META["test_mae_kwh"]
diff = pred - median
c1, c2, c3 = st.columns(3)
c1.metric(f"Predicted use in {month_name}", f"{pred:,.0f} kWh", f"{diff:+,.0f} vs typical household", delta_color="off")
c2.metric("Typical household (dataset median)", f"{median:,.0f} kWh")
c3.metric("Typical error of the model", f"± {mae:,.0f} kWh", help="Mean absolute error on households the model never saw.")
st.markdown(f"**Likely range:** about **{max(pred - mae, 0):,.0f} – {pred + mae:,.0f} kWh** this month. "
            f"Roughly 80% of households in the data use between {META['train_p10_kwh']:,.0f} and {META['train_p90_kwh']:,.0f} kWh.")

left, right = st.columns(2)

with left:
    st.subheader("Predicted use across the year")
    fig = go.Figure()
    fig.add_bar(x=MONTHS, y=profile["kwh"].round(1), marker_color=["#e15759" if m == month else "#4c78a8" for m in profile["month"]],
                hovertemplate="%{x}: %{y:.0f} kWh<extra></extra>")
    fig.add_hline(y=median, line_dash="dash", line_color="grey", annotation_text="dataset median")
    fig.update_layout(yaxis_title="kWh per month", margin=dict(t=20, b=10), height=380, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Seasonality in the data is mild, so the chart is fairly flat; the household's size and appliances matter far more than the month.")

with right:
    st.subheader("What drives this prediction?")
    top = contrib.head(8)[::-1]
    labels = [f"{NICE[k]}" for k in top.index]
    fig2 = go.Figure(go.Bar(x=top.values, y=labels, orientation="h",
                            marker_color=["#e15759" if v > 0 else "#59a14f" for v in top.values],
                            hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
    fig2.update_layout(xaxis_title="Effect on the prediction (log scale)  ←lower   higher→", margin=dict(t=20, b=10), height=380)
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Red bars push the estimate above the typical household, green bars push it below (SHAP values from the model).")

# ------------------------------------------------------------------ about
with st.expander("ℹ️ About this model, its limits and the data"):
    st.markdown(f"""
**Model.** A tuned LightGBM gradient-boosted tree regressor predicting `log(1 + kWh)`. It was compared with linear regression and a decision tree,
and with CatBoost and an ensemble; LightGBM had the lowest cross-validated error. Training used {len(META['features'])} features
from the household survey plus the calendar month.

**How well does it work?** On 810 households the model never saw, it is off by about **{mae:,.0f} kWh/month** on average.
That beats a "guess the median" approach (≈ 66 kWh) but the errors are large for the heaviest users.

**Limitations**
- The model learns from a *one-off household survey (Wave 1)*, so it cannot see day-to-day behaviour, tariff changes or appliance efficiency.
- It **under-predicts very high users** (several ACs, > 400 kWh/month) - treat those estimates as a lower bound.
- Data comes from LECO customers in Western/Southern Province only; it may not generalise to other regions or to CEB customers.
- Expenditure and appliance counts were self-reported. Results are estimates, not a billing tool.

**Data.** [RECON-SL: Residential Electricity Consumption Dataset for Sri Lanka](https://ieee-dataport.org/open-access/residential-electricity-consumption-dataset-sri-lanka-recon-sl)
(LIRNEasia / LECO, CC BY 4.0, DOI 10.21227/n1dk-q860). Only the monthly billing data and Wave-1 survey were used.
""")

st.caption("CM3720 Machine Learning coursework · Data: RECON-SL (LIRNEasia, CC BY 4.0) · Built with Streamlit, LightGBM and Plotly")
