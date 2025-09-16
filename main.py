import fastf1
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

fastf1.Cache.enable_cache('./f1_cache')

session = fastf1.get_session(2023, 'Monaco', 'R')
session.load()
laps = session.laps

inputs = laps[[
    "Driver",
    "LapNumber",
    "LapTime",
    "Stint",
    "Compound",
    "TyreLife",
    "PitInTime",
    "PitOutTime",
    "Position",
    "TrackStatus",
]]

inputs = inputs.copy()

inputs.loc[:, "LapTime"] = pd.to_timedelta(inputs["LapTime"]).dt.total_seconds()
inputs.loc[:, "PitInTime"] = pd.to_timedelta(inputs["PitInTime"]).dt.total_seconds()
inputs.loc[:, "PitOutTime"] = pd.to_timedelta(inputs["PitOutTime"]).dt.total_seconds()


inputs = inputs.dropna(subset=['LapTime'])

def build_degredation_models(race_data, driver_code):
    degredation_models = {}

    driver_data = race_data[race_data['Driver'] == driver_code]

    if len(driver_data) == 0:
        print("No data found for driver " + driver_code)
        return {}

    actual_compounds = driver_data['Compound'].unique()

    for compound in actual_compounds:
        compound_data = driver_data[driver_data['Compound'] == compound]
        data = pd.get_dummies(compound_data, columns=["Driver", 'Compound', 'TrackStatus'])

        x = data.drop(columns=['LapTime'])
        y = data["LapTime"]

        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(x, y)

        degredation_models[compound] = rf

    return degredation_models

def simulate_stint(degredation_models, compound, laps_on_tire, starting_age, base_features):
    total_time = 0
    rf_model = degredation_models[compound]

    for lap in range(1, laps_on_tire + 1):
        features = base_features.copy()
        features["TyreLife"] = starting_age + lap
        features["LapNumber"] = lap

        features_df = pd.DataFrame([features])
        features_df = pd.get_dummies(features_df)

        for col in rf_model.feature_names_in_:
            if col not in features_df.columns:
                features_df[col] = 0
        features_df = features_df[rf_model.feature_names_in_]

        lap_time = rf_model.predict(features_df)[0]
        total_time += lap_time

    return total_time

def simulate_strategy(strategy_plan, degredation_models, pit_loss_time, base_features):
    total_race_time = 0
    tyre_age = 0

    for i, stint in enumerate(strategy_plan):
        compound = stint["Compound"]
        laps_on_tire = stint["length"]

        stint_time = simulate_stint(degredation_models, compound, laps_on_tire, tyre_age , base_features)
        total_race_time += stint_time

        if i != len(strategy_plan) - 1:
            total_race_time += pit_loss_time

        tyre_age = 0

    return total_race_time

base_features = {
    "Driver": "NOR",          # categorical → will become dummies
    "Compound": "Soft",       # categorical → will become dummies
    "TrackStatus": 1,         # categorical (green flag) → will become dummies
    "LapNumber": 1,           # starting lap (can update later if needed)
    "Stint": 1,               # current stint number
    "TyreLife": 0,            # will be overwritten in simulate_stint
    "PitInTime": 0,           # default unless simulating pit entry
    "PitOutTime": 0,          # default unless simulating pit exit
    "Position": 4             # assumed starting position
}

degradation_models = build_degredation_models(inputs, "NOR")

print(degradation_models.keys())


strategy_plan = [
    {"Compound": "MEDIUM", "length": 25},
    {"Compound": "HARD", "length": 53},
]

pit_loss_time =20

total_race_time = simulate_strategy(
    strategy_plan,
    degradation_models,
    pit_loss_time,
    base_features
)

print("Simulated race time (Soft → Hard):", total_race_time, "seconds")
