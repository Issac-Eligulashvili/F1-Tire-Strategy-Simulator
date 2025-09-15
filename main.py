import fastf1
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


print(build_degredation_models(inputs, "VER"))
