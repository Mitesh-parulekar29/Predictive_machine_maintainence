from app.ml.prediction import MaintenanceModel
from app.utils.validators import InvalidInput

model = MaintenanceModel()

# Sample reading. Optional sensors are left out because Mixer machines don't have them.
sample = {
    "Machine_Type": "Mixer",
    "Installation_Year": 2015,
    "Operational_Hours": 60000,
    "Temperature_C": 65.0,
    "Vibration_mms": 12.0,
    "Sound_dB": 80.0,
    "Oil_Level_pct": 60.0,
    "Coolant_Level_pct": 55.0,
    "Power_Consumption_kW": 150.0,
    "Last_Maintenance_Days_Ago": 100,
    "Maintenance_History_Count": 4,
    "Failure_History_Count": 2,
    "AI_Supervision": True,
    "Error_Codes_Last_30_Days": 3,
    "AI_Override_Events": 1,
}

try:
    result = model.predict(sample)
except InvalidInput as error:
    print("Invalid input:", error.errors)
else:
    print("\n MACHINE HEALTH REPORT ")
    print("Failure Probability:", result["failure_probability"], "%")
    print("Maintenance Risk:", result["maintenance_risk"])
    print("Recommendation:", result["recommendation"])
    print("Top factors:", result["top_factors"])
