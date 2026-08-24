"""Quick model inspector for JalDrishti AI V6."""
import joblib

FEATURES = [
    "population", "agri_area_ha", "rainfall_mm", "temperature_c",
    "reservoir_pct", "groundwater_depth_m", "month", "year",
]

demand = joblib.load("models/demand_model.joblib")
availability = joblib.load("models/availability_model.joblib")
metrics = joblib.load("models/metrics.joblib")

print("\n=== DEMAND MODEL ===")
print(demand)
print("Trees:", len(demand.estimators_))
for name, score in sorted(zip(FEATURES, demand.feature_importances_), key=lambda x: x[1], reverse=True):
    print(f"  {name:24s} {score:.4f}")

print("\n=== AVAILABILITY MODEL ===")
print(availability)
print("Trees:", len(availability.estimators_))
for name, score in sorted(zip(FEATURES, availability.feature_importances_), key=lambda x: x[1], reverse=True):
    print(f"  {name:24s} {score:.4f}")

print("\n=== METRICS ===")
print(metrics)
