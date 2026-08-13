from pathlib import Path
import math
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "employee_performance.csv"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)

features = ["Experience", "WorkingHours", "TrainingHours", "ProjectsCompleted"]
target = "PerformanceScore"

print("Dataset shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nDescriptive statistics:\n", df.describe())

df.describe().to_csv(OUT / "descriptive_statistics.csv")
df[features + [target]].corr().to_csv(OUT / "correlation_matrix.csv")

plt.figure(figsize=(7,5))
plt.hist(df[target], bins=12)
plt.xlabel("Performance Score")
plt.ylabel("Number of Employees")
plt.title("Performance Score Distribution")
plt.tight_layout()
plt.savefig(OUT / "performance_distribution.png", dpi=160)
plt.close()

for feature in features:
    plt.figure(figsize=(7,5))
    plt.scatter(df[feature], df[target])
    plt.xlabel(feature)
    plt.ylabel(target)
    plt.title(f"{feature} vs {target}")
    plt.tight_layout()
    plt.savefig(OUT / f"{feature.lower()}_vs_performance.png", dpi=160)
    plt.close()

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
rmse = math.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

metrics = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "R2"],
    "Value": [mae, rmse, r2]
})
metrics.to_csv(OUT / "model_metrics.csv", index=False)

coefficients = pd.DataFrame({
    "Feature": features,
    "Coefficient": model.coef_
})
coefficients["AbsoluteEffect"] = coefficients["Coefficient"].abs()
coefficients.sort_values("AbsoluteEffect", ascending=False).to_csv(
    OUT / "model_coefficients.csv", index=False
)

plt.figure(figsize=(6,6))
plt.scatter(y_test, pred)
mn, mx = min(y_test.min(), pred.min()), max(y_test.max(), pred.max())
plt.plot([mn,mx], [mn,mx])
plt.xlabel("Actual Performance Score")
plt.ylabel("Predicted Performance Score")
plt.title("Actual vs Predicted Performance")
plt.tight_layout()
plt.savefig(OUT / "actual_vs_predicted.png", dpi=160)
plt.close()

print("\nModel Performance")
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2:", round(r2, 3))
print("\nCoefficients:\n", coefficients)
