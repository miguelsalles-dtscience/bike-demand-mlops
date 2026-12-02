from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "hour.csv"

# Generates the figures directory if it doesn't exist
FIGURES_PATH = ROOT / "reports" / "figures"
FIGURES_PATH.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

# 1. Hourly demand distribution Graphics
hourly = df.groupby("hr")["cnt"].mean()

plt.figure(figsize=(10, 5))
sns.lineplot(x = hourly.index, y = hourly.values)
plt.title("Average Hourly Bike Demand")
plt.xlabel("Hour of the Day")
plt.ylabel("Average Demand")
plt.grid()
plt.savefig(ROOT / "reports" / "figures" / "hourly_demand_distribution.png")
plt.close()

# 2. Seasonal demand distribution Graphics
season_names = {
    1: "Spring",
    2: "Summer",
    3: "Fall",
    4: "Winter"
}

# adding a new column for season names
df["season_name"] = df["season"].map(season_names)

seasonal = df.groupby("season_name")["cnt"].mean()

seasonal = seasonal.reindex([
    "Spring",
    "Summer",
    "Fall",
    "Winter"
])

plt.figure(figsize=(8, 5))
sns.barplot(x = seasonal.index, y = seasonal.values)
plt.title("Average Seasonal Bike Demand")
plt.xlabel("Season")
plt.ylabel("Average Demand")
plt.grid()
plt.savefig(ROOT / "reports" / "figures" / "seasonal_demand_distribution.png")
plt.close()

# 3. Weather impact on bike demand
weather_names = {
    1: "Good",
    2: "Cloudy",
    3: "Light Rain/Snow",
    4: "Heavy Rain/Snow"
}

# adding a new column for weather situation names
df["weather_name"] = df["weathersit"].map(weather_names)

weather = df.groupby("weather_name")["cnt"].mean()

# 4. Correlation between temperature and bike demand
correlation = df["temp"].corr(df["cnt"])

plt.figure(figsize=(9, 5))

sns.scatterplot(x = "temp", y = "cnt", alpha=0.5, data=df)

plt.title("Correlation between Temperature and Bike Demand")
plt.xlabel("Temperature (Normalized)")
plt.ylabel("Bike Demand")
plt.grid()
plt.savefig(ROOT / "reports" / "figures" / "temp_demand_correlation.png")
plt.close()

# 5. Average temperature and bike demand by season
season_temp = df.groupby("season_name").agg(average_temp=("temp", "mean"), average_demand=("cnt", "mean"))

# 6. Print the results
print("\nAverage Bike Demand by Weather Situation:")
print(weather)

print("\nCorrelation between Temperature and Bike Demand:")
print(correlation)

print("\nAverage Bike Demand Hourly")
print(hourly)

print("\nAverage Bike Demand by Season")
print(seasonal)

print("\nAverage Temperature and Bike Demand by Season:")
print(season_temp)