from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "hour.csv"

df = pd.read_csv(DATA_PATH)

#Verificação dos intervalos
checks = {
    "hr": (0, 23),
    "season": (1, 4),
    "mnth": (1, 12),
    "weekday": (0, 6),
    "weathersit": (1, 4),
    "temp": (0, 1),
    "hum": (0, 1),
    "windspeed": (0, 1),
    "cnt": (0, None)  # cnt não tem limite superior definido
}

for column, (minimum, maximum) in checks.items():
    valid = df[column].ge(minimum)
    if maximum is not None:
        valid &= df[column].le(maximum)

    print(f"{column}: {valid.all()} (valores válidos: {valid.sum()}, total: {len(df)})")

# This code snippet reads a CSV file containing hourly data and 
# performs validation checks on specific columns to ensure that their
# values fall within defined ranges. It uses the pandas library
# to read the data and check each column against
# its respective minimum and maximum values, printing out whether
# all values are valid along with the count of valid entries
# aand the total number of entries in the DataFrame.
