
from pathlib import Path
import pandas as pd

# Projects path
ROOT = Path(__file__).resolve().parents[2]

# Way to the data file
DATA_PATH = ROOT / "data" / "raw" / "hour.csv"

# Loading the dataset
df = pd.read_csv(DATA_PATH)

# 1. Dimensions of the dataset
print("\n--- DIMENSIONS ---")
print(df.shape)

# 2. First few rows of the dataset
print("\n--- FIRST FEW ROWS ---")
print(df.head())

# 3. Type of each column
print("\n--- INFO ---")
df.info()

# 4. Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 5. duplicated rows
print("\n--- DUPLICATES ---")
print(df.duplicated().sum())

# 6. Descriptive statistics
print("\n--- STATISTICS ---")
print(df.describe())

# 7. Distribution of the target variable (cnt)
print("\n--- BIKE DEMAND DISTRIBUTION ---")
print(df["cnt"].describe())

# 8. Columns of the dataset
print("\n--- COLUMNS OF THE DATASET ---")
print(df.columns.tolist())

# 9. Variable types
print("\n--- VARIABLE TYPES ---")
print(df.dtypes)


