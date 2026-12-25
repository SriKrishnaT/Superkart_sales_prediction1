import pandas as pd

RAW_PATH = "superkart_project/data/superkart.csv"
TARGET = "Product_Store_Sales_Total"

# Load the raw dataset
df = pd.read_csv(RAW_PATH)

# Validate that the expected columns are present before registering it
expected_columns = [
    "Product_Id", "Product_Weight", "Product_Sugar_Content", "Product_Allocated_Area",
    "Product_Type", "Product_MRP", "Store_Id", "Store_Establishment_Year",
    "Store_Size", "Store_Location_City_Type", "Store_Type", TARGET,
]
missing = [c for c in expected_columns if c not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing expected columns: {missing}")

if df[TARGET].isna().any():
    raise ValueError(f"Target column '{TARGET}' contains missing values.")

print("Dataset registered successfully.")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Columns:", list(df.columns))
print("\nRecords per store:")
print(df["Store_Id"].value_counts())
print(f"\n{TARGET} summary:")
print(df[TARGET].describe())
