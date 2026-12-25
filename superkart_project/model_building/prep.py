import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = "superkart_project/data/superkart.csv"
TARGET = "Product_Store_Sales_Total"
REFERENCE_YEAR = 2026   # used to derive Store_Age; the Streamlit app uses the same value

df = pd.read_csv(RAW_PATH)

# Data cleaning: 'reg' and 'Regular' are the same sugar-content category
df["Product_Sugar_Content"] = df["Product_Sugar_Content"].replace("reg", "Regular")

# Feature engineering: store age instead of establishment year
df["Store_Age"] = REFERENCE_YEAR - df["Store_Establishment_Year"]

# Drop identifiers and the column replaced by Store_Age
df = df.drop(columns=["Product_Id", "Store_Id", "Store_Establishment_Year"])

X = df.drop(columns=[TARGET])
y = df[TARGET]

Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42) # stratify=y

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
print(f"Train shape: {Xtrain.shape}, Test shape: {Xtest.shape}")
print("Features:", list(X.columns))
print("Sugar content values:", sorted(X["Product_Sugar_Content"].unique()))
