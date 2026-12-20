
import pandas as pd

# Load Dataset
df = pd.read_csv("dataset/employee_attrition.csv")

print("Original Dataset Shape:", df.shape)

# Remove unnecessary columns
columns_to_drop = [
    "EmployeeNumber",
    "EmployeeCount",
    "Over18",
    "StandardHours"
]

df.drop(columns=columns_to_drop, inplace=True)

print("\nAfter Removing Columns:", df.shape)

# Check missing values
print("\nMissing Values:", df.isnull().sum().sum())

# Check duplicates
print("Duplicate Records:", df.duplicated().sum())

# Convert target column
df["Attrition"] = df["Attrition"].map({
    "Yes": 1,
    "No": 0
})

print("\nTarget Values:")
print(df["Attrition"].value_counts())

# Separate features and target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# Categorical columns
categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nCategorical Columns:")
print(categorical_columns)

# Numerical columns
numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

print("\nNumerical Columns:")
print(numerical_columns)

print("\nData Preprocessing Completed Successfully!")
