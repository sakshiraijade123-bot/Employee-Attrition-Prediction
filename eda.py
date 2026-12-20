import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/employee_attrition.csv")

# Graph style
sns.set_theme(style="whitegrid")

# 1. Attrition Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Attrition")
plt.title("Employee Attrition Distribution")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")
plt.savefig("attrition_distribution.png")
plt.show()

# 2. Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="Age", bins=20, kde=True)
plt.title("Employee Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Employees")
plt.savefig("age_distribution.png")
plt.show()

# 3. Overtime vs Attrition Rate
overtime_rate = (
    df.groupby("OverTime")["Attrition"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

plt.figure(figsize=(7, 5))
overtime_rate.plot(kind="bar")
plt.title("Attrition Rate by Overtime")
plt.xlabel("OverTime")
plt.ylabel("Attrition Rate (%)")
plt.xticks(rotation=0)
plt.savefig("overtime_attrition.png")
plt.show()

# 4. Department-wise Attrition Rate
department_rate = (
    df.groupby("Department")["Attrition"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

plt.figure(figsize=(8, 5))
department_rate.plot(kind="bar")
plt.title("Department-wise Attrition Rate")
plt.xlabel("Department")
plt.ylabel("Attrition Rate (%)")
plt.xticks(rotation=15)
plt.savefig("department_attrition.png")
plt.show()

# 5. Job Satisfaction vs Attrition
plt.figure(figsize=(8, 5))
sns.barplot(
    data=df,
    x="JobSatisfaction",
    y=df["Attrition"].eq("Yes").astype(int) * 100
)
plt.title("Job Satisfaction vs Attrition")
plt.xlabel("Job Satisfaction Level")
plt.ylabel("Attrition Rate (%)")
plt.savefig("satisfaction_attrition.png")
plt.show()

print("All 5 EDA Graphs Generated Successfully!")
