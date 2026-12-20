import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="👥",
    layout="wide"
)

# Load Model and Dataset
model = joblib.load("models/employee_attrition_model.pkl")

df = pd.read_csv("dataset/employee_attrition.csv")

# Remove unnecessary and sensitive columns
X = df.drop(
    columns=[
        "Attrition",
        "EmployeeNumber",
        "EmployeeCount",
        "Over18",
        "StandardHours",
        "Gender",
        "MaritalStatus"
    ]
)

# Application Header
st.title("👥 Employee Attrition Prediction System")
st.subheader("Machine Learning Based HR Analytics")

st.write(
    "Predict employee attrition risk using "
    "Machine Learning."
)

st.divider()

st.info(
    "Enter employee details below to estimate "
    "the attrition risk."
)

# Employee Input Form
st.header("Employee Information")

user_input = {}

with st.form("employee_form"):

    col1, col2 = st.columns(2)

    for i, column in enumerate(X.columns):

        sample_value = X[column].mode()[0]

        if column in X.select_dtypes(
            include=["object", "str"]
        ).columns:

            options = sorted(
                X[column].dropna().unique().tolist()
            )

            if column == "BusinessTravel":
                options = [
                    sample_value
                ] + [
                    value for value in options
                    if value != sample_value
                ]

            with (col1 if i % 2 == 0 else col2):
                user_input[column] = st.selectbox(
                    column,
                    options,
                    index=options.index(sample_value)
                )

        else:
            minimum = int(X[column].min())
            maximum = int(X[column].max())

            with (col1 if i % 2 == 0 else col2):
                user_input[column] = st.number_input(
                    column,
                    min_value=minimum,
                    max_value=maximum,
                    value=int(sample_value),
                    step=1
                )

    submitted = st.form_submit_button(
        "Predict Attrition Risk",
        use_container_width=True
    )

# Prediction
if submitted:

    input_df = pd.DataFrame(
        [user_input],
        columns=X.columns
    )

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(
        input_df
    )[0][1]

    st.divider()
    st.header("Prediction Result")

    st.metric(
        "Estimated Attrition Risk",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    if prediction == 1:
        st.warning(
            "Higher estimated attrition risk. "
            "Consider reviewing employee support needs."
        )
    else:
        st.success(
            "Lower estimated attrition risk "
            "according to this model."
        )

    st.caption(
        "This is a statistical estimate, not a certainty. "
        "It should not be used as the sole basis for "
        "employment decisions."
    )

st.divider()

st.caption(
    "Developed as an M.Sc. Computer Science Machine Learning Project."
)

# ---------------- HR ANALYTICS DASHBOARD ----------------

st.divider()
st.header("📊 HR Analytics Dashboard")

# Load dataset
df = pd.read_csv("dataset/employee_attrition.csv")

# KPI Calculations
total_employees = len(df)
employees_left = (df["Attrition"] == "Yes").sum()
employees_stayed = (df["Attrition"] == "No").sum()
attrition_rate = (employees_left / total_employees) * 100

# KPI Cards
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Employees", total_employees)
col2.metric("Employees Left", employees_left)
col3.metric("Employees Stayed", employees_stayed)
col4.metric("Attrition Rate", f"{attrition_rate:.2f}%")

st.divider()

# Department-wise Attrition
st.subheader("🏢 Department-wise Attrition")

dept_data = df[df["Attrition"] == "Yes"]["Department"].value_counts()

st.bar_chart(dept_data)

# Age-wise Attrition
st.subheader("👥 Age-wise Attrition")

age_data = df[df["Attrition"] == "Yes"]["Age"]

st.histogram if False else None
st.bar_chart(age_data.value_counts().sort_index())

# Overtime Analysis
st.subheader("⏰ Overtime vs Attrition")

overtime_data = pd.crosstab(
    df["OverTime"],
    df["Attrition"]
)

st.bar_chart(overtime_data)
