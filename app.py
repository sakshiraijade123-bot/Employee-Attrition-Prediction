
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import os

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="👥",
    layout="wide"
)


# ---------------- DARK THEME DESIGN ----------------

st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
}
/* Remove White Header */
[data-testid="stHeader"] {
    background-color: #0B1220 !important;
}

/* Main App Background */
.stApp {
    background-color: #0B1220 !important;
}

/* Toolbar Background */
[data-testid="stToolbar"] {
    background-color: transparent !important;
}

/* Main Headings */
h1 {
    color: #38BDF8 !important;
    font-weight: 800 !important;
}

h2 {
    color: #A78BFA !important;
    font-weight: 700 !important;
}

h3 {
    color: #22D3EE !important;
}


/* Normal Text */
p, label, .stMarkdown {
    color: #A5B4FC !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #111827;
    color: #A5B4FC;
}

/* Input Labels */
[data-testid="stWidgetLabel"] p {
    color: #67E8F9 !important;
}

/* Input Text */
.stSelectbox, .stNumberInput {
    color: #C4B5FD !important;
}

/* Info Box */
[data-testid="stAlert"] p {
    color: #A5B4FC !important;
}


</style>
""", unsafe_allow_html=True)


model = joblib.load("models/employee_attrition_model.pkl")

df = pd.read_csv("dataset/employee_attrition.csv")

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

# ---------------- SIDEBAR NAVIGATION ----------------

st.sidebar.title("👥 HR Analytics")
st.sidebar.caption("Employee Attrition System")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Prediction", "📊 HR Dashboard"]
)



# =====================================================
#                 PREDICTION PAGE
# =====================================================

if page == "🏠 Prediction":

    st.title("👥 Employee Attrition Prediction")
    st.subheader("Machine Learning Based HR Analytics")

    st.write(
        "Predict employee attrition risk using Machine Learning."
    )

    st.divider()

    st.info(
        "Enter employee details below to estimate attrition risk."
    )

    st.header("Employee Information")

    user_input = {}

    with st.form("employee_form"):

        col1, col2 = st.columns(2)

        categorical_columns = X.select_dtypes(
            include=["object", "category"]
        ).columns

        for i, column in enumerate(X.columns):

            sample_value = X[column].mode()[0]

            with (col1 if i % 2 == 0 else col2):

                if column in categorical_columns:

                    options = sorted(
                        X[column].dropna().unique().tolist()
                    )

                    user_input[column] = st.selectbox(
                        column,
                        options,
                        index=options.index(sample_value)
                    )

                else:

                    minimum = int(X[column].min())
                    maximum = int(X[column].max())

                    user_input[column] = st.number_input(
                        column,
                        min_value=minimum,
                        max_value=maximum,
                        value=int(sample_value),
                        step=1
                    )

        submitted = st.form_submit_button(
            "🔍 Predict Attrition Risk",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [user_input],
            columns=X.columns
        )

        prediction = model.predict(input_df)[0]

        probability = model.predict_proba(input_df)[0][1]

        st.divider()
        st.header("📈 Prediction Result")

        st.metric(
            "Estimated Attrition Risk",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        if prediction == 1:
            st.warning(
                "Higher estimated attrition risk according to this model."
            )
        else:
            st.success(
                "Lower estimated attrition risk according to this model."
            )

        st.caption(
            "This is a statistical estimate, not a certainty. "
            "It should not be used as the sole basis for employment decisions."
        )

    st.divider()

    st.caption(
        "Developed as an M.Sc. Computer Science Machine Learning Project."
    )

# =====================================================
#                 HR DASHBOARD PAGE
# =====================================================

elif page == "📊 HR Dashboard":

    st.title("📊 HR Analytics Dashboard")

    st.write(
        "Explore employee attrition patterns and workforce insights."
    )

    st.divider()

    # KPI CALCULATIONS

    total_employees = len(df)

    employees_left = (df["Attrition"] == "Yes").sum()

    employees_stayed = (df["Attrition"] == "No").sum()

    attrition_rate = (
        employees_left / total_employees
    ) * 100

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Employees", f"{total_employees:,}")

    col2.metric("Employees Left", f"{employees_left:,}")

    col3.metric("Employees Stayed", f"{employees_stayed:,}")

    col4.metric("Attrition Rate", f"{attrition_rate:.2f}%")

    st.divider()

    # DEPARTMENT-WISE ATTRITION

    st.subheader("🏢 Department-wise Attrition")

    dept_data = (
        df.groupby("Department")
        .agg(
            Total_Employees=("Attrition", "count"),
            Employees_Left=("Attrition", lambda x: (x == "Yes").sum())
        )
        .reset_index()
    )

    dept_data["Attrition_Rate"] = (
        dept_data["Employees_Left"] /
        dept_data["Total_Employees"] * 100
    )

    fig_dept = px.bar(
        dept_data,
        x="Department",
        y="Attrition_Rate",
        color="Department",
        text_auto=".2f",
        title="Attrition Rate by Department (%)",
        template="plotly_dark"
    )

    st.plotly_chart(fig_dept, use_container_width=True)

    st.divider()

    # AGE GROUP ANALYSIS

    st.subheader("👥 Age Group-wise Attrition")

    age_df = df.copy()

    age_df["Age_Group"] = pd.cut(
        age_df["Age"],
        bins=[17, 25, 35, 45, 55, 65],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65"]
    )

    age_data = (
        age_df[age_df["Attrition"] == "Yes"]
        .groupby("Age_Group", observed=False)
        .size()
        .reset_index(name="Employees_Left")
    )

    fig_age = px.bar(
        age_data,
        x="Age_Group",
        y="Employees_Left",
        text="Employees_Left",
        title="Employees Left by Age Group",
        template="plotly_dark"
    )

    st.plotly_chart(fig_age, use_container_width=True)

    st.divider()

    # OVERTIME ANALYSIS

    st.subheader("⏰ Overtime vs Attrition")

    overtime_data = (
        df.groupby(["OverTime", "Attrition"])
        .size()
        .reset_index(name="Employee_Count")
    )

    fig_overtime = px.bar(
        overtime_data,
        x="OverTime",
        y="Employee_Count",
        color="Attrition",
        barmode="group",
        text="Employee_Count",
        title="Overtime and Employee Attrition",
        template="plotly_dark"
    )

    st.plotly_chart(fig_overtime, use_container_width=True)

    st.divider()

    # JOB ROLE ANALYSIS

    st.subheader("💼 Job Role-wise Attrition")

    role_data = (
        df[df["Attrition"] == "Yes"]["JobRole"]
        .value_counts()
        .reset_index()
    )

    role_data.columns = ["JobRole", "Employees_Left"]

    fig_role = px.bar(
        role_data,
        x="Employees_Left",
        y="JobRole",
        orientation="h",
        text="Employees_Left",
        title="Employees Left by Job Role",
        template="plotly_dark"
    )

    st.plotly_chart(fig_role, use_container_width=True)

    st.divider()

    st.divider()

    # ADVANCED ML ANALYTICS

    st.header("🤖 Advanced ML Analytics")

    st.subheader("🎯 Feature Importance Analysis")

    saved_model = joblib.load(
        "models/employee_attrition_model.pkl"
    )

    classifier = saved_model.named_steps["classifier"]
    preprocessor = saved_model.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    importance = abs(classifier.coef_[0])

    feature_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    feature_df = feature_df.sort_values(
        by="Importance",
        ascending=False
    ).head(15)

    st.divider()

    # MODEL PERFORMANCE COMPARISON

    st.subheader("📊 Model Performance Comparison")

    comparison_df = pd.read_csv(
        "models/model_comparison.csv"
    )

    st.divider()

    # CONFUSION MATRIX

    st.subheader("🎯 Confusion Matrix")

    if os.path.exists("models/confusion_matrix.png"):
        st.image(
            "models/confusion_matrix.png",
            caption="Employee Attrition Confusion Matrix",
            use_container_width=True
        )

    # ROC CURVE

    st.divider()

    st.subheader("📈 ROC Curve Analysis")

    if os.path.exists("models/roc_curve.png"):
        st.image(
            "models/roc_curve.png",
            caption="ROC Curve - Logistic Regression",
            use_container_width=True
        )


    comparison_data = comparison_df.melt(
        id_vars=["Model"],
        value_vars=[
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC AUC"
        ],
        var_name="Metric",
        value_name="Score"
    )

    fig_comparison = px.bar(
        comparison_data,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        title="ML Algorithm Performance Comparison",
        template="plotly_dark",
        text_auto=".2f"
    )

    fig_comparison.update_layout(
        yaxis=dict(range=[0, 1]),
        legend_title="ML Algorithms"
    )

    st.plotly_chart(
        fig_comparison,
        use_container_width=True
    )

    fig_importance = px.bar(
        feature_df.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 15 Important Features",
        template="plotly_dark"
    )

    st.plotly_chart(
        fig_importance,
        use_container_width=True
    )

    st.caption(
        "Feature importance is based on absolute Logistic Regression "
        "coefficients. It represents model influence, not causation."
    )


    st.caption(
        "Dashboard based on the IBM HR Analytics fictional employee dataset."
    )
    st.caption(
        "These historical patterns are descriptive, not proof of causation."
    )



   