import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


st.set_page_config(page_title="Online vs Store Shopping", layout="wide")
st.title("Online vs Store Shopping - Dashboard")

# Smaller default font size for charts
plt.rcParams.update({"font.size": 9})

# Load data
df = pd.read_csv("online vs store shopping dataset.csv")

# Rename columns for clarity
df = df.rename(columns={
    "age": "Age",
    "monthly_income": "Monthly_Income",
    "daily_internet_hours": "Daily_Internet_Hours",
    "smartphone_usage_years": "Smartphone_Usage_Years",
    "social_media_hours": "Social_Media_Hours",
    "online_payment_trust_score": "Online_Payment_Trust_Score",
    "tech_savvy_score": "Tech_Savvy_Score",
    "monthly_online_orders": "Monthly_Online_Orders",
    "monthly_store_visits": "Monthly_Store_Visits",
    "avg_online_spend": "Avg_Online_Spend",
    "avg_store_spend": "Avg_Store_Spend",
    "discount_sensitivity": "Discount_Sensitivity",
    "return_frequency": "Return_Frequency",
    "avg_delivery_days": "Avg_Delivery_Days",
    "delivery_fee_sensitivity": "Delivery_Fee_Sensitivity",
    "free_return_importance": "Free_Return_Importance",
    "product_availability_online": "Product_Availability_Online",
    "impulse_buying_score": "Impulse_Buying_Score",
    "need_touch_feel_score": "Need_Touch_Feel_Score",
    "brand_loyalty_score": "Brand_Loyalty_Score",
    "environmental_awareness": "Environmental_Awareness",
    "time_pressure_level": "Time_Pressure_Level",
    "gender": "Gender",
    "city_tier": "City_Tier",
    "shopping_preference": "Shopping_Preference"
})

# Data Cleaning: missing values and filtering
df_clean = df.copy()
any_missing = df_clean.isnull().values.any()
missing_counts = df_clean.isnull().sum()
missing_percentage = (df_clean.isnull().sum() / len(df_clean)) * 100
rows_with_missing = df_clean[df_clean.isnull().any(axis=1)]

if any_missing:
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    categorical_cols = df_clean.select_dtypes(exclude=[np.number]).columns
    df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())
    for col in categorical_cols:
        mode_value = df_clean[col].mode(dropna=True)
        if not mode_value.empty:
            df_clean[col] = df_clean[col].fillna(mode_value[0])

valid_preferences = ["Online", "Store", "Hybrid"]
df_clean = df_clean[df_clean["Shopping_Preference"].isin(valid_preferences)].copy()

st.sidebar.header("Filters")
pref_filter = st.sidebar.multiselect(
    "Shopping Preference",
    options=sorted(df_clean["Shopping_Preference"].unique()),
    default=sorted(df_clean["Shopping_Preference"].unique())
)
gender_filter = st.sidebar.multiselect(
    "Gender",
    options=sorted(df_clean["Gender"].unique()),
    default=sorted(df_clean["Gender"].unique())
)
city_filter = st.sidebar.multiselect(
    "City Tier",
    options=sorted(df_clean["City_Tier"].unique()),
    default=sorted(df_clean["City_Tier"].unique())
)

# If user clears all filters, reset to all to avoid empty data errors
if not pref_filter:
    pref_filter = sorted(df_clean["Shopping_Preference"].unique())
if not gender_filter:
    gender_filter = sorted(df_clean["Gender"].unique())
if not city_filter:
    city_filter = sorted(df_clean["City_Tier"].unique())

filtered_df = df_clean[
    (df_clean["Shopping_Preference"].isin(pref_filter)) &
    (df_clean["Gender"].isin(gender_filter)) &
    (df_clean["City_Tier"].isin(city_filter))
].copy()

tab1, tab2, tab3, tab4 = st.tabs(
    ["Clean Data & Charts", "Tables", "Cleaning Details", "Data Collection"]
)

with tab1:
    st.subheader("Overview")
    st.write("Filtered rows:", filtered_df.shape[0])
    st.dataframe(filtered_df.head(20))

    st.subheader("Metrics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Average income", f"{filtered_df['Monthly_Income'].mean():.2f}")
    col2.metric("Average online spend", f"{filtered_df['Avg_Online_Spend'].mean():.2f}")
    col3.metric("Average store spend", f"{filtered_df['Avg_Store_Spend'].mean():.2f}")

    st.subheader("Data Analysis")
    avg_age = filtered_df.groupby("Shopping_Preference")["Age"].mean()
    gender_count = filtered_df.groupby(["Shopping_Preference", "Gender"]).size().unstack(fill_value=0)
    avg_income = filtered_df.groupby("Shopping_Preference")["Monthly_Income"].mean()
    avg_online_orders = filtered_df.groupby("Shopping_Preference")["Monthly_Online_Orders"].mean()
    avg_store_visits = filtered_df.groupby("Shopping_Preference")["Monthly_Store_Visits"].mean()
    avg_online_spend = filtered_df.groupby("Shopping_Preference")["Avg_Online_Spend"].mean()
    avg_store_spend = filtered_df.groupby("Shopping_Preference")["Avg_Store_Spend"].mean()
    avg_impulse = filtered_df.groupby("Shopping_Preference")["Impulse_Buying_Score"].mean()
    avg_tech = filtered_df.groupby("Shopping_Preference")["Tech_Savvy_Score"].mean()

    st.write("Average age by preference:")
    st.dataframe(avg_age.rename("average_age"))

    st.write("Gender count by preference:")
    st.dataframe(gender_count)

    st.write("Average income by preference:")
    st.dataframe(avg_income.rename("average_income"))
    if not avg_income.empty:
        st.write("Highest average income preference:", avg_income.idxmax())
        st.write("Lowest average income preference:", avg_income.idxmin())

    st.write("Average monthly online orders:")
    st.dataframe(avg_online_orders.rename("average_monthly_online_orders"))

    st.write("Average monthly store visits:")
    st.dataframe(avg_store_visits.rename("average_monthly_store_visits"))

    st.write("Average online spend:")
    st.dataframe(avg_online_spend.rename("average_online_spend"))

    st.write("Average store spend:")
    st.dataframe(avg_store_spend.rename("average_store_spend"))

    st.write("Average impulse buying score:")
    st.dataframe(avg_impulse.rename("average_impulse_buying"))

    st.write("Average tech savvy score:")
    st.dataframe(avg_tech.rename("average_tech_savvy"))

    st.subheader("Chart 1: Preference counts")
    preference_counts = filtered_df["Shopping_Preference"].value_counts()
    fig1, ax1 = plt.subplots(figsize=(4.2, 2.8))
    preference_counts.plot(kind="bar", ax=ax1, color=["#4C78A8", "#F58518", "#54A24B"])
    ax1.set_title("Shopping Preference Count")
    ax1.set_xlabel("")
    ax1.set_ylabel("Count")
    for container in ax1.containers:
        ax1.bar_label(container)
    ax1.tick_params(axis="both", labelsize=8)
    st.write("Total records:", int(preference_counts.sum()))
    st.pyplot(fig1, use_container_width=True)

    st.subheader("Chart 2: Average income by preference")
    avg_income = filtered_df.groupby("Shopping_Preference")["Monthly_Income"].mean()
    fig2, ax2 = plt.subplots(figsize=(4.2, 2.8))
    avg_income.plot(kind="line", ax=ax2, color="#72B7B2", marker="o")
    for x_pos, y_val in enumerate(avg_income.values):
        ax2.annotate(
            f"{y_val:.0f}",
            (x_pos, y_val),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=7,
        )
    if len(avg_income) >= 2:
        x_vals = np.arange(len(avg_income))
        y_vals = avg_income.values
        trend = np.poly1d(np.polyfit(x_vals, y_vals, 1))
        ax2.plot(x_vals, trend(x_vals), linestyle="--", color="#4C78A8", label="Trend")
        ax2.legend()
    ax2.set_title("Average Income by Shopping Preference")
    ax2.set_xlabel("")
    ax2.set_ylabel("Average Monthly Income")
    ax2.tick_params(axis="both", labelsize=8)
    st.pyplot(fig2, use_container_width=True)

    st.subheader("Chart 3: Age vs income (by preference)")
    fig3, ax3 = plt.subplots(figsize=(4.2, 2.8))
    age_bins = list(range(18, 81, 5))
    filtered_df["Age_Bin"] = pd.cut(filtered_df["Age"], bins=age_bins, right=False)
    chart3_pref = st.selectbox(
        "Chart 3 preference",
        options=["All"] + list(pref_filter),
        index=0,
    )
    show_labels = st.checkbox("Show point labels", value=False)
    prefs_to_plot = pref_filter if chart3_pref == "All" else [chart3_pref]
    for pref in prefs_to_plot:
        subset = filtered_df[filtered_df["Shopping_Preference"] == pref]
        avg_by_bin = subset.groupby("Age_Bin", observed=True)["Monthly_Income"].mean()
        x_vals = [interval.left for interval in avg_by_bin.index]
        y_vals = avg_by_bin.values
        ax3.plot(
            x_vals,
            y_vals,
            marker="o",
            label=pref,
        )
        if show_labels and chart3_pref != "All":
            for x, y in zip(x_vals, y_vals):
                ax3.annotate(
                    f"{y:.0f}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 4),
                    ha="center",
                    fontsize=7,
                )
    ax3.set_title("Average Monthly Income by Age")
    ax3.set_xlabel("Age")
    ax3.set_ylabel("Average Monthly Income")
    ax3.legend()
    ax3.tick_params(axis="both", labelsize=8)
    st.pyplot(fig3, use_container_width=True)

    st.subheader("Top Categories")
    st.write("Total count by shopping preference:")
    st.dataframe(preference_counts.rename("count"))
    if not preference_counts.empty:
        st.write("Most common preference:", preference_counts.idxmax())

    top_city_by_pref = filtered_df.groupby("Shopping_Preference")["City_Tier"].agg(lambda x: x.value_counts().idxmax())
    st.write("Top city tier by preference:")
    st.dataframe(top_city_by_pref.rename("top_city_tier"))

with tab2:
    st.subheader("Prepared Tables (first 10 rows)")
    personal_df = df_clean[["Age", "Monthly_Income", "Gender", "City_Tier", "Shopping_Preference"]]
    online_df = df_clean[
        [
            "Daily_Internet_Hours",
            "Social_Media_Hours",
            "Online_Payment_Trust_Score",
            "Tech_Savvy_Score",
            "Monthly_Online_Orders",
            "Avg_Online_Spend",
            "Product_Availability_Online",
            "Impulse_Buying_Score",
            "Avg_Delivery_Days",
            "Delivery_Fee_Sensitivity",
            "Free_Return_Importance",
        ]
    ]
    store_df = df_clean[["Monthly_Store_Visits", "Avg_Store_Spend", "Need_Touch_Feel_Score", "Brand_Loyalty_Score"]]
    with st.expander("Personal information"):
        st.dataframe(personal_df.head(10))
    with st.expander("Online shopping"):
        st.dataframe(online_df.head(10))
    with st.expander("Store shopping"):
        st.dataframe(store_df.head(10))

with tab3:
    st.subheader("Data Cleaning")
    st.write("Any missing values:", any_missing)
    st.write("Missing values per column:")
    st.dataframe(missing_counts.rename("missing_count"))
    st.write("Missing values percentage:")
    st.dataframe(missing_percentage.rename("missing_percentage"))
    if not rows_with_missing.empty:
        st.write("Rows with missing values:")
        st.dataframe(rows_with_missing.head(10))
    else:
        st.write("Rows with missing values: none")

with tab4:
    st.subheader("Data Collection")
    st.write("Shape (rows, columns):", df.shape)
    st.write("Columns:", list(df.columns))
    st.write("First 5 rows:")
    st.dataframe(df.head(5))
    buffer = io.StringIO()
    df.info(buf=buffer)
    st.text("Info:")
    st.text(buffer.getvalue())
