# PROJECT
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 

# This is to import the csv

df = pd.read_csv("online vs store shopping dataset.csv")

# We change the name of the columns to easier to understand and more readable with underscores and capital letters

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

# print ot see it

print("\nFirst 10 rows:")
print(df.head(10))
print("Shape (rows, columns):", df.shape)
print("Columns:", list(df.columns))
print("\nInfo:")
print(df.info())

# 1. Missing values per column
missing_counts = df.isnull().sum()

# 2. Check if any missing values exist
any_missing = df.isnull().values.any()

# 3. Rows with missing values
rows_with_missing = df[df.isnull().any(axis=1)]

# 4. Percentage of missing values per column
missing_percentage = (df.isnull().sum() / len(df)) * 100

# Display results - to check for any missing values
print("Missing values per column:\n", missing_counts)
print("\nAny missing values in dataset:", any_missing)
print("\nPercentage of missing values:\n", missing_percentage)
print("\nRows with missing values:\n", rows_with_missing)

df_clean = df.copy()
if any_missing:
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    categorical_cols = df_clean.select_dtypes(exclude=[np.number]).columns
    df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())
    for col in categorical_cols:
        mode_value = df_clean[col].mode(dropna=True)
        if not mode_value.empty:
            df_clean[col] = df_clean[col].fillna(mode_value[0])

# Data Cleaning: filter relevant rows (valid shopping preferences)
valid_preferences = ["Online", "Store", "Hybrid"]
df_clean = df_clean[df_clean["Shopping_Preference"].isin(valid_preferences)].copy()

# 1. Personal Information Table
personal_df = df_clean[[
    "Age",
    "Monthly_Income",
    "Gender",
    "City_Tier",
    "Shopping_Preference"
]]


# 2. Online Shopping Table

online_df = df_clean[[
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
    "Free_Return_Importance"
]]


# 3. Store Shopping Table

store_df = df_clean[[
    "Monthly_Store_Visits",
    "Avg_Store_Spend",
    "Need_Touch_Feel_Score",
    "Brand_Loyalty_Score"
]]


# Display the tables the new tables, the tables were made to help us separate the variables into smaller blocks for easier manipulation later

print("=== Personal Information Table - First 10 rows only ===")
print(personal_df.head(10))

print("\n=== Online Shopping Table - First 10 rows only===")
print(online_df.head(10))

print("\n=== Store Shopping Table - First 10 rows only ===")
print(store_df.head(10))

# Data Analysis


# Average Age vs Shopping Preference

avg_age = df_clean.groupby("Shopping_Preference")["Age"].mean()
print("=== Average Age vs Shopping Preference ===")
print(avg_age)
print("\n")


# Gender Count vs Shopping Preference

gender_count = df_clean.groupby(["Shopping_Preference", "Gender"]).size().unstack()
print("=== Gender Count vs Shopping Preference ===")
print(gender_count)
print("\n")


# Average Income vs Shopping Preference

avg_income = df_clean.groupby("Shopping_Preference")["Monthly_Income"].mean()

highest_income_pref = avg_income.idxmax()
lowest_income_pref = avg_income.idxmin()

print("=== Average Income vs Shopping Preference ===")
print(avg_income)
print(f"\nShopping Preference with Highest Average Income: {highest_income_pref}")
print(f"Shopping Preference with Lowest Average Income: {lowest_income_pref}")

#print(f"--------------------------- Test -----------------")

# Average Online Orders vs Shopping Preference

avg_online_orders = df_clean.groupby("Shopping_Preference")["Monthly_Online_Orders"].mean()
print("Average Monthly Online Orders by Shopping Preference:\n", avg_online_orders, "\n")


# Average Store Visits vs Shopping Preference

avg_store_visits = df_clean.groupby("Shopping_Preference")["Monthly_Store_Visits"].mean()
print("Average Monthly Store Visits by Shopping Preference:\n", avg_store_visits, "\n")


# Average Online Spend vs Shopping Preference

avg_online_spend = df_clean.groupby("Shopping_Preference")["Avg_Online_Spend"].mean()
print("Average Online Spend by Shopping Preference:\n", avg_online_spend, "\n")


# Average Store Spend vs Shopping Preference

avg_store_spend = df_clean.groupby("Shopping_Preference")["Avg_Store_Spend"].mean()
print("Average Store Spend by Shopping Preference:\n", avg_store_spend, "\n")

# Average Impulse Buying Score vs Shopping Preference

avg_impulse = df_clean.groupby("Shopping_Preference")["Impulse_Buying_Score"].mean()
print("Average Impulse Buying Score by Shopping Preference:\n", avg_impulse, "\n")


# Average Tech Savvy Score vs Shopping Preference

avg_tech = df_clean.groupby("Shopping_Preference")["Tech_Savvy_Score"].mean()
print("Average Tech Savvy Score by Shopping Preference:\n", avg_tech, "\n")

# Total Count by Shopping Preference

print("=== Total Count by Shopping Preference ===")
preference_counts = df_clean["Shopping_Preference"].value_counts()
print(preference_counts)
print("\nMost Common Shopping Preference:", preference_counts.idxmax())

# Top City Tier by Shopping Preference

print("\n=== Top City Tier by Shopping Preference ===")
top_city_by_pref = df_clean.groupby("Shopping_Preference")["City_Tier"].agg(lambda x: x.value_counts().idxmax())
print(top_city_by_pref)

# Data Visualization  # Comentario de visualizacion de datos

# Grafico 1: conteo de preferencias de compra
plt.figure(figsize=(7, 4))  # Tamano del grafico
preference_counts.plot(kind="bar", color=["#4C78A8", "#F58518", "#54A24B"])  # Barra por preferencia
plt.title("Shopping Preference Count")  # Titulo
plt.xlabel("Shopping Preference")  # Etiqueta eje X
plt.ylabel("Count")  # Etiqueta eje Y
plt.tight_layout()  # Ajuste de margen
plt.show()  # Muestra el grafico

# Grafico 2: ingreso promedio por preferencia
plt.figure(figsize=(7, 4))  # Tamano del grafico
avg_income.plot(kind="bar", color="#72B7B2")  # Barra de ingresos promedio
plt.title("Average Income by Shopping Preference")  # Titulo
plt.xlabel("Shopping Preference")  # Etiqueta eje X
plt.ylabel("Average Monthly Income")  # Etiqueta eje Y
plt.tight_layout()  # Ajuste de margen
plt.show()  # Muestra el grafico

# Grafico 3: dispersion Edad vs Ingreso (coloreado por preferencia)
plt.figure(figsize=(7, 4))  # Tamano del grafico
for pref in valid_preferences:  # Recorre cada preferencia
    subset = df_clean[df_clean["Shopping_Preference"] == pref]  # Filtra por preferencia
    plt.scatter(subset["Age"], subset["Monthly_Income"], alpha=0.5, label=pref)  # Puntos por grupo
plt.title("Age vs Monthly Income by Shopping Preference")  # Titulo
plt.xlabel("Age")  # Etiqueta eje X
plt.ylabel("Monthly Income")  # Etiqueta eje Y
plt.legend()  # Muestra leyenda
plt.tight_layout()  # Ajuste de margen
plt.show()  # Muestra el grafico