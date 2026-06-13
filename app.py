import streamlit as st
import pandas as pd
import pickle

# Load model and encoders
@st.cache_resource
def load_files():
    with open("random_forest_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("label_encoders_dict.pkl", "rb") as file:
        label_encoders = pickle.load(file)

    return model, label_encoders

loaded_model, loaded_label_encoders = load_files()

st.title("🚚 Delivery Time Prediction")

# Input Widgets
distance_km = st.slider(
    "Distance (km)",
    min_value=0.59,
    max_value=19.99,
    value=10.0,
    step=0.1
)

preparation_time = st.slider(
    "Preparation Time (min)",
    min_value=5,
    max_value=29,
    value=17
)

courier_experience = st.slider(
    "Courier Experience (yrs)",
    min_value=0.0,
    max_value=9.0,
    value=4.5,
    step=0.5
)

weather = st.selectbox(
    "Weather",
    loaded_label_encoders["Weather"].classes_.tolist()
)

traffic_level = st.selectbox(
    "Traffic Level",
    loaded_label_encoders["Traffic_Level"].classes_.tolist()
)

time_of_day = st.selectbox(
    "Time of Day",
    loaded_label_encoders["Time_of_Day"].classes_.tolist()
)

vehicle_type = st.selectbox(
    "Vehicle Type",
    loaded_label_encoders["Vehicle_Type"].classes_.tolist()
)

if st.button("Predict Delivery Time"):

    # Encode categorical variables
    Weather = loaded_label_encoders["Weather"].transform([weather])[0]
    Traffic_Level = loaded_label_encoders["Traffic_Level"].transform([traffic_level])[0]
    Time_of_Day = loaded_label_encoders["Time_of_Day"].transform([time_of_day])[0]
    Vehicle_Type = loaded_label_encoders["Vehicle_Type"].transform([vehicle_type])[0]

    # Feature Engineering
    Peak_Hours = 1 if time_of_day in ["Evening", "Afternoon"] else 0

    traffic_mapping = {
        "Low": 0,
        "Medium": 1,
        "High": 2,
        "Jams": 3
    }

    Traffic_Level_Mapped = traffic_mapping[traffic_level]

    Distance_Traffic_Interaction = distance_km * Traffic_Level_Mapped
    Preparation_Weather_Interaction = preparation_time * Weather
    Distance_km_sq = distance_km ** 2
    Preparation_Time_min_sq = preparation_time ** 2

    # Create input dataframe
    input_data = pd.DataFrame([{
        'Distance_km': distance_km,
        'Weather': Weather,
        'Traffic_Level': Traffic_Level,
        'Time_of_Day': Time_of_Day,
        'Vehicle_Type': Vehicle_Type,
        'Preparation_Time_min': preparation_time,
        'Courier_Experience_yrs': courier_experience,
        'Peak_Hours': Peak_Hours,
        'Traffic_Level_Mapped': Traffic_Level_Mapped,
        'Distance_Traffic_Interaction': Distance_Traffic_Interaction,
        'Preparation_Weather_Interaction': Preparation_Weather_Interaction,
        'Distance_km_sq': Distance_km_sq,
        'Preparation_Time_min_sq': Preparation_Time_min_sq
    }])

    prediction = loaded_model.predict(input_data)[0]

    st.success(
        f"📦 Predicted Delivery Time: {prediction:.2f} minutes"
    )