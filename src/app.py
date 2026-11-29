import streamlit as st
from src.product_predict import predict_one

st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Predictive Maintenance System")

st.write(
    "Enter machine sensor readings to predict potential equipment failure."
)

st.info(
    "Educational demonstration using synthetic data. "
    "Not validated for real industrial use."
)

st.subheader("Machine Sensor Readings")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        temperature = st.text_input("Temperature (°C)", "75")
        vibration = st.text_input("Vibration", "5")
        rotational_speed = st.text_input("Rotational Speed (RPM)", "1500")

    with col2:
        current = st.text_input("Current", "20")
        pressure = st.text_input("Pressure", "5")
        operating_hours = st.text_input("Operating Hours", "3000")

    submitted = st.form_submit_button(
        "Predict Machine Condition",
        use_container_width=True
    )

if submitted:
    readings = {
        "temperature": temperature,
        "vibration": vibration,
        "rotational_speed": rotational_speed,
        "current": current,
        "pressure": pressure,
        "operating_hours": operating_hours
    }

    try:
        result = predict_one(readings)

        st.divider()
        st.subheader("Prediction Results")

        if result["prediction"] == 1:
            st.error("⚠️ Failure Predicted")
        else:
            st.success("✅ No Failure Predicted")

        st.write("### Sensor Readings")
        st.json(result["inputs"])

        if result["imputed_features"]:
            st.warning(
                "Median imputation applied to: "
                + ", ".join(result["imputed_features"])
            )

        st.write("### Model Information")
        st.caption(result["limitation"])

    except (ValueError, FileNotFoundError) as error:
        st.error(str(error))