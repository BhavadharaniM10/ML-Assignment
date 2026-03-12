import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Page Configuration ---
st.set_page_config(
    page_title="Ride Analytics ML System",
    page_icon="🚖",
    layout="wide"
)

# --- Model & Asset Loading ---
@st.cache_resource
def load_all_models():
    """Load all models and encoders from disk and cache them."""
    models = {
        "price_predictor": joblib.load("models/Gradient_Boost.pkl"),
        "service_type_predictor": joblib.load("models/ride_service_model.pkl"),
        "service_type_encoder": joblib.load("models/ride_label_encoder.pkl"),
        "anomaly_detector": joblib.load("models/isolation_forest.pkl"),
        "anomaly_scaler": joblib.load("models/isolation_scaler.pkl"),
        "clusterer": joblib.load("models/kmeans_model.pkl"),
        "cluster_scaler": joblib.load("models/scaler.pkl"),
        "source_encoder": joblib.load("models/source_encoder.pkl"),
        "destination_encoder": joblib.load("models/destination_encoder.pkl"),
        "cab_encoder": joblib.load("models/cab_encoder.pkl"),
        "cluster_labels": joblib.load("models/cluster_labels.pkl")
    }
    return models

models = load_all_models()

st.title("🚖 Ride Analytics ML System")

# --- UI: Sidebar ---
st.sidebar.title("Select Model")
option = st.sidebar.selectbox(
    "Choose Task",
    (
        "Ride Price Prediction",
        "Ride Service Type Prediction",
        "Ride Anomaly Detection",
        "Ride Pattern Clustering"
    ),
    key="main_task_selector"
)

# --- Page 1: Ride Price Prediction ---
def display_price_prediction():
    st.header("1. Ride Price Prediction")
    st.markdown("Enter ride details to predict the estimated fare. The model uses factors like distance, time, and service type.")

    with st.container():
        col1, col2, col3 = st.columns(3)
        with col1:
            distance = st.number_input("Distance (miles)", 0.0, 20.0, 1.0, key="price_dist")
            cab_type = st.selectbox("Cab Type", ["Uber", "Lyft"], key="price_cab")
        with col2:
            surge = st.number_input("Surge Multiplier", 1.0, 5.0, 1.0, key="price_surge")
            if cab_type == "Uber":
                ride_type = st.selectbox("Ride Name", ["UberX", "UberXL"], key="price_ride_uber")
            else: # Lyft
                ride_type = st.selectbox("Ride Name", ["Shared", "Lyft", "Lyft XL", "Lux", "Lux Black"], key="price_ride_lyft")
        with col3:
            hour = st.slider("Hour of Day", 0, 23, 10, key="price_hour")
            route = st.text_input("Route (e.g., Source_Destination)", "Haymarket Square_North Station", key="price_route")

    if st.button("Predict Price", type="primary"):
        sample = pd.DataFrame({
            "distance": [distance],
            "surge_multiplier": [surge],
            "hour": [hour],
            "cab_type": [cab_type],
            "name": [ride_type],
            "route": [route]
        })

        try:
            prediction = models["price_predictor"].predict(sample)
            st.metric(label="💰 Predicted Price", value=f"${prediction[0]:.2f}")
            st.success("Prediction successful!")
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")

# --- Page 2: Ride Service Type Prediction ---
def display_service_type_prediction():
    st.header("2. Ride Service Type Prediction")
    st.markdown("Predict the most likely ride service (e.g., UberX, Lyft Shared) based on trip characteristics.")

    with st.container():
        col1, col2 = st.columns(2)
        with col1:
            distance = st.number_input("Distance (miles)", 0.0, 10.0, 1.0, key="svc_dist")
            price = st.number_input("Price ($)", 0.0, 100.0, 10.0, key="svc_price")
            source = st.text_input("Source Location", "Haymarket Square", key="svc_source")
        with col2:
            surge = st.number_input("Surge Multiplier", 1.0, 5.0, 1.0, key="svc_surge")
            hour = st.slider("Hour of Day", 0, 23, 10, key="svc_hour")
            destination = st.text_input("Destination Location", "North Station", key="svc_dest")
        
        cab_type = st.selectbox("Cab Type", ["Uber", "Lyft"], key="svc_cab")

    if st.button("Predict Ride Type", type="primary"):
        sample = pd.DataFrame({
            "distance": [distance],
            "price": [price],
            "surge_multiplier": [surge],
            "hour": [hour],
            "cab_type": [cab_type],
            "source": [source],
            "destination": [destination]
        })

        # One-hot encode and align columns to match model's training features
        sample_encoded = pd.get_dummies(sample)
        model_features = models["service_type_predictor"].feature_names_in_
        sample_aligned = sample_encoded.reindex(columns=model_features, fill_value=0)

        try:
            prediction = models["service_type_predictor"].predict(sample_aligned)
            ride_name = models["service_type_encoder"].inverse_transform(prediction)
            st.metric(label="🚕 Predicted Ride Type", value=ride_name[0])
            st.success("Prediction successful!")
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")

# --- Page 3: Anomaly Detection ---
def display_anomaly_detection():
    st.header("3. Ride Anomaly Detection")
    st.markdown("Identify unusual or potentially fraudulent rides based on their price, distance, and surge multiplier.")

    with st.container():
        col1, col2 = st.columns(2)
        with col1:
            distance = st.number_input("Distance (miles)", 0.0, 20.0, 1.0, key="anom_dist")
            surge = st.number_input("Surge Multiplier", 1.0, 10.0, 1.0, key="anom_surge")
        with col2:
            price = st.number_input("Price ($)", 0.0, 200.0, 10.0, key="anom_price")
            hour = st.slider("Hour of Day", 0, 23, 10, key="anom_hour")

    if st.button("Check for Anomaly", type="primary"):
        # Note: The model expects log-transformed price
        sample = np.array([[distance, surge, hour, np.log1p(price)]])
        
        try:
            scaler = models["anomaly_scaler"]
            sample_scaled = scaler.transform(sample)
            
            model = models["anomaly_detector"]
            pred = model.predict(sample_scaled)

            if pred[0] == -1:
                st.error("⚠️ Anomalous Ride Detected!", icon="🚨")
                st.warning("This ride's characteristics are significantly different from the typical pattern.")
            else:
                st.success("✅ This appears to be a Normal Ride.", icon="👍")
        except Exception as e:
            st.error(f"An error occurred during analysis: {e}")

# --- Page 4: Ride Pattern Clustering ---
def display_ride_clustering():
    st.header("4. Ride Pattern Clustering")
    st.markdown("Group a ride into a predefined cluster (e.g., 'Short distance, low surge') to understand its pattern.")

    with st.container():
        col1, col2 = st.columns(2)
        with col1:
            distance = st.number_input("Distance (miles)", 0.0, 10.0, 1.0, key="clust_dist")
            surge = st.number_input("Surge Multiplier", 1.0, 5.0, 1.0, key="clust_surge")
            source = st.selectbox("Source", list(models["source_encoder"].classes_), key="clust_source")
            cab_type = st.selectbox("Cab Type", list(models["cab_encoder"].classes_), key="clust_cab")
        with col2:
            price = st.number_input("Price ($)", 0.0, 100.0, 10.0, key="clust_price")
            hour = st.slider("Hour of Day", 0, 23, 10, key="clust_hour")
            destination = st.selectbox("Destination", list(models["destination_encoder"].classes_), key="clust_dest")

    if st.button("Find Ride Cluster", type="primary"):
        try:
            # Encode categorical features
            source_encoded = models["source_encoder"].transform([source])[0]
            destination_encoded = models["destination_encoder"].transform([destination])[0]
            cab_encoded = models["cab_encoder"].transform([cab_type])[0]

            # Prepare sample for scaling and prediction
            sample = np.array([
                [distance, surge, hour, np.log1p(price),
                 source_encoded, destination_encoded, cab_encoded]
            ])

            sample_scaled = models["cluster_scaler"].transform(sample)
            cluster = models["clusterer"].predict(sample_scaled)[0]
            cluster_name = models["cluster_labels"].get(cluster, "Unknown Ride Pattern")

            st.metric(label="📊 Ride Cluster", value=f"Cluster {cluster}")
            st.info(f"**Pattern:** {cluster_name}", icon="🚖")
        except Exception as e:
            st.error(f"An error occurred during clustering: {e}")

# --- Main App Router ---
if option == "Ride Price Prediction":
    display_price_prediction()
elif option == "Ride Service Type Prediction":
    display_service_type_prediction()
elif option == "Ride Anomaly Detection":
    display_anomaly_detection()
elif option == "Ride Pattern Clustering":
    display_ride_clustering()