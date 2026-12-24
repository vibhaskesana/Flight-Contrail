import streamlit as st
import pandas as pd
import requests

from config import CORRIDORS
from data.opensky_client import fetch_live_states_over_corridor

st.set_page_config(page_title="Contrail Climate Impact", page_icon="✈️", layout="wide")

st.title("✈️ Indian Airspace Contrail Climate Impact Explorer")

st.markdown("""
This dashboard allows you to explore live flights over Indian domestic corridors and estimate their climate impact (CO2 & Contrails).
""")

# Sidebar for Corridor Selection
st.sidebar.header("Settings")
corridor_names = [c.name for c in CORRIDORS]
selected_corridor_name = st.sidebar.selectbox("Select a Corridor", corridor_names)

selected_corridor = next((c for c in CORRIDORS if c.name == selected_corridor_name), None)

if st.sidebar.button("Fetch Live Flights"):
    with st.spinner("Fetching live flights..."):
        try:
            live_flights = fetch_live_states_over_corridor(selected_corridor)
            if not live_flights.empty:
                st.session_state['live_flights'] = live_flights
                st.success(f"Found {len(live_flights)} live aircraft in the {selected_corridor.name} corridor.")
            else:
                st.session_state['live_flights'] = pd.DataFrame()
                st.warning(f"No live flights currently detected in the {selected_corridor.name} corridor.")
        except Exception as e:
            st.error(f"Error fetching data: {e}")

if 'live_flights' in st.session_state and not st.session_state['live_flights'].empty:
    df = st.session_state['live_flights']
    
    # Find correct column names dynamically (pyopensky versions differ)
    lat_col = 'latitude' if 'latitude' in df.columns else 'lat'
    lon_col = 'longitude' if 'longitude' in df.columns else 'lon'
    alt_col = 'geo_altitude' if 'geo_altitude' in df.columns else 'geoaltitude'
    
    # Map visualization
    st.subheader("Live Flight Map")
    map_df = df[[lat_col, lon_col]].dropna().rename(columns={lat_col: 'latitude', lon_col: 'longitude'})
    st.map(map_df)
    
    st.subheader("Flight Data")
    cols_to_show = ['icao24', 'callsign', 'origin_country', lon_col, lat_col, 'velocity', alt_col]
    st.dataframe(df[[c for c in cols_to_show if c in df.columns]])
    
    st.subheader("Climate Impact Estimator")
    callsigns = df['callsign'].dropna().str.strip().unique()
    selected_callsign = st.selectbox("Select a flight callsign to estimate impact:", callsigns)
    
    if st.button("Calculate Impact Score"):
        with st.spinner(f"Calculating climate score for {selected_callsign}..."):
            try:
                # Call the local FastAPI layer
                response = requests.get(f"http://localhost:8000/flight/{selected_callsign}/climate-score?corridor_name={selected_corridor.name}")
                if response.status_code == 200:
                    data = response.json()
                    col1, col2 = st.columns(2)
                    col1.metric("CO2 Estimate", f"{data['co2_kg_estimate']:.1f} kg")
                    col2.metric("Contrail Formed", "Yes" if data['contrail_formed'] else "No")
                    st.info(data['note'])
                else:
                    st.error(f"API Error: {response.json().get('detail', 'Unknown error')}")
            except Exception as e:
                st.error(f"Failed to connect to API: {e}. Make sure the FastAPI server is running!")
