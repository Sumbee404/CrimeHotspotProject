import streamlit as st
import streamlit.components.v1 as components
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import time
import numpy as np
from pathlib import Path

# Utility functions for risk analysis
def build_cluster_hour_risk(df):
    """Build risk scores for each cluster by hour"""
    # Create pivot table of crime counts by cluster and hour
    pivot = pd.pivot_table(
        df,
        values='crime_type',
        index='cluster',
        columns='hour',
        aggfunc='count',
        fill_value=0
    )
    
    # Normalize by hour
    hour_totals = pivot.sum()
    normalized = pivot.div(hour_totals, axis=1)
    
    # Calculate risk scores (0-100)
    risk_scores = (normalized * 100).round(1)
    risk_scores.columns = [f"{hour:02d}:00" for hour in risk_scores.columns]
    
    return risk_scores

def top_risk_windows(risk_df, n=5):
    """Find top N highest risk time windows for each cluster"""
    results = []
    for cluster in risk_df.index:
        cluster_risks = risk_df.loc[cluster]
        top_hours = cluster_risks.nlargest(n)
        for hour, risk in top_hours.items():
            results.append({
                'cluster': cluster,
                'time_window': hour,
                'risk_score': risk
            })
    return pd.DataFrame(results).sort_values('risk_score', ascending=False)

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="Smart Patrol AI - Real-time",
    page_icon="🚓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# CUSTOM CSS FOR STYLING
# ============================================
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .risk-very-high {
        background: linear-gradient(135deg, #ff0844 0%, #ffb199 100%);
    }
    
    .risk-high {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    }
    
    .risk-medium {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    }
    
    .risk-low {
        background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
    }
    
    .realtime-badge {
        display: inline-block;
        background: #ff4757;
        color: white;
        padding: 0.3rem 0.6rem;
        border-radius: 15px;
        font-size: 0.8rem;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.6; }
    }
    
    .alert-box {
        background: #fff3cd;
        border-left: 4px solid #ff4757;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    
    .success-box {
        background: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    
    .patrol-card {
        background: white;
        border-left: 4px solid #667eea;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .immediate-priority {
        border-left-color: #ff0844;
        background: #fff5f5;
    }
    
    .high-priority {
        border-left-color: #ff6b6b;
        background: #fff8f8;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# API CONFIGURATION
# ============================================
# point frontend to local FastAPI server (default port 8000)
API_BASE_URL = "http://127.0.0.1:8000/api"

def fetch_api_data(endpoint):
    """Fetch data from backend API"""
    try:
        response = requests.get(f"{API_BASE_URL}/{endpoint}", timeout=5)
        if response.status_code == 200:
            return response.json()
        else:
            return None
    except Exception as e:
        st.error(f"⚠️ API Connection Error: {str(e)}")
        return None

def post_api_data(endpoint, data):
    """Post data to backend API"""
    try:
        response = requests.post(f"{API_BASE_URL}/{endpoint}", json=data, timeout=10)
        if response.status_code == 200:
            return response.json()
        else:
            error_msg = response.json().get('error', 'Unknown error')
            return {'error': error_msg}
    except Exception as e:
        return {'error': f"API Connection Error: {str(e)}"}

# ============================================
# HEADER WITH LIVE STATUS
# ============================================
st.markdown('<h1 class="main-header">🚓 Smart Patrol AI - Real-time Dashboard</h1>', unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #666; font-size: 1.2rem;'>AI-Powered Crime Prediction & Live Patrol Optimization</p>", unsafe_allow_html=True)

# Live status indicator
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    status_data = fetch_api_data("status")
    if status_data and status_data.get('api') == 'running':
        realtime_info = status_data.get('realtime_status', {})
        st.success(f"🟢 System Online | Mode: Real-time | New Crimes: {realtime_info.get('new_crimes_reported', 0)}")
    else:
        st.error("🔴 System Offline - Please start the backend server")

st.markdown("---")

# ============================================
# SIDEBAR
# ============================================
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/police-badge.png", width=80)
    st.title("Navigation")
    
    page = st.radio(
        "Select View:",
        ["🏠 Real-time Overview", "📝 Report Crime", "🗺️ Crime Map", "📊 Analytics", 
         "⚠️ Risk Predictions", "🚨 Live Patrol", "📍 Area Details"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.subheader("Quick Stats")
    
    if status_data:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Historical", status_data.get('historical_data', {}).get('total_crimes', 0))
        with col2:
            realtime_crimes = status_data.get('realtime_status', {}).get('new_crimes_reported', 0)
            st.metric("New Today", realtime_crimes, delta=realtime_crimes if realtime_crimes > 0 else None)
        
        st.metric("Total Areas", status_data.get('historical_data', {}).get('total_areas', 0))
    
    st.markdown("---")
    
    # Real-time updates toggle
    auto_refresh = st.checkbox("🔴 Auto Refresh (30s)", value=True)
    
    if status_data and status_data.get('realtime_status'):
        last_update = status_data['realtime_status'].get('last_update', '')
        if last_update:
            update_time = datetime.fromisoformat(last_update).strftime('%H:%M:%S')
            st.caption(f"Last Update: {update_time}")
    
    if auto_refresh:
        st.caption("⏱️ Next refresh in 30s")

# initialize some session state defaults used across pages
if 'show_hotspots' not in st.session_state:
    st.session_state['show_hotspots'] = True
if 'show_realtime' not in st.session_state:
    st.session_state['show_realtime'] = True

# default map style used in plotly mapbox traces
map_style = "open-street-map"

# ============================================
# PAGE: REAL-TIME OVERVIEW
# ============================================
if page == "🏠 Real-time Overview":
    st.header("📊 Real-time System Overview")
    
    # Fetch data
    crime_stats = fetch_api_data("crime-stats")
    realtime_stats = fetch_api_data("realtime-stats")
    patrol_data = fetch_api_data("patrol-recommendations")
    
    if crime_stats:
        # Real-time Alert Banner
        if realtime_stats and realtime_stats.get('total_new_crimes', 0) > 0:
            st.markdown(f"""
            <div class="alert-box">
                <h3>⚠️ LIVE ALERT: {realtime_stats['total_new_crimes']} New Crime(s) Reported</h3>
                <p>Areas affected: {realtime_stats['areas_affected']} | Last update: {datetime.fromisoformat(realtime_stats['last_update']).strftime('%H:%M:%S')}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Key Metrics Row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            total = crime_stats['historical']['total_crimes']
            new = crime_stats['realtime']['new_crimes_count']
            st.metric("Total Crimes", f"{total + new}", delta=f"+{new} new")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Areas Monitored", crime_stats['historical']['total_areas'])
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            trend = crime_stats['combined']['trend']
            trend_emoji = "📈" if trend == "increasing" else "📊"
            st.metric("Trend", trend.title(), delta=trend_emoji)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            active_areas = crime_stats['realtime']['areas_affected']
            st.metric("Active Areas", active_areas, delta=f"{active_areas} today")
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Real-time vs Historical
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Historical vs Real-time")
            comparison_data = {
                'Category': ['Historical Crimes', 'New Crimes Today'],
                'Count': [
                    crime_stats['historical']['total_crimes'],
                    crime_stats['realtime']['new_crimes_count']
                ]
            }
            fig = px.bar(pd.DataFrame(comparison_data), x='Category', y='Count',
                        color='Category', color_discrete_sequence=['#667eea', '#ff4757'])
            fig.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("🎯 Top Crime Areas (Historical)")
            if crime_stats['historical']['top_crime_areas']:
                top_areas = pd.DataFrame(
                    list(crime_stats['historical']['top_crime_areas'].items()),
                    columns=['Area', 'Crimes']
                ).head(5)
                fig = px.bar(top_areas, x='Crimes', y='Area', orientation='h',
                            color='Crimes', color_continuous_scale='Reds')
                fig.update_layout(showlegend=False, height=300)
                st.plotly_chart(fig, use_container_width=True)
        
        # Live Patrol Recommendations
        if patrol_data and patrol_data.get('realtime_alerts'):
            st.subheader("🚨 IMMEDIATE PATROL ALERTS")
            for alert in patrol_data['realtime_alerts'][:3]:
                priority_color = "🔴" if alert['priority'] == 'IMMEDIATE' else "🟡"
                st.warning(f"{priority_color} **{alert['area']}**: {alert['new_crimes']} new crimes reported - Priority: {alert['priority']}")

# ============================================
# PAGE: REPORT CRIME (MAIN FEATURE)
# ============================================
elif page == "📝 Report Crime":
    st.header("📝 Report New Crime - Real-time Prediction")
    
    st.info("🔴 **Live System**: Enter crime details to get instant AI risk prediction")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        with st.form("crime_report_form"):
            st.subheader("Crime Details")
            
            # Essential Information
            area_name = st.text_input("📍 Area/Location Name", 
                                     placeholder="e.g., Connaught Place, Rohini, Dwarka")
            
            crime_type = st.selectbox(
                "🔍 Crime Type",
                ["Cybercrime", "Theft", "Robbery", "Fraud", "Assault", 
                 "Burglary", "Hacking", "Identity Theft", "Phishing", "Other"]
            )
            
            st.markdown("---")
            st.subheader("Area Demographics (Optional - for better prediction)")
            
            col_a, col_b = st.columns(2)
            with col_a:
                population = st.number_input("Population", min_value=1000, max_value=10000000, 
                                            value=100000, step=10000)
                area_sq_km = st.number_input("Area (sq. km)", min_value=0.1, max_value=500.0, 
                                             value=10.0, step=0.5)
                police_stations = st.number_input("Police Stations", min_value=1, max_value=20, 
                                                 value=2)
            
            with col_b:
                avg_response_time = st.number_input("Avg Response Time (min)", 
                                                   min_value=1, max_value=60, value=15)
                crime_rate = st.number_input("Crime Rate per 1000", min_value=0.1, 
                                            max_value=100.0, value=5.0, step=0.1)
            
            st.markdown("---")
            st.subheader("Crime Pattern Data (Optional)")
            
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                weekday_crimes = st.slider("Recent Weekday Crimes", 0, 50, 10)
                weekend_crimes = st.slider("Recent Weekend Crimes", 0, 50, 5)
            with col_b:
                night_crimes = st.slider("Night Crimes", 0, 50, 4)
                evening_crimes = st.slider("Evening Crimes", 0, 50, 3)
            with col_c:
                crime_diversity = st.slider("Crime Type Diversity", 1, 10, 4)
                theft_count = st.slider("Recent Thefts", 0, 20, 2)
            
            submit_button = st.form_submit_button("🚀 Submit & Get Prediction", use_container_width=True)
        
        if submit_button:
            if not area_name:
                st.error("❌ Please enter an area name")
            else:
                with st.spinner("🔄 Processing crime report and generating prediction..."):
                    payload = {
                        "area_name": area_name,
                        "crime_type": crime_type,
                        "population": population,
                        "area_sq_km": area_sq_km,
                        "police_stations": police_stations,
                        "avg_response_time": avg_response_time,
                        "crime_rate_per_1000": crime_rate,
                        "weekday_crimes": weekday_crimes,
                        "weekend_crimes": weekend_crimes,
                        "night_crimes": night_crimes,
                        "evening_crimes": evening_crimes,
                        "crime_diversity": crime_diversity,
                        "theft_count": theft_count,
                        "assault_count": 1,
                        "burglary_count": 0,
                        "population_density": population / area_sq_km
                    }
                    
                    result = post_api_data("report-crime", payload)
                    
                    if 'error' in result:
                        st.error(f"❌ {result['error']}")
                    else:
                        st.success("✅ Crime Reported Successfully!")
                        
                        # Display prediction results
                        st.markdown("---")
                        st.subheader("🎯 AI Prediction Results")
                        
                        prediction = result.get('prediction', {})
                        if isinstance(prediction, dict):
                            risk_category = prediction.get('risk_category', 'N/A')
                            risk_score = prediction.get('risk_score', 'N/A')
                            predicted_crimes = prediction.get('predicted_crimes', 'N/A')
                        else:
                            risk_category = 'N/A'
                            risk_score = 'N/A'
                            predicted_crimes = 'N/A'
                        
                        # Risk-based styling
                        risk_class = {
                            'Very High': 'risk-very-high',
                            'High': 'risk-high',
                            'Medium': 'risk-medium',
                            'Low': 'risk-low'
                        }.get(risk_category, 'risk-medium')
                        
                        col_a, col_b, col_c = st.columns(3)
                        with col_a:
                            st.markdown(f'<div class="metric-card {risk_class}">', unsafe_allow_html=True)
                            st.metric("Risk Category", risk_category)
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with col_b:
                            st.markdown(f'<div class="metric-card {risk_class}">', unsafe_allow_html=True)
                            st.metric("Risk Score", f"{risk_score}/100")
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with col_c:
                            st.markdown(f'<div class="metric-card {risk_class}">', unsafe_allow_html=True)
                            st.metric("Predicted Crimes", f"{predicted_crimes}")
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        # Recommendation
                        if risk_category in ['Very High', 'High']:
                            st.error(f"⚠️ **ALERT**: Area '{area_name}' is marked as {risk_category} risk. Immediate patrol recommended!")
                        elif risk_category == 'Medium':
                            st.warning(f"📊 Area '{area_name}' has Medium risk. Regular monitoring suggested.")
                        else:
                            st.info(f"✅ Area '{area_name}' has Low risk. Standard patrol schedule.")
                        
                        # Crime ID
                        st.caption(f"Crime ID: {result['crime_id']} | Reported: {datetime.fromisoformat(result['timestamp']).strftime('%Y-%m-%d %H:%M:%S')}")
    
    with col2:
        st.subheader("📋 Recent Reports")
        realtime_crimes = fetch_api_data("realtime-crimes")
        
        if realtime_crimes and realtime_crimes.get('crimes'):
            st.metric("Total New Reports", realtime_crimes['total_new_crimes'])
            
            for crime in realtime_crimes['crimes'][-5:]:  # Last 5
                with st.container():
                    st.markdown(f"**{crime['area_name']}**")
                    st.caption(f"{crime['crime_type']} | {crime['id']}")
                    st.caption(datetime.fromisoformat(crime['timestamp']).strftime('%H:%M:%S'))
                    st.markdown("---")
        else:
            st.info("No new reports yet")

# ============================================
# PAGE: CRIME MAP
# ============================================
elif page == "🗺️ Crime Map":
    st.header("🗺️ Interactive Crime Map - Real-time")
    
    # Embed the interactive map using components.html
    map_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
        <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.css" />
        <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.Default.css" />
        <link rel="stylesheet" href="https://unpkg.com/leaflet-routing-machine@3.2.12/dist/leaflet-routing-machine.css" />
        <style>
            #map { height: 600px; width: 100%; }
            .leaflet-popup-content-wrapper { background: rgba(255,255,255,0.9); }
            .leaflet-popup-content { font-size: 14px; }
            .popup-title { font-weight: bold; color: #1E88E5; margin-bottom: 5px; }
            .popup-detail { font-size: 12px; color: #666; }
        </style>
    </head>
    <body>
        <div id="map"></div>
        <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
        <script src="https://unpkg.com/leaflet.markercluster@1.5.3/dist/leaflet.markercluster.js"></script>
        <script src="https://unpkg.com/leaflet.heat@0.2.0/dist/leaflet-heat.js"></script>
        <script src="https://unpkg.com/leaflet-routing-machine@3.2.12/dist/leaflet-routing-machine.js"></script>
        <script>
            const API_URL = 'http://127.0.0.1:8000';
            const POLICE_STATION = {
                lat: 30.3165,
                lng: 78.0322,
                name: 'Dehradun Central Police Station'
            };
            
            const map = L.map('map').setView([POLICE_STATION.lat, POLICE_STATION.lng], 13);
            
            L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
                attribution: '© OpenStreetMap contributors',
                maxZoom: 19
            }).addTo(map);

            const crimeMarkers = L.markerClusterGroup();
            const hotspotLayer = L.layerGroup().addTo(map);
            const routeLayer = L.layerGroup().addTo(map);
            let heatmapLayer = null;
            let routingControl = null;

            // Police Station Marker
            const policeIcon = L.divIcon({
                className: 'police-station-marker',
                html: '🏛️',
                iconSize: [30, 30]
            });

            L.marker([POLICE_STATION.lat, POLICE_STATION.lng], {
                icon: policeIcon,
                title: POLICE_STATION.name
            }).addTo(map);

            // Add controls
            L.control.layers({
                'OpenStreetMap': L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png'),
                'Satellite': L.tileLayer('https://{s}.google.com/vt/lyrs=s&x={x}&y={y}&z={z}', {
                    maxZoom: 20,
                    subdomains: ['mt0', 'mt1', 'mt2', 'mt3']
                })
            }, {
                'Crime Clusters': crimeMarkers,
                'Hotspots': hotspotLayer,
                'Route': routeLayer
            }).addTo(map);

            // Load initial data
            fetch(API_URL + '/api/crimes')
                .then(response => response.json())
                .then(data => {
                    data.forEach(crime => {
                        const marker = L.marker([crime.location.lat, crime.location.lng])
                            .bindPopup(`
                                <div class="popup-title">${crime.crime_type}</div>
                                <div class="popup-detail">
                                    <strong>Time:</strong> ${new Date(crime.timestamp).toLocaleString()}<br>
                                    <strong>Severity:</strong> ${crime.severity}/5
                                </div>
                            `);
                        crimeMarkers.addLayer(marker);
                    });
                    map.addLayer(crimeMarkers);
                });
        </script>
    </body>
    </html>
    """
    
    # use the explicit components module to embed raw HTML
    components.html(map_html, height=600)
    
    # Controls below the map
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.rerun()
    with col2:
        if st.button("🔥 Toggle Hotspots", use_container_width=True):
            st.session_state['show_hotspots'] = not st.session_state.get('show_hotspots', True)
    with col3:
        if st.button("🚓 Generate Patrol Route", use_container_width=True):
            st.session_state['generate_route'] = True
    
    # Create base map with real data
    # load hotspot and crime data from API (backend may return different shapes)
    hotspots_data = fetch_api_data("hotspots") or []
    crimes_data_map = fetch_api_data("crimes") or []

    show_hotspots = st.session_state.get('show_hotspots', True)
    show_realtime = st.session_state.get('show_realtime', True)

    # normalize hotspots into a DataFrame with expected columns
    hotspot_df = None
    if hotspots_data and isinstance(hotspots_data, list) and len(hotspots_data) > 0:
        rows = []
        for i, h in enumerate(hotspots_data):
            center = h.get('center') if isinstance(h, dict) else getattr(h, 'center', None)
            lat = center.get('lat') if isinstance(center, dict) and center.get('lat') is not None else (getattr(center, 'lat', None) if center is not None else None)
            lon = center.get('lng') if isinstance(center, dict) and center.get('lng') is not None else (getattr(center, 'lng', None) if center is not None else None)
            crime_count = h.get('crime_count', 0) if isinstance(h, dict) else getattr(h, 'crime_count', 0)
            area_name = h.get('area_name') if isinstance(h, dict) else getattr(h, 'area_name', f'hotspot_{i}')
            crime_types = h.get('crime_types', {}) if isinstance(h, dict) else getattr(h, 'crime_types', {})
            dominant = None
            try:
                if isinstance(crime_types, dict) and crime_types:
                    dominant = max(crime_types.items(), key=lambda x: x[1])[0]
            except Exception:
                dominant = None

            rows.append({
                'area_name': area_name,
                'center_lat': lat if lat is not None else 0.0,
                'center_lon': lon if lon is not None else 0.0,
                'crime_count': crime_count,
                'dominant_crime': dominant or 'Unknown',
                'has_realtime_activity': h.get('has_realtime_activity', False) if isinstance(h, dict) else getattr(h, 'has_realtime_activity', False)
            })

        hotspot_df = pd.DataFrame(rows)
        
    # render viewport when we have hotspot data
    if hotspot_df is not None and len(hotspot_df) > 0:
        fig = go.Figure()

        # Add hotspots layer
        if show_hotspots:
            # Separate active and inactive hotspots
            active_hotspots = hotspot_df[hotspot_df['has_realtime_activity'] == True]
            inactive_hotspots = hotspot_df[hotspot_df['has_realtime_activity'] == False]

            # Add inactive hotspots
            if len(inactive_hotspots) > 0:
                fig.add_trace(go.Scattermapbox(
                    lat=inactive_hotspots['center_lat'],
                    lon=inactive_hotspots['center_lon'],
                    mode='markers',
                    marker=dict(
                        size=inactive_hotspots['crime_count'] * 2,
                        color='orange',
                        opacity=0.6,
                        sizemode='diameter'
                    ),
                    text=inactive_hotspots['area_name'],
                    hovertemplate='<b>%{text}</b><br>' +
                                  'Crimes: %{customdata[0]}<br>' +
                                  'Type: %{customdata[1]}<br>' +
                                  'Status: Inactive<extra></extra>',
                    customdata=inactive_hotspots[['crime_count', 'dominant_crime']].values,
                    name='Historical Hotspots'
                ))

            # Add active hotspots (with pulsing effect)
            if len(active_hotspots) > 0:
                fig.add_trace(go.Scattermapbox(
                    lat=active_hotspots['center_lat'],
                    lon=active_hotspots['center_lon'],
                    mode='markers',
                    marker=dict(
                        size=active_hotspots['crime_count'] * 2.5,
                        color='red',
                        opacity=0.8,
                        sizemode='diameter'
                    ),
                    text=active_hotspots['area_name'],
                    hovertemplate='<b>🔴 %{text}</b><br>' +
                                  'Crimes: %{customdata[0]}<br>' +
                                  'Type: %{customdata[1]}<br>' +
                                  'Status: ACTIVE<extra></extra>',
                    customdata=active_hotspots[['crime_count', 'dominant_crime']].values,
                    name='🔴 Active Hotspots'
                ))

        # Add real-time crimes layer
        if show_realtime and crimes_data_map:
            try:
                realtime_df = pd.DataFrame(crimes_data_map)
            except Exception:
                realtime_df = None

            if realtime_df is not None:
                # If we have hotspots, jitter crimes around hotspots for demo
                if hotspot_df is not None and len(hotspot_df) > 0:
                    import numpy as np
                    np.random.seed(42)
                    base_lat = hotspot_df['center_lat'].mean()
                    base_lon = hotspot_df['center_lon'].mean()
                    realtime_lats = base_lat + np.random.uniform(-0.05, 0.05, len(realtime_df))
                    realtime_lons = base_lon + np.random.uniform(-0.05, 0.05, len(realtime_df))

                    fig.add_trace(go.Scattermapbox(
                        lat=realtime_lats,
                        lon=realtime_lons,
                        mode='markers',
                        marker=dict(
                            size=12,
                            color='#ff4757',
                            opacity=1,
                            symbol='circle'
                        ),
                        text=realtime_df.get('area_name', None),
                        hovertemplate='<b>NEW CRIME</b><br>' +
                                      'Area: %{text}<br>' +
                                      'Type: %{customdata[0]}<br>' +
                                      'Time: %{customdata[1]}<extra></extra>',
                        customdata=realtime_df[['crime_type', 'timestamp']].values if set(['crime_type','timestamp']).issubset(realtime_df.columns) else None,
                        name='🆕 Live Reports'
                    ))
                else:
                    # If no hotspots, try to use crime coordinates directly
                    if {'location'}.issubset(realtime_df.columns):
                        lats = realtime_df['location'].apply(lambda x: x.get('lat') if isinstance(x, dict) else None)
                        lons = realtime_df['location'].apply(lambda x: x.get('lng') if isinstance(x, dict) else None)
                        fig.add_trace(go.Scattermapbox(
                            lat=lats,
                            lon=lons,
                            mode='markers',
                            marker=dict(size=10, color='#ff4757'),
                            text=realtime_df.get('area_name', None),
                            name='🆕 Live Reports'
                        ))

        # Calculate map center
        center_lat = hotspot_df['center_lat'].mean() if hotspot_df is not None and len(hotspot_df) > 0 else 0.0
        center_lon = hotspot_df['center_lon'].mean() if hotspot_df is not None and len(hotspot_df) > 0 else 0.0

        # Update layout
        fig.update_layout(
            mapbox=dict(
                style=map_style,
                center=dict(lat=center_lat, lon=center_lon),
                zoom=11
            ),
            height=600,
            margin={"r": 0, "t": 0, "l": 0, "b": 0},
            showlegend=True,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01,
                bgcolor="rgba(255, 255, 255, 0.8)"
            )
        )

        st.plotly_chart(fig, use_container_width=True)

        # Map legend
        st.markdown("""
        **Legend:**
        - 🔴 **Red markers (large)**: Active hotspots with recent crime activity
        - 🟠 **Orange markers**: Historical hotspots
        - 🔴 **Small red dots**: Live crime reports (today)
        - **Size**: Proportional to crime count
        """)

        st.markdown("---")

        # Hotspot details
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🔥 All Hotspots")
            hotspot_display = hotspot_df.copy()
            hotspot_display['Status'] = hotspot_display['has_realtime_activity'].apply(
                lambda x: '🔴 ACTIVE' if x else '⚪ Inactive'
            )
            hotspot_display['Coordinates'] = hotspot_display.apply(
                lambda row: f"{row['center_lat']:.4f}, {row['center_lon']:.4f}", axis=1
            )
            st.dataframe(
                hotspot_display[['area_name', 'crime_count', 'dominant_crime', 'Status', 'Coordinates']]
                .sort_values('crime_count', ascending=False),
                use_container_width=True, height=300
            )

        with col2:
            st.subheader("📊 Hotspot Activity")
            # derive counts from normalized hotspot data
            active_count = int(hotspot_df[hotspot_df['has_realtime_activity'] == True].shape[0]) if hotspot_df is not None else 0
            total_count = int(hotspot_df.shape[0]) if hotspot_df is not None else 0

            activity_data = pd.DataFrame({
                'Status': ['Active (New Crimes)', 'Inactive'],
                'Count': [active_count, total_count - active_count]
            })

            fig_pie = px.pie(activity_data, values='Count', names='Status',
                        color_discrete_sequence=['#ff4757', '#95a5a6'],
                        hole=0.4)
            fig_pie.update_layout(height=300)
            st.plotly_chart(fig_pie, use_container_width=True)

        # Heatmap intensity visualization
        st.subheader("🌡️ Crime Density Heatmap")

        crime_intensity = hotspot_df.nlargest(10, 'crime_count')[['area_name', 'crime_count']]
        fig_heat = px.bar(
            crime_intensity,
            x='crime_count',
            y='area_name',
            orientation='h',
            color='crime_count',
            color_continuous_scale='Reds',
            title="Top 10 Crime Density Areas"
        )
        fig_heat.update_layout(
            showlegend=False,
            height=400,
            xaxis_title="Crime Count",
            yaxis_title=""
        )
        st.plotly_chart(fig_heat, use_container_width=True)
        
    else:
        # Show demo map with Delhi coordinates
        st.warning("⚠️ No hotspot data available. Showing demo map of Delhi.")
        
        # Delhi coordinates
        delhi_lat, delhi_lon = 28.6139, 77.2090
        
        fig = go.Figure(go.Scattermapbox(
            lat=[delhi_lat],
            lon=[delhi_lon],
            mode='markers',
            marker=dict(size=15, color='blue'),
            text=['Delhi'],
            hovertemplate='<b>Delhi</b><br>Awaiting crime data<extra></extra>'
        ))
        
        fig.update_layout(
            mapbox=dict(
                style=map_style,
                center=dict(lat=delhi_lat, lon=delhi_lon),
                zoom=10
            ),
            height=600,
            margin={"r": 0, "t": 0, "l": 0, "b": 0}
        )
        
        st.plotly_chart(fig, use_container_width=True)
        st.info("💡 Start reporting crimes or upload historical data to populate the map.")

# ============================================
# PAGE: ANALYTICS
# ============================================
elif page == "📊 Analytics":
    st.header("📊 Advanced Analytics - Real-time")
    
    crime_stats = fetch_api_data("crime-stats")
    realtime_stats = fetch_api_data("realtime-stats")
    
    # Real-time stats banner
    if realtime_stats and realtime_stats.get('total_new_crimes', 0) > 0:
        st.warning(f"🔴 {realtime_stats['total_new_crimes']} new crimes reported | {realtime_stats['areas_affected']} areas affected")
    
    if crime_stats:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 Crime Type Distribution (Historical)")
            if crime_stats['historical']['crime_types']:
                crime_types_df = pd.DataFrame(
                    list(crime_stats['historical']['crime_types'].items()),
                    columns=['Crime Type', 'Count']
                ).sort_values('Count', ascending=False)
                
                fig = px.bar(crime_types_df, x='Crime Type', y='Count',
                            color='Count', color_continuous_scale='Blues')
                fig.update_layout(showlegend=False, height=350)
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("🆕 New Crime Types (Today)")
            if realtime_stats and realtime_stats.get('crime_types'):
                new_crimes_df = pd.DataFrame(
                    list(realtime_stats['crime_types'].items()),
                    columns=['Crime Type', 'Count']
                )
                
                fig = px.bar(new_crimes_df, x='Crime Type', y='Count',
                            color='Count', color_continuous_scale='Reds')
                fig.update_layout(showlegend=False, height=350)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No new crimes reported yet")
        
        # Top affected areas comparison
        st.subheader("🎯 Most Affected Areas Comparison")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Historical Top 5**")
            if crime_stats['historical']['top_crime_areas']:
                hist_areas = pd.DataFrame(
                    list(crime_stats['historical']['top_crime_areas'].items()),
                    columns=['Area', 'Crimes']
                ).head(5)
                st.dataframe(hist_areas, use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("**Today's Top Areas**")
            if realtime_stats and realtime_stats.get('top_affected_areas'):
                today_areas = pd.DataFrame(
                    list(realtime_stats['top_affected_areas'].items()),
                    columns=['Area', 'New Crimes']
                )
                st.dataframe(today_areas, use_container_width=True, hide_index=True)
            else:
                st.info("No new crime data")

# ============================================
# PAGE: RISK PREDICTIONS
# ============================================
elif page == "⚠️ Risk Predictions":
    st.header("⚠️ Crime Risk Predictions - Dynamic")
    
    # Fetch crime data
    crimes_data = fetch_api_data("crimes")
    
    if crimes_data:
        # Convert to DataFrame
        df = pd.DataFrame([{
            'cluster': c.get('cluster', 0),
            'crime_type': c.get('crime_type'),
            'timestamp': pd.to_datetime(c.get('timestamp')),
            'hour': pd.to_datetime(c.get('timestamp')).hour
        } for c in crimes_data])
        
        # Calculate risk scores
        risk_scores = build_cluster_hour_risk(df)
        
        # Show hourly risk heatmap
        st.subheader("🕒 Hourly Risk Scores by Cluster")
        fig = px.imshow(
            risk_scores,
            labels=dict(x="Hour of Day", y="Cluster", color="Risk Score"),
            title="Risk Score Heatmap (0-100)",
            color_continuous_scale="RdYlBu_r"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Show top risk windows
        st.subheader("⚠️ Top Risk Windows")
        top_risks = top_risk_windows(risk_scores)
        
        for _, row in top_risks.head(10).iterrows():
            with st.container():
                st.markdown(f"""
                <div class="alert-box">
                    <strong>Cluster {int(row['cluster'])}</strong><br>
                    Time: {row['time_window']}<br>
                    Risk Score: {row['risk_score']:.1f}
                </div>
                """, unsafe_allow_html=True)
        
        # Regular risk predictions
        risk_data = fetch_api_data("risk-predictions")
        if risk_data and 'risk_predictions' in risk_data and isinstance(risk_data['risk_predictions'], list):
            st.info(f"📊 Monitoring {risk_data.get('total_areas', 0)} areas | 🔴 {risk_data.get('realtime_updated_areas', 0)} with recent updates")
            st.subheader("🚨 Top 10 High-Risk Areas")

            risk_df = pd.DataFrame(risk_data['risk_predictions'])
            risk_df = risk_df.sort_values('risk_score', ascending=False).head(10)

            for idx, area in risk_df.iterrows():
                col1, col2, col3, col4, col5 = st.columns([3, 2, 2, 2, 1])

                risk_class = {
                    'Very High': 'risk-very-high',
                    'High': 'risk-high',
                    'Medium': 'risk-medium',
                    'Low': 'risk-low'
                }.get(str(area.get('risk_category') or ''), 'risk-medium')

                with col1:
                    realtime_badge = '<span class="realtime-badge">LIVE UPDATE</span>' if area.get('has_realtime_update') else ''
                    st.markdown(f"### {area.get('area_name', 'Unknown')} {realtime_badge}", unsafe_allow_html=True)

                with col2:
                    st.markdown(f"<div class=\"metric-card {risk_class}\" style=\"padding:0.8rem;\">{area.get('risk_score', 0):.1f}/100</div>", unsafe_allow_html=True)

                with col3:
                    st.metric("Category", area.get('risk_category', 'N/A'))

                with col4:
                    st.metric("Predicted", f"{area.get('predicted_crimes', 0):.0f}")

                with col5:
                    st.metric("Stations", area.get('police_stations', 0))

                st.markdown("---")

            # Risk distribution visualization
            st.subheader("📊 Risk Distribution Analysis")
            col1, col2 = st.columns(2)

            with col1:
                all_risk_df = pd.DataFrame(risk_data['risk_predictions'])
                if not all_risk_df.empty and 'risk_category' in all_risk_df.columns:
                    risk_counts = all_risk_df['risk_category'].value_counts()
                    fig = px.pie(values=risk_counts.values, names=risk_counts.index,
                                title="Risk Category Distribution",
                                color_discrete_map={
                                    'Very High': '#ff0844',
                                    'High': '#f5576c',
                                    'Medium': '#4facfe',
                                    'Low': '#43e97b'
                                })
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No risk prediction categories available")

            with col2:
                if not all_risk_df.empty and {'population','risk_score'}.issubset(all_risk_df.columns):
                    fig = px.scatter(all_risk_df, x='population', y='risk_score',
                                   size='predicted_crimes', color='risk_category',
                                   hover_name='area_name',
                                   title="Risk vs Population",
                                   color_discrete_map={
                                       'Very High': '#ff0844',
                                       'High': '#f5576c',
                                       'Medium': '#4facfe',
                                       'Low': '#43e97b'
                                   })
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Not enough data for Risk vs Population plot")

# ============================================
# PAGE: LIVE PATROL
# ============================================
elif page == "🚨 Live Patrol":
    st.header("🚨 Live Patrol Recommendations")
    
    patrol_data = fetch_api_data("patrol-recommendations")
    
    if patrol_data:
        # Current time info
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.info(f"🕐 Current Period: **{patrol_data['current_time_period'].title()}** | {datetime.now().strftime('%H:%M:%S')}")
        with col2:
            immediate_alerts = sum(1 for s in patrol_data['patrol_suggestions'] if s.get('recommended_time') == 'IMMEDIATE')
            st.metric("🚨 Immediate", immediate_alerts)
        with col3:
            total_suggestions = len(patrol_data['patrol_suggestions'])
            st.metric("📍 Total", total_suggestions)
        
        st.markdown("---")
        
        # Patrol suggestions
        st.subheader("🚔 Recommended Patrol Routes")
        
        for suggestion in patrol_data['patrol_suggestions']:
            priority = suggestion['priority']
            card_class = "immediate-priority" if suggestion.get('recommended_time') == 'IMMEDIATE' else \
                        "high-priority" if priority <= 3 else ""
            
            st.markdown(f"""
            <div class="patrol-card {card_class}">
                <h4>Priority #{priority} - {suggestion['type'].replace('_', ' ').title()}</h4>
                <p><strong>📍 Area:</strong> {suggestion['area']}</p>
                <p><strong>📋 Reason:</strong> {suggestion['reason']}</p>
                <p><strong>⏰ Action:</strong> {suggestion.get('recommended_time', 'Schedule patrol')}</p>
            </div>
            """, unsafe_allow_html=True)
            
            if 'coordinates' in suggestion:
                st.caption(f"📌 Coordinates: {suggestion['coordinates']['lat']:.4f}, {suggestion['coordinates']['lon']:.4f}")
            
            st.markdown("<br>", unsafe_allow_html=True)
        
        # Priority hotspots map
        if patrol_data.get('priority_hotspots'):
            st.subheader("🗺️ Priority Hotspot Locations - Patrol Routes")
            
            hotspot_df = pd.DataFrame(patrol_data['priority_hotspots'])
            
            # Create patrol route map
            fig = go.Figure()
            
            # Add numbered markers for each priority location
            for priority_num, (_idx, row) in enumerate(hotspot_df.iterrows(), start=1):
                # use enumerate to guarantee an integer priority index
                marker_color = '#ff0844' if priority_num <= 3 else '#ff6b6b' if priority_num <= 5 else '#ffa502'

                fig.add_trace(go.Scattermapbox(
                    lat=[row['center_lat']],
                    lon=[row['center_lon']],
                    mode='markers+text',
                    marker=dict(
                        size=row['crime_count'] * 2,
                        color=marker_color,
                        opacity=0.8
                    ),
                    text=[f"#{priority_num}"],
                    textposition="middle center",
                    textfont=dict(size=12, color='white', family='Arial Black'),
                    hovertemplate=f'<b>Priority #{priority_num}</b><br>' +
                                  f'Area: {row["area_name"]}<br>' +
                                  f'Crimes: {row["crime_count"]}<br>' +
                                  f'<extra></extra>',
                    name=f'Priority {priority_num}',
                    showlegend=False
                ))
            
            # Add patrol route lines
            if len(hotspot_df) > 1:
                fig.add_trace(go.Scattermapbox(
                    lat=hotspot_df['center_lat'].tolist(),
                    lon=hotspot_df['center_lon'].tolist(),
                    mode='lines',
                    line=dict(width=3, color='blue'),
                    opacity=0.5,
                    hoverinfo='skip',
                    name='Suggested Route',
                    showlegend=True
                ))
            
            # Calculate center
            center_lat = hotspot_df['center_lat'].mean()
            center_lon = hotspot_df['center_lon'].mean()
            
            fig.update_layout(
                mapbox=dict(
                    style="open-street-map",
                    center=dict(lat=center_lat, lon=center_lon),
                    zoom=11
                ),
                height=500,
                margin={"r": 0, "t": 0, "l": 0, "b": 0},
                showlegend=True,
                legend=dict(
                    yanchor="top",
                    y=0.99,
                    xanchor="right",
                    x=0.99,
                    bgcolor="rgba(255, 255, 255, 0.8)"
                )
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Route summary
            st.info(f"📍 **Patrol Route**: {len(hotspot_df)} priority locations | 🔴 High Priority: First 3 stops")

# ============================================
# PAGE: AREA DETAILS
# ============================================
elif page == "📍 Area Details":
    st.header("📍 Area-wise Crime Analysis")
    
    # Area selection
    area_name = st.text_input("🔍 Enter Area Name", placeholder="e.g., Connaught Place, Rohini")
    
    if st.button("🔎 Search Area", use_container_width=True):
        if area_name:
            with st.spinner(f"Fetching details for {area_name}..."):
                area_data = fetch_api_data(f"area/{area_name}")
                
                if area_data and 'error' not in area_data:
                    st.success(f"✅ Found data for **{area_data['area_name']}**")
                    
                    # Real-time status banner
                    realtime_status = area_data['realtime_data']['status']
                    if realtime_status == 'Active':
                        st.warning(f"🔴 **ACTIVE AREA** - {area_data['realtime_data']['new_crimes_today']} new crimes reported today")
                    else:
                        st.info(f"🟢 Status: {realtime_status}")
                    
                    st.markdown("---")
                    
                    # Key metrics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                        st.metric("Historical Crimes", area_data['historical_data']['total_crimes'])
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                        st.metric("New Today", area_data['realtime_data']['new_crimes_today'])
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    with col3:
                        pop_info = area_data.get('population_info') or {}
                        if pop_info:
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.metric("Population", f"{pop_info.get('population', 0):,}")
                            st.markdown('</div>', unsafe_allow_html=True)
                    
                    with col4:
                        rp = area_data.get('risk_prediction') or {}
                        risk_cat = rp.get('risk_category', 'N/A')
                        risk_class = {
                            'Very High': 'risk-very-high',
                            'High': 'risk-high',
                            'Medium': 'risk-medium',
                            'Low': 'risk-low'
                        }.get(str(risk_cat), 'risk-medium')

                        st.markdown(f'<div class="metric-card {risk_class}">', unsafe_allow_html=True)
                        st.metric("Risk Level", risk_cat)
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    st.markdown("---")
                    
                    # Detailed analysis
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("📊 Historical Crime Analysis")
                        
                        # Crime types
                        if area_data['historical_data']['crime_types']:
                            st.markdown("**Crime Type Distribution:**")
                            crime_types_df = pd.DataFrame(
                                list(area_data['historical_data']['crime_types'].items()),
                                columns=['Crime Type', 'Count']
                            ).sort_values('Count', ascending=False)
                            
                            fig = px.bar(crime_types_df, x='Crime Type', y='Count',
                                        color='Count', color_continuous_scale='Blues')
                            fig.update_layout(showlegend=False, height=300)
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Time period distribution
                        if area_data['historical_data']['time_period_crimes']:
                            st.markdown("**Crime by Time Period:**")
                            time_df = pd.DataFrame(
                                list(area_data['historical_data']['time_period_crimes'].items()),
                                columns=['Period', 'Count']
                            )
                            
                            fig = px.pie(time_df, values='Count', names='Period',
                                        color_discrete_sequence=px.colors.sequential.RdBu)
                            fig.update_layout(height=300)
                            st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        st.subheader("🔴 Real-time Activity")
                        
                        # New crime types today
                        if area_data['realtime_data']['new_crime_types']:
                            st.markdown("**New Crimes Today (By Type):**")
                            new_crimes_df = pd.DataFrame(
                                list(area_data['realtime_data']['new_crime_types'].items()),
                                columns=['Crime Type', 'Count']
                            )
                            
                            fig = px.bar(new_crimes_df, x='Crime Type', y='Count',
                                        color='Count', color_continuous_scale='Reds')
                            fig.update_layout(showlegend=False, height=300)
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info("No new crimes reported today")
                        
                        # Last crime details
                        if area_data['realtime_data']['last_crime']:
                            st.markdown("**Most Recent Crime:**")
                            last_crime = area_data['realtime_data']['last_crime']
                            st.markdown(f"""
                            <div class="alert-box">
                                <p><strong>Type:</strong> {last_crime['crime_type']}</p>
                                <p><strong>Time:</strong> {datetime.fromisoformat(last_crime['timestamp']).strftime('%Y-%m-%d %H:%M:%S')}</p>
                                <p><strong>ID:</strong> {last_crime['id']}</p>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    # Population and infrastructure info
                    if area_data['population_info']:
                        st.markdown("---")
                        st.subheader("🏛️ Area Infrastructure")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        pop_info = area_data['population_info']
                        
                        with col1:
                            st.metric("Population", f"{pop_info['population']:,}")
                        with col2:
                            st.metric("Area (sq km)", f"{pop_info['area_sq_km']:.2f}")
                        with col3:
                            st.metric("Police Stations", pop_info['police_stations'])
                        with col4:
                            st.metric("Response Time", f"{pop_info['avg_response_time']} min")
                    
                    # Risk prediction details
                    if area_data['risk_prediction']:
                        st.markdown("---")
                        st.subheader("⚠️ AI Risk Assessment")
                        
                        risk_pred = area_data['risk_prediction']
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Risk Score", f"{risk_pred['risk_score']:.1f}/100")
                        with col2:
                            st.metric("Predicted Crimes", f"{risk_pred['predicted_crimes']:.0f}")
                        with col3:
                            st.metric("Crime Rate", f"{risk_pred['crime_rate_per_1000']:.2f}/1000")
                        
                        # Risk gauge
                        fig = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=risk_pred['risk_score'],
                            domain={'x': [0, 1], 'y': [0, 1]},
                            title={'text': "Risk Score"},
                            gauge={
                                'axis': {'range': [None, 100]},
                                'bar': {'color': "darkred"},
                                'steps': [
                                    {'range': [0, 25], 'color': "#43e97b"},
                                    {'range': [25, 50], 'color': "#4facfe"},
                                    {'range': [50, 75], 'color': "#f5576c"},
                                    {'range': [75, 100], 'color': "#ff0844"}
                                ],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': 75
                                }
                            }
                        ))
                        
                        fig.update_layout(height=300)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    st.caption(f"Last updated: {area_data['last_update']}")
                    
                else:
                    st.error(f"❌ No data found for area: {area_name}")
        else:
            st.warning("⚠️ Please enter an area name")
    
    # Show example areas
    st.markdown("---")
    st.subheader("💡 Example Areas")
    st.info("Try searching: Connaught Place, Rohini, Dwarka, Saket, Karol Bagh")

# ============================================
# AUTO-REFRESH MECHANISM
# ============================================
if auto_refresh:
    time.sleep(30)
    st.rerun()

# ============================================
# FOOTER
# ============================================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p><strong>🚓 Smart Patrol AI</strong> - Real-time Crime Prediction & Patrol Optimization System</p>
    <p>Powered by Machine Learning | Last Update: {}</p>
    <p style='font-size: 0.9rem;'>⚠️ For demonstration purposes only</p>
</div>
""".format(datetime.now().strftime('%Y-%m-%d %H:%M:%S')), unsafe_allow_html=True)