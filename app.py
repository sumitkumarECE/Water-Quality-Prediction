# Import all the necessary libraries
import pandas as pd
import numpy as np
import joblib
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster

# Load improved model and components
@st.cache_resource
def load_model_components():
    model = joblib.load("pollution_model_improved.pkl")
    scaler = joblib.load("feature_scaler.pkl")
    model_cols = joblib.load("model_columns.pkl")
    return model, scaler, model_cols

model, scaler, model_cols = load_model_components()

# Load historical data for lag features
@st.cache_data
def load_historical_data():
    df = pd.read_csv('PB_All_2000_2021.csv', sep=';')
    df['date'] = pd.to_datetime(df['date'], format='%d.%m.%Y')
    return df

df_historical = load_historical_data()

# Valid station IDs (1 to 22)
VALID_STATIONS = list(range(1, 23))
MIN_YEAR = 2000
MAX_YEAR = 2050

# Page settings
st.set_page_config(
    page_title="Water Quality Predictor", 
    layout="wide",
    page_icon="💧"
)

# Custom Branding Header
st.markdown("""
    <div style='text-align: center; padding: 20px 0; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; margin-bottom: 30px;'>
        <h1 style='color: white; margin: 0;'>💧 Water Quality Prediction System</h1>
        <p style='color: #e0e7ff; margin: 10px 0 0 0;'>AI-Powered Environmental Monitoring | Developed by <a href='https://github.com/prilectro1098' target='_blank' style='color: #fbbf24;'>Team PENTAVALENTS🤝</a></p>
    </div>
""", unsafe_allow_html=True)

# Info section
with st.expander("ℹ️ About This System"):
    st.markdown("""
    This advanced prediction system uses Machine Learning to forecast water quality parameters.
    
    **Features:**
    - **Improved Model** with temporal features, lag variables, and proper scaling
    - Predict pollutant levels for years 2000-2050
    - Real-time safety analysis with visualizations
    - Water Quality Index (WQI) calculation
    - Interactive charts and trend analysis
    - Historical data validation (2000-2021)
    - Future projection capabilities (2022-2050)
    - Station comparison tool
    - Historical data analysis
    - **NEW: Geographical Correlation Analysis** 🗺️
    
    **Valid Station IDs:** 1 to 22
    """)

# Sidebar for Additional Controls
with st.sidebar:
    st.header("⚙️ Settings")
    
    prediction_mode = st.radio(
        "Prediction Mode🤖🧠",
        ["Single Prediction", "Compare Stations", "Historical Analysis", "Geographical Correlation 🗺️"],
        help="Choose your analysis type"
    )
    
    st.markdown("---")
    st.subheader("🎨 Visualization Options")
    # st.markdown("✅ **Show Confidence Intervals (Always Enabled)**")
    show_statistics = st.checkbox("Show Statistical Summary", value=True)
    show_wqi = st.checkbox("Calculate Water Quality Index", value=True)
    show_confidence = True

    
    st.markdown("---")
    st.markdown("### 📊 Quick Stats")
    st.info(f"Valid Stations: 1-22\nYear Range: {MIN_YEAR}-{MAX_YEAR}")
    
    # Station info
    st.markdown("---")
    st.markdown("### 📍 Station Information")
    station_data_summary = df_historical.groupby('id').agg({
        'date': ['min', 'max', 'count']
    }).reset_index()
    station_data_summary.columns = ['Station', 'First Record', 'Last Record', 'Total Records']
    
    selected_info_station = st.selectbox("View Station Info", VALID_STATIONS, key="info_station")
    if selected_info_station:
        station_info = station_data_summary[station_data_summary['Station'] == selected_info_station]
        if not station_info.empty:
            st.write(f"**Records:** {station_info['Total Records'].values[0]}")
            first_record = pd.Timestamp(station_info['First Record'].values[0])
            last_record = pd.Timestamp(station_info['Last Record'].values[0])
            st.write(f"**Period:** {first_record.strftime('%Y')} - {last_record.strftime('%Y')}")
    
    st.markdown("---")
    st.markdown("### 🎯 Model Info")
    st.success("✅ Using Improved Model\n- Trained by Random Forest Regressor\n- 2800+ data samples trained\n- Robust Scaling")

# Water Quality Index Calculator
def calculate_wqi(pollutants_dict):
    """Calculate Water Quality Index based on pollutant levels"""
    weights = {
        'O2': 0.20, 'NO3': 0.15, 'NO2': 0.15,
        'SO4': 0.15, 'PO4': 0.15, 'CL': 0.20
    }
    
    standards = {
        'O2': (5, 'low'), 'NO3': (10, 'high'), 'NO2': (0.1, 'high'),
        'SO4': (250, 'high'), 'PO4': (0.1, 'high'), 'CL': (250, 'high')
    }
    
    wqi_score = 0
    
    for pollutant, value in pollutants_dict.items():
        standard, check_type = standards[pollutant]
        
        if check_type == 'low':
            sub_index = min((value / standard) * 100, 100)
        else:
            if value <= standard:
                sub_index = 100 - (value / standard) * 100
            else:
                excess_ratio = (value - standard) / standard
                sub_index = max(0, 50 - (excess_ratio * 50))
        
        wqi_score += sub_index * weights[pollutant]
    
    if wqi_score >= 90:
        category = "Excellent"
        color = "#10b981"
    elif wqi_score >= 70:
        category = "Good"
        color = "#3b82f6"
    elif wqi_score >= 50:
        category = "Fair"
        color = "#f59e0b"
    elif wqi_score >= 25:
        category = "Poor"
        color = "#ef4444"
    else:
        category = "Very Poor"
        color = "#7f1d1d"
    
    return wqi_score, category, color

# Improved Prediction Function
def make_prediction_improved(year, station, month=6):
    """Make prediction using the improved model with all features"""
    pollutants = ['O2', 'NO3', 'NO2', 'SO4', 'PO4', 'CL']
    
    # Get historical data for lag features
    station_data = df_historical[df_historical['id'] == station].sort_values('date')
    
    # Create base features
    input_data = {
        'year': year,
        'month': month,
        'quarter': (month - 1) // 3 + 1,
        'day_of_year': 150,
        'month_sin': np.sin(2 * np.pi * month / 12),
        'month_cos': np.cos(2 * np.pi * month / 12),
    }
    
    # Add lag features from historical data
    if len(station_data) > 0:
        recent_data = station_data.tail(3)
        
        for pollutant in pollutants:
            if pollutant in recent_data.columns:
                if len(recent_data) >= 1:
                    input_data[f'{pollutant}_lag1'] = recent_data[pollutant].iloc[-1]
                else:
                    input_data[f'{pollutant}_lag1'] = 0
                
                if len(recent_data) >= 2:
                    input_data[f'{pollutant}_lag2'] = recent_data[pollutant].iloc[-2]
                else:
                    input_data[f'{pollutant}_lag2'] = 0
                
                input_data[f'{pollutant}_rolling_mean'] = recent_data[pollutant].mean()
    else:
        for pollutant in pollutants:
            input_data[f'{pollutant}_lag1'] = 0
            input_data[f'{pollutant}_lag2'] = 0
            input_data[f'{pollutant}_rolling_mean'] = 0
    
    # Create DataFrame
    input_df = pd.DataFrame([input_data])
    
    # One-hot encode station ID
    for col in model_cols:
        if col.startswith('id_'):
            input_df[col] = 1 if col == f'id_{station}' else 0
    
    # Ensure all columns exist
    for col in model_cols:
        if col not in input_df.columns:
            input_df[col] = 0
    
    # Reorder columns to match training
    input_df = input_df[model_cols]
    
    # Scale features
    input_scaled = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    
    # Ensure non-negative predictions
    prediction = np.maximum(prediction, 0)
    
    # Calculate confidence intervals (15% margin)
    confidence_margin = prediction * 0.15
    lower_bound = np.maximum(prediction - confidence_margin, 0)
    upper_bound = prediction + confidence_margin
    
    return prediction, lower_bound, upper_bound

# Safety Analysis Function
def analyze_safety(pollutants_dict):
    """Analyze water safety based on pollutant levels"""
    safe_limits = {
        'O2': (5, 'low'), 'NO3': (10, 'high'), 'NO2': (0.1, 'high'),
        'SO4': (250, 'high'), 'PO4': (0.1, 'high'), 'CL': (250, 'high')
    }
    
    alerts = []
    severity_score = 0
    safe_count = 0
    unsafe_count = 0
    
    for pollutant, value in pollutants_dict.items():
        limit, check_type = safe_limits[pollutant]
        
        is_safe = True
        if check_type == 'low' and value < limit:
            is_safe = False
            alerts.append({
                'pollutant': pollutant, 'value': value, 'limit': limit,
                'status': 'Low', 'severity': 'high'
            })
            severity_score += 2
        elif check_type == 'high' and value > limit:
            is_safe = False
            excess_percent = ((value - limit) / limit) * 100
            severity = 'critical' if excess_percent > 50 else 'moderate'
            alerts.append({
                'pollutant': pollutant, 'value': value, 'limit': limit,
                'status': 'High', 'severity': severity
            })
            severity_score += (3 if severity == 'critical' else 1)
        
        if is_safe:
            safe_count += 1
        else:
            unsafe_count += 1
    
    if severity_score == 0:
        overall_status = "EXCELLENT"
        status_color = "green"
    elif severity_score <= 3:
        overall_status = "GOOD"
        status_color = "blue"
    elif severity_score <= 6:
        overall_status = "MODERATE"
        status_color = "orange"
    else:
        overall_status = "CRITICAL"
        status_color = "red"
    
    return alerts, overall_status, status_color, severity_score, safe_count, unsafe_count

# Function to predict all stations for geographical correlation
def predict_all_stations(year):
    """Predict water quality for all 22 stations"""
    pollutants = ['O2', 'NO3', 'NO2', 'SO4', 'PO4', 'CL']
    predictions = []
    
    for station_id in range(1, 23):
        try:
            predicted_pollutants, _, _ = make_prediction_improved(year, station_id)
            station_pred = {'Station': station_id}
            for i, pollutant in enumerate(pollutants):
                station_pred[pollutant] = predicted_pollutants[i]
            predictions.append(station_pred)
        except Exception as e:
            st.error(f"Error predicting for station {station_id}: {str(e)}")
    
    return pd.DataFrame(predictions)

# Clustering functions
def calculate_distance_matrix(data):
    """Calculate distance matrix between stations"""
    pollutants = ['O2', 'NO3', 'NO2', 'SO4', 'PO4', 'CL']
    X = data[pollutants].values
    
    scaler_cluster = StandardScaler()
    X_scaled = scaler_cluster.fit_transform(X)
    
    distances = pdist(X_scaled, metric='euclidean')
    dist_matrix = squareform(distances)
    
    return dist_matrix, X_scaled

def perform_clustering(data, n_clusters=5):
    """Perform hierarchical clustering"""
    pollutants = ['O2', 'NO3', 'NO2', 'SO4', 'PO4', 'CL']
    X = data[pollutants].values
    
    scaler_cluster = StandardScaler()
    X_scaled = scaler_cluster.fit_transform(X)
    
    linkage_matrix = linkage(X_scaled, method='ward')
    clusters = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
    
    return clusters, linkage_matrix

def find_similar_stations(data, station_id, pollutant, threshold):
    """Find stations with similar pollutant levels"""
    station_row = data[data['Station'] == station_id]
    if station_row.empty:
        return pd.DataFrame()
    
    base_value = station_row[pollutant].values[0]
    
    similar = data[data['Station'] != station_id].copy()
    similar['Difference'] = abs(similar[pollutant] - base_value)
    similar['Percent_Diff'] = abs((similar[pollutant] - base_value) / base_value * 100)
    similar = similar[similar['Percent_Diff'] <= threshold].sort_values('Difference')
    
    return similar

# Main content based on prediction mode
if prediction_mode == "Single Prediction":
    st.markdown("### 🔍 Enter Prediction Parameters")
    
    col1, col2 = st.columns(2)
    with col1:
        year_input = st.number_input(
            "📅 Year", 
            min_value=MIN_YEAR, 
            max_value=MAX_YEAR, 
            value=2025,
            step=1,
            help=f"Enter year between {MIN_YEAR} and {MAX_YEAR}"
        )
        
        if year_input <= 2021:
            st.caption("🔵 Historical Data Range")
        else:
            st.caption("🔮 Future Prediction")

    with col2:
        station_id = st.selectbox(
            "🏷️ Station ID",
            options=VALID_STATIONS,
            index=0,
            help="Select a valid station ID (1-22)"
        )

    # Prediction Button
    if st.button('🔮 Predict Water Quality', type="primary", use_container_width=True):
        with st.spinner('Analyzing water quality parameters...'):
            try:
                predicted_pollutants, lower_bound, upper_bound = make_prediction_improved(year_input, station_id)
                pollutants = ['O2', 'NO3', 'NO2', 'SO4', 'PO4', 'CL']
                pollutants_dict = dict(zip(pollutants, predicted_pollutants))
                
                st.success("✅ Prediction Complete!")
                
                # Calculate WQI if enabled
                if show_wqi:
                    wqi_score, wqi_category, wqi_color = calculate_wqi(pollutants_dict)
                    
                    col_wqi1, col_wqi2 = st.columns(2)
                    with col_wqi1:
                        st.markdown(f"""
                            <div style='text-align: center; padding: 20px; background-color: {wqi_color}22; border-radius: 10px; border: 2px solid {wqi_color}; margin-bottom: 20px;'>
                                <h2 style='color: {wqi_color}; margin: 0;'>Water Quality Index</h2>
                                <h1 style='color: {wqi_color}; margin: 10px 0;'>{wqi_score:.1f}</h1>
                                <h3 style='color: {wqi_color}; margin: 0;'>{wqi_category}</h3>
                            </div>
                        """, unsafe_allow_html=True)
                    
                    with col_wqi2:
                        # WQI Gauge Chart
                        fig_gauge = go.Figure(go.Indicator(
                            mode = "gauge+number+delta",
                            value = wqi_score,
                            domain = {'x': [0, 1], 'y': [0, 1]},
                            title = {'text': "WQI Score"},
                            delta = {'reference': 70},
                            gauge = {
                                'axis': {'range': [None, 100]},
                                'bar': {'color': wqi_color},
                                'steps': [
                                    {'range': [0, 25], 'color': "#fee2e2"},
                                    {'range': [25, 50], 'color': "#fed7aa"},
                                    {'range': [50, 70], 'color': "#fef3c7"},
                                    {'range': [70, 90], 'color': "#dbeafe"},
                                    {'range': [90, 100], 'color': "#d1fae5"}
                                ],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': 90
                                }
                            }
                        ))
                        fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
                        st.plotly_chart(fig_gauge, use_container_width=True)
                
                # Safety Analysis
                alerts, overall_status, status_color, severity_score, safe_count, unsafe_count = analyze_safety(pollutants_dict)
                
                # Display metrics in columns
                st.markdown("### 📊 Predicted Pollutant Levels")
                
                cols = st.columns(3)
                for idx, (pollutant, value) in enumerate(pollutants_dict.items()):
                    with cols[idx % 3]:
                        if show_confidence:
                            st.metric(
                                label=f"{pollutant}",
                                value=f"{value:.3f} mg/L",
                                help=f"Range: {lower_bound[idx]:.3f} - {upper_bound[idx]:.3f} mg/L"
                            )
                        else:
                            st.metric(
                                label=f"{pollutant}",
                                value=f"{value:.3f} mg/L"
                            )
                
                # Create visualizations
                col_left, col_right = st.columns(2)
                
                with col_left:
                    st.markdown("### 📊 Pollutant Levels")
                    
                    fig = go.Figure()
                    
                    fig.add_trace(go.Bar(
                        x=pollutants,
                        y=predicted_pollutants,
                        marker_color=['#10b981' if p == 'O2' else '#ef4444' for p in pollutants],
                        text=[f"{val:.3f}" for val in predicted_pollutants],
                        textposition='outside',
                        hovertemplate='<b>%{x}</b><br>Level: %{y:.3f} mg/L<extra></extra>',
                        name='Predicted Value'
                    ))
                    
                    if show_confidence:
                        fig.add_trace(go.Scatter(
                            x=pollutants + pollutants[::-1],
                            y=list(upper_bound) + list(lower_bound[::-1]),
                            fill='toself',
                            fillcolor='rgba(100, 100, 100, 0.2)',
                            line=dict(color='rgba(255,255,255,0)'),
                            showlegend=True,
                            name='Confidence Range',
                            hoverinfo='skip'
                        ))
                    
                    fig.update_layout(
                        xaxis_title="Pollutants",
                        yaxis_title="Concentration (mg/L)",
                        template="plotly_white",
                        height=400,
                        showlegend=show_confidence
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                with col_right:
                    st.markdown("### 🥧 Safety Status")
                    
                    pie_fig = go.Figure(data=[go.Pie(
                        labels=['Safe Parameters', 'Unsafe Parameters'],
                        values=[safe_count, unsafe_count],
                        marker=dict(colors=['#10b981', '#ef4444']),
                        hole=0.4,
                        textinfo='label+percent+value',
                        hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>',
                        pull=[0.1, 0.1]
                    )])
                    
                    pie_fig.update_layout(
                        title=f"Safety Distribution - Station {station_id}",
                        template="plotly_white",
                        height=400,
                        annotations=[dict(text=f'{safe_count}/{len(pollutants)}', x=0.5, y=0.5, font_size=20, showarrow=False)]
                    )
                    
                    st.plotly_chart(pie_fig, use_container_width=True)
                
                # Statistics Summary
                if show_statistics:
                    st.markdown("### 📈 Statistical Summary")
                    stats_cols = st.columns(4)
                    
                    with stats_cols[0]:
                        st.metric("Mean", f"{np.mean(predicted_pollutants):.3f} mg/L")
                    with stats_cols[1]:
                        st.metric("Median", f"{np.median(predicted_pollutants):.3f} mg/L")
                    with stats_cols[2]:
                        st.metric("Std Dev", f"{np.std(predicted_pollutants):.3f}")
                    with stats_cols[3]:
                        st.metric("Range", f"{np.ptp(predicted_pollutants):.3f}")
                
                # Safety Analysis Display
                st.markdown("### ⚠️ Safety Analysis")
                
                status_emoji = {"EXCELLENT": "🟢", "GOOD": "🔵", "MODERATE": "🟡", "CRITICAL": "🔴"}
                st.markdown(f"""
                    <div style='text-align: center; padding: 20px; background-color: {status_color}22; border-radius: 10px; border: 2px solid {status_color};'>
                        <h2 style='color: {status_color}; margin: 0;'>{status_emoji.get(overall_status, '')} {overall_status}</h2>
                        <p style='margin: 10px 0 0 0;'>Severity Score: {severity_score}/12 | Safe: {safe_count} | Unsafe: {unsafe_count}</p>
                    </div>
                """, unsafe_allow_html=True)
                
                st.markdown("")
                
                if alerts:
                    st.warning(f"⚠️ {len(alerts)} parameter(s) outside safe limits:")
                    for alert in alerts:
                        severity_icon = "🔴" if alert['severity'] == 'critical' else "🟡"
                        st.markdown(f"""
                        - {severity_icon} **{alert['pollutant']}**: {alert['value']:.3f} mg/L 
                          ({'Below' if alert['status'] == 'Low' else 'Above'} safe limit of {alert['limit']} mg/L)
                        """)
                else:
                    st.success("✅ All pollutant levels are within safe environmental limits!")
                
                # Download Section
                st.markdown("### 💾 Export Results")
                
                results_df = pd.DataFrame([predicted_pollutants], columns=pollutants)
                results_df.index = [f"Station {station_id}, Year {year_input}"]
                if show_wqi:
                    results_df['WQI'] = wqi_score
                    results_df['Category'] = wqi_category
                
                csv = results_df.to_csv().encode('utf-8')
                st.download_button(
                    label="⬇️ Download as CSV",
                    data=csv,
                    file_name=f'water_quality_station_{station_id}_{year_input}.csv',
                    mime='text/csv',
                    use_container_width=True
                )
                
            except Exception as e:
                st.error(f"❌ Error during prediction: {str(e)}")
                st.error("Please ensure you've trained the improved model first!")

elif prediction_mode == "Compare Stations":
    st.markdown("### 📊 Station Comparison")
    
    col1, col2 = st.columns(2)
    with col1:
        year_input = st.number_input(
            "📅 Year", 
            min_value=MIN_YEAR, 
            max_value=MAX_YEAR, 
            value=2025,
            step=1
        )
    with col2:
        selected_stations = st.multiselect(
            "🏷️ Select Stations to Compare",
            options=VALID_STATIONS,
            default=[1, 2, 3],
            max_selections=5
        )
    
    if st.button('📊 Compare Stations', type="primary", use_container_width=True):
        if not selected_stations:
            st.error("Please select at least one station to compare!")
        else:
            st.markdown("### 📊 Station Comparison Results")
            
            comparison_data = []
            for station in selected_stations:
                predicted_pollutants, _, _ = make_prediction_improved(year_input, station)
                pollutants = ['O2', 'NO3', 'NO2', 'SO4', 'PO4', 'CL']
                row = {'Station': f"Station {station}"}
                for i, pollutant in enumerate(pollutants):
                    row[pollutant] = predicted_pollutants[i]
                
                # Add WQI
                if show_wqi:
                    pollutants_dict = dict(zip(pollutants, predicted_pollutants))
                    wqi_score, wqi_category, _ = calculate_wqi(pollutants_dict)
                    row['WQI'] = wqi_score
                    row['Category'] = wqi_category
                
                comparison_data.append(row)
            
            comparison_df = pd.DataFrame(comparison_data)
            
            # Display comparison table
            st.dataframe(
                comparison_df.style.highlight_max(axis=0, color='lightcoral', subset=pollutants)
                                  .highlight_min(axis=0, color='lightgreen', subset=pollutants),
                use_container_width=True
            )
            
            # Comparison chart
            if show_wqi:
                fig = make_subplots(
                    rows=2, cols=1,
                    subplot_titles=("Pollutant Comparison", "Water Quality Index Comparison"),
                    vertical_spacing=0.15,
                    row_heights=[0.6, 0.4]
                )
            else:
                fig = go.Figure()
            
            pollutants = ['O2', 'NO3', 'NO2', 'SO4', 'PO4', 'CL']
            
            for station in selected_stations:
                station_data = comparison_df[comparison_df['Station'] == f"Station {station}"]
                values = [station_data[pol].values[0] for pol in pollutants]
                
                if show_wqi:
                    fig.add_trace(
                        go.Bar(
                            name=f'Station {station}',
                            x=pollutants,
                            y=values,
                            text=[f"{val:.2f}" for val in values],
                            textposition='outside'
                        ),
                        row=1, col=1
                    )
                    
                    # WQI comparison
                    fig.add_trace(
                        go.Bar(
                            name=f'Station {station}',
                            x=[f'Station {station}'],
                            y=[station_data['WQI'].values[0]],
                            text=[f"{station_data['WQI'].values[0]:.1f}<br>{station_data['Category'].values[0]}"],
                            textposition='outside',
                            showlegend=False
                        ),
                        row=2, col=1
                    )
                else:
                    fig.add_trace(go.Bar(
                        name=f'Station {station}',
                        x=pollutants,
                        y=values,
                        text=[f"{val:.2f}" for val in values],
                        textposition='outside'
                    ))
            
            if show_wqi:
                fig.update_xaxes(title_text="Pollutants", row=1, col=1)
                fig.update_yaxes(title_text="Concentration (mg/L)", row=1, col=1)
                fig.update_xaxes(title_text="Stations", row=2, col=1)
                fig.update_yaxes(title_text="WQI Score", row=2, col=1)
                fig.update_layout(height=800, template="plotly_white", barmode='group')
            else:
                fig.update_layout(
                    title=f"Pollutant Comparison Across Stations - Year {year_input}",
                    xaxis_title="Pollutants",
                    yaxis_title="Concentration (mg/L)",
                    barmode='group',
                    template="plotly_white",
                    height=500
                )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Download comparison
            csv = comparison_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="⬇️ Download Comparison Results",
                data=csv,
                file_name=f'station_comparison_{year_input}.csv',
                mime='text/csv',
                use_container_width=True
            )

elif prediction_mode == "Historical Analysis":
    st.markdown("### 📍 Historical Data Analysis")
    
    hist_station = st.selectbox("🏷️ Select Station", VALID_STATIONS)
    
    if st.button('📍 Analyze Historical Data', type="primary", use_container_width=True):
        station_historical = df_historical[df_historical['id'] == hist_station].copy()
        
        if station_historical.empty:
            st.error(f"No historical data available for Station {hist_station}")
        else:
            pollutants = ['O2', 'NO3', 'NO2', 'SO4', 'PO4', 'CL']
            
            st.markdown(f"### 📊 Yearly Overview - Station {hist_station}")
            
            station_historical['year'] = station_historical['date'].dt.year
            yearly_avg = station_historical.groupby('year')[pollutants].mean()
            
            # Create yearly visualization
            fig = go.Figure()
            
            for pollutant in pollutants:
                fig.add_trace(go.Scatter(
                    x=yearly_avg.index,
                    y=yearly_avg[pollutant],
                    mode='lines+markers',
                    name=pollutant,
                    line=dict(width=2),
                    marker=dict(size=8)
                ))
            
            fig.update_layout(
                title=f"Historical Pollutant Levels - Station {hist_station}",
                xaxis_title="Year",
                yaxis_title="Concentration (mg/L)",
                template="plotly_white",
                height=500,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Display statistics table
            st.markdown("### 📈 Yearly Statistics")
            stats_df = yearly_avg.describe().T
            st.dataframe(stats_df.style.highlight_max(axis=1, color='lightcoral')
                                       .highlight_min(axis=1, color='lightgreen'), 
                        use_container_width=True)
            
            # Calculate and display WQI trend over years
            if show_wqi:
                st.markdown("### 💧 Water Quality Index Trend")
                
                wqi_by_year = []
                for year in yearly_avg.index:
                    year_pollutants = yearly_avg.loc[year].to_dict()
                    wqi_score, _, _ = calculate_wqi(year_pollutants)
                    wqi_by_year.append({'Year': year, 'WQI': wqi_score})
                
                wqi_df = pd.DataFrame(wqi_by_year)
                
                fig_wqi = go.Figure()
                fig_wqi.add_trace(go.Scatter(
                    x=wqi_df['Year'],
                    y=wqi_df['WQI'],
                    mode='lines+markers',
                    name='WQI',
                    line=dict(width=3, color='#667eea'),
                    marker=dict(size=10),
                    fill='tozeroy',
                    fillcolor='rgba(102, 126, 234, 0.2)'
                ))
                
                fig_wqi.update_layout(
                    title=f"Water Quality Index Over Time - Station {hist_station}",
                    xaxis_title="Year",
                    yaxis_title="WQI Score",
                    template="plotly_white",
                    height=400
                )
                
                st.plotly_chart(fig_wqi, use_container_width=True)
                
                # Summary statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Average WQI", f"{wqi_df['WQI'].mean():.1f}")
                with col2:
                    st.metric("Best Year", f"{wqi_df.loc[wqi_df['WQI'].idxmax(), 'Year']:.0f}")
                with col3:
                    st.metric("Worst Year", f"{wqi_df.loc[wqi_df['WQI'].idxmin(), 'Year']:.0f}")
            
            # Download historical data
            st.markdown("### 💾 Download Historical Analysis")
            
            export_df = yearly_avg.copy()
            if show_wqi:
                export_df['WQI'] = wqi_df.set_index('Year')['WQI']
            
            csv = export_df.to_csv().encode('utf-8')
            st.download_button(
                label="⬇️ Download Historical Data",
                data=csv,
                file_name=f'historical_analysis_station_{hist_station}.csv',
                mime='text/csv',
                use_container_width=True
            )

elif prediction_mode == "Geographical Correlation 🗺️":
    st.markdown("""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 10px; color: white; text-align: center; margin-bottom: 30px;'>
            <h1 style='margin: 0;'>🗺️ Geographical Correlation Analysis</h1>
            <p style='margin: 10px 0 0 0;'>Discover stations with similar water quality profiles (likely in similar geographical locations)</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Controls
    col1, col2 = st.columns(2)
    with col1:
        year = st.number_input(
            "Select Year for Prediction",
            min_value=MIN_YEAR,
            max_value=MAX_YEAR,
            value=2028,
            step=1
        )
    
    with col2:
        n_clusters = st.slider("Number of Geographic Clusters", 3, 8, 5)
    
    # Get predictions
    with st.spinner(f'🔮 Predicting water quality for all stations in {year}...'):
        predictions = predict_all_stations(year)
    
    if predictions.empty:
        st.error("Could not generate predictions")
    else:
        st.success(f"✅ Successfully predicted for {len(predictions)} stations!")
        
        # Perform clustering
        clusters, linkage_matrix = perform_clustering(predictions, n_clusters)
        predictions['Cluster'] = clusters
        
        # Calculate distance matrix
        dist_matrix, X_scaled = calculate_distance_matrix(predictions)
        
        # Tab layout
        tab1, tab2 = st.tabs([
            "📍 Cluster Overview",
            "🎯 Station Similarity"
            
            
        ])
        
        # TAB 1: Cluster Overview
        with tab1:
            st.header("Geographic Clusters Based on Water Quality Similarity")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Cluster visualization
                cluster_counts = predictions['Cluster'].value_counts().sort_index()
                
                fig = go.Figure()
                
                colors = px.colors.qualitative.Set3[:n_clusters]
                
                for cluster in range(1, n_clusters + 1):
                    cluster_data = predictions[predictions['Cluster'] == cluster]
                    stations = cluster_data['Station'].values
                    
                    fig.add_trace(go.Bar(
                        name=f'Cluster {cluster}',
                        x=[f"Cluster {cluster}"],
                        y=[len(stations)],
                        text=[f"Stations: {', '.join(map(str, stations))}"],
                        marker_color=colors[cluster-1],
                        hovertemplate='<b>%{text}</b><br>Count: %{y}<extra></extra>'
                    ))
                
                fig.update_layout(
                    title=f"Station Distribution Across {n_clusters} Geographic Clusters",
                    xaxis_title="Cluster",
                    yaxis_title="Number of Stations",
                    height=400,
                    showlegend=False
                )
                
                st.plotly_chart(fig, use_container_width=True)
            

             

                with col2:
                    st.markdown("### 📋 Cluster Details")

                    for cluster in range(1, n_clusters + 1):
                        cluster_stations = predictions[predictions['Cluster'] == cluster]['Station'].tolist()

                        st.markdown(f"""
                        **Cluster {cluster}**  
                        Stations: {', '.join(map(str, cluster_stations))}  

                          
                        """)

    
            
            
            
            st.info("💡 **Interpretation:** Stations connected at lower heights are more similar in water quality and likely geographically closer.")
        
        # TAB 2: Station Similarity
        with tab2:
            st.header("Find Stations with Similar Pollutant Levels")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                selected_station = st.selectbox(
                    "Select Base Station",
                    options=predictions['Station'].tolist()
                )
            
            with col2:
                pollutants = ['O2', 'NO3', 'NO2', 'SO4', 'PO4', 'CL']
                selected_pollutant = st.selectbox(
                    "Select Pollutant",
                    options=pollutants
                )
            
            with col3:
                threshold = st.slider(
                    "Similarity Threshold (±%)",
                    min_value=5,
                    max_value=30,
                    value=15
                )
            
            # Find similar stations
            similar = find_similar_stations(predictions, selected_station, selected_pollutant, threshold)
            
            # Display base station info
            base_info = predictions[predictions['Station'] == selected_station].iloc[0]
            
            col1, col2, col3 = st.columns(3)
            col1.metric(
                f"Station {selected_station} - {selected_pollutant}",
                f"{base_info[selected_pollutant]:.3f} mg/L"
            )
            col2.metric("Cluster", f"Cluster {base_info['Cluster']}")
            col3.metric("Similar Stations Found", len(similar))
            
            if not similar.empty:
                st.subheader(f"🎯 Stations Similar to Station {selected_station}")
                
                # Prepare display dataframe
                display_df = similar[['Station', 'Cluster', selected_pollutant, 'Difference', 'Percent_Diff']].copy()
                display_df.columns = ['Station', 'Cluster', f'{selected_pollutant} (mg/L)', 'Difference (mg/L)', '% Difference']
                display_df['% Difference'] = display_df['% Difference'].round(2)
                display_df[f'{selected_pollutant} (mg/L)'] = display_df[f'{selected_pollutant} (mg/L)'].round(3)
                display_df['Difference (mg/L)'] = display_df['Difference (mg/L)'].round(3)
                
                st.dataframe(
                    display_df.style.background_gradient(subset=['% Difference'], cmap='RdYlGn_r'),
                    use_container_width=True
                )
                
                # Comparison chart
                st.subheader("📊 Pollutant Profile Comparison")
                
                comparison_stations = [selected_station] + similar['Station'].head(5).tolist()
                comparison_data = predictions[predictions['Station'].isin(comparison_stations)]
                
                fig = go.Figure()
                
                for _, row in comparison_data.iterrows():
                    fig.add_trace(go.Bar(
                        name=f"Station {row['Station']}",
                        x=pollutants,
                        y=[row[p] for p in pollutants],
                    ))
                
                fig.update_layout(
                    title=f"Comparison: Station {selected_station} vs Similar Stations",
                    xaxis_title="Pollutant",
                    yaxis_title="Concentration (mg/L)",
                    barmode='group',
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning(f"No similar stations found within ±{threshold}% threshold for {selected_pollutant}")
        
        

# Information Sections
with st.expander("📘 Pollutant Information Guide"):
    st.markdown("""
    | Pollutant | Full Name | Safe Limit | Health Impact |
    |-----------|-----------|------------|---------------|
    | **O₂** | Dissolved Oxygen | ≥ 5 mg/L | Essential for aquatic life |
    | **NO₃** | Nitrate | ≤ 10 mg/L | Causes algal blooms, health risks |
    | **NO₂** | Nitrite | ≤ 0.1 mg/L | Toxic, nitrogen cycle indicator |
    | **SO₄** | Sulfate | ≤ 250 mg/L | Affects taste, corrosive to pipes |
    | **PO₄** | Phosphate | ≤ 0.1 mg/L | Promotes eutrophication |
    | **Cl** | Chloride | ≤ 250 mg/L | Harms freshwater life |
    """)

with st.expander("📖 Water Quality Index (WQI) Calculation Guide"):
    st.markdown("""
    ### Understanding WQI Calculation
    
    The Water Quality Index (WQI) combines multiple water quality parameters into a single comprehensive score.
    
    #### **Formula:**
    ```
    WQI = Σ(Wi × Qi)
    ```
    Where:
    - **Wi** = Weight of each parameter (importance factor)
    - **Qi** = Quality rating (sub-index) for each parameter
    
    #### **Parameter Weights:**
    | Parameter | Weight | Importance |
    |-----------|--------|------------|
    | O₂ (Dissolved Oxygen) | 20% | Essential for aquatic life |
    | NO₃ (Nitrate) | 15% | Nutrient pollution indicator |
    | NO₂ (Nitrite) | 15% | Toxicity indicator |
    | SO₄ (Sulfate) | 15% | Industrial pollution marker |
    | PO₄ (Phosphate) | 15% | Eutrophication indicator |
    | Cl (Chloride) | 20% | Salinity indicator |
    
    #### **Final WQI Categories:**
    | WQI Range | Category | Water Quality | Usage |
    |-----------|----------|---------------|-------|
    | 90-100 | Excellent 🟢 | Pristine water | All purposes |
    | 70-89 | Good 🔵 | Acceptable quality | Generally safe |
    | 50-69 | Fair 🟡 | Moderate pollution | May need treatment |
    | 25-49 | Poor 🟠 | Significant pollution | Treatment required |
    | 0-24 | Very Poor 🔴 | Heavily polluted | Not suitable |
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 20px;'>
    <p><b>Water Quality Prediction System with Geographical Correlation</b></p>
    <p>Created by <b>Team PENTAVALENTS</b> | <a href='https://github.com/prilectro1098' target='_blank'>GitHub</a></p>
    <p style='font-size: 12px;'>⚠️ This is a predictive model. Always verify with laboratory testing for critical decisions.</p>
    <p style='font-size: 11px; margin-top: 10px;'>
        Features: Single Prediction | Station Comparison | Historical Analysis | Geographical Correlation | WQI Calculator | Export Options
    </p>
</div>
""", unsafe_allow_html=True)