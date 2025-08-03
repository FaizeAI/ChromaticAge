import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
from datetime import datetime, timedelta

from models.cryptochrome_model import CryptochromeModel
from models.environmental_model import EnvironmentalModel
from models.genetic_model import GeneticModel
from models.temporal_dynamics import TemporalDynamics
# from models.world_model import WorldModel  # Temporarily disabled due to TensorFlow compatibility
from utils.data_generator import DataGenerator
from utils.visualization import VisualizationUtils

# Page configuration
st.set_page_config(
    page_title="Chromatic Age Digital Twin",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🧬 Chromatic Age Digital Twin Simulation Engine")
st.markdown("*Modeling cryptochrome-mediated circadian function using physiological, environmental, and genetic data*")

# Initialize session state
if 'simulation_data' not in st.session_state:
    st.session_state.simulation_data = None
if 'models_initialized' not in st.session_state:
    st.session_state.models_initialized = False

# Sidebar controls
st.sidebar.header("Simulation Parameters")

# Time parameters
st.sidebar.subheader("Temporal Settings")
simulation_days = st.sidebar.slider("Simulation Duration (days)", 1, 30, 7)
time_resolution = st.sidebar.selectbox("Time Resolution", ["1H", "30T", "15T", "5T"], index=1)

# Genetic parameters
st.sidebar.subheader("Genetic Profile")
cry1_genotype = st.sidebar.selectbox("CRY1 rs2287161", ["AA", "AG", "GG"], index=1)
cry2_genotype_1 = st.sidebar.selectbox("CRY2 rs7123390", ["TT", "TC", "CC"], index=1)
cry2_genotype_2 = st.sidebar.selectbox("CRY2 rs10838524", ["GG", "GA", "AA"], index=1)

# Environmental parameters
st.sidebar.subheader("Environmental Conditions")
base_light_level = st.sidebar.slider("Base Light Level (lux)", 0, 10000, 500)
light_variability = st.sidebar.slider("Light Variability", 0.0, 1.0, 0.3)
magnetic_field_strength = st.sidebar.slider("Magnetic Field (μT)", 20, 100, 50)
temperature_range = st.sidebar.slider("Temperature Variation (°C)", 0.5, 5.0, 2.0)

# Physiological parameters
st.sidebar.subheader("Baseline Physiology")
baseline_hrv = st.sidebar.slider("Baseline HRV (ms)", 20, 80, 45)
baseline_temp = st.sidebar.slider("Core Temperature (°C)", 36.0, 37.5, 36.8)
activity_level = st.sidebar.selectbox("Activity Level", ["Low", "Moderate", "High"], index=1)

# Noise parameters
st.sidebar.subheader("Simulation Noise")
sensor_noise = st.sidebar.slider("Sensor Noise Level", 0.0, 0.3, 0.1)
environmental_noise = st.sidebar.slider("Environmental Noise", 0.0, 0.3, 0.05)

# Initialize models
@st.cache_resource
def initialize_models():
    """Initialize all simulation models"""
    crypto_model = CryptochromeModel()
    env_model = EnvironmentalModel()
    genetic_model = GeneticModel()
    temporal_model = TemporalDynamics()
    # world_model = WorldModel()  # Temporarily disabled due to TensorFlow compatibility
    data_gen = DataGenerator()
    viz_utils = VisualizationUtils()
    
    return crypto_model, env_model, genetic_model, temporal_model, data_gen, viz_utils

# Run simulation button
if st.sidebar.button("🚀 Run Simulation", type="primary"):
    with st.spinner("Initializing models and running simulation..."):
        # Initialize models
        crypto_model, env_model, genetic_model, temporal_model, data_gen, viz_utils = initialize_models()
        
        # Set genetic profile
        genetic_profile = {
            'CRY1_rs2287161': cry1_genotype,
            'CRY2_rs7123390': cry2_genotype_1,
            'CRY2_rs10838524': cry2_genotype_2
        }
        
        # Generate simulation parameters
        sim_params = {
            'days': simulation_days,
            'resolution': time_resolution,
            'base_light': base_light_level,
            'light_var': light_variability,
            'mag_field': magnetic_field_strength,
            'temp_range': temperature_range,
            'baseline_hrv': baseline_hrv,
            'baseline_temp': baseline_temp,
            'activity': activity_level,
            'sensor_noise': sensor_noise,
            'env_noise': environmental_noise
        }
        
        # Run simulation
        simulation_data = data_gen.generate_simulation_data(
            genetic_profile, sim_params, crypto_model, env_model, 
            genetic_model, temporal_model, None  # world_model temporarily disabled
        )
        
        st.session_state.simulation_data = simulation_data
        st.session_state.models_initialized = True
        
    st.success("Simulation completed successfully!")
    st.rerun()

# Display results if simulation has been run
if st.session_state.simulation_data is not None:
    data = st.session_state.simulation_data
    viz_utils = VisualizationUtils()
    
    # Main metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_chromatic_age = np.mean(data['chromatic_age'])
        st.metric("Average Chromatic Age", f"{avg_chromatic_age:.2f}")
    
    with col2:
        cry1_amplitude = np.max(data['CRY1_activity']) - np.min(data['CRY1_activity'])
        st.metric("CRY1 Amplitude", f"{cry1_amplitude:.3f}")
    
    with col3:
        cry2_amplitude = np.max(data['CRY2_activity']) - np.min(data['CRY2_activity'])
        st.metric("CRY2 Amplitude", f"{cry2_amplitude:.3f}")
    
    with col4:
        circadian_coherence = np.corrcoef(data['CRY1_activity'], data['CRY2_activity'])[0,1]
        st.metric("Circadian Coherence", f"{circadian_coherence:.3f}")
    
    # Tabs for different visualizations
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Cryptochrome Activity", "Environmental Inputs", "Physiological Signals", 
        "Chromatic Age Trajectory", "Analysis Dashboard"
    ])
    
    with tab1:
        st.header("Cryptochrome Activity Over Time")
        fig = viz_utils.plot_cryptochrome_activity(data)
        st.plotly_chart(fig, use_container_width=True)
        
        # Phase analysis
        col1, col2 = st.columns(2)
        with col1:
            fig_phase = viz_utils.plot_circadian_phase(data)
            st.plotly_chart(fig_phase, use_container_width=True)
        
        with col2:
            fig_correlation = viz_utils.plot_crypto_correlation(data)
            st.plotly_chart(fig_correlation, use_container_width=True)
    
    with tab2:
        st.header("Environmental Inputs")
        fig = viz_utils.plot_environmental_data(data)
        st.plotly_chart(fig, use_container_width=True)
        
        # Environmental correlations
        st.subheader("Environmental Impact Analysis")
        col1, col2 = st.columns(2)
        with col1:
            fig_light = viz_utils.plot_light_response(data)
            st.plotly_chart(fig_light, use_container_width=True)
        
        with col2:
            fig_temp = viz_utils.plot_temperature_response(data)
            st.plotly_chart(fig_temp, use_container_width=True)
    
    with tab3:
        st.header("Physiological Signals")
        fig = viz_utils.plot_physiological_data(data)
        st.plotly_chart(fig, use_container_width=True)
        
        # HRV analysis
        col1, col2 = st.columns(2)
        with col1:
            fig_hrv = viz_utils.plot_hrv_analysis(data)
            st.plotly_chart(fig_hrv, use_container_width=True)
        
        with col2:
            fig_activity = viz_utils.plot_activity_patterns(data)
            st.plotly_chart(fig_activity, use_container_width=True)
    
    with tab4:
        st.header("Chromatic Age Trajectory")
        fig = viz_utils.plot_chromatic_age(data)
        st.plotly_chart(fig, use_container_width=True)
        
        # Age prediction metrics
        st.subheader("Age Prediction Analysis")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age_trend = np.polyfit(range(len(data['chromatic_age'])), data['chromatic_age'], 1)[0]
            st.metric("Age Trend (per hour)", f"{age_trend*24:.4f}")
        
        with col2:
            age_variance = np.var(data['chromatic_age'])
            st.metric("Age Variance", f"{age_variance:.4f}")
        
        with col3:
            confidence_interval = np.percentile(data['confidence'], [25, 75])
            st.metric("Confidence Range", f"{confidence_interval[0]:.2f}-{confidence_interval[1]:.2f}")
    
    with tab5:
        st.header("Comprehensive Analysis Dashboard")
        
        # Correlation matrix
        st.subheader("Variable Correlation Matrix")
        fig_corr = viz_utils.plot_correlation_matrix(data)
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # Spectral analysis
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Circadian Rhythm Spectral Analysis")
            fig_spectrum = viz_utils.plot_spectral_analysis(data)
            st.plotly_chart(fig_spectrum, use_container_width=True)
        
        with col2:
            st.subheader("Genetic Impact Assessment")
            if 'genetic_profile' in data:
                fig_genetic = viz_utils.plot_genetic_effects(data, data['genetic_profile'])
                st.plotly_chart(fig_genetic, use_container_width=True)
            else:
                st.info("Genetic data not available in simulation results")
        
        # Data export
        st.subheader("Data Export")
        if st.button("Download Simulation Data"):
            df = pd.DataFrame(data)
            csv = df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"chromatic_age_simulation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

# Information panel
st.sidebar.markdown("---")
st.sidebar.subheader("About Chromatic Age")
st.sidebar.markdown("""
This digital twin simulates the Chromatic Age biomarker framework, 
which infers cryptochrome-mediated circadian coherence through 
multimodal sensor data.

**Key Components:**
- CRY1/CRY2 activity modeling
- Environmental input integration
- Genetic variant effects
- Temporal dynamics simulation
- Neural network inference

**Based on:** Munro, G. (2025). Chromatic Age: A Cryptochrome-Based 
Biomarker for Real-Time Circadian and Biological Ageing Assessment.
""")

# Footer
st.markdown("---")
st.markdown(
    "**Chromatic Age Digital Twin** | Developed for circadian biology research and chronotherapy applications"
)
