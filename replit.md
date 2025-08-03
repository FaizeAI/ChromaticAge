# Chromatic Age Digital Twin Simulation Engine

## Overview

This is a sophisticated biological simulation engine that models cryptochrome-mediated circadian function using a digital twin approach. The application combines physiological, environmental, and genetic data to simulate CRY1 and CRY2 cryptochrome protein activities over time. Built with Streamlit for the web interface, the system uses mathematical models to predict circadian clock behavior based on various inputs including blue light exposure, heart rate variability, temperature, sleep patterns, and genetic polymorphisms. The simulation engine provides real-time visualization of cryptochrome activities and can be used for research into circadian rhythm disorders and personalized chronotherapy.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit web application with interactive sidebar controls
- **Visualization**: Plotly for interactive charts and real-time data visualization
- **State Management**: Streamlit session state for maintaining simulation data and model initialization
- **User Interface**: Wide layout with expandable sidebar for parameter configuration

### Core Model Architecture
- **Modular Design**: Separate model classes for different biological systems
- **CryptochromeModel**: Implements mathematical equations for CRY1 and CRY2 protein activity
- **EnvironmentalModel**: Simulates blue light patterns, magnetic fields, and temperature variations
- **GeneticModel**: Models effects of genetic polymorphisms on cryptochrome function
- **TemporalDynamics**: Handles time-series updating with feedback loops and circadian phase tracking
- **WorldModel**: Neural network inference layer using TensorFlow/Keras for pattern recognition

### Data Processing Pipeline
- **DataGenerator**: Creates realistic simulation datasets combining multiple biological factors
- **Time Series Processing**: Support for multiple time resolutions (1H, 30T, 15T, 5T)
- **Parameter Integration**: Combines genetic profiles, environmental conditions, and temporal dynamics
- **Real-time Simulation**: Generates continuous data streams for cryptochrome activity prediction

### Mathematical Models
- **Cryptochrome Equations**: Implements research-based mathematical formulas for protein activity
- **Circadian Oscillators**: Models natural 24-hour biological rhythms with phase shifts
- **Genetic Modifiers**: Applies polymorphism effects to baseline protein function
- **Environmental Coupling**: Links external factors (light, temperature) to biological responses
- **Feedback Systems**: Models autoregressive behavior and cross-coupling between CRY1/CRY2

### Machine Learning Components
- **Neural Networks**: TensorFlow/Keras RNN and transformer architectures
- **Feature Scaling**: StandardScaler for input/output normalization
- **Ensemble Methods**: Multiple model approaches with weighted predictions
- **Training Pipeline**: Automated model training with validation and performance metrics

### Visualization System
- **Interactive Charts**: Real-time plotly visualizations for all model outputs
- **Multi-panel Dashboards**: Comprehensive view of cryptochrome activity, environmental factors, and analysis
- **Color-coded Displays**: Consistent color schemes for different biological signals
- **Responsive Design**: Adaptive layouts for different screen sizes

## External Dependencies

### Core Libraries
- **Streamlit**: Web application framework for interactive dashboard
- **NumPy/Pandas**: Numerical computing and data manipulation
- **Plotly**: Interactive visualization and charting
- **TensorFlow/Keras**: Machine learning and neural network implementation
- **Scikit-learn**: Data preprocessing and model evaluation metrics

### Scientific Computing
- **SciPy**: Signal processing, FFT analysis, and mathematical functions
- **Collections**: Deque for efficient time-series memory management
- **Datetime**: Time handling and temporal calculations

### Data Processing
- **StandardScaler**: Feature normalization for machine learning models
- **Signal Processing**: Frequency domain analysis and filtering
- **Statistical Analysis**: Performance metrics (R², MSE) for model validation

### Development Tools
- **Warnings**: Error handling and debugging support
- **Type Hints**: Static type checking for code reliability
- **Configuration Management**: Parameter handling and model initialization

Note: The system is designed to be modular and extensible, allowing for easy integration of additional biological models, environmental sensors, or genetic markers as research advances.