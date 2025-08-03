import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class CryptochromeModel:
    """
    Mathematical model for CRY1 and CRY2 cryptochrome activity based on 
    the Chromatic Age framework from Munro (2025).
    
    Implements the equations:
    CRY1(t) = f1(BL(t), HRV(t), Temp(t), Act(t)) × G1
    CRY2(t) = f2(BL(t), Sleep(t), Cort(t), Met(t)) × G2
    """
    
    def __init__(self):
        """Initialize cryptochrome model parameters"""
        # CRY1 parameters (photoreception and metabolic coupling)
        self.cry1_params = {
            'blue_light_sensitivity': 0.8,
            'hrv_coupling': 0.6,
            'temperature_sensitivity': 0.4,
            'activity_coupling': 0.5,
            'baseline_activity': 0.3,
            'circadian_amplitude': 0.7,
            'phase_offset': 0.0  # radians
        }
        
        # CRY2 parameters (sleep regulation and metabolic state)
        self.cry2_params = {
            'sleep_coupling': 0.9,
            'cortisol_sensitivity': 0.7,
            'metabolic_coupling': 0.6,
            'blue_light_sensitivity': 0.5,
            'baseline_activity': 0.25,
            'circadian_amplitude': 0.6,
            'phase_offset': np.pi/6  # 4-hour phase shift from CRY1
        }
        
        # Interaction parameters
        self.interaction_strength = 0.3
        self.feedback_delay = 2  # hours
        
    def calculate_cry1_activity(self, 
                               blue_light: float, 
                               hrv: float, 
                               temperature: float, 
                               activity: float, 
                               time_hour: float,
                               genetic_modifier: float = 1.0) -> float:
        """
        Calculate CRY1 activity based on input parameters
        
        Args:
            blue_light: Blue light exposure (0-1 normalized)
            hrv: Heart rate variability (ms)
            temperature: Core body temperature (°C)
            activity: Physical activity level (0-1 normalized)
            time_hour: Hour of day (0-24)
            genetic_modifier: Genetic modification factor
            
        Returns:
            CRY1 activity level (0-1)
        """
        params = self.cry1_params
        
        # Circadian base rhythm
        circadian_phase = 2 * np.pi * time_hour / 24 + params['phase_offset']
        circadian_base = params['baseline_activity'] + \
                        params['circadian_amplitude'] * np.sin(circadian_phase)
        
        # Blue light response (photoreception)
        light_response = params['blue_light_sensitivity'] * \
                        self._sigmoid(blue_light - 0.3, steepness=3.0)
        
        # HRV coupling (metabolic state indicator)
        hrv_normalized = (hrv - 30) / 50  # Normalize HRV to 0-1 range
        hrv_response = params['hrv_coupling'] * \
                      self._sigmoid(hrv_normalized, steepness=2.0)
        
        # Temperature sensitivity
        temp_deviation = temperature - 36.8  # Normal core temperature
        temp_response = params['temperature_sensitivity'] * \
                       np.exp(-0.5 * (temp_deviation / 0.5)**2)  # Gaussian response
        
        # Activity coupling
        activity_response = params['activity_coupling'] * \
                           self._sigmoid(activity - 0.2, steepness=2.0)
        
        # Combine responses
        cry1_activity = circadian_base + light_response + hrv_response + \
                       temp_response + activity_response
        
        # Apply genetic modifier
        cry1_activity *= genetic_modifier
        
        # Ensure bounds [0, 1]
        return np.clip(cry1_activity, 0, 1)
    
    def calculate_cry2_activity(self, 
                               blue_light: float,
                               sleep_pressure: float, 
                               cortisol_proxy: float, 
                               metabolic_state: float,
                               time_hour: float,
                               genetic_modifier: float = 1.0) -> float:
        """
        Calculate CRY2 activity based on input parameters
        
        Args:
            blue_light: Blue light exposure (0-1 normalized)
            sleep_pressure: Sleep pressure/homeostatic drive (0-1)
            cortisol_proxy: Cortisol rhythm proxy (0-1)
            metabolic_state: Metabolic state indicator (0-1)
            time_hour: Hour of day (0-24)
            genetic_modifier: Genetic modification factor
            
        Returns:
            CRY2 activity level (0-1)
        """
        params = self.cry2_params
        
        # Circadian base rhythm (phase-shifted from CRY1)
        circadian_phase = 2 * np.pi * time_hour / 24 + params['phase_offset']
        circadian_base = params['baseline_activity'] + \
                        params['circadian_amplitude'] * np.sin(circadian_phase)
        
        # Sleep regulation coupling
        sleep_response = params['sleep_coupling'] * \
                        (1 - self._sigmoid(sleep_pressure - 0.5, steepness=2.0))
        
        # Cortisol sensitivity (stress response)
        cortisol_response = params['cortisol_sensitivity'] * \
                           self._sigmoid(cortisol_proxy - 0.4, steepness=2.5)
        
        # Metabolic coupling
        metabolic_response = params['metabolic_coupling'] * \
                            self._sigmoid(metabolic_state - 0.3, steepness=2.0)
        
        # Blue light sensitivity (reduced compared to CRY1)
        light_response = params['blue_light_sensitivity'] * \
                        self._sigmoid(blue_light - 0.4, steepness=2.0)
        
        # Combine responses
        cry2_activity = circadian_base + sleep_response - cortisol_response + \
                       metabolic_response + light_response
        
        # Apply genetic modifier
        cry2_activity *= genetic_modifier
        
        # Ensure bounds [0, 1]
        return np.clip(cry2_activity, 0, 1)
    
    def calculate_chromatic_age(self, 
                               cry1_activity: float, 
                               cry2_activity: float,
                               environmental_factors: Dict[str, float],
                               genetic_weights: Dict[str, float],
                               time_noise: float = 0.0) -> Tuple[float, float]:
        """
        Calculate Chromatic Age based on the paper's equation:
        CA(t) = α₀ + Σαᵢ·CRYᵢ(t) + Σβⱼ·Eⱼ(t) + Σγₖ·Gₖ + ε(t)
        
        Args:
            cry1_activity: CRY1 activity level
            cry2_activity: CRY2 activity level
            environmental_factors: Dictionary of environmental variables
            genetic_weights: Dictionary of genetic modifiers
            time_noise: Temporal noise component
            
        Returns:
            Tuple of (chromatic_age, confidence)
        """
        # Base age offset
        alpha_0 = 0.5
        
        # Cryptochrome coefficients
        alpha_cry1 = -0.4  # Higher CRY1 activity reduces biological age
        alpha_cry2 = -0.3  # Higher CRY2 activity reduces biological age
        
        # Environmental coefficients
        beta_light = -0.1    # Appropriate light exposure reduces age
        beta_magnetic = 0.05  # Magnetic field variation (small effect)
        beta_temperature = -0.08  # Stable temperature reduces age
        
        # Genetic coefficients (example values)
        gamma_cry1_snp = genetic_weights.get('CRY1', 0.0)
        gamma_cry2_snp = genetic_weights.get('CRY2', 0.0)
        
        # Calculate Chromatic Age
        chromatic_age = (alpha_0 + 
                        alpha_cry1 * cry1_activity + 
                        alpha_cry2 * cry2_activity +
                        beta_light * environmental_factors.get('blue_light', 0) +
                        beta_magnetic * environmental_factors.get('magnetic_field', 0) +
                        beta_temperature * environmental_factors.get('temperature_stability', 0) +
                        gamma_cry1_snp + gamma_cry2_snp +
                        time_noise)
        
        # Calculate confidence based on signal coherence
        coherence = np.abs(np.corrcoef([cry1_activity], [cry2_activity])[0,1])
        confidence = 0.7 + 0.3 * coherence  # Base confidence + coherence bonus
        
        return np.clip(chromatic_age, 0, 2), np.clip(confidence, 0, 1)
    
    def _sigmoid(self, x: float, steepness: float = 1.0) -> float:
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-steepness * x))
    
    def simulate_cryptochrome_interaction(self, 
                                        cry1_activity: float, 
                                        cry2_activity: float,
                                        previous_cry1: float = None,
                                        previous_cry2: float = None) -> Tuple[float, float]:
        """
        Simulate CRY1-CRY2 interaction and feedback loops
        
        Args:
            cry1_activity: Current CRY1 activity
            cry2_activity: Current CRY2 activity
            previous_cry1: Previous time step CRY1 activity
            previous_cry2: Previous time step CRY2 activity
            
        Returns:
            Adjusted (CRY1, CRY2) activities after interaction
        """
        if previous_cry1 is None or previous_cry2 is None:
            return cry1_activity, cry2_activity
        
        # Negative feedback between cryptochromes
        cry1_feedback = -self.interaction_strength * previous_cry2
        cry2_feedback = -self.interaction_strength * previous_cry1
        
        # Apply feedback with delay
        adjusted_cry1 = np.clip(cry1_activity + cry1_feedback, 0, 1)
        adjusted_cry2 = np.clip(cry2_activity + cry2_feedback, 0, 1)
        
        return adjusted_cry1, adjusted_cry2
    
    def get_circadian_phase(self, cry1_activity: float, cry2_activity: float) -> float:
        """
        Estimate circadian phase from cryptochrome activities
        
        Returns:
            Phase in radians (0 to 2π)
        """
        # Use the ratio and sum of activities to estimate phase
        phase_indicator = np.arctan2(cry2_activity, cry1_activity)
        return (phase_indicator + np.pi) % (2 * np.pi)  # Normalize to 0-2π
