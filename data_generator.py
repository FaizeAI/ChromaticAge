import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta

class DataGenerator:
    """
    Data generation utility for creating realistic simulation data
    combining physiological, environmental, and genetic factors
    for cryptochrome activity modeling.
    """
    
    def __init__(self):
        """Initialize data generator"""
        pass
    
    def generate_simulation_data(self, 
                               genetic_profile: Dict[str, str],
                               sim_params: Dict[str, any],
                               crypto_model,
                               env_model, 
                               genetic_model,
                               temporal_model,
                               world_model=None) -> Dict[str, np.ndarray]:
        """
        Generate complete simulation dataset
        
        Args:
            genetic_profile: Genetic profile dictionary
            sim_params: Simulation parameters
            crypto_model: Cryptochrome model instance
            env_model: Environmental model instance
            genetic_model: Genetic model instance
            temporal_model: Temporal dynamics model instance
            world_model: World model instance
            
        Returns:
            Dictionary with complete simulation data
        """
        # Time parameters
        days = sim_params['days']
        resolution = sim_params['resolution']
        
        # Create time array
        if resolution == '1H':
            hours_per_step = 1.0
        elif resolution == '30T':
            hours_per_step = 0.5
        elif resolution == '15T':
            hours_per_step = 0.25
        elif resolution == '5T':
            hours_per_step = 0.083
        else:
            hours_per_step = 1.0
        
        n_steps = int(days * 24 / hours_per_step)
        time_hours = np.arange(n_steps) * hours_per_step
        
        # Generate genetic modifiers
        genetic_modifiers = genetic_model.get_genetic_modifiers(genetic_profile)
        chronotype_info = genetic_model.calculate_chronotype_tendency(genetic_profile)
        epistasis_effects = genetic_model.simulate_genetic_epistasis(genetic_profile)
        
        # Generate environmental data
        light_data = env_model.generate_light_exposure(
            time_hours, 
            base_level=sim_params['base_light'],
            variability=sim_params['light_var'],
            noise_level=sim_params['env_noise']
        )
        
        magnetic_data = env_model.generate_magnetic_field(
            time_hours,
            base_field=sim_params['mag_field'],
            noise_level=sim_params['env_noise']
        )
        
        temperature_data = env_model.generate_temperature_profile(
            time_hours,
            daily_amplitude=sim_params['temp_range'],
            noise_level=sim_params['env_noise']
        )
        
        context_data = env_model.generate_environmental_context(time_hours)
        
        environmental_stress = env_model.calculate_environmental_stress(
            light_data, magnetic_data, temperature_data, context_data
        )
        
        # Generate physiological data
        physio_data = self._generate_physiological_signals(
            time_hours, sim_params, genetic_modifiers
        )
        
        # Initialize arrays for cryptochrome activities
        cry1_activities = np.zeros(n_steps)
        cry2_activities = np.zeros(n_steps)
        chromatic_ages = np.zeros(n_steps)
        confidences = np.zeros(n_steps)
        circadian_phases = np.zeros(n_steps)
        circadian_amplitudes = np.zeros(n_steps)
        
        # Reset temporal dynamics
        temporal_model.reset_dynamics()
        
        # Simulate over time
        for i, hour in enumerate(time_hours):
            # Calculate cryptochrome activities
            cry1_base = crypto_model.calculate_cry1_activity(
                blue_light=light_data['blue_light_normalized'][i],
                hrv=physio_data['hrv'][i],
                temperature=physio_data['core_temperature'][i],
                activity=physio_data['activity'][i],
                time_hour=hour,
                genetic_modifier=genetic_modifiers['cry1_activity']
            )
            
            cry2_base = crypto_model.calculate_cry2_activity(
                blue_light=light_data['blue_light_normalized'][i],
                sleep_pressure=physio_data['sleep_pressure'][i],
                cortisol_proxy=physio_data['cortisol_proxy'][i],
                metabolic_state=physio_data['metabolic_state'][i],
                time_hour=hour,
                genetic_modifier=genetic_modifiers['cry2_activity']
            )
            
            # Apply temporal dynamics
            cry1_updated, cry2_updated = temporal_model.update_cryptochrome_dynamics(
                cry1_base, cry2_base, hour,
                {'environmental_stress': environmental_stress[i]},
                genetic_modifiers
            )
            
            # Update circadian phase
            phase_info = temporal_model.update_circadian_phase(
                hour, light_data['blue_light_normalized'][i],
                cry1_updated, cry2_updated, genetic_modifiers
            )
            
            # Calculate Chromatic Age
            env_factors = {
                'blue_light': light_data['blue_light_normalized'][i],
                'magnetic_field': magnetic_data['magnetic_field_normalized'][i],
                'temperature_stability': temperature_data['temperature_stability']
            }
            
            genetic_weights = {
                'CRY1': genetic_modifiers['genetic_risk_score'] * 0.5,
                'CRY2': genetic_modifiers['genetic_risk_score'] * 0.5
            }
            
            # Add noise
            time_noise = sim_params['sensor_noise'] * np.random.randn()
            
            chromatic_age, confidence = crypto_model.calculate_chromatic_age(
                cry1_updated, cry2_updated, env_factors, genetic_weights, time_noise
            )
            
            # Store results
            cry1_activities[i] = cry1_updated
            cry2_activities[i] = cry2_updated
            chromatic_ages[i] = chromatic_age
            confidences[i] = confidence
            circadian_phases[i] = phase_info['phase_hours']
            circadian_amplitudes[i] = phase_info['amplitude']
        
        # Compile all data
        simulation_data = {
            'time_hours': time_hours,
            'CRY1_activity': cry1_activities,
            'CRY2_activity': cry2_activities,
            'chromatic_age': chromatic_ages,
            'confidence': confidences,
            'circadian_phase_hours': circadian_phases,
            'circadian_amplitude': circadian_amplitudes,
            
            # Environmental data
            'blue_light_lux': light_data['blue_light_lux'],
            'blue_light_normalized': light_data['blue_light_normalized'],
            'total_light_lux': light_data['total_light_lux'],
            'magnetic_field_ut': magnetic_data['magnetic_field_ut'],
            'magnetic_field_normalized': magnetic_data['magnetic_field_normalized'],
            'ambient_temperature': temperature_data['ambient_temperature'],
            'temperature_stability': np.full(n_steps, temperature_data['temperature_stability']),
            'environmental_stress': environmental_stress,
            'uv_index': context_data['uv_index'],
            'air_quality_index': context_data['air_quality_index'],
            
            # Physiological data
            'hrv': physio_data['hrv'],
            'core_temperature': physio_data['core_temperature'],
            'activity': physio_data['activity'],
            'sleep_pressure': physio_data['sleep_pressure'],
            'cortisol_proxy': physio_data['cortisol_proxy'],
            'metabolic_state': physio_data['metabolic_state'],
            'sleep_state': physio_data['sleep_state'],
            
            # Genetic information
            'genetic_profile': genetic_profile,
            'genetic_modifiers': genetic_modifiers,
            'chronotype_info': chronotype_info,
            'epistasis_effects': epistasis_effects
        }
        
        return simulation_data
    
    def _generate_physiological_signals(self, 
                                      time_hours: np.ndarray,
                                      sim_params: Dict[str, any],
                                      genetic_modifiers: Dict[str, float]) -> Dict[str, np.ndarray]:
        """Generate realistic physiological signal time series"""
        
        n_steps = len(time_hours)
        
        # Activity level mapping
        activity_levels = {
            'Low': 0.3,
            'Moderate': 0.6,
            'High': 0.8
        }
        base_activity = activity_levels.get(sim_params['activity'], 0.6)
        
        # Generate circadian patterns
        physio_data = {}
        
        # Heart Rate Variability (HRV)
        hrv_base = sim_params['baseline_hrv']
        hrv_circadian = 15 * np.sin(2 * np.pi * time_hours / 24 - np.pi/3)  # Peak in early morning
        hrv_noise = sim_params['sensor_noise'] * 5 * np.random.randn(n_steps)
        physio_data['hrv'] = np.maximum(hrv_base + hrv_circadian + hrv_noise, 10)
        
        # Core body temperature
        temp_base = sim_params['baseline_temp']
        temp_circadian = 0.5 * np.sin(2 * np.pi * time_hours / 24 - np.pi/6)  # Peak in evening
        temp_noise = sim_params['sensor_noise'] * 0.1 * np.random.randn(n_steps)
        physio_data['core_temperature'] = temp_base + temp_circadian + temp_noise
        
        # Physical activity
        activity_circadian = base_activity * (
            0.5 + 0.5 * np.sin(2 * np.pi * time_hours / 24 - np.pi/2)
        )  # Peak in afternoon
        activity_noise = sim_params['sensor_noise'] * 0.2 * np.random.randn(n_steps)
        physio_data['activity'] = np.clip(activity_circadian + activity_noise, 0, 1)
        
        # Sleep state (simplified binary)
        sleep_start = 22.0 + genetic_modifiers.get('cry2_phase_shift', 0) * 2
        sleep_end = 7.0 + genetic_modifiers.get('cry1_phase_shift', 0) * 2
        
        sleep_state = np.zeros(n_steps)
        for i, hour in enumerate(time_hours):
            hour_of_day = hour % 24
            if sleep_start <= hour_of_day or hour_of_day <= sleep_end:
                sleep_state[i] = 1.0
        
        # Add sleep variability
        sleep_noise = 0.1 * np.random.randn(n_steps)
        physio_data['sleep_state'] = np.clip(sleep_state + sleep_noise, 0, 1)
        
        # Sleep pressure (homeostatic)
        sleep_pressure = np.zeros(n_steps)
        current_pressure = 0.0
        
        for i in range(n_steps):
            if physio_data['sleep_state'][i] > 0.5:  # Sleeping
                current_pressure *= 0.95  # Decay
            else:  # Awake
                current_pressure += 0.02  # Accumulate
            
            current_pressure = np.clip(current_pressure, 0, 1)
            sleep_pressure[i] = current_pressure
        
        physio_data['sleep_pressure'] = sleep_pressure
        
        # Cortisol proxy (inverted HRV pattern, peaks in morning)
        cortisol_circadian = 0.8 * np.sin(2 * np.pi * time_hours / 24 + np.pi/3)  # Peak in morning
        cortisol_base = 0.4
        cortisol_noise = sim_params['sensor_noise'] * 0.15 * np.random.randn(n_steps)
        physio_data['cortisol_proxy'] = np.clip(
            cortisol_base + 0.3 * (cortisol_circadian + 1)/2 + cortisol_noise, 0, 1
        )
        
        # Metabolic state (combination of activity and temperature)
        metabolic_base = 0.5
        metabolic_temp_factor = (physio_data['core_temperature'] - sim_params['baseline_temp']) / 0.5
        metabolic_activity_factor = physio_data['activity']
        metabolic_circadian = 0.2 * np.sin(2 * np.pi * time_hours / 24)  # Mild circadian rhythm
        
        physio_data['metabolic_state'] = np.clip(
            metabolic_base + 0.2 * metabolic_temp_factor + 0.2 * metabolic_activity_factor + 
            metabolic_circadian, 0, 1
        )
        
        return physio_data
    
    def generate_validation_dataset(self, 
                                  n_subjects: int = 100,
                                  days_per_subject: int = 7) -> Dict[str, any]:
        """Generate validation dataset with multiple subjects"""
        
        validation_data = {
            'subjects': [],
            'aggregated_metrics': {},
            'population_statistics': {}
        }
        
        # Generate data for multiple subjects
        for subject_id in range(n_subjects):
            # Random genetic profile
            genetic_profile = self._generate_random_genetic_profile()
            
            # Random simulation parameters
            sim_params = self._generate_random_sim_params(days_per_subject)
            
            # Generate subject data (simplified for demonstration)
            subject_data = {
                'subject_id': subject_id,
                'genetic_profile': genetic_profile,
                'sim_params': sim_params,
                'chromatic_age_mean': np.random.normal(0.5, 0.2),
                'cry1_amplitude': np.random.uniform(0.3, 0.8),
                'cry2_amplitude': np.random.uniform(0.3, 0.8),
                'circadian_coherence': np.random.uniform(0.6, 0.95)
            }
            
            validation_data['subjects'].append(subject_data)
        
        return validation_data
    
    def _generate_random_genetic_profile(self) -> Dict[str, str]:
        """Generate random genetic profile for validation"""
        
        cry1_alleles = ['AA', 'AG', 'GG']
        cry2_alleles_1 = ['TT', 'TC', 'CC']
        cry2_alleles_2 = ['GG', 'GA', 'AA']
        
        return {
            'CRY1_rs2287161': np.random.choice(cry1_alleles),
            'CRY2_rs7123390': np.random.choice(cry2_alleles_1),
            'CRY2_rs10838524': np.random.choice(cry2_alleles_2)
        }
    
    def _generate_random_sim_params(self, days: int) -> Dict[str, any]:
        """Generate random simulation parameters"""
        
        return {
            'days': days,
            'resolution': '1H',
            'base_light': np.random.uniform(200, 1000),
            'light_var': np.random.uniform(0.1, 0.5),
            'mag_field': np.random.uniform(40, 60),
            'temp_range': np.random.uniform(1.0, 4.0),
            'baseline_hrv': np.random.uniform(30, 60),
            'baseline_temp': np.random.uniform(36.5, 37.2),
            'activity': np.random.choice(['Low', 'Moderate', 'High']),
            'sensor_noise': np.random.uniform(0.05, 0.15),
            'env_noise': np.random.uniform(0.02, 0.08)
        }
