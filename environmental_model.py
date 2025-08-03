import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from datetime import datetime, timedelta

class EnvironmentalModel:
    """
    Environmental input model for cryptochrome simulation including
    blue light patterns, magnetic field variations, temperature, and other
    environmental factors that influence circadian function.
    """
    
    def __init__(self):
        """Initialize environmental model parameters"""
        self.light_params = {
            'dawn': 6.0,      # Dawn time (hours)
            'dusk': 18.0,     # Dusk time (hours)
            'peak_intensity': 1.0,  # Peak daylight intensity
            'night_level': 0.02,    # Night light level
            'blue_fraction': 0.3,   # Fraction of light that's blue
            'indoor_attenuation': 0.4  # Indoor light reduction
        }
        
        self.magnetic_params = {
            'base_field': 50.0,     # Base magnetic field (μT)
            'daily_variation': 5.0,  # Daily variation amplitude
            'noise_level': 1.0,     # Random noise level
            'geomagnetic_period': 24.8  # Geomagnetic daily period
        }
        
        self.temperature_params = {
            'daily_mean': 20.0,     # Mean ambient temperature (°C)
            'daily_amplitude': 8.0,  # Daily temperature swing
            'peak_time': 14.0,      # Time of peak temperature
            'seasonal_variation': 0.0  # Seasonal effects (simplified)
        }
        
    def generate_light_exposure(self, 
                               time_hours: np.ndarray, 
                               base_level: float = 500.0,
                               variability: float = 0.3,
                               indoor_fraction: float = 0.8,
                               noise_level: float = 0.1) -> Dict[str, np.ndarray]:
        """
        Generate realistic light exposure patterns
        
        Args:
            time_hours: Array of time points in hours
            base_level: Base light level in lux
            variability: Variability in light exposure (0-1)
            indoor_fraction: Fraction of time spent indoors
            noise_level: Random noise level
            
        Returns:
            Dictionary with light exposure data
        """
        n_points = len(time_hours)
        
        # Solar light pattern (cosine model)
        solar_pattern = np.zeros(n_points)
        for i, hour in enumerate(time_hours):
            hour_of_day = hour % 24
            if self.light_params['dawn'] <= hour_of_day <= self.light_params['dusk']:
                # Daylight hours
                solar_phase = np.pi * (hour_of_day - self.light_params['dawn']) / \
                             (self.light_params['dusk'] - self.light_params['dawn'])
                solar_pattern[i] = self.light_params['peak_intensity'] * np.sin(solar_phase)
            else:
                # Night hours
                solar_pattern[i] = self.light_params['night_level']
        
        # Total light exposure (lux)
        total_light = base_level * solar_pattern
        
        # Indoor/outdoor effects
        indoor_mask = np.random.random(n_points) < indoor_fraction
        total_light[indoor_mask] *= self.light_params['indoor_attenuation']
        
        # Blue light component
        blue_light = total_light * self.light_params['blue_fraction']
        
        # Add variability and noise
        variability_factor = 1 + variability * (np.random.random(n_points) - 0.5)
        noise = noise_level * np.random.randn(n_points)
        
        total_light *= variability_factor
        blue_light *= variability_factor
        
        total_light = np.maximum(total_light + noise * base_level, 0)
        blue_light = np.maximum(blue_light + noise * base_level * 0.3, 0)
        
        # Normalize blue light for cryptochrome model (0-1)
        blue_light_normalized = np.clip(blue_light / (base_level * 0.5), 0, 1)
        
        return {
            'total_light_lux': total_light,
            'blue_light_lux': blue_light,
            'blue_light_normalized': blue_light_normalized,
            'solar_pattern': solar_pattern
        }
    
    def generate_magnetic_field(self, 
                               time_hours: np.ndarray,
                               base_field: float = None,
                               daily_variation: float = None,
                               noise_level: float = 0.1) -> Dict[str, np.ndarray]:
        """
        Generate magnetic field variations
        
        Args:
            time_hours: Array of time points in hours
            base_field: Base magnetic field strength (μT)
            daily_variation: Daily variation amplitude
            noise_level: Random noise level
            
        Returns:
            Dictionary with magnetic field data
        """
        if base_field is None:
            base_field = self.magnetic_params['base_field']
        if daily_variation is None:
            daily_variation = self.magnetic_params['daily_variation']
        
        n_points = len(time_hours)
        
        # Daily geomagnetic variation
        daily_phase = 2 * np.pi * time_hours / self.magnetic_params['geomagnetic_period']
        daily_component = daily_variation * np.sin(daily_phase)
        
        # Random geomagnetic disturbances
        noise = noise_level * daily_variation * np.random.randn(n_points)
        
        # Total magnetic field
        magnetic_field = base_field + daily_component + noise
        
        # Normalize for cryptochrome model
        magnetic_field_normalized = (magnetic_field - base_field) / (2 * daily_variation) + 0.5
        magnetic_field_normalized = np.clip(magnetic_field_normalized, 0, 1)
        
        return {
            'magnetic_field_ut': magnetic_field,
            'magnetic_field_normalized': magnetic_field_normalized,
            'daily_component': daily_component,
            'geomagnetic_noise': noise
        }
    
    def generate_temperature_profile(self, 
                                   time_hours: np.ndarray,
                                   mean_temp: float = None,
                                   daily_amplitude: float = None,
                                   noise_level: float = 0.5) -> Dict[str, np.ndarray]:
        """
        Generate ambient temperature profile
        
        Args:
            time_hours: Array of time points in hours
            mean_temp: Mean ambient temperature (°C)
            daily_amplitude: Daily temperature variation
            noise_level: Temperature noise level
            
        Returns:
            Dictionary with temperature data
        """
        if mean_temp is None:
            mean_temp = self.temperature_params['daily_mean']
        if daily_amplitude is None:
            daily_amplitude = self.temperature_params['daily_amplitude']
        
        n_points = len(time_hours)
        
        # Daily temperature cycle (peak in early afternoon)
        daily_phase = 2 * np.pi * (time_hours - self.temperature_params['peak_time']) / 24
        daily_cycle = daily_amplitude * np.sin(daily_phase)
        
        # Random temperature noise
        noise = noise_level * np.random.randn(n_points)
        
        # Ambient temperature
        ambient_temp = mean_temp + daily_cycle + noise
        
        # Temperature stability indicator (inverse of variance)
        temp_stability = 1 / (1 + np.var(np.diff(ambient_temp)))
        
        return {
            'ambient_temperature': ambient_temp,
            'daily_cycle': daily_cycle,
            'temperature_stability': temp_stability,
            'temperature_noise': noise
        }
    
    def generate_environmental_context(self, 
                                     time_hours: np.ndarray,
                                     latitude: float = 40.0,
                                     season: str = 'spring') -> Dict[str, np.ndarray]:
        """
        Generate additional environmental context factors
        
        Args:
            time_hours: Array of time points in hours
            latitude: Geographic latitude
            season: Season ('spring', 'summer', 'autumn', 'winter')
            
        Returns:
            Dictionary with environmental context data
        """
        n_points = len(time_hours)
        
        # Seasonal daylight adjustments
        season_factors = {
            'spring': {'daylight_hours': 12, 'intensity_factor': 0.8},
            'summer': {'daylight_hours': 16, 'intensity_factor': 1.0},
            'autumn': {'daylight_hours': 10, 'intensity_factor': 0.7},
            'winter': {'daylight_hours': 8, 'intensity_factor': 0.6}
        }
        
        season_info = season_factors.get(season, season_factors['spring'])
        
        # UV index simulation (affects circadian entrainment)
        hour_of_day = time_hours % 24
        uv_index = np.zeros(n_points)
        for i, hour in enumerate(hour_of_day):
            if 8 <= hour <= 16:
                uv_phase = np.pi * (hour - 8) / 8
                uv_index[i] = season_info['intensity_factor'] * 10 * np.sin(uv_phase)
        
        # Air quality index (affects light transmission)
        air_quality = 50 + 30 * np.random.randn(n_points)  # AQI scale
        air_quality = np.clip(air_quality, 0, 300)
        
        # Altitude effects on light intensity
        altitude_factor = 1.0  # Simplified - assume sea level
        
        return {
            'uv_index': uv_index,
            'air_quality_index': air_quality,
            'altitude_factor': altitude_factor,
            'season': season,
            'daylight_hours': season_info['daylight_hours']
        }
    
    def calculate_environmental_stress(self, 
                                     light_data: Dict,
                                     magnetic_data: Dict,
                                     temperature_data: Dict,
                                     context_data: Dict) -> np.ndarray:
        """
        Calculate environmental stress factor that affects cryptochrome function
        
        Args:
            light_data: Light exposure data
            magnetic_data: Magnetic field data
            temperature_data: Temperature data
            context_data: Environmental context data
            
        Returns:
            Environmental stress factor (0-1, where 0 is no stress)
        """
        n_points = len(light_data['total_light_lux'])
        
        # Light pollution stress (too much light at night)
        night_hours = np.array([(h % 24) for h in range(n_points)])
        night_mask = (night_hours < 6) | (night_hours > 22)
        light_pollution = np.zeros(n_points)
        light_pollution[night_mask] = light_data['blue_light_normalized'][night_mask]
        
        # Temperature stress (deviation from comfort zone)
        temp_comfort_zone = (18, 24)  # °C
        temp_stress = np.maximum(
            0, 
            np.maximum(
                temp_comfort_zone[0] - temperature_data['ambient_temperature'],
                temperature_data['ambient_temperature'] - temp_comfort_zone[1]
            )
        ) / 10  # Normalize
        
        # Magnetic field disturbance stress
        mag_stress = np.abs(magnetic_data['geomagnetic_noise']) / \
                    self.magnetic_params['daily_variation']
        
        # Air quality stress
        air_stress = np.maximum(0, context_data['air_quality_index'] - 50) / 200
        
        # Combined environmental stress
        total_stress = (0.3 * light_pollution + 
                       0.25 * temp_stress + 
                       0.15 * mag_stress + 
                       0.3 * air_stress)
        
        return np.clip(total_stress, 0, 1)
