import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy import signal
from collections import deque

class TemporalDynamics:
    """
    Temporal dynamics engine for cryptochrome activity simulation.
    Implements time-series updating with noise, feedback loops, and
    circadian phase tracking over time.
    """
    
    def __init__(self, memory_length: int = 48):
        """
        Initialize temporal dynamics model
        
        Args:
            memory_length: Number of time steps to keep in memory for feedback
        """
        self.memory_length = memory_length
        self.history = {
            'cry1_activity': deque(maxlen=memory_length),
            'cry2_activity': deque(maxlen=memory_length),
            'phase': deque(maxlen=memory_length),
            'amplitude': deque(maxlen=memory_length),
            'environmental_stress': deque(maxlen=memory_length)
        }
        
        # Temporal model parameters
        self.feedback_params = {
            'cry1_autoregression': 0.7,    # AR(1) coefficient for CRY1
            'cry2_autoregression': 0.75,   # AR(1) coefficient for CRY2
            'cross_coupling': 0.2,         # Cross-coupling strength
            'memory_decay': 0.95,          # Memory decay factor
            'adaptation_rate': 0.1,        # Environmental adaptation rate
            'homeostatic_strength': 0.3    # Sleep homeostasis strength
        }
        
        # Noise parameters
        self.noise_params = {
            'process_noise': 0.05,         # Process noise std
            'measurement_noise': 0.03,     # Measurement noise std
            'burst_probability': 0.02,     # Probability of noise bursts
            'burst_magnitude': 0.2         # Magnitude of noise bursts
        }
        
        # Circadian parameters
        self.circadian_params = {
            'free_running_period': 24.2,   # Free-running period (hours)
            'entrainment_strength': 0.8,   # Light entrainment strength
            'phase_response_curve_amplitude': 1.0,  # PRC amplitude
            'amplitude_recovery_rate': 0.1  # Amplitude recovery after disruption
        }
        
        # Initialize state variables
        self.current_phase = 0.0
        self.current_amplitude = 1.0
        self.sleep_debt = 0.0
        self.adaptation_state = 0.0
        
    def update_cryptochrome_dynamics(self, 
                                   current_cry1: float,
                                   current_cry2: float,
                                   time_step: float,
                                   environmental_factors: Dict[str, float],
                                   genetic_modifiers: Dict[str, float]) -> Tuple[float, float]:
        """
        Update cryptochrome activities with temporal dynamics
        
        Args:
            current_cry1: Current CRY1 activity
            current_cry2: Current CRY2 activity
            time_step: Current time step (hours)
            environmental_factors: Environmental conditions
            genetic_modifiers: Genetic modification factors
            
        Returns:
            Updated (CRY1, CRY2) activities
        """
        # Get previous values for autoregression
        prev_cry1 = self.history['cry1_activity'][-1] if self.history['cry1_activity'] else current_cry1
        prev_cry2 = self.history['cry2_activity'][-1] if self.history['cry2_activity'] else current_cry2
        
        # Autoregressive component
        ar_cry1 = self.feedback_params['cry1_autoregression'] * prev_cry1
        ar_cry2 = self.feedback_params['cry2_autoregression'] * prev_cry2
        
        # Cross-coupling between CRY1 and CRY2
        cross_cry1 = self.feedback_params['cross_coupling'] * prev_cry2
        cross_cry2 = self.feedback_params['cross_coupling'] * prev_cry1
        
        # Environmental adaptation
        env_stress = environmental_factors.get('environmental_stress', 0.0)
        adaptation_factor = self._calculate_adaptation_factor(env_stress)
        
        # Update activities with temporal dynamics
        updated_cry1 = (
            (1 - self.feedback_params['cry1_autoregression'] - self.feedback_params['cross_coupling']) * current_cry1 +
            ar_cry1 - cross_cry1 * adaptation_factor
        )
        
        updated_cry2 = (
            (1 - self.feedback_params['cry2_autoregression'] - self.feedback_params['cross_coupling']) * current_cry2 +
            ar_cry2 - cross_cry2 * adaptation_factor
        )
        
        # Apply genetic modifiers to temporal dynamics
        updated_cry1 *= genetic_modifiers.get('cry1_activity', 1.0)
        updated_cry2 *= genetic_modifiers.get('cry2_activity', 1.0)
        
        # Add process noise
        noise_cry1, noise_cry2 = self._generate_process_noise(time_step)
        updated_cry1 += noise_cry1
        updated_cry2 += noise_cry2
        
        # Ensure bounds
        updated_cry1 = np.clip(updated_cry1, 0, 1)
        updated_cry2 = np.clip(updated_cry2, 0, 1)
        
        # Update history
        self.history['cry1_activity'].append(updated_cry1)
        self.history['cry2_activity'].append(updated_cry2)
        
        return updated_cry1, updated_cry2
    
    def update_circadian_phase(self, 
                              time_step: float,
                              light_input: float,
                              cry1_activity: float,
                              cry2_activity: float,
                              genetic_modifiers: Dict[str, float]) -> Dict[str, float]:
        """
        Update circadian phase using a phase response curve model
        
        Args:
            time_step: Current time (hours)
            light_input: Light input strength (0-1)
            cry1_activity: Current CRY1 activity
            cry2_activity: Current CRY2 activity
            genetic_modifiers: Genetic modification factors
            
        Returns:
            Dictionary with phase information
        """
        # Free-running period with genetic modification
        period = self.circadian_params['free_running_period']
        period += genetic_modifiers.get('cry1_phase_shift', 0.0) * 0.5
        period += genetic_modifiers.get('cry2_phase_shift', 0.0) * 0.5
        
        # Phase advance from free-running
        dt = 1.0  # Assuming 1-hour time steps
        phase_advance = 2 * np.pi * dt / period
        
        # Light-induced phase shift (Phase Response Curve)
        prc_shift = self._calculate_prc_shift(self.current_phase, light_input)
        prc_shift *= self.circadian_params['entrainment_strength']
        prc_shift *= genetic_modifiers.get('cry1_light_sensitivity', 1.0)
        
        # Update phase
        self.current_phase += phase_advance + prc_shift
        self.current_phase = self.current_phase % (2 * np.pi)
        
        # Update amplitude based on cryptochrome coherence
        coherence = np.abs(np.corrcoef([cry1_activity], [cry2_activity])[0,1]) if len([cry1_activity, cry2_activity]) > 1 else 1.0
        target_amplitude = coherence * genetic_modifiers.get('cry1_amplitude', 1.0) * genetic_modifiers.get('cry2_amplitude', 1.0)
        
        # Amplitude recovery dynamics
        amplitude_diff = target_amplitude - self.current_amplitude
        self.current_amplitude += self.circadian_params['amplitude_recovery_rate'] * amplitude_diff
        self.current_amplitude = np.clip(self.current_amplitude, 0.1, 1.5)
        
        # Store in history
        self.history['phase'].append(self.current_phase)
        self.history['amplitude'].append(self.current_amplitude)
        
        return {
            'phase_radians': self.current_phase,
            'phase_hours': self.current_phase * 24 / (2 * np.pi),
            'amplitude': self.current_amplitude,
            'period_hours': period,
            'coherence': coherence
        }
    
    def simulate_sleep_homeostasis(self, 
                                 time_step: float,
                                 sleep_state: float,
                                 cry2_activity: float) -> Dict[str, float]:
        """
        Simulate sleep homeostatic process (Process S)
        
        Args:
            time_step: Current time (hours)
            sleep_state: Sleep state (0=wake, 1=sleep)
            cry2_activity: Current CRY2 activity
            
        Returns:
            Dictionary with sleep homeostasis information
        """
        dt = 1.0  # Time step in hours
        
        if sleep_state < 0.5:  # Awake
            # Sleep debt accumulation (exponential approach to asymptote)
            max_debt = 1.0
            accumulation_rate = 0.1 * (1 + 0.5 * (1 - cry2_activity))  # CRY2 modulates accumulation
            self.sleep_debt += accumulation_rate * (max_debt - self.sleep_debt) * dt
        else:  # Asleep
            # Sleep debt dissipation (exponential decay)
            dissipation_rate = 0.2 * (1 + 0.3 * cry2_activity)  # CRY2 modulates sleep efficiency
            self.sleep_debt *= np.exp(-dissipation_rate * dt)
        
        # Calculate sleep pressure
        sleep_pressure = np.clip(self.sleep_debt, 0, 1)
        
        # Calculate optimal sleep timing based on circadian phase
        circadian_sleep_drive = 0.5 * (1 + np.cos(self.current_phase + np.pi))  # Peak at phase π
        
        return {
            'sleep_debt': self.sleep_debt,
            'sleep_pressure': sleep_pressure,
            'circadian_sleep_drive': circadian_sleep_drive,
            'combined_sleep_drive': 0.6 * sleep_pressure + 0.4 * circadian_sleep_drive
        }
    
    def _calculate_adaptation_factor(self, environmental_stress: float) -> float:
        """Calculate environmental adaptation factor"""
        # Update adaptation state
        target_adaptation = environmental_stress
        adaptation_diff = target_adaptation - self.adaptation_state
        self.adaptation_state += self.feedback_params['adaptation_rate'] * adaptation_diff
        
        # Store in history
        self.history['environmental_stress'].append(environmental_stress)
        
        return 1.0 + self.adaptation_state * 0.5  # Adaptation reduces coupling strength
    
    def _calculate_prc_shift(self, current_phase: float, light_input: float) -> float:
        """
        Calculate phase shift based on Phase Response Curve (PRC)
        
        Args:
            current_phase: Current circadian phase (radians)
            light_input: Light input strength (0-1)
            
        Returns:
            Phase shift in radians
        """
        # Type 1 PRC (phase delays in early night, advances in late night)
        # Peak sensitivity around subjective dawn and dusk
        
        if light_input < 0.1:  # Very dim light
            return 0.0
        
        # PRC shape: negative (delays) in early subjective night, positive (advances) in late night
        prc_amplitude = self.circadian_params['phase_response_curve_amplitude']
        
        # Phase-dependent sensitivity
        if 0 <= current_phase < np.pi:  # Subjective day
            prc_value = 0.1 * np.sin(current_phase)  # Weak response during day
        else:  # Subjective night
            prc_value = -0.5 * np.sin(current_phase - np.pi)  # Strong response at night
        
        # Light intensity dependence (saturating function)
        light_factor = light_input / (light_input + 0.3)
        
        return prc_amplitude * prc_value * light_factor
    
    def _generate_process_noise(self, time_step: float) -> Tuple[float, float]:
        """Generate process noise for cryptochrome activities"""
        # Base Gaussian noise
        noise_cry1 = np.random.normal(0, self.noise_params['process_noise'])
        noise_cry2 = np.random.normal(0, self.noise_params['process_noise'])
        
        # Occasional noise bursts (simulate biological variability)
        if np.random.random() < self.noise_params['burst_probability']:
            burst_magnitude = self.noise_params['burst_magnitude']
            noise_cry1 += np.random.normal(0, burst_magnitude)
            noise_cry2 += np.random.normal(0, burst_magnitude)
        
        return noise_cry1, noise_cry2
    
    def get_temporal_statistics(self) -> Dict[str, float]:
        """Calculate temporal statistics from history"""
        if len(self.history['cry1_activity']) < 10:
            return {}
        
        cry1_array = np.array(self.history['cry1_activity'])
        cry2_array = np.array(self.history['cry2_activity'])
        phase_array = np.array(self.history['phase'])
        
        # Calculate statistics
        stats = {
            'cry1_mean': np.mean(cry1_array),
            'cry1_std': np.std(cry1_array),
            'cry2_mean': np.mean(cry2_array),
            'cry2_std': np.std(cry2_array),
            'cry1_cry2_correlation': np.corrcoef(cry1_array, cry2_array)[0,1],
            'phase_stability': 1.0 / (1.0 + np.std(np.diff(phase_array))),
            'amplitude_mean': np.mean(self.history['amplitude']),
            'rhythm_strength': np.std(cry1_array) + np.std(cry2_array)
        }
        
        return stats
    
    def reset_dynamics(self):
        """Reset temporal dynamics to initial state"""
        for key in self.history:
            self.history[key].clear()
        
        self.current_phase = 0.0
        self.current_amplitude = 1.0
        self.sleep_debt = 0.0
        self.adaptation_state = 0.0
