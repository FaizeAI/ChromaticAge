import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

class GeneticModel:
    """
    Genetic variant model for cryptochrome function modulation.
    Implements the effects of CRY1/CRY2 polymorphisms and other circadian
    clock gene variants on cryptochrome activity and light sensitivity.
    """
    
    def __init__(self):
        """Initialize genetic model with known polymorphism effects"""
        
        # CRY1 rs2287161 polymorphism effects
        self.cry1_rs2287161_effects = {
            'AA': {  # Wild type
                'activity_modifier': 1.0,
                'light_sensitivity': 1.0,
                'phase_shift': 0.0,
                'amplitude_modifier': 1.0
            },
            'AG': {  # Heterozygous
                'activity_modifier': 0.95,
                'light_sensitivity': 1.1,
                'phase_shift': 0.1,  # Slight phase advance
                'amplitude_modifier': 1.05
            },
            'GG': {  # Homozygous variant
                'activity_modifier': 0.85,
                'light_sensitivity': 1.2,
                'phase_shift': 0.2,  # Phase advance
                'amplitude_modifier': 1.1
            }
        }
        
        # CRY2 rs7123390 polymorphism effects
        self.cry2_rs7123390_effects = {
            'TT': {  # Wild type
                'activity_modifier': 1.0,
                'sleep_sensitivity': 1.0,
                'metabolic_coupling': 1.0,
                'phase_shift': 0.0
            },
            'TC': {  # Heterozygous
                'activity_modifier': 1.05,
                'sleep_sensitivity': 0.95,
                'metabolic_coupling': 1.1,
                'phase_shift': -0.05  # Slight phase delay
            },
            'CC': {  # Homozygous variant
                'activity_modifier': 1.15,
                'sleep_sensitivity': 0.9,
                'metabolic_coupling': 1.2,
                'phase_shift': -0.1  # Phase delay
            }
        }
        
        # CRY2 rs10838524 polymorphism effects
        self.cry2_rs10838524_effects = {
            'GG': {  # Wild type
                'activity_modifier': 1.0,
                'cortisol_sensitivity': 1.0,
                'stress_resilience': 1.0,
                'amplitude_modifier': 1.0
            },
            'GA': {  # Heterozygous
                'activity_modifier': 0.98,
                'cortisol_sensitivity': 1.05,
                'stress_resilience': 0.95,
                'amplitude_modifier': 0.98
            },
            'AA': {  # Homozygous variant
                'activity_modifier': 0.9,
                'cortisol_sensitivity': 1.15,
                'stress_resilience': 0.85,
                'amplitude_modifier': 0.92
            }
        }
        
        # Additional clock gene variants (simplified)
        self.clock_gene_effects = {
            'CLOCK_3111': {
                'T/T': {'period_modifier': 1.0, 'amplitude_modifier': 1.0},
                'T/C': {'period_modifier': 1.02, 'amplitude_modifier': 0.98},
                'C/C': {'period_modifier': 1.05, 'amplitude_modifier': 0.95}
            },
            'PER2_10870': {
                'G/G': {'phase_modifier': 0.0, 'amplitude_modifier': 1.0},
                'G/C': {'phase_modifier': 0.1, 'amplitude_modifier': 1.05},
                'C/C': {'phase_modifier': 0.2, 'amplitude_modifier': 1.1}
            }
        }
        
    def get_genetic_modifiers(self, genetic_profile: Dict[str, str]) -> Dict[str, float]:
        """
        Calculate genetic modification factors for cryptochrome activity
        
        Args:
            genetic_profile: Dictionary with genotype information
                           e.g., {'CRY1_rs2287161': 'AG', 'CRY2_rs7123390': 'TC', ...}
                           
        Returns:
            Dictionary with genetic modifier values
        """
        modifiers = {
            'cry1_activity': 1.0,
            'cry2_activity': 1.0,
            'cry1_light_sensitivity': 1.0,
            'cry1_phase_shift': 0.0,
            'cry1_amplitude': 1.0,
            'cry2_sleep_sensitivity': 1.0,
            'cry2_metabolic_coupling': 1.0,
            'cry2_cortisol_sensitivity': 1.0,
            'cry2_phase_shift': 0.0,
            'cry2_amplitude': 1.0,
            'stress_resilience': 1.0,
            'circadian_period': 24.0,
            'genetic_risk_score': 0.0
        }
        
        # CRY1 rs2287161 effects
        cry1_genotype = genetic_profile.get('CRY1_rs2287161', 'AA')
        if cry1_genotype in self.cry1_rs2287161_effects:
            effects = self.cry1_rs2287161_effects[cry1_genotype]
            modifiers['cry1_activity'] *= effects['activity_modifier']
            modifiers['cry1_light_sensitivity'] *= effects['light_sensitivity']
            modifiers['cry1_phase_shift'] += effects['phase_shift']
            modifiers['cry1_amplitude'] *= effects['amplitude_modifier']
        
        # CRY2 rs7123390 effects
        cry2_genotype_1 = genetic_profile.get('CRY2_rs7123390', 'TT')
        if cry2_genotype_1 in self.cry2_rs7123390_effects:
            effects = self.cry2_rs7123390_effects[cry2_genotype_1]
            modifiers['cry2_activity'] *= effects['activity_modifier']
            modifiers['cry2_sleep_sensitivity'] *= effects['sleep_sensitivity']
            modifiers['cry2_metabolic_coupling'] *= effects['metabolic_coupling']
            modifiers['cry2_phase_shift'] += effects['phase_shift']
        
        # CRY2 rs10838524 effects
        cry2_genotype_2 = genetic_profile.get('CRY2_rs10838524', 'GG')
        if cry2_genotype_2 in self.cry2_rs10838524_effects:
            effects = self.cry2_rs10838524_effects[cry2_genotype_2]
            modifiers['cry2_activity'] *= effects['activity_modifier']
            modifiers['cry2_cortisol_sensitivity'] *= effects['cortisol_sensitivity']
            modifiers['stress_resilience'] *= effects['stress_resilience']
            modifiers['cry2_amplitude'] *= effects['amplitude_modifier']
        
        # Calculate genetic risk score for Chromatic Age
        risk_factors = []
        
        # CRY1 risk (higher with variant alleles)
        if cry1_genotype == 'AG':
            risk_factors.append(0.05)
        elif cry1_genotype == 'GG':
            risk_factors.append(0.1)
        
        # CRY2 risk (complex - some variants protective, others risk)
        if cry2_genotype_1 == 'CC':
            risk_factors.append(-0.05)  # Protective for some aspects
        if cry2_genotype_2 == 'AA':
            risk_factors.append(0.08)   # Risk for stress sensitivity
        
        modifiers['genetic_risk_score'] = np.sum(risk_factors)
        
        return modifiers
    
    def calculate_chronotype_tendency(self, genetic_profile: Dict[str, str]) -> Dict[str, float]:
        """
        Calculate genetic tendency towards chronotype (morningness/eveningness)
        
        Args:
            genetic_profile: Dictionary with genotype information
            
        Returns:
            Dictionary with chronotype parameters
        """
        chronotype_score = 0.0  # Neutral = 0, Morning = +, Evening = -
        
        # CRY1 effects on chronotype
        cry1_genotype = genetic_profile.get('CRY1_rs2287161', 'AA')
        if cry1_genotype == 'AG':
            chronotype_score += 0.1  # Slight morning tendency
        elif cry1_genotype == 'GG':
            chronotype_score += 0.2  # Morning tendency
        
        # CRY2 effects on chronotype
        cry2_genotype_1 = genetic_profile.get('CRY2_rs7123390', 'TT')
        if cry2_genotype_1 == 'TC':
            chronotype_score -= 0.05  # Slight evening tendency
        elif cry2_genotype_1 == 'CC':
            chronotype_score -= 0.1   # Evening tendency
        
        # Convert to interpretable values
        if chronotype_score > 0.15:
            chronotype = "Strong Morning"
        elif chronotype_score > 0.05:
            chronotype = "Moderate Morning"
        elif chronotype_score < -0.15:
            chronotype = "Strong Evening"
        elif chronotype_score < -0.05:
            chronotype = "Moderate Evening"
        else:
            chronotype = "Neutral"
        
        return {
            'chronotype_score': chronotype_score,
            'chronotype_category': chronotype,
            'optimal_bedtime': 22.0 - chronotype_score * 2,  # Hours
            'optimal_wake_time': 7.0 - chronotype_score * 2   # Hours
        }
    
    def simulate_genetic_epistasis(self, genetic_profile: Dict[str, str]) -> Dict[str, float]:
        """
        Simulate gene-gene interactions (epistasis) between circadian clock genes
        
        Args:
            genetic_profile: Dictionary with genotype information
            
        Returns:
            Dictionary with epistatic interaction effects
        """
        epistasis_effects = {
            'cry1_cry2_interaction': 0.0,
            'amplitude_enhancement': 1.0,
            'phase_coherence': 1.0,
            'environmental_sensitivity': 1.0
        }
        
        cry1_genotype = genetic_profile.get('CRY1_rs2287161', 'AA')
        cry2_genotype_1 = genetic_profile.get('CRY2_rs7123390', 'TT')
        cry2_genotype_2 = genetic_profile.get('CRY2_rs10838524', 'GG')
        
        # CRY1-CRY2 interaction effects
        if cry1_genotype in ['AG', 'GG'] and cry2_genotype_1 in ['TC', 'CC']:
            # Both CRY genes have variants - potential for enhanced or disrupted function
            if cry1_genotype == 'GG' and cry2_genotype_1 == 'CC':
                # Strong variant combination - enhanced light sensitivity but potential instability
                epistasis_effects['cry1_cry2_interaction'] = 0.15
                epistasis_effects['amplitude_enhancement'] = 1.2
                epistasis_effects['environmental_sensitivity'] = 1.3
                epistasis_effects['phase_coherence'] = 0.9
            else:
                # Moderate variant combination
                epistasis_effects['cry1_cry2_interaction'] = 0.08
                epistasis_effects['amplitude_enhancement'] = 1.1
                epistasis_effects['environmental_sensitivity'] = 1.15
                epistasis_effects['phase_coherence'] = 0.95
        
        # Stress sensitivity interactions
        if cry2_genotype_2 == 'AA':  # High cortisol sensitivity
            epistasis_effects['environmental_sensitivity'] *= 1.2
            if cry2_genotype_1 == 'CC':  # Combined with enhanced activity
                epistasis_effects['phase_coherence'] *= 0.9  # Potential instability under stress
        
        return epistasis_effects
    
    def get_pharmacogenetic_profile(self, genetic_profile: Dict[str, str]) -> Dict[str, str]:
        """
        Generate pharmacogenetic profile for chronotherapy response
        
        Args:
            genetic_profile: Dictionary with genotype information
            
        Returns:
            Dictionary with pharmacogenetic predictions
        """
        profile = {
            'light_therapy_response': 'Normal',
            'melatonin_sensitivity': 'Normal',
            'stimulant_sensitivity': 'Normal',
            'shift_work_tolerance': 'Normal'
        }
        
        cry1_genotype = genetic_profile.get('CRY1_rs2287161', 'AA')
        cry2_genotype_1 = genetic_profile.get('CRY2_rs7123390', 'TT')
        cry2_genotype_2 = genetic_profile.get('CRY2_rs10838524', 'GG')
        
        # Light therapy response prediction
        if cry1_genotype in ['AG', 'GG']:
            profile['light_therapy_response'] = 'Enhanced'
        
        # Melatonin sensitivity
        if cry2_genotype_1 == 'CC':
            profile['melatonin_sensitivity'] = 'Reduced'
        elif cry2_genotype_2 == 'AA':
            profile['melatonin_sensitivity'] = 'Enhanced'
        
        # Shift work tolerance
        modifiers = self.get_genetic_modifiers(genetic_profile)
        if modifiers['stress_resilience'] < 0.9:
            profile['shift_work_tolerance'] = 'Poor'
        elif modifiers['stress_resilience'] > 1.1:
            profile['shift_work_tolerance'] = 'Good'
        
        return profile
