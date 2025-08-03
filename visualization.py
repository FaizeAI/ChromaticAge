import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import signal
from scipy.fft import fft, fftfreq
import warnings
warnings.filterwarnings('ignore')

class VisualizationUtils:
    """
    Visualization utilities for Chromatic Age digital twin simulation.
    Creates interactive Plotly visualizations for cryptochrome activity,
    environmental factors, physiological signals, and analysis dashboards.
    """
    
    def __init__(self):
        """Initialize visualization utility with color schemes"""
        self.colors = {
            'cry1': '#FF6B6B',      # Red for CRY1
            'cry2': '#4ECDC4',      # Teal for CRY2
            'chromatic_age': '#45B7D1',  # Blue for Chromatic Age
            'light': '#FFD93D',     # Yellow for light
            'temperature': '#FF8C42', # Orange for temperature
            'magnetic': '#6BCF7F',   # Green for magnetic field
            'activity': '#9B59B6',   # Purple for activity
            'hrv': '#E74C3C',       # Red for HRV
            'sleep': '#34495E',     # Dark blue for sleep
            'confidence': '#95A5A6'  # Gray for confidence
        }
        
        self.layout_config = {
            'font': dict(size=12),
            'showlegend': True,
            'hovermode': 'x unified',
            'template': 'plotly_white'
        }
    
    def _get_layout_config(self, **overrides):
        """Get layout config with optional overrides to avoid keyword conflicts"""
        config = self.layout_config.copy()
        config.update(overrides)
        return config
    
    def plot_cryptochrome_activity(self, data: dict) -> go.Figure:
        """
        Plot CRY1 and CRY2 activity over time
        
        Args:
            data: Simulation data dictionary
            
        Returns:
            Plotly figure with cryptochrome activities
        """
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=['Cryptochrome Activities', 'Circadian Phase', 'Amplitude & Coherence'],
            specs=[[{"secondary_y": False}],
                   [{"secondary_y": False}],
                   [{"secondary_y": True}]],
            vertical_spacing=0.1
        )
        
        time_hours = data['time_hours']
        
        # CRY1 and CRY2 activities
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['CRY1_activity'],
                mode='lines',
                name='CRY1 Activity',
                line=dict(color=self.colors['cry1'], width=2),
                hovertemplate='Time: %{x:.1f}h<br>CRY1: %{y:.3f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['CRY2_activity'],
                mode='lines',
                name='CRY2 Activity',
                line=dict(color=self.colors['cry2'], width=2),
                hovertemplate='Time: %{x:.1f}h<br>CRY2: %{y:.3f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Circadian phase
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['circadian_phase_hours'],
                mode='lines',
                name='Circadian Phase',
                line=dict(color='#34495E', width=2),
                hovertemplate='Time: %{x:.1f}h<br>Phase: %{y:.1f}h<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Add phase markers (dawn, noon, dusk, midnight)
        phase_markers = [6, 12, 18, 24]  # Hours
        for phase_h in phase_markers:
            phase_lines = time_hours[np.where(np.abs(data['circadian_phase_hours'] % 24 - phase_h) < 0.5)[0]]
            if len(phase_lines) > 0:
                fig.add_vline(
                    x=phase_lines[0], line_dash="dash", line_color="gray", 
                    opacity=0.5, row=2, col=1
                )
        
        # Amplitude and coherence
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['circadian_amplitude'],
                mode='lines',
                name='Circadian Amplitude',
                line=dict(color='#8E44AD', width=2),
                hovertemplate='Time: %{x:.1f}h<br>Amplitude: %{y:.3f}<extra></extra>'
            ),
            row=3, col=1
        )
        
        # Calculate running correlation for coherence
        window_size = min(24, len(data['CRY1_activity']) // 4)
        coherence = []
        for i in range(len(data['CRY1_activity'])):
            start = max(0, i - window_size // 2)
            end = min(len(data['CRY1_activity']), i + window_size // 2)
            if end - start > 5:
                corr = np.corrcoef(
                    data['CRY1_activity'][start:end],
                    data['CRY2_activity'][start:end]
                )[0, 1]
                coherence.append(abs(corr) if not np.isnan(corr) else 0)
            else:
                coherence.append(0)
        
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=coherence,
                mode='lines',
                name='CRY1-CRY2 Coherence',
                line=dict(color='#E67E22', width=2),
                yaxis='y2',
                hovertemplate='Time: %{x:.1f}h<br>Coherence: %{y:.3f}<extra></extra>'
            ),
            row=3, col=1, secondary_y=True
        )
        
        # Update layout
        fig.update_xaxes(title_text="Time (hours)", row=3, col=1)
        fig.update_yaxes(title_text="Activity Level", row=1, col=1)
        fig.update_yaxes(title_text="Phase (hours)", row=2, col=1)
        fig.update_yaxes(title_text="Amplitude", row=3, col=1)
        fig.update_yaxes(title_text="Coherence", row=3, col=1, secondary_y=True)
        
        fig.update_layout(
            height=800,
            title_text="Cryptochrome Activity Dynamics",
            **self.layout_config
        )
        
        return fig
    
    def plot_circadian_phase(self, data: dict) -> go.Figure:
        """Plot circadian phase as a polar plot"""
        
        fig = go.Figure()
        
        # Convert phase to polar coordinates
        phases_rad = data['circadian_phase_hours'] * 2 * np.pi / 24
        amplitudes = data['circadian_amplitude']
        
        # Create polar scatter plot
        fig.add_trace(go.Scatterpolar(
            r=amplitudes,
            theta=phases_rad * 180 / np.pi,  # Convert to degrees
            mode='markers+lines',
            marker=dict(
                size=6,
                color=data['CRY1_activity'],
                colorscale='Viridis',
                colorbar=dict(title="CRY1 Activity"),
                line=dict(width=1, color='white')
            ),
            line=dict(color='rgba(0,0,0,0.3)', width=1),
            name='Circadian Vector',
            hovertemplate='Phase: %{theta:.1f}°<br>Amplitude: %{r:.3f}<br>CRY1: %{marker.color:.3f}<extra></extra>'
        ))
        
        # Add time markers
        time_labels = ['6AM', '12PM', '6PM', '12AM']
        time_angles = [90, 0, 270, 180]  # Polar angles for 6, 12, 18, 24 hours
        
        fig.update_layout(
            polar=dict(
                angularaxis=dict(
                    tickvals=time_angles,
                    ticktext=time_labels,
                    direction='clockwise',
                    rotation=90
                ),
                radialaxis=dict(
                    title="Amplitude",
                    range=[0, max(amplitudes) * 1.1]
                )
            ),
            title="Circadian Phase Vector Plot",
            **self.layout_config
        )
        
        return fig
    
    def plot_crypto_correlation(self, data: dict) -> go.Figure:
        """Plot CRY1 vs CRY2 correlation scatter"""
        
        # Calculate correlation coefficient
        corr_coef = np.corrcoef(data['CRY1_activity'], data['CRY2_activity'])[0, 1]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=data['CRY1_activity'],
            y=data['CRY2_activity'],
            mode='markers',
            marker=dict(
                size=6,
                color=data['time_hours'] % 24,  # Color by time of day
                colorscale='HSV',
                colorbar=dict(title="Time of Day (h)"),
                opacity=0.7,
                line=dict(width=1, color='white')
            ),
            name='CRY1 vs CRY2',
            hovertemplate='CRY1: %{x:.3f}<br>CRY2: %{y:.3f}<br>Time: %{marker.color:.1f}h<extra></extra>'
        ))
        
        # Add correlation line
        z = np.polyfit(data['CRY1_activity'], data['CRY2_activity'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(data['CRY1_activity']), max(data['CRY1_activity']), 100)
        
        fig.add_trace(go.Scatter(
            x=x_line,
            y=p(x_line),
            mode='lines',
            line=dict(color='red', width=2, dash='dash'),
            name=f'Correlation (r={corr_coef:.3f})',
            hovertemplate='Correlation line<extra></extra>'
        ))
        
        fig.update_layout(
            title=f"CRY1 vs CRY2 Correlation (r = {corr_coef:.3f})",
            xaxis_title="CRY1 Activity",
            yaxis_title="CRY2 Activity",
            **self.layout_config
        )
        
        return fig
    
    def plot_environmental_data(self, data: dict) -> go.Figure:
        """Plot environmental inputs over time"""
        
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=['Light Exposure', 'Magnetic Field', 'Temperature', 'Environmental Stress'],
            vertical_spacing=0.08
        )
        
        time_hours = data['time_hours']
        
        # Light exposure
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['blue_light_lux'],
                mode='lines',
                name='Blue Light (lux)',
                line=dict(color=self.colors['light'], width=2),
                hovertemplate='Time: %{x:.1f}h<br>Blue Light: %{y:.0f} lux<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Magnetic field
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['magnetic_field_ut'],
                mode='lines',
                name='Magnetic Field (μT)',
                line=dict(color=self.colors['magnetic'], width=2),
                hovertemplate='Time: %{x:.1f}h<br>Magnetic Field: %{y:.1f} μT<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Temperature
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['ambient_temperature'],
                mode='lines',
                name='Ambient Temperature (°C)',
                line=dict(color=self.colors['temperature'], width=2),
                hovertemplate='Time: %{x:.1f}h<br>Temperature: %{y:.1f}°C<extra></extra>'
            ),
            row=3, col=1
        )
        
        # Environmental stress
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['environmental_stress'],
                mode='lines',
                name='Environmental Stress',
                line=dict(color='#E74C3C', width=2),
                fill='tonexty',
                fillcolor='rgba(231, 76, 60, 0.2)',
                hovertemplate='Time: %{x:.1f}h<br>Stress: %{y:.3f}<extra></extra>'
            ),
            row=4, col=1
        )
        
        # Add day/night shading
        for row in range(1, 5):
            for day in range(int(max(time_hours) // 24) + 1):
                # Night periods (10 PM to 6 AM)
                night_start = day * 24 + 22
                night_end = (day + 1) * 24 + 6
                
                if night_start < max(time_hours):
                    fig.add_vrect(
                        x0=night_start, x1=min(night_end, max(time_hours)),
                        fillcolor="rgba(0,0,0,0.1)",
                        layer="below", line_width=0,
                        row=row, col=1
                    )
        
        # Update layout
        fig.update_xaxes(title_text="Time (hours)", row=4, col=1)
        fig.update_yaxes(title_text="Blue Light (lux)", row=1, col=1)
        fig.update_yaxes(title_text="Magnetic Field (μT)", row=2, col=1)
        fig.update_yaxes(title_text="Temperature (°C)", row=3, col=1)
        fig.update_yaxes(title_text="Stress Level", row=4, col=1)
        
        fig.update_layout(
            height=800,
            title_text="Environmental Inputs",
            **self._get_layout_config(showlegend=False)
        )
        
        return fig
    
    def plot_light_response(self, data: dict) -> go.Figure:
        """Plot cryptochrome response to light exposure"""
        
        fig = go.Figure()
        
        # Scatter plot of light vs CRY1 activity
        fig.add_trace(go.Scatter(
            x=data['blue_light_normalized'],
            y=data['CRY1_activity'],
            mode='markers',
            marker=dict(
                size=6,
                color=data['time_hours'] % 24,
                colorscale='Plasma',
                colorbar=dict(title="Time of Day (h)"),
                opacity=0.6
            ),
            name='CRY1 vs Light',
            hovertemplate='Light: %{x:.3f}<br>CRY1: %{y:.3f}<br>Time: %{marker.color:.1f}h<extra></extra>'
        ))
        
        # Add trend line
        valid_mask = ~(np.isnan(data['blue_light_normalized']) | np.isnan(data['CRY1_activity']))
        if np.sum(valid_mask) > 10:
            z = np.polyfit(data['blue_light_normalized'][valid_mask], 
                          data['CRY1_activity'][valid_mask], 1)
            p = np.poly1d(z)
            x_trend = np.linspace(min(data['blue_light_normalized']), 
                                 max(data['blue_light_normalized']), 100)
            
            fig.add_trace(go.Scatter(
                x=x_trend,
                y=p(x_trend),
                mode='lines',
                line=dict(color='red', width=3, dash='dash'),
                name='Trend Line',
                hovertemplate='Trend line<extra></extra>'
            ))
        
        fig.update_layout(
            title="CRY1 Response to Blue Light Exposure",
            xaxis_title="Blue Light (normalized)",
            yaxis_title="CRY1 Activity",
            **self.layout_config
        )
        
        return fig
    
    def plot_temperature_response(self, data: dict) -> go.Figure:
        """Plot cryptochrome response to temperature"""
        
        fig = go.Figure()
        
        # Scatter plot of temperature vs CRY activities
        fig.add_trace(go.Scatter(
            x=data['core_temperature'],
            y=data['CRY1_activity'],
            mode='markers',
            marker=dict(
                size=6,
                color=self.colors['cry1'],
                opacity=0.6
            ),
            name='CRY1',
            hovertemplate='Temperature: %{x:.2f}°C<br>CRY1: %{y:.3f}<extra></extra>'
        ))
        
        fig.add_trace(go.Scatter(
            x=data['core_temperature'],
            y=data['CRY2_activity'],
            mode='markers',
            marker=dict(
                size=6,
                color=self.colors['cry2'],
                opacity=0.6
            ),
            name='CRY2',
            hovertemplate='Temperature: %{x:.2f}°C<br>CRY2: %{y:.3f}<extra></extra>'
        ))
        
        fig.update_layout(
            title="Cryptochrome Response to Core Body Temperature",
            xaxis_title="Core Body Temperature (°C)",
            yaxis_title="Cryptochrome Activity",
            **self.layout_config
        )
        
        return fig
    
    def plot_physiological_data(self, data: dict) -> go.Figure:
        """Plot physiological signals over time"""
        
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=['Heart Rate Variability', 'Core Body Temperature', 'Physical Activity', 'Sleep States'],
            vertical_spacing=0.08
        )
        
        time_hours = data['time_hours']
        
        # HRV
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['hrv'],
                mode='lines',
                name='HRV (ms)',
                line=dict(color=self.colors['hrv'], width=2),
                hovertemplate='Time: %{x:.1f}h<br>HRV: %{y:.1f} ms<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Core temperature
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['core_temperature'],
                mode='lines',
                name='Core Temperature (°C)',
                line=dict(color=self.colors['temperature'], width=2),
                hovertemplate='Time: %{x:.1f}h<br>Temperature: %{y:.2f}°C<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Activity
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['activity'],
                mode='lines',
                name='Activity Level',
                line=dict(color=self.colors['activity'], width=2),
                fill='tonexty',
                fillcolor=f'rgba{tuple(list(px.colors.hex_to_rgb(self.colors["activity"])) + [0.3])}',
                hovertemplate='Time: %{x:.1f}h<br>Activity: %{y:.3f}<extra></extra>'
            ),
            row=3, col=1
        )
        
        # Sleep states
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['sleep_state'],
                mode='lines',
                name='Sleep State',
                line=dict(color=self.colors['sleep'], width=2),
                fill='tonexty',
                fillcolor=f'rgba{tuple(list(px.colors.hex_to_rgb(self.colors["sleep"])) + [0.3])}',
                hovertemplate='Time: %{x:.1f}h<br>Sleep: %{y:.1f}<extra></extra>'
            ),
            row=4, col=1
        )
        
        # Add sleep pressure as secondary trace
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['sleep_pressure'],
                mode='lines',
                name='Sleep Pressure',
                line=dict(color='orange', width=2, dash='dash'),
                hovertemplate='Time: %{x:.1f}h<br>Sleep Pressure: %{y:.3f}<extra></extra>'
            ),
            row=4, col=1
        )
        
        # Update layout
        fig.update_xaxes(title_text="Time (hours)", row=4, col=1)
        fig.update_yaxes(title_text="HRV (ms)", row=1, col=1)
        fig.update_yaxes(title_text="Temperature (°C)", row=2, col=1)
        fig.update_yaxes(title_text="Activity Level", row=3, col=1)
        fig.update_yaxes(title_text="Sleep State", row=4, col=1)
        
        fig.update_layout(
            height=800,
            title_text="Physiological Signals",
            **self._get_layout_config(showlegend=False)
        )
        
        return fig
    
    def plot_hrv_analysis(self, data: dict) -> go.Figure:
        """Plot HRV analysis and correlation with cryptochrome"""
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=['HRV Time Series', 'HRV vs CRY1 Correlation'],
            vertical_spacing=0.15
        )
        
        time_hours = data['time_hours']
        
        # HRV time series with moving average
        window_size = min(12, len(data['hrv']) // 4)
        if window_size > 1:
            hrv_smooth = pd.Series(data['hrv']).rolling(window=window_size, center=True).mean()
        else:
            hrv_smooth = data['hrv']
        
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['hrv'],
                mode='lines',
                name='HRV Raw',
                line=dict(color='lightblue', width=1),
                opacity=0.5,
                hovertemplate='Time: %{x:.1f}h<br>HRV: %{y:.1f} ms<extra></extra>'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=hrv_smooth,
                mode='lines',
                name='HRV Smoothed',
                line=dict(color=self.colors['hrv'], width=3),
                hovertemplate='Time: %{x:.1f}h<br>HRV (smooth): %{y:.1f} ms<extra></extra>'
            ),
            row=1, col=1
        )
        
        # HRV vs CRY1 scatter
        fig.add_trace(
            go.Scatter(
                x=data['hrv'],
                y=data['CRY1_activity'],
                mode='markers',
                marker=dict(
                    size=5,
                    color=data['time_hours'] % 24,
                    colorscale='Viridis',
                    opacity=0.7
                ),
                name='HRV vs CRY1',
                hovertemplate='HRV: %{x:.1f} ms<br>CRY1: %{y:.3f}<extra></extra>',
                showlegend=False
            ),
            row=2, col=1
        )
        
        # Update layout
        fig.update_xaxes(title_text="Time (hours)", row=1, col=1)
        fig.update_xaxes(title_text="HRV (ms)", row=2, col=1)
        fig.update_yaxes(title_text="HRV (ms)", row=1, col=1)
        fig.update_yaxes(title_text="CRY1 Activity", row=2, col=1)
        
        fig.update_layout(
            height=600,
            title_text="Heart Rate Variability Analysis",
            **self.layout_config
        )
        
        return fig
    
    def plot_activity_patterns(self, data: dict) -> go.Figure:
        """Plot activity patterns and circadian alignment"""
        
        fig = go.Figure()
        
        # Create 24-hour bins for activity averaging
        hours_of_day = data['time_hours'] % 24
        unique_hours = np.arange(0, 24, 0.5)  # 30-minute bins
        avg_activity = []
        avg_cry1 = []
        avg_cry2 = []
        
        for hour in unique_hours:
            mask = (hours_of_day >= hour) & (hours_of_day < hour + 0.5)
            if np.sum(mask) > 0:
                avg_activity.append(np.mean(data['activity'][mask]))
                avg_cry1.append(np.mean(data['CRY1_activity'][mask]))
                avg_cry2.append(np.mean(data['CRY2_activity'][mask]))
            else:
                avg_activity.append(0)
                avg_cry1.append(0)
                avg_cry2.append(0)
        
        # Activity pattern
        fig.add_trace(go.Scatter(
            x=unique_hours,
            y=avg_activity,
            mode='lines+markers',
            name='Average Activity',
            line=dict(color=self.colors['activity'], width=3),
            marker=dict(size=6),
            hovertemplate='Hour: %{x:.1f}<br>Activity: %{y:.3f}<extra></extra>'
        ))
        
        # CRY1 pattern
        fig.add_trace(go.Scatter(
            x=unique_hours,
            y=avg_cry1,
            mode='lines',
            name='Average CRY1',
            line=dict(color=self.colors['cry1'], width=2, dash='dash'),
            hovertemplate='Hour: %{x:.1f}<br>CRY1: %{y:.3f}<extra></extra>'
        ))
        
        # CRY2 pattern
        fig.add_trace(go.Scatter(
            x=unique_hours,
            y=avg_cry2,
            mode='lines',
            name='Average CRY2',
            line=dict(color=self.colors['cry2'], width=2, dash='dot'),
            hovertemplate='Hour: %{x:.1f}<br>CRY2: %{y:.3f}<extra></extra>'
        ))
        
        # Add time of day markers
        fig.add_vline(x=6, line_dash="solid", line_color="orange", opacity=0.5, annotation_text="Dawn")
        fig.add_vline(x=12, line_dash="solid", line_color="yellow", opacity=0.5, annotation_text="Noon")
        fig.add_vline(x=18, line_dash="solid", line_color="orange", opacity=0.5, annotation_text="Dusk")
        fig.add_vline(x=0, line_dash="solid", line_color="darkblue", opacity=0.5, annotation_text="Midnight")
        
        fig.update_layout(
            title="24-Hour Activity and Cryptochrome Patterns",
            xaxis_title="Hour of Day",
            yaxis_title="Normalized Activity/CRY Level",
            xaxis=dict(range=[0, 24], dtick=3),
            **self.layout_config
        )
        
        return fig
    
    def plot_chromatic_age(self, data: dict) -> go.Figure:
        """Plot Chromatic Age trajectory over time"""
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=['Chromatic Age Over Time', 'Confidence Intervals'],
            vertical_spacing=0.15
        )
        
        time_hours = data['time_hours']
        
        # Chromatic Age with confidence bands
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=data['chromatic_age'],
                mode='lines',
                name='Chromatic Age',
                line=dict(color=self.colors['chromatic_age'], width=3),
                hovertemplate='Time: %{x:.1f}h<br>Chromatic Age: %{y:.3f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Add confidence bands
        confidence = data['confidence']
        age_upper = data['chromatic_age'] + (1 - confidence) * 0.1
        age_lower = data['chromatic_age'] - (1 - confidence) * 0.1
        
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=age_upper,
                mode='lines',
                line=dict(color='rgba(0,0,0,0)'),
                showlegend=False,
                hoverinfo='skip'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=age_lower,
                mode='lines',
                line=dict(color='rgba(0,0,0,0)'),
                fill='tonexty',
                fillcolor='rgba(69, 183, 209, 0.2)',
                name='Confidence Band',
                hovertemplate='Time: %{x:.1f}h<br>Confidence Range<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Confidence over time
        fig.add_trace(
            go.Scatter(
                x=time_hours,
                y=confidence,
                mode='lines',
                name='Confidence',
                line=dict(color=self.colors['confidence'], width=2),
                hovertemplate='Time: %{x:.1f}h<br>Confidence: %{y:.3f}<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Add trend line for Chromatic Age
        if len(data['chromatic_age']) > 10:
            z = np.polyfit(time_hours, data['chromatic_age'], 1)
            p = np.poly1d(z)
            
            fig.add_trace(
                go.Scatter(
                    x=time_hours,
                    y=p(time_hours),
                    mode='lines',
                    line=dict(color='red', width=2, dash='dash'),
                    name=f'Trend (slope: {z[0]:.4f})',
                    hovertemplate='Trend line<extra></extra>'
                ),
                row=1, col=1
            )
        
        # Update layout
        fig.update_xaxes(title_text="Time (hours)", row=2, col=1)
        fig.update_yaxes(title_text="Chromatic Age", row=1, col=1)
        fig.update_yaxes(title_text="Confidence", row=2, col=1)
        
        fig.update_layout(
            height=600,
            title_text="Chromatic Age Trajectory",
            **self.layout_config
        )
        
        return fig
    
    def plot_correlation_matrix(self, data: dict) -> go.Figure:
        """Plot correlation matrix of all variables"""
        
        # Select numeric variables for correlation
        variables = [
            'CRY1_activity', 'CRY2_activity', 'chromatic_age',
            'blue_light_normalized', 'magnetic_field_normalized',
            'hrv', 'core_temperature', 'activity', 'sleep_pressure',
            'environmental_stress', 'circadian_amplitude'
        ]
        
        # Create correlation matrix
        corr_data = {}
        for var in variables:
            if var in data:
                corr_data[var] = data[var]
        
        df = pd.DataFrame(corr_data)
        corr_matrix = df.corr()
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            zmin=-1,
            zmax=1,
            colorbar=dict(title="Correlation"),
            hovertemplate='%{x} vs %{y}<br>Correlation: %{z:.3f}<extra></extra>'
        ))
        
        # Add correlation values as text
        for i in range(len(corr_matrix.columns)):
            for j in range(len(corr_matrix.columns)):
                fig.add_annotation(
                    x=j,
                    y=i,
                    text=f"{corr_matrix.iloc[i, j]:.2f}",
                    showarrow=False,
                    font=dict(color="black" if abs(corr_matrix.iloc[i, j]) < 0.5 else "white")
                )
        
        fig.update_layout(
            title="Variable Correlation Matrix",
            xaxis_title="Variables",
            yaxis_title="Variables",
            **self.layout_config
        )
        
        return fig
    
    def plot_spectral_analysis(self, data: dict) -> go.Figure:
        """Plot spectral analysis of circadian rhythms"""
        
        # Perform FFT on CRY1 and CRY2 activities
        dt = data['time_hours'][1] - data['time_hours'][0] if len(data['time_hours']) > 1 else 1.0
        
        cry1_fft = fft(data['CRY1_activity'])
        cry2_fft = fft(data['CRY2_activity'])
        freqs = fftfreq(len(data['CRY1_activity']), dt)
        
        # Convert to periods (hours)
        positive_freqs = freqs[freqs > 0]
        periods = 1.0 / positive_freqs
        
        cry1_power = np.abs(cry1_fft[freqs > 0])**2
        cry2_power = np.abs(cry2_fft[freqs > 0])**2
        
        fig = go.Figure()
        
        # CRY1 power spectrum
        fig.add_trace(go.Scatter(
            x=periods,
            y=cry1_power,
            mode='lines',
            name='CRY1 Power',
            line=dict(color=self.colors['cry1'], width=2),
            hovertemplate='Period: %{x:.1f}h<br>Power: %{y:.2e}<extra></extra>'
        ))
        
        # CRY2 power spectrum
        fig.add_trace(go.Scatter(
            x=periods,
            y=cry2_power,
            mode='lines',
            name='CRY2 Power',
            line=dict(color=self.colors['cry2'], width=2),
            hovertemplate='Period: %{x:.1f}h<br>Power: %{y:.2e}<extra></extra>'
        ))
        
        # Mark 24-hour period
        fig.add_vline(
            x=24, line_dash="dash", line_color="red", 
            annotation_text="24h Circadian"
        )
        
        # Mark 12-hour period (ultradian)
        fig.add_vline(
            x=12, line_dash="dash", line_color="orange", 
            annotation_text="12h Ultradian"
        )
        
        fig.update_layout(
            title="Circadian Rhythm Spectral Analysis",
            xaxis_title="Period (hours)",
            yaxis_title="Power",
            xaxis=dict(type="log", range=[np.log10(2), np.log10(72)]),  # 2h to 72h
            yaxis=dict(type="log"),
            **self.layout_config
        )
        
        return fig
    
    def plot_genetic_effects(self, data: dict, genetic_profile: dict) -> go.Figure:
        """Plot genetic effects on cryptochrome function"""
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Genetic Profile', 'CRY Activity by Genotype',
                'Chronotype Prediction', 'Genetic Risk Score'
            ],
            specs=[[{"type": "table"}, {"type": "bar"}],
                   [{"type": "indicator"}, {"type": "indicator"}]]
        )
        
        # Genetic profile table
        genotype_data = []
        for gene, genotype in genetic_profile.items():
            genotype_data.append([gene, genotype])
        
        fig.add_trace(
            go.Table(
                header=dict(values=['Gene', 'Genotype']),
                cells=dict(values=list(zip(*genotype_data)))
            ),
            row=1, col=1
        )
        
        # CRY activity comparison (simulated population data)
        # This would ideally come from the genetic model
        genotype_effects = {
            'CRY1 (WT)': np.mean(data['CRY1_activity']),
            'CRY1 (Variant)': np.mean(data['CRY1_activity']) * 0.95,
            'CRY2 (WT)': np.mean(data['CRY2_activity']),
            'CRY2 (Variant)': np.mean(data['CRY2_activity']) * 1.05
        }
        
        fig.add_trace(
            go.Bar(
                x=list(genotype_effects.keys()),
                y=list(genotype_effects.values()),
                marker_color=[self.colors['cry1'], self.colors['cry1'], 
                             self.colors['cry2'], self.colors['cry2']],
                name='CRY Activity'
            ),
            row=1, col=2
        )
        
        # Chronotype indicator
        chronotype_score = data['genetic_modifiers'].get('cry1_phase_shift', 0) + \
                          data['genetic_modifiers'].get('cry2_phase_shift', 0)
        
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=chronotype_score,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Chronotype Score"},
                gauge={
                    'axis': {'range': [-0.5, 0.5]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [-0.5, -0.1], 'color': "lightgray"},
                        {'range': [-0.1, 0.1], 'color': "gray"},
                        {'range': [0.1, 0.5], 'color': "lightgray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 0
                    }
                }
            ),
            row=2, col=1
        )
        
        # Genetic risk score
        risk_score = data['genetic_modifiers'].get('genetic_risk_score', 0)
        
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=risk_score,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Genetic Risk Score"},
                gauge={
                    'axis': {'range': [-0.2, 0.2]},
                    'bar': {'color': "red"},
                    'steps': [
                        {'range': [-0.2, -0.05], 'color': "lightgreen"},
                        {'range': [-0.05, 0.05], 'color': "yellow"},
                        {'range': [0.05, 0.2], 'color': "lightcoral"}
                    ]
                }
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=600,
            title_text="Genetic Effects Analysis",
            **self._get_layout_config(showlegend=False)
        )
        
        return fig
