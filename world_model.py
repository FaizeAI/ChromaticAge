import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class WorldModel:
    """
    World Model Inference Layer - Simplified transformer/RNN architecture
    that infers cryptochrome activity from multimodal sensor data streams.
    
    This implements the computational inference framework from the 
    Chromatic Age paper for estimating CRY1/CRY2 function.
    """
    
    def __init__(self, 
                 input_dim: int = 12,
                 hidden_dim: int = 64,
                 num_layers: int = 2,
                 sequence_length: int = 24):
        """
        Initialize World Model architecture
        
        Args:
            input_dim: Number of input features
            hidden_dim: Hidden layer dimension
            num_layers: Number of recurrent layers
            sequence_length: Length of input sequences (hours)
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.sequence_length = sequence_length
        
        # Feature scalers
        self.input_scaler = StandardScaler()
        self.output_scaler = StandardScaler()
        
        # Model components
        self.rnn_model = None
        self.transformer_model = None
        self.ensemble_weights = None
        
        # Training history
        self.training_history = {'loss': [], 'val_loss': [], 'r2_score': []}
        
        # Model parameters
        self.model_config = {
            'dropout_rate': 0.2,
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 100,
            'early_stopping_patience': 10,
            'use_attention': True,
            'use_ensemble': True
        }
        
    def build_rnn_model(self) -> keras.Model:
        """Build RNN-based model for cryptochrome inference"""
        
        # Input layer
        inputs = keras.layers.Input(shape=(self.sequence_length, self.input_dim))
        
        # RNN layers
        x = inputs
        for i in range(self.num_layers):
            return_sequences = i < self.num_layers - 1
            x = keras.layers.LSTM(
                self.hidden_dim,
                return_sequences=return_sequences,
                dropout=self.model_config['dropout_rate'],
                recurrent_dropout=self.model_config['dropout_rate'],
                name=f'lstm_{i}'
            )(x)
        
        # Dense layers for cryptochrome prediction
        x = keras.layers.Dense(self.hidden_dim // 2, activation='relu', name='dense_1')(x)
        x = keras.layers.Dropout(self.model_config['dropout_rate'])(x)
        x = keras.layers.Dense(self.hidden_dim // 4, activation='relu', name='dense_2')(x)
        
        # Output layers (CRY1, CRY2, confidence)
        cry1_output = keras.layers.Dense(1, activation='sigmoid', name='cry1_output')(x)
        cry2_output = keras.layers.Dense(1, activation='sigmoid', name='cry2_output')(x)
        confidence_output = keras.layers.Dense(1, activation='sigmoid', name='confidence_output')(x)
        
        # Combine outputs
        outputs = keras.layers.Concatenate(name='combined_output')([cry1_output, cry2_output, confidence_output])
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='CryptochromeRNN')
        
        return model
    
    def build_transformer_model(self) -> keras.Model:
        """Build Transformer-based model for cryptochrome inference"""
        
        # Input layer
        inputs = keras.layers.Input(shape=(self.sequence_length, self.input_dim))
        
        # Positional encoding
        positions = tf.range(start=0, limit=self.sequence_length, delta=1)
        positions = tf.cast(positions, tf.float32)
        
        position_embedding = keras.layers.Embedding(
            input_dim=self.sequence_length, 
            output_dim=self.input_dim
        )(positions)
        
        x = inputs + position_embedding
        
        # Multi-head attention layers
        for i in range(self.num_layers):
            # Multi-head attention
            attention_output = keras.layers.MultiHeadAttention(
                num_heads=4,
                key_dim=self.hidden_dim // 4,
                dropout=self.model_config['dropout_rate'],
                name=f'attention_{i}'
            )(x, x)
            
            # Add & Norm
            x = keras.layers.Add()([x, attention_output])
            x = keras.layers.LayerNormalization()(x)
            
            # Feed Forward Network
            ffn_output = keras.layers.Dense(self.hidden_dim, activation='relu')(x)
            ffn_output = keras.layers.Dropout(self.model_config['dropout_rate'])(ffn_output)
            ffn_output = keras.layers.Dense(self.input_dim)(ffn_output)
            
            # Add & Norm
            x = keras.layers.Add()([x, ffn_output])
            x = keras.layers.LayerNormalization()(x)
        
        # Global average pooling
        x = keras.layers.GlobalAveragePooling1D()(x)
        
        # Dense layers
        x = keras.layers.Dense(self.hidden_dim, activation='relu')(x)
        x = keras.layers.Dropout(self.model_config['dropout_rate'])(x)
        x = keras.layers.Dense(self.hidden_dim // 2, activation='relu')(x)
        
        # Output layers
        cry1_output = keras.layers.Dense(1, activation='sigmoid', name='cry1_output')(x)
        cry2_output = keras.layers.Dense(1, activation='sigmoid', name='cry2_output')(x)
        confidence_output = keras.layers.Dense(1, activation='sigmoid', name='confidence_output')(x)
        
        outputs = keras.layers.Concatenate(name='combined_output')([cry1_output, cry2_output, confidence_output])
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='CryptochromeTransformer')
        
        return model
    
    def prepare_training_data(self, 
                            sensor_data: Dict[str, np.ndarray],
                            target_data: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare training data from sensor inputs and target cryptochrome activities
        
        Args:
            sensor_data: Dictionary with sensor time series
            target_data: Dictionary with target CRY1/CRY2 activities
            
        Returns:
            Tuple of (X_sequences, y_targets)
        """
        # Feature names expected by the model
        feature_names = [
            'blue_light', 'hrv', 'temperature', 'activity', 'sleep_pressure',
            'cortisol_proxy', 'metabolic_state', 'magnetic_field', 
            'environmental_stress', 'time_of_day_sin', 'time_of_day_cos', 'day_of_year'
        ]
        
        # Combine sensor data into feature matrix
        n_samples = len(list(sensor_data.values())[0])
        X = np.zeros((n_samples, len(feature_names)))
        
        for i, feature in enumerate(feature_names):
            if feature in sensor_data:
                X[:, i] = sensor_data[feature]
            elif feature == 'time_of_day_sin':
                hours = np.arange(n_samples) % 24
                X[:, i] = np.sin(2 * np.pi * hours / 24)
            elif feature == 'time_of_day_cos':
                hours = np.arange(n_samples) % 24
                X[:, i] = np.cos(2 * np.pi * hours / 24)
            elif feature == 'day_of_year':
                X[:, i] = np.sin(2 * np.pi * np.arange(n_samples) / (24 * 365))
        
        # Create sequences
        X_sequences = []
        y_targets = []
        
        for i in range(self.sequence_length, n_samples):
            # Input sequence
            seq = X[i-self.sequence_length:i, :]
            X_sequences.append(seq)
            
            # Target (CRY1, CRY2, confidence)
            target = [
                target_data['cry1_activity'][i],
                target_data['cry2_activity'][i],
                target_data.get('confidence', np.ones(n_samples))[i]
            ]
            y_targets.append(target)
        
        X_sequences = np.array(X_sequences)
        y_targets = np.array(y_targets)
        
        # Scale features
        X_sequences_scaled = np.zeros_like(X_sequences)
        for i in range(X_sequences.shape[0]):
            X_sequences_scaled[i] = self.input_scaler.fit_transform(X_sequences[i])
        
        # Scale targets
        y_targets_scaled = self.output_scaler.fit_transform(y_targets)
        
        return X_sequences_scaled, y_targets_scaled
    
    def train_models(self, 
                    X_train: np.ndarray, 
                    y_train: np.ndarray,
                    X_val: Optional[np.ndarray] = None,
                    y_val: Optional[np.ndarray] = None) -> Dict[str, any]:
        """
        Train both RNN and Transformer models
        
        Args:
            X_train: Training sequences
            y_train: Training targets
            X_val: Validation sequences
            y_val: Validation targets
            
        Returns:
            Training results dictionary
        """
        # Build models
        self.rnn_model = self.build_rnn_model()
        self.transformer_model = self.build_transformer_model()
        
        # Compile models
        optimizer = keras.optimizers.Adam(learning_rate=self.model_config['learning_rate'])
        loss = 'mse'
        metrics = ['mae']
        
        self.rnn_model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        self.transformer_model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                patience=self.model_config['early_stopping_patience'],
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        # Training data
        validation_data = (X_val, y_val) if X_val is not None else None
        
        # Train RNN model
        rnn_history = self.rnn_model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=self.model_config['epochs'],
            batch_size=self.model_config['batch_size'],
            callbacks=callbacks,
            verbose=0
        )
        
        # Train Transformer model
        transformer_history = self.transformer_model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=self.model_config['epochs'],
            batch_size=self.model_config['batch_size'],
            callbacks=callbacks,
            verbose=0
        )
        
        # Calculate ensemble weights based on validation performance
        if X_val is not None:
            rnn_pred = self.rnn_model.predict(X_val, verbose=0)
            transformer_pred = self.transformer_model.predict(X_val, verbose=0)
            
            rnn_r2 = r2_score(y_val, rnn_pred)
            transformer_r2 = r2_score(y_val, transformer_pred)
            
            # Softmax weights based on R² scores
            scores = np.array([rnn_r2, transformer_r2])
            self.ensemble_weights = np.exp(scores) / np.sum(np.exp(scores))
        else:
            self.ensemble_weights = np.array([0.5, 0.5])  # Equal weights
        
        # Store training history
        self.training_history['loss'].extend(rnn_history.history['loss'])
        self.training_history['val_loss'].extend(rnn_history.history.get('val_loss', []))
        
        return {
            'rnn_history': rnn_history.history,
            'transformer_history': transformer_history.history,
            'ensemble_weights': self.ensemble_weights,
            'final_loss': min(rnn_history.history['loss']),
            'final_val_loss': min(rnn_history.history.get('val_loss', [float('inf')]))
        }
    
    def predict_cryptochrome_activity(self, 
                                    X_input: np.ndarray,
                                    use_ensemble: bool = True) -> Dict[str, np.ndarray]:
        """
        Predict cryptochrome activities from sensor data
        
        Args:
            X_input: Input sequences
            use_ensemble: Whether to use ensemble prediction
            
        Returns:
            Dictionary with predictions
        """
        if self.rnn_model is None or self.transformer_model is None:
            raise ValueError("Models must be trained before prediction")
        
        # Get predictions from both models
        rnn_pred = self.rnn_model.predict(X_input, verbose=0)
        transformer_pred = self.transformer_model.predict(X_input, verbose=0)
        
        if use_ensemble and self.ensemble_weights is not None:
            # Ensemble prediction
            ensemble_pred = (self.ensemble_weights[0] * rnn_pred + 
                           self.ensemble_weights[1] * transformer_pred)
        else:
            # Use RNN model as default
            ensemble_pred = rnn_pred
        
        # Inverse transform predictions
        pred_original = self.output_scaler.inverse_transform(ensemble_pred)
        
        return {
            'cry1_activity': pred_original[:, 0],
            'cry2_activity': pred_original[:, 1],
            'confidence': pred_original[:, 2],
            'rnn_prediction': rnn_pred,
            'transformer_prediction': transformer_pred,
            'ensemble_weights': self.ensemble_weights
        }
    
    def calculate_feature_importance(self, X_input: np.ndarray) -> Dict[str, float]:
        """
        Calculate feature importance using permutation importance
        
        Args:
            X_input: Input sequences for importance calculation
            
        Returns:
            Dictionary with feature importance scores
        """
        if self.rnn_model is None:
            return {}
        
        feature_names = [
            'blue_light', 'hrv', 'temperature', 'activity', 'sleep_pressure',
            'cortisol_proxy', 'metabolic_state', 'magnetic_field', 
            'environmental_stress', 'time_of_day_sin', 'time_of_day_cos', 'day_of_year'
        ]
        
        # Baseline prediction
        baseline_pred = self.rnn_model.predict(X_input, verbose=0)
        baseline_mse = np.mean(baseline_pred ** 2)
        
        importance_scores = {}
        
        for i, feature_name in enumerate(feature_names):
            # Permute feature
            X_permuted = X_input.copy()
            np.random.shuffle(X_permuted[:, :, i])
            
            # Get prediction with permuted feature
            permuted_pred = self.rnn_model.predict(X_permuted, verbose=0)
            permuted_mse = np.mean(permuted_pred ** 2)
            
            # Importance = increase in MSE
            importance_scores[feature_name] = permuted_mse - baseline_mse
        
        return importance_scores
    
    def get_model_interpretation(self) -> Dict[str, any]:
        """Get model interpretation and diagnostics"""
        if self.rnn_model is None:
            return {}
        
        return {
            'model_architecture': {
                'rnn_params': self.rnn_model.count_params(),
                'transformer_params': self.transformer_model.count_params() if self.transformer_model else 0,
                'sequence_length': self.sequence_length,
                'input_features': self.input_dim
            },
            'training_metrics': {
                'final_loss': self.training_history['loss'][-1] if self.training_history['loss'] else None,
                'final_val_loss': self.training_history['val_loss'][-1] if self.training_history['val_loss'] else None,
                'ensemble_weights': self.ensemble_weights.tolist() if self.ensemble_weights is not None else None
            },
            'model_config': self.model_config
        }
