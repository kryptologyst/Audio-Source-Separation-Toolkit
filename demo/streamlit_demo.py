"""Streamlit demo for audio source separation."""

import os
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
import torch
import torchaudio
from omegaconf import OmegaConf

from src.models.separation import ConvTasNet, DPRNN, UNet1D
from src.utils.core import get_device, suppress_warnings
from src.utils.audio import load_audio, save_audio, normalize_audio


# Page configuration
st.set_page_config(
    page_title="Audio Source Separation Demo",
    page_icon="🎵",
    layout="wide",
)

# Suppress warnings
suppress_warnings()

# Load configuration
@st.cache_data
def load_config():
    """Load configuration."""
    return OmegaConf.load("configs/config.yaml")


def create_model(model_type: str, config) -> torch.nn.Module:
    """Create model based on type and configuration.
    
    Args:
        model_type: Type of model to create.
        config: Model configuration.
        
    Returns:
        Model instance.
    """
    if model_type == "convtasnet":
        return ConvTasNet(
            n_sources=config.data.n_sources,
            n_channels=config.data.n_channels,
            kernel_size=config.model.kernel_size,
            stride=config.model.stride,
            hidden_channels=config.model.hidden_channels,
            n_layers=config.model.n_layers,
            n_repeats=config.model.n_repeats,
            dropout=config.model.dropout,
        )
    elif model_type == "dprnn":
        return DPRNN(
            n_sources=config.data.n_sources,
            n_channels=config.data.n_channels,
            kernel_size=config.model.kernel_size,
            stride=config.model.stride,
            hidden_channels=config.model.hidden_channels,
            n_layers=config.model.n_layers,
            dropout=config.model.dropout,
            chunk_size=getattr(config.model, "chunk_size", 100),
        )
    elif model_type == "unet":
        return UNet1D(
            n_sources=config.data.n_sources,
            n_channels=config.data.n_channels,
            base_channels=config.model.base_channels,
            depth=config.model.depth,
            kernel_size=config.model.kernel_size,
            dropout=config.model.dropout,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


@st.cache_resource
def load_model(model_type: str, checkpoint_path: str):
    """Load model from checkpoint.
    
    Args:
        model_type: Type of model to load.
        checkpoint_path: Path to checkpoint.
        
    Returns:
        Loaded model.
    """
    config = load_config()
    model = create_model(model_type, config)
    
    device = get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model


def separate_audio(model: torch.nn.Module, audio: np.ndarray, sample_rate: int) -> Dict[str, np.ndarray]:
    """Separate audio using the model.
    
    Args:
        model: Separation model.
        audio: Input audio.
        sample_rate: Sample rate.
        
    Returns:
        Dictionary of separated sources.
    """
    device = get_device()
    
    # Normalize audio
    audio = normalize_audio(audio)
    
    # Convert to tensor
    audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).to(device)
    
    # Separate
    with torch.no_grad():
        separated = model(audio_tensor)
    
    # Convert back to numpy
    sources = {}
    source_names = ["vocals", "accompaniment"]
    
    for i, source_name in enumerate(source_names):
        source_audio = separated[0, i].cpu().numpy()
        sources[source_name] = normalize_audio(source_audio)
    
    return sources


def main():
    """Main demo function."""
    st.title("🎵 Audio Source Separation Demo")
    
    # Privacy disclaimer
    st.warning("""
    **PRIVACY DISCLAIMER**: This is a research demonstration tool. 
    - No audio data is stored or transmitted to external servers
    - All processing is done locally on your device
    - This tool is not intended for biometric identification or voice cloning
    - Misuse of this technology for deceptive purposes is prohibited
    """)
    
    # Load configuration
    config = load_config()
    
    # Sidebar
    st.sidebar.header("Model Configuration")
    
    model_type = st.sidebar.selectbox(
        "Model Type",
        ["convtasnet", "dprnn", "unet"],
        index=0,
        help="Choose the separation model architecture"
    )
    
    # Model checkpoint selection
    checkpoint_dir = "checkpoints"
    if os.path.exists(checkpoint_dir):
        checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pth")]
        if checkpoint_files:
            checkpoint_file = st.sidebar.selectbox(
                "Model Checkpoint",
                checkpoint_files,
                help="Select a trained model checkpoint"
            )
            checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
        else:
            st.sidebar.error("No model checkpoints found. Please train a model first.")
            st.stop()
    else:
        st.sidebar.error("Checkpoints directory not found. Please train a model first.")
        st.stop()
    
    # Load model
    try:
        model = load_model(model_type, checkpoint_path)
        st.sidebar.success(f"Model loaded: {model_type}")
    except Exception as e:
        st.sidebar.error(f"Failed to load model: {str(e)}")
        st.stop()
    
    # Main content
    st.header("Audio Input")
    
    # Audio input options
    input_option = st.radio(
        "Choose input method:",
        ["Upload Audio File", "Record Audio", "Use Sample Audio"],
        horizontal=True
    )
    
    audio_data = None
    sample_rate = config.data.sample_rate
    
    if input_option == "Upload Audio File":
        uploaded_file = st.file_uploader(
            "Upload an audio file",
            type=["wav", "mp3", "flac", "m4a"],
            help="Supported formats: WAV, MP3, FLAC, M4A"
        )
        
        if uploaded_file is not None:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name
            
            try:
                # Load audio
                audio_data, orig_sr = load_audio(tmp_path, sample_rate=sample_rate)
                st.success(f"Audio loaded: {uploaded_file.name}")
                st.info(f"Original sample rate: {orig_sr} Hz, Target: {sample_rate} Hz")
            except Exception as e:
                st.error(f"Failed to load audio: {str(e)}")
            finally:
                os.unlink(tmp_path)
    
    elif input_option == "Record Audio":
        st.info("Audio recording functionality would be implemented here")
        st.write("For now, please use file upload or sample audio.")
    
    elif input_option == "Use Sample Audio":
        # Generate sample audio
        duration = st.slider("Sample duration (seconds)", 1.0, 10.0, 3.0)
        
        if st.button("Generate Sample Audio"):
            # Create synthetic mixture
            t = np.linspace(0, duration, int(duration * sample_rate))
            
            # Vocals (sine wave)
            vocals = np.sin(2 * np.pi * 440 * t) * 0.5
            
            # Accompaniment (noise + lower frequency)
            accompaniment = np.random.randn(len(t)) * 0.3 + np.sin(2 * np.pi * 220 * t) * 0.2
            
            # Mix
            audio_data = vocals + accompaniment
            audio_data = normalize_audio(audio_data)
            
            st.success("Sample audio generated!")
    
    # Process audio if available
    if audio_data is not None:
        st.header("Audio Processing")
        
        # Display audio info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Duration", f"{len(audio_data) / sample_rate:.2f} seconds")
        with col2:
            st.metric("Sample Rate", f"{sample_rate} Hz")
        with col3:
            st.metric("Samples", f"{len(audio_data):,}")
        
        # Play original audio
        st.subheader("Original Audio")
        st.audio(audio_data, sample_rate=sample_rate)
        
        # Process button
        if st.button("Separate Sources", type="primary"):
            with st.spinner("Separating audio sources..."):
                try:
                    # Separate audio
                    separated_sources = separate_audio(model, audio_data, sample_rate)
                    
                    st.header("Separated Sources")
                    
                    # Display separated sources
                    cols = st.columns(len(separated_sources))
                    
                    for i, (source_name, source_audio) in enumerate(separated_sources.items()):
                        with cols[i]:
                            st.subheader(f"{source_name.title()}")
                            st.audio(source_audio, sample_rate=sample_rate)
                            
                            # Download button
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                                save_audio(source_audio, tmp_file.name, sample_rate)
                                with open(tmp_file.name, "rb") as f:
                                    st.download_button(
                                        f"Download {source_name}",
                                        f.read(),
                                        f"{source_name}_separated.wav",
                                        "audio/wav"
                                    )
                                os.unlink(tmp_file.name)
                    
                    # Display comparison
                    st.subheader("Comparison")
                    
                    # Create comparison plot
                    import matplotlib.pyplot as plt
                    
                    fig, axes = plt.subplots(len(separated_sources) + 1, 1, figsize=(12, 8))
                    
                    # Original
                    axes[0].plot(audio_data)
                    axes[0].set_title("Original Mixture")
                    axes[0].set_ylabel("Amplitude")
                    
                    # Separated sources
                    for i, (source_name, source_audio) in enumerate(separated_sources.items()):
                        axes[i + 1].plot(source_audio)
                        axes[i + 1].set_title(f"Separated {source_name.title()}")
                        axes[i + 1].set_ylabel("Amplitude")
                    
                    axes[-1].set_xlabel("Sample")
                    plt.tight_layout()
                    st.pyplot(fig)
                    
                except Exception as e:
                    st.error(f"Separation failed: {str(e)}")
    
    # Model information
    st.header("Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Architecture")
        st.write(f"**Model Type**: {model_type.upper()}")
        st.write(f"**Sources**: {config.data.n_sources}")
        st.write(f"**Sample Rate**: {config.data.sample_rate} Hz")
        
        # Model parameters
        total_params = sum(p.numel() for p in model.parameters())
        st.write(f"**Parameters**: {total_params:,}")
    
    with col2:
        st.subheader("Configuration")
        st.json({
            "n_sources": config.data.n_sources,
            "sample_rate": config.data.sample_rate,
            "duration": config.data.duration,
            "sources": config.data.sources,
        })
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **Audio Source Separation Demo** - A modern toolkit for separating audio sources using deep learning.
    
    This demo showcases various neural network architectures for audio source separation,
    including Conv-TasNet, DPRNN, and U-Net models.
    """)


if __name__ == "__main__":
    main()
