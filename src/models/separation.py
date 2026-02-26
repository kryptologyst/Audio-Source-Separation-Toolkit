"""Modern source separation models."""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class Conv1dBlock(nn.Module):
    """1D Convolutional block with normalization and activation."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        norm: str = "batch",
        activation: str = "relu",
        dropout: float = 0.0,
    ):
        """Initialize convolutional block.
        
        Args:
            in_channels: Input channels.
            out_channels: Output channels.
            kernel_size: Kernel size.
            stride: Stride.
            padding: Padding.
            dilation: Dilation.
            groups: Groups.
            bias: Whether to use bias.
            norm: Normalization type.
            activation: Activation type.
            dropout: Dropout rate.
        """
        super().__init__()
        
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        
        # Normalization
        if norm == "batch":
            self.norm = nn.BatchNorm1d(out_channels)
        elif norm == "layer":
            self.norm = nn.LayerNorm(out_channels)
        elif norm == "group":
            self.norm = nn.GroupNorm(min(32, out_channels), out_channels)
        else:
            self.norm = None
        
        # Activation
        if activation == "relu":
            self.activation = nn.ReLU(inplace=True)
        elif activation == "leaky_relu":
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "swish":
            self.activation = nn.SiLU()
        else:
            self.activation = None
        
        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
    
    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor.
            
        Returns:
            Output tensor.
        """
        x = self.conv(x)
        
        if self.norm is not None:
            x = self.norm(x)
        
        if self.activation is not None:
            x = self.activation(x)
        
        if self.dropout is not None:
            x = self.dropout(x)
        
        return x


class ConvTranspose1dBlock(nn.Module):
    """1D Transpose Convolutional block."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        output_padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        norm: str = "batch",
        activation: str = "relu",
        dropout: float = 0.0,
    ):
        """Initialize transpose convolutional block.
        
        Args:
            in_channels: Input channels.
            out_channels: Output channels.
            kernel_size: Kernel size.
            stride: Stride.
            padding: Padding.
            output_padding: Output padding.
            dilation: Dilation.
            groups: Groups.
            bias: Whether to use bias.
            norm: Normalization type.
            activation: Activation type.
            dropout: Dropout rate.
        """
        super().__init__()
        
        self.conv = nn.ConvTranspose1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        
        # Normalization
        if norm == "batch":
            self.norm = nn.BatchNorm1d(out_channels)
        elif norm == "layer":
            self.norm = nn.LayerNorm(out_channels)
        elif norm == "group":
            self.norm = nn.GroupNorm(min(32, out_channels), out_channels)
        else:
            self.norm = None
        
        # Activation
        if activation == "relu":
            self.activation = nn.ReLU(inplace=True)
        elif activation == "leaky_relu":
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "swish":
            self.activation = nn.SiLU()
        else:
            self.activation = None
        
        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
    
    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor.
            
        Returns:
            Output tensor.
        """
        x = self.conv(x)
        
        if self.norm is not None:
            x = self.norm(x)
        
        if self.activation is not None:
            x = self.activation(x)
        
        if self.dropout is not None:
            x = self.dropout(x)
        
        return x


class TCNBlock(nn.Module):
    """Temporal Convolutional Network block."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.0,
        norm: str = "batch",
    ):
        """Initialize TCN block.
        
        Args:
            in_channels: Input channels.
            out_channels: Output channels.
            kernel_size: Kernel size.
            dilation: Dilation rate.
            dropout: Dropout rate.
            norm: Normalization type.
        """
        super().__init__()
        
        padding = (kernel_size - 1) * dilation
        
        self.conv1 = Conv1dBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            norm=norm,
            activation="relu",
            dropout=dropout,
        )
        
        self.conv2 = Conv1dBlock(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            norm=norm,
            activation="relu",
            dropout=dropout,
        )
        
        # Residual connection
        if in_channels != out_channels:
            self.residual = Conv1dBlock(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                norm=None,
                activation=None,
            )
        else:
            self.residual = nn.Identity()
    
    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor.
            
        Returns:
            Output tensor.
        """
        residual = self.residual(x)
        
        out = self.conv1(x)
        out = self.conv2(out)
        
        # Crop to match input length
        if out.size(-1) != residual.size(-1):
            out = out[..., : residual.size(-1)]
        
        return out + residual


class ConvTasNet(nn.Module):
    """Convolutional Time-domain Audio Separation Network."""
    
    def __init__(
        self,
        n_sources: int = 2,
        n_channels: int = 1,
        kernel_size: int = 16,
        stride: int = 8,
        hidden_channels: int = 512,
        n_layers: int = 8,
        n_repeats: int = 3,
        dropout: float = 0.0,
    ):
        """Initialize Conv-TasNet.
        
        Args:
            n_sources: Number of sources to separate.
            n_channels: Number of input channels.
            kernel_size: Encoder/decoder kernel size.
            stride: Encoder/decoder stride.
            hidden_channels: Hidden channels in TCN.
            n_layers: Number of TCN layers.
            n_repeats: Number of TCN repeats.
            dropout: Dropout rate.
        """
        super().__init__()
        
        self.n_sources = n_sources
        self.n_channels = n_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.hidden_channels = hidden_channels
        
        # Encoder
        self.encoder = Conv1dBlock(
            in_channels=n_channels,
            out_channels=hidden_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            norm=None,
            activation=None,
        )
        
        # Separator (TCN)
        self.separator = nn.ModuleList()
        for _ in range(n_repeats):
            for i in range(n_layers):
                dilation = 2 ** i
                self.separator.append(
                    TCNBlock(
                        in_channels=hidden_channels,
                        out_channels=hidden_channels,
                        kernel_size=3,
                        dilation=dilation,
                        dropout=dropout,
                    )
                )
        
        # Mask generator
        self.mask_generator = Conv1dBlock(
            in_channels=hidden_channels,
            out_channels=n_sources * hidden_channels,
            kernel_size=1,
            norm=None,
            activation="sigmoid",
        )
        
        # Decoder
        self.decoder = ConvTranspose1dBlock(
            in_channels=hidden_channels,
            out_channels=n_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            norm=None,
            activation=None,
        )
    
    def forward(self, mixture: Tensor) -> Tensor:
        """Forward pass.
        
        Args:
            mixture: Input mixture [batch, channels, samples].
            
        Returns:
            Separated sources [batch, n_sources, channels, samples].
        """
        batch_size = mixture.size(0)
        
        # Encode
        encoded = self.encoder(mixture)  # [batch, hidden_channels, time]
        
        # Separate
        separated = encoded
        for layer in self.separator:
            separated = layer(separated)
        
        # Generate masks
        masks = self.mask_generator(separated)  # [batch, n_sources * hidden_channels, time]
        masks = masks.view(batch_size, self.n_sources, self.hidden_channels, -1)
        
        # Apply masks
        masked = encoded.unsqueeze(1) * masks  # [batch, n_sources, hidden_channels, time]
        
        # Decode each source
        sources = []
        for i in range(self.n_sources):
            source = self.decoder(masked[:, i])  # [batch, channels, samples]
            sources.append(source)
        
        return torch.stack(sources, dim=1)  # [batch, n_sources, channels, samples]


class DPRNNBlock(nn.Module):
    """Dual-Path RNN block."""
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        bidirectional: bool = True,
    ):
        """Initialize DPRNN block.
        
        Args:
            input_size: Input size.
            hidden_size: Hidden size.
            output_size: Output size.
            num_layers: Number of RNN layers.
            dropout: Dropout rate.
            bidirectional: Whether to use bidirectional RNN.
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Intra-chunk RNN
        self.intra_rnn = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True,
        )
        
        # Inter-chunk RNN
        self.inter_rnn = nn.LSTM(
            input_size=hidden_size * (2 if bidirectional else 1),
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True,
        )
        
        # Output projection
        self.output_proj = nn.Linear(
            hidden_size * (2 if bidirectional else 1),
            output_size,
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: Tensor, chunk_size: int = 100) -> Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor [batch, time, features].
            chunk_size: Chunk size for processing.
            
        Returns:
            Output tensor [batch, time, features].
        """
        batch_size, seq_len, features = x.size()
        
        # Pad sequence to be divisible by chunk_size
        pad_len = (chunk_size - seq_len % chunk_size) % chunk_size
        if pad_len > 0:
            x = F.pad(x, (0, 0, 0, pad_len))
            seq_len = x.size(1)
        
        # Reshape to chunks
        num_chunks = seq_len // chunk_size
        x = x.view(batch_size, num_chunks, chunk_size, features)
        
        # Process intra-chunk
        x = x.view(batch_size * num_chunks, chunk_size, features)
        intra_out, _ = self.intra_rnn(x)
        intra_out = self.dropout(intra_out)
        
        # Process inter-chunk
        intra_out = intra_out.view(batch_size, num_chunks, chunk_size, -1)
        intra_out = intra_out.transpose(1, 2)  # [batch, chunk_size, num_chunks, features]
        intra_out = intra_out.contiguous().view(batch_size * chunk_size, num_chunks, -1)
        inter_out, _ = self.inter_rnn(intra_out)
        inter_out = self.dropout(inter_out)
        
        # Reshape back
        inter_out = inter_out.view(batch_size, chunk_size, num_chunks, -1)
        inter_out = inter_out.transpose(1, 2)  # [batch, num_chunks, chunk_size, features]
        inter_out = inter_out.contiguous().view(batch_size, seq_len, -1)
        
        # Output projection
        output = self.output_proj(inter_out)
        
        # Remove padding
        if pad_len > 0:
            output = output[:, : seq_len - pad_len]
        
        return output


class DPRNN(nn.Module):
    """Dual-Path RNN for source separation."""
    
    def __init__(
        self,
        n_sources: int = 2,
        n_channels: int = 1,
        kernel_size: int = 16,
        stride: int = 8,
        hidden_channels: int = 64,
        n_layers: int = 6,
        dropout: float = 0.0,
        chunk_size: int = 100,
    ):
        """Initialize DPRNN.
        
        Args:
            n_sources: Number of sources to separate.
            n_channels: Number of input channels.
            kernel_size: Encoder/decoder kernel size.
            stride: Encoder/decoder stride.
            hidden_channels: Hidden channels in RNN.
            n_layers: Number of DPRNN layers.
            dropout: Dropout rate.
            chunk_size: Chunk size for processing.
        """
        super().__init__()
        
        self.n_sources = n_sources
        self.n_channels = n_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.hidden_channels = hidden_channels
        self.chunk_size = chunk_size
        
        # Encoder
        self.encoder = Conv1dBlock(
            in_channels=n_channels,
            out_channels=hidden_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            norm=None,
            activation=None,
        )
        
        # Separator (DPRNN)
        self.separator = nn.ModuleList()
        for _ in range(n_layers):
            self.separator.append(
                DPRNNBlock(
                    input_size=hidden_channels,
                    hidden_size=hidden_channels,
                    output_size=hidden_channels,
                    dropout=dropout,
                )
            )
        
        # Mask generator
        self.mask_generator = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, n_sources * hidden_channels),
            nn.Sigmoid(),
        )
        
        # Decoder
        self.decoder = ConvTranspose1dBlock(
            in_channels=hidden_channels,
            out_channels=n_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            norm=None,
            activation=None,
        )
    
    def forward(self, mixture: Tensor) -> Tensor:
        """Forward pass.
        
        Args:
            mixture: Input mixture [batch, channels, samples].
            
        Returns:
            Separated sources [batch, n_sources, channels, samples].
        """
        batch_size = mixture.size(0)
        
        # Encode
        encoded = self.encoder(mixture)  # [batch, hidden_channels, time]
        
        # Transpose for RNN processing
        encoded = encoded.transpose(1, 2)  # [batch, time, hidden_channels]
        
        # Separate
        separated = encoded
        for layer in self.separator:
            separated = layer(separated, self.chunk_size)
        
        # Generate masks
        masks = self.mask_generator(separated)  # [batch, time, n_sources * hidden_channels]
        masks = masks.view(batch_size, -1, self.n_sources, self.hidden_channels)
        masks = masks.transpose(1, 2)  # [batch, n_sources, time, hidden_channels]
        
        # Apply masks
        encoded_for_mask = encoded.unsqueeze(1)  # [batch, 1, time, hidden_channels]
        masked = encoded_for_mask * masks  # [batch, n_sources, time, hidden_channels]
        
        # Decode each source
        sources = []
        for i in range(self.n_sources):
            source_encoded = masked[:, i].transpose(1, 2)  # [batch, hidden_channels, time]
            source = self.decoder(source_encoded)  # [batch, channels, samples]
            sources.append(source)
        
        return torch.stack(sources, dim=1)  # [batch, n_sources, channels, samples]


class UNet1D(nn.Module):
    """1D U-Net for source separation."""
    
    def __init__(
        self,
        n_sources: int = 2,
        n_channels: int = 1,
        base_channels: int = 64,
        depth: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ):
        """Initialize U-Net.
        
        Args:
            n_sources: Number of sources to separate.
            n_channels: Number of input channels.
            base_channels: Base number of channels.
            depth: Network depth.
            kernel_size: Kernel size.
            dropout: Dropout rate.
        """
        super().__init__()
        
        self.n_sources = n_sources
        self.n_channels = n_channels
        self.base_channels = base_channels
        self.depth = depth
        
        # Encoder
        self.encoder = nn.ModuleList()
        in_channels = n_channels
        for i in range(depth):
            out_channels = base_channels * (2 ** i)
            self.encoder.append(
                Conv1dBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    norm="batch",
                    activation="relu",
                    dropout=dropout,
                )
            )
            in_channels = out_channels
        
        # Bottleneck
        self.bottleneck = Conv1dBlock(
            in_channels=in_channels,
            out_channels=in_channels * 2,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            norm="batch",
            activation="relu",
            dropout=dropout,
        )
        
        # Decoder
        self.decoder = nn.ModuleList()
        in_channels = in_channels * 2
        for i in range(depth):
            out_channels = base_channels * (2 ** (depth - 1 - i))
            self.decoder.append(
                ConvTranspose1dBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    norm="batch",
                    activation="relu",
                    dropout=dropout,
                )
            )
            in_channels = out_channels
        
        # Output layers
        self.output_layers = nn.ModuleList()
        for _ in range(n_sources):
            self.output_layers.append(
                Conv1dBlock(
                    in_channels=in_channels,
                    out_channels=n_channels,
                    kernel_size=1,
                    norm=None,
                    activation="tanh",
                )
            )
    
    def forward(self, mixture: Tensor) -> Tensor:
        """Forward pass.
        
        Args:
            mixture: Input mixture [batch, channels, samples].
            
        Returns:
            Separated sources [batch, n_sources, channels, samples].
        """
        # Encoder
        encoder_outputs = []
        x = mixture
        for layer in self.encoder:
            x = layer(x)
            encoder_outputs.append(x)
            x = F.max_pool1d(x, kernel_size=2, stride=2)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder
        for i, layer in enumerate(self.decoder):
            x = F.interpolate(x, scale_factor=2, mode="linear", align_corners=False)
            if i < len(encoder_outputs):
                x = x + encoder_outputs[-(i + 1)]
            x = layer(x)
        
        # Output
        sources = []
        for output_layer in self.output_layers:
            source = output_layer(x)
            sources.append(source)
        
        return torch.stack(sources, dim=1)  # [batch, n_sources, channels, samples]
