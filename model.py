import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional, Tuple, Union, Callable


class EmbeddingEncoder:
    """
    Handles embedding generation and caching for sequences.
    Standalone class for embedding generation - not coupled to downstream models.
    Supports GPU acceleration and mixed precision training.
    """
    
    def __init__(
        self,
        encoder_type: str = "lucagplm",
        encoder_model_path: Optional[str] = None,
        encoder_config: Optional[Dict] = None,
        device: Optional[torch.device] = None,
        mixed_precision: str = "no",  # "no", "fp16", "bf16"
        embedding_complete: bool = False,
        embedding_fixed_len_a_time: Optional[int] = None,
        matrix_add_special_token: bool = False,
        embedding_complete_seg_overlap: bool = False,
        **kwargs
    ):
        """
        Initialize the embedding encoder.
        
        Args:
            encoder_type: Type of encoder to use ("lucagplm", "esm", "dnabert2", etc.)
            encoder_model_path: Path to the encoder model
            encoder_config: Configuration for the encoder
            device: Device to use for computations (auto-detected if None)
            mixed_precision: Mixed precision mode ("no", "fp16", "bf16")
            embedding_complete: Enable complete embedding generation for long sequences
            embedding_fixed_len_a_time: Fixed length for embedding generation when using embedding_complete
            matrix_add_special_token: Add special token embeddings to the output matrix
        """
        self.encoder_type = encoder_type
        self.encoder_model_path = encoder_model_path
        self.encoder_config = encoder_config or {}
        self.mixed_precision = mixed_precision
        self.embedding_complete = embedding_complete
        self.embedding_fixed_len_a_time = embedding_fixed_len_a_time
        self.matrix_add_special_token = matrix_add_special_token
        self.embedding_complete_seg_overlap = embedding_complete_seg_overlap
        
        # For long sequences, we always want to complete the embedding
        if embedding_complete is False and embedding_fixed_len_a_time is not None:
            self.embedding_complete = True
            print(f"Auto-enabled embedding_complete for long sequences with fixed length: {embedding_fixed_len_a_time}")
        else:
            self.embedding_complete = embedding_complete

        # Auto-detect device if not provided
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                print(f"Auto-detected GPU device: {torch.cuda.get_device_name()}")
                print(f"Available CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = torch.device("mps")
                print("Auto-detected MPS (Apple Silicon) device")
            else:
                self.device = torch.device("cpu")
                print("Using CPU device (no GPU available)")
        else:
            self.device = device
        
        # Initialize encoder
        self._encoder = None
        self._tokenizer = None
        self._predict_embedding_func = None
        self._init_encoder()
    
    def _init_encoder(self):
        """Initialize the encoder based on encoder_type."""
        if self.encoder_type == "lucagplm":
            # For LucaGPLM, we'll use the existing embedding generation infrastructure
            
            from lucagplm import LucaGPLMModel, LucaGPLMTokenizer
            
            if self.encoder_model_path:
                self._encoder = LucaGPLMModel.from_pretrained(self.encoder_model_path)
                self._tokenizer = LucaGPLMTokenizer.from_pretrained(self.encoder_model_path)
            else:
                print("Warning: encoder_model_path not provided for lucagplm encoder")
        else:
            print(f"Warning: Unsupported encoder type: {self.encoder_type}")
        
        if self._encoder is not None:
            # Move model to device and set to eval mode
            self._encoder = self._encoder.to(self.device)
            self._encoder.eval()
        else:
            raise ValueError(f"Could not initialize encoder of type {self.encoder_type}")
    

    def encode_sequence(
        self,
        sequence: str,
        seq_type: str = "prot",
        max_length: int = 4096,
        **kwargs
    ) -> Optional[torch.Tensor]:
        """
        Encode a single sequence to embeddings.
        
        Args:
            sequence: The sequence to encode
            seq_type: Type of sequence ("prot", "gene", etc.)
            max_length: Maximum sequence length
            **kwargs: Additional arguments
            
        Returns:
            Tensor of shape (seq_len, hidden_size) or None if failed
        """
        # Generate embedding directly (no caching)
        embedding = self._generate_embedding(sequence, seq_type, max_length, **kwargs)
        
        # Return embedding on the correct device
        if embedding is not None:
            return embedding.to(self.device)
        
        return embedding
    
    def _generate_embedding(
        self,
        sequence: str,
        seq_type: str,
        max_length: int,
        **kwargs
    ) -> Optional[torch.Tensor]:
        """Generate embedding for a sequence with GPU acceleration."""

        """
        Coding here
        
        """

        pass
    

    


class LucaDownstreamSequenceRegressor(nn.module):
    def __init__(self,embedding_size):
        super.__init__()
        self.embedding_size = embedding_size

    def forward(x):
        pass

