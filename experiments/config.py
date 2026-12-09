"""Dataset, encoder and training configuration shared by the feature-extraction scripts."""

from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path
import json

# ==============================================================================
# PATHS
# ==============================================================================

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"
DATA_DIR = BASE_DIR / "data"

# Create directories
RESULTS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)


# ==============================================================================
# EXPERIMENT CONFIGURATION
# ==============================================================================

@dataclass
class DataConfig:
    """Dataset configuration."""
    name: str = "nvidia/HelpSteer2"
    test_fraction: float = 0.2
    max_pairs: Optional[int] = None  # None = use all
    seed: int = 42


@dataclass  
class EmbeddingConfig:
    """Embedding model configuration."""
    # Options: "lowdim", "minilm", "bge", "mpnet", "llama", "qwen", "mistral"
    model_type: str = "minilm"
    
    # Model names for HuggingFace
    model_map: dict = field(default_factory=lambda: {
        "lowdim": None,  # Use dataset attributes directly
        "minilm": "sentence-transformers/all-MiniLM-L6-v2",
        "mpnet": "sentence-transformers/all-mpnet-base-v2",
        "bge": "BAAI/bge-large-en-v1.5",
        "llama": "meta-llama/Meta-Llama-3-8B-Instruct",
        "qwen": "Qwen/Qwen2.5-7B-Instruct",
        "mistral": "mistralai/Mistral-7B-Instruct-v0.3"
    })
    
    batch_size: int = 32
    max_length: int = 512
    use_gpu: bool = True
    dtype: str = "float16"  # "float16" or "float32"
    gpu_id: int = None  # None = auto, 0/1/... = specific GPU


@dataclass
class Exp1Config:
    """Phase Identification experiment config."""
    pilot_sizes: List[int] = field(default_factory=lambda: [1000, 2000, 5000])
    n_bootstrap: int = 100
    B_values: List[float] = field(default_factory=lambda: [0.25, 0.5, 1.0, 2.0, 4.0])
    svd_components: int = 500  # For randomized SVD


@dataclass
class Exp2Config:
    """Learning Curves experiment config."""
    T_values: List[int] = field(default_factory=lambda: [500, 1000, 2000, 5000, 10000, 20000])
    n_seeds: int = 10
    seed_offset: int = 100
    methods: List[str] = field(default_factory=lambda: [
        "passive",
        "margin_twophase", 
        "margin_adaptive",
        "dopt",
        "margin_diversity"
    ])
    reg_C: str = 'cv'  # Use CV for regularization selection (not hardcoded 1.0)


@dataclass
class Exp3Config:
    """Budget Model experiment config."""
    T_labeled: int = 5000
    B_values: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0, 4.0])
    n_runs: int = 5


@dataclass
class Exp4Config:
    """Targeting Collapse experiment config."""
    T_fixed: int = 20000
    B_values: List[float] = field(default_factory=lambda: [4.0, 2.0, 1.0, 0.5, 0.25, 0.1])
    n_runs: int = 5
    use_gaussian_control: bool = True


@dataclass
class Exp5Config:
    """Metric Comparison experiment config."""
    # Uses results from Exp2, no additional config needed
    pass


@dataclass
class Config:
    """Master configuration."""
    data: DataConfig = field(default_factory=DataConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    exp1: Exp1Config = field(default_factory=Exp1Config)
    exp2: Exp2Config = field(default_factory=Exp2Config)
    exp3: Exp3Config = field(default_factory=Exp3Config)
    exp4: Exp4Config = field(default_factory=Exp4Config)
    exp5: Exp5Config = field(default_factory=Exp5Config)
    
    # Global settings
    random_seed: int = 42
    log_level: str = "INFO"
    save_intermediate: bool = True
    
    def save(self, path: Path):
        """Save config to JSON."""
        with open(path, 'w') as f:
            json.dump(self.__dict__, f, indent=2, default=str)
    
    @classmethod
    def load(cls, path: Path) -> 'Config':
        """Load config from JSON."""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(**data)


# Default configuration
DEFAULT_CONFIG = Config()


# ==============================================================================
# PRESETS
# ==============================================================================

def get_quick_test_config() -> Config:
    """Quick test configuration (small scale)."""
    cfg = Config()
    cfg.data.max_pairs = 5000
    cfg.exp1.pilot_sizes = [500, 1000]
    cfg.exp1.n_bootstrap = 20
    cfg.exp2.T_values = [500, 1000, 2000]
    cfg.exp2.n_seeds = 3
    return cfg

def get_smoke_test_config() -> Config:
    """Ultra-fast smoke test (~30-40 min per embedding).
    
    Purpose: verify new embeddings work end-to-end before committing
    to multi-hour full runs. Uses minimal parameters.
    """
    cfg = Config()
    cfg.data.max_pairs = 1000
    cfg.exp1.pilot_sizes = [500]
    cfg.exp1.n_bootstrap = 5
    cfg.exp2.T_values = [200, 500]
    cfg.exp2.n_seeds = 2
    cfg.exp2.methods = ["passive", "margin_twophase"]
    cfg.exp3.n_runs = 1
    cfg.exp3.B_values = [1.0, 2.0]
    cfg.exp4.T_fixed = 500
    cfg.exp4.n_runs = 1
    cfg.exp4.B_values = [1.0, 0.5]
    return cfg

def get_full_config() -> Config:
    """Full experiment configuration."""
    cfg = Config()
    cfg.data.max_pairs = None
    cfg.exp1.n_bootstrap = 200
    cfg.exp2.T_values = [500, 1000, 2000, 5000, 10000, 20000, 50000]
    cfg.exp2.n_seeds = 10
    return cfg

def get_gpu_config() -> Config:
    """Configuration for strong GPU (A100/H100)."""
    cfg = get_full_config()
    cfg.embedding.model_type = "llama"
    cfg.embedding.batch_size = 16
    cfg.embedding.dtype = "float16"
    return cfg
