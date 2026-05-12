"""
# --- Public API ---
Central configuration manager for model paths and inference settings.
Loads configuration from config.yaml with fallback defaults.
"""

import torch
import yaml
from pathlib import Path
from typing import Literal, Dict, Any

# --- Public API: DeviceType & ModelConfig ---
DeviceType = Literal['cuda', 'mps', 'cpu', 'auto']

class ModelConfig:
    """
    Configuration container loaded from config.yaml.

    Parameters:
        config_path: str - Path to YAML configuration file (default: 'config.yaml')

    Returns:
        ModelConfig instance with all settings loaded from YAML

    Errors:
        FileNotFoundError: If config.yaml is missing and no defaults available
        ValueError: If checkpoint file doesn't exist
    """
    def __init__(self, config_path: str = "config.yaml"):
        self._load_from_yaml(config_path)
        self._validate()

    def _load_from_yaml(self, config_path: str):
        """Load configuration from YAML file"""
        config_file = Path(config_path)

        if not config_file.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {config_path}\n"
                f"Please create config.yaml in the project root."
            )

        with open(config_file, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)

        # Model settings
        model_cfg = cfg.get('model', {})
        self.checkpoint_path = Path(model_cfg.get('checkpoint_path', 'inermedia/_29280.pt'))
        device = model_cfg.get('device', 'auto')
        self.device = self._resolve_device(device)
        self.history_num = model_cfg.get('history_num', 5)
        self.hidden_channels = model_cfg.get('hidden_channels', 256)
        self.num_res_blocks = model_cfg.get('num_res_blocks', 14)
        self.hidden_mlp = model_cfg.get('hidden_mlp', 512)

        # Engine settings
        engine_cfg = cfg.get('engine', {})
        self.stockfish_path = engine_cfg.get('stockfish_path', 'stockfish')
        self.stockfish_skill_level = engine_cfg.get('stockfish_skill_level', 10)
        # Server settings
        server_cfg = cfg.get('server', {})
        self.server_host = server_cfg.get('host', '0.0.0.0')
        self.server_port = server_cfg.get('port', 5000)
        self.server_debug = server_cfg.get('debug', True)
        self.secret_key = server_cfg.get('secret_key', 'wechess_secret_2026')

        # AI settings
        ai_cfg = cfg.get('ai', {})
        self.inference_level = ai_cfg.get('inference_level', 0)
        self.top_k = ai_cfg['top_k']
        self.mcts_simulations = ai_cfg.get('mcts_simulations', {50})

        # Game settings
        game_cfg = cfg.get('game', {})
        self.show_win_rates = game_cfg.get('show_win_rates', True)
        self.enable_advice = game_cfg.get('enable_advice', True)
        self.enable_oracle = game_cfg.get('enable_oracle', True)

        # PPO settings (store raw dict for RL.py)
        self.ppo = cfg.get('ppo', {})

    def _resolve_device(self, device: str) -> DeviceType:
        """Resolve device string to actual device"""
        if device == 'auto':
            print(f'using {self._auto_detect_device()}')
            return self._auto_detect_device()
        if device in ('cuda', 'mps', 'cpu'):
            return device
        raise ValueError(f"Invalid device: {device}. Use 'auto', 'cuda', 'mps', or 'cpu'")

    def _auto_detect_device(self) -> DeviceType:
        """Auto-detect best available device"""
        if torch.cuda.is_available():
            return 'cuda'
        if torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'

    def _validate(self):
        """Validate configuration values"""
        if not self.checkpoint_path.exists():
            raise ValueError(f"Checkpoint not found: {self.checkpoint_path}")

    def to_dict(self) -> Dict[str, Any]:
        """Export config as dictionary"""
        return {
            'checkpoint_path': str(self.checkpoint_path),
            'device': self.device,
            'stockfish_path': self.stockfish_path,
            'history_num': self.history_num,
            'hidden_channels': self.hidden_channels,
            'num_res_blocks': self.num_res_blocks,
            'hidden_mlp': self.hidden_mlp,
            'server': {
                'host': self.server_host,
                'port': self.server_port,
                'debug': self.server_debug
            },
            'ai': {
                'inference_level': self.inference_level,
                'mcts_simulations': self.mcts_simulations
            },
            'ppo': self.ppo
        }


# --- Global Singleton Instance ---
_config: ModelConfig = None

def get_config() -> ModelConfig:
    """
    Get the global configuration singleton.

    Returns:
        ModelConfig: Active configuration instance
    """
    global _config
    if _config is None:
        _config = ModelConfig()
    return _config

def set_config(config: ModelConfig) -> None:
    """
    Override the global configuration.

    Parameters:
        config: ModelConfig - New configuration to use
    """
    global _config
    _config = config
