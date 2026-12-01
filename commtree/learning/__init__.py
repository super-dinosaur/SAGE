"""SAGE RL & Preference Learning package (SFT, DPO/IPO, Offline Tree-PPO, Online Rollout-PPO)."""
from .common_agent import CommonCommAgent, evaluate_policy_on_tree
from .datasets import DPODataset, RolloutBuffer, SFTDataset, TreeRLDataset, resolve_data_paths
from .dpo_agent import DPOAgent
from .models import (
    BaseDecisionPolicy,
    HFDecisionPolicy,
    LinearSoftmaxPolicy,
    PolicyBackend,
    StateFeatureExtractor,
    TorchMLPPolicy,
    build_policy,
    load_policy_from_checkpoint,
)
from .platforms import JsonlPlatform, NoPlatform, TensorboardPlatform, TrainPlatform, WandBPlatform, build_platform
from .player import CommPlayer
from .ppo_agent import PPOAgent
from .runner import Runner
from .sft_agent import SFTAgent

__all__ = [
    "Runner",
    "CommonCommAgent",
    "SFTAgent",
    "DPOAgent",
    "PPOAgent",
    "CommPlayer",
    "evaluate_policy_on_tree",
    "BaseDecisionPolicy",
    "LinearSoftmaxPolicy",
    "TorchMLPPolicy",
    "HFDecisionPolicy",
    "PolicyBackend",
    "StateFeatureExtractor",
    "build_policy",
    "load_policy_from_checkpoint",
    "SFTDataset",
    "DPODataset",
    "TreeRLDataset",
    "RolloutBuffer",
    "resolve_data_paths",
    "TrainPlatform",
    "JsonlPlatform",
    "WandBPlatform",
    "TensorboardPlatform",
    "NoPlatform",
    "build_platform",
]
