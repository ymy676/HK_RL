"""The Hollow Knight actor-critic model: architecture, configuration and checkpoints.

This package is the neural network only.  It consumes the environment's structured
observation (never a screenshot), returns raw action logits and a state value, and knows
nothing about the game, the action transport, rewards, episode lifecycle or PPO.

    from model import ModelConfig, HollowKnightActorCritic

    model = HollowKnightActorCritic(ModelConfig())
    action_logits, state_value, hidden = model(observation)

See ``docs/model_architecture.md``.
"""

from __future__ import annotations

from .actor_critic import HollowKnightActorCritic
from .checkpoint import (
    MODEL_CHECKPOINT_FORMAT_VERSION,
    LoadedModelCheckpoint,
    ModelCheckpointError,
    architecture_fingerprint,
    load_model_checkpoint,
    load_model_state,
    save_model_checkpoint,
)
from .config import (
    ACTOR_HIDDEN_DIM,
    ATTENTION_HEADS,
    BOSS_DIM,
    CRITIC_HIDDEN_DIM,
    ENTITY_DIM,
    ENTITY_POOLING_ATTENTION,
    ENTITY_POOLING_CHOICES,
    ENTITY_POOLING_MLP,
    FUSION_HIDDEN_DIM,
    FUSION_OUTPUT_DIM,
    GRU_DROPOUT,
    GRU_HIDDEN_DIM,
    GRU_LAYERS,
    PLAYER_DIM,
    TERRAIN_DIM,
    ModelConfig,
    ModelConfigError,
)
from .contract import FeatureLayout, ModelContractError
from .encoders import (
    BossEncoder,
    BossSetEncoder,
    EntityEncoder,
    OneHotProjection,
    PlayerEncoder,
    TerrainEncoder,
)
from .fusion import FusionMLP
from .validation import FSMValidationError, ModelInputError
from .vocabularies import (
    FSM_VOCABULARY_BLOCKER,
    FSM_VOCABULARY_SOURCE,
    fsm_fingerprint,
    fsm_index,
    fsm_vocabulary,
)

__all__ = [
    # model
    "HollowKnightActorCritic",
    "FusionMLP",
    # configuration
    "ModelConfig",
    "ModelConfigError",
    "PLAYER_DIM",
    "BOSS_DIM",
    "ENTITY_DIM",
    "TERRAIN_DIM",
    "FUSION_HIDDEN_DIM",
    "FUSION_OUTPUT_DIM",
    "ACTOR_HIDDEN_DIM",
    "CRITIC_HIDDEN_DIM",
    "ATTENTION_HEADS",
    "ENTITY_POOLING_ATTENTION",
    "ENTITY_POOLING_MLP",
    "ENTITY_POOLING_CHOICES",
    "GRU_HIDDEN_DIM",
    "GRU_LAYERS",
    "GRU_DROPOUT",
    # encoders
    "PlayerEncoder",
    "BossEncoder",
    "BossSetEncoder",
    "EntityEncoder",
    "TerrainEncoder",
    "OneHotProjection",
    # contract and validation
    "FeatureLayout",
    "ModelContractError",
    "ModelInputError",
    "FSMValidationError",
    # fsm vocabulary
    "fsm_vocabulary",
    "fsm_index",
    "fsm_fingerprint",
    "FSM_VOCABULARY_SOURCE",
    "FSM_VOCABULARY_BLOCKER",
    # checkpoints
    "save_model_checkpoint",
    "load_model_checkpoint",
    "load_model_state",
    "architecture_fingerprint",
    "LoadedModelCheckpoint",
    "ModelCheckpointError",
    "MODEL_CHECKPOINT_FORMAT_VERSION",
]
