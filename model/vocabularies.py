"""The authoritative FSM vocabulary, and the rules for validating an FSM value.

Where the vocabulary lives
--------------------------
The **single authoritative definition** is
:attr:`hk_rl_env.config.ObservationConfig.boss_fsm_vocab`.  That is the same tuple the
observation builder one-hots ``bosses[].fsm`` against, so the environment and the model
cannot disagree about the token order or the index of a category.  This module does not
define a second list; it reads the environment's list and adds the validation and
fingerprinting the model needs.

The blocker, stated plainly
---------------------------
The producer emits a PlayMaker ``ActiveStateName``.  The complete closed set is
**scene-specific** (a boss's states are scene data, not code), so it is not derivable from
the project's authorised sources, and the shipped default
(``ObservationConfig.boss_fsm_vocab == ("none",)``) is explicitly documented in
``hk_rl_env/config.py`` as a placeholder rather than the real set.

The model therefore **does not fabricate a vocabulary**.  Until the vocabulary is
enumerated for the boss under test, a live boss whose FSM token is not ``"none"`` lights no
one-hot slot in the observation and :class:`~model.encoders.boss_encoder.BossEncoder`
raises :class:`~model.validation.FSMValidationError`.  That is deliberate: a loud failure is
correct, and silently mapping an unknown state onto a real one would feed the policy a
false observation.

To use the model against a real boss, enumerate the states and supply them, e.g.::

    from hk_rl_env.config import ObservationConfig
    from model import ModelConfig

    observation = ObservationConfig(boss_fsm_vocab=(
        "Idle", "Evade Antic", "Dash Antic", "Attack Antic", "Recover", "Stun",
    ))
    config = ModelConfig(observation=observation)

The index of a category is its position in the tuple and is stable for a given
vocabulary: ``"Idle"`` is index 0, ``"Evade Antic"`` index 1, and so on.  There is **no
trailing "unknown" entry and no fallback index** -- a value that is not in the tuple has no
index at all.

Changing the vocabulary changes the boss input width and every FSM index, so the
vocabulary is part of a model's identity: :func:`fsm_fingerprint` is recorded in a
checkpoint and a mismatch is rejected on load.
"""

from __future__ import annotations

import hashlib
import json
from typing import Iterable, Sequence

from hk_rl_env.config import ObservationConfig

__all__ = [
    "FSM_VOCABULARY_SOURCE",
    "FSM_VOCABULARY_BLOCKER",
    "fsm_vocabulary",
    "fsm_index",
    "fsm_fingerprint",
    "validate_fsm_vocabulary",
]

#: Where the authoritative vocabulary lives.
FSM_VOCABULARY_SOURCE = "hk_rl_env.config.ObservationConfig.boss_fsm_vocab"

#: One-line statement of what must be supplied before training against a real boss.
FSM_VOCABULARY_BLOCKER = (
    "the boss FSM vocabulary is scene-specific and is not derivable from the project's "
    "authorised sources; ObservationConfig.boss_fsm_vocab ships as the placeholder "
    '("none",) and must be enumerated for the boss under test before training'
)


def fsm_vocabulary(config: ObservationConfig | None = None) -> tuple[str, ...]:
    """The authoritative FSM vocabulary for ``config`` (defaults to the shipped config)."""
    cfg = config or ObservationConfig()
    vocab = tuple(cfg.boss_fsm_vocab)
    validate_fsm_vocabulary(vocab)
    return vocab


def validate_fsm_vocabulary(vocab: Sequence[str]) -> None:
    """A vocabulary must be a non-empty tuple of unique, non-empty strings.

    This validates the *vocabulary*, not a value.  It cannot tell whether the list is
    complete -- that is the user's enumeration job -- but it rejects a malformed one.
    """
    if not isinstance(vocab, (tuple, list)):
        raise TypeError(f"fsm vocabulary must be a tuple or list, got {type(vocab).__name__}")
    if not vocab:
        raise ValueError("fsm vocabulary must not be empty")
    seen: set[str] = set()
    for token in vocab:
        if not isinstance(token, str):
            raise TypeError(f"fsm vocabulary entries must be strings, got {token!r}")
        if not token:
            raise ValueError("fsm vocabulary entries must be non-empty strings")
        if token in seen:
            raise ValueError(f"fsm vocabulary contains duplicate token {token!r}")
        seen.add(token)


def fsm_index(vocab: Sequence[str], token: str) -> int:
    """The stable index of ``token`` in ``vocab``.

    Raises :class:`ValueError` when the token is absent.  There is no default index: an
    unknown token is an error, never a fallback category.
    """
    validate_fsm_vocabulary(vocab)
    if token not in vocab:
        raise ValueError(
            f"fsm token {token!r} is not in the vocabulary {list(vocab)}; "
            f"{FSM_VOCABULARY_BLOCKER}"
        )
    return list(vocab).index(token)


def fsm_fingerprint(vocab: Iterable[str]) -> str:
    """A stable SHA-256 over the vocabulary and its order.

    Recorded in a model checkpoint so weights trained against one vocabulary are never
    loaded into a model whose FSM indices mean something else.
    """
    tokens = [str(token) for token in vocab]
    blob = json.dumps(tokens, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
