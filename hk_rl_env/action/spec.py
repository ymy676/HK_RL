"""Action definitions and semantics, kept separate from the transport.

The environment exposes a :class:`gymnasium.spaces.MultiBinary` action space over the
eight independent binary keys Hollow Knight's control scheme exposes plus one explicit
**noop** slot, in the order :data:`ACTION_BUTTONS`.  One action is therefore a
length-:data:`ACTION_DIM` (9) vector of ``0``/``1``, and a ``1`` means "hold this button
until a later action clears it".  The eight keys are the representation the authorised
reference project uses -- OC_STORM drives the game with the eight independent keys
``w``/``a``/``s``/``d``/``j``/``k``/``l``/``i`` through ``IndependentActionSpace`` -- so no
combination the game accepts is unrepresentable, unlike a hand-written discrete table.

The ninth slot, ``noop``, is **a mask, not a button**: when it is set, *nothing* is held,
whatever the other eight bits say (:func:`button_names` and the game-side receiver both
apply the same rule).  It gives "do nothing" a name the policy can select on purpose,
rather than only as an emergent all-zeros vector; an all-zeros vector is behaviourally the
same thing and is treated the same way downstream.

Nothing here knows how a command reaches the game -- that is the transport job
(:mod:`hk_rl_env.action.transports`).

Button tokens are semantic (``left``, ``jump``, ``attack``, ...).  How a token becomes
an actual game input is a game-side concern, so the environment never assumes a key
binding.  ``ActionConfig.button_bindings`` may supply one per instance; by default only
the four movement tokens are bound, because those are the only bindings the authorised
reference projects establish (OC_STORM sends the literal keys ``w``/``a``/``s``/``d``
for up/left/down/right -- see ``envs/hollow_knight/env_wrapper.py``).  OC_STORM also
sends ``j``/``k``/``l``/``i`` and its own code labels ``j`` as attack and ``i`` as
spell, but that is OC_STORM's custom keyboard remap for its rig rather than Hollow
Knight's own bindings, so adopting it here would bake one researcher's key layout into
the environment.  The tokens are therefore left unbound and pass through as-is, so a
receiver sees the intent and applies its own binding.

Only mechanics that exist in the original Hollow Knight are represented.  Nothing from
Silksong (clawline, silk skills, needle-throw variants, tools) appears here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ..config import ActionConfig

__all__ = [
    "ACTION_BUTTONS",
    "ACTION_DIM",
    "NOOP_BUTTON",
    "NOOP_INDEX",
    "MOVEMENT_BUTTONS",
    "COMBAT_BUTTONS",
    "DEFAULT_BUTTON_BINDINGS",
    "InvalidActionError",
    "ResolvedAction",
    "button_names",
    "bind_buttons",
    "is_attack_like",
    "resolve_action",
    "action_mask",
]


class InvalidActionError(ValueError):
    """Raised when an action is not a valid binary vector over the button set."""


#: The explicit "do nothing" slot.  Setting it holds no button at all, and it overrides
#: every other bit in the vector -- it is a mask, not a button.
NOOP_BUTTON = "noop"

#: The eight independent binary keys, then the noop mask, in bit order.  Index ``i`` of an
#: action vector is this token.  The order is the environment's own -- movement first, then
#: combat, then the mask -- and is documented rather than derived: OC_STORM's
#: ``w``/``a``/``s``/``d``/``j``/``k``/``l``/``i`` order would place jump/dash/attack/spell in
#: an order its own sources do not pin down.  The mask is last so the eight key bits keep
#: the indices they had before it existed.
ACTION_BUTTONS: tuple[str, ...] = (
    "left",
    "right",
    "up",
    "down",
    "jump",
    "dash",
    "attack",
    "spell",
    NOOP_BUTTON,
)

#: Bit index of :data:`NOOP_BUTTON` in one action vector.
NOOP_INDEX: int = ACTION_BUTTONS.index(NOOP_BUTTON)

#: Number of binary slots == the length of one action vector.
ACTION_DIM: int = len(ACTION_BUTTONS)

MOVEMENT_BUTTONS = ("left", "right", "up", "down")
COMBAT_BUTTONS = ("jump", "dash", "attack", "spell")

#: The only bindings the authorised sources establish.  See the module docstring.
DEFAULT_BUTTON_BINDINGS: dict[str, str] = {
    "up": "w",
    "left": "a",
    "down": "s",
    "right": "d",
}

#: Buttons whose presence makes an action "attack-like" (used by the reward penalty).
_ATTACK_LIKE = frozenset({"attack", "spell"})


def button_names(vector: Sequence[int]) -> tuple[str, ...]:
    """The button tokens ``vector`` holds, in :data:`ACTION_BUTTONS` order.

    The noop slot masks the rest: when it is set the result is empty, whatever other bits
    the vector carries.  ``noop`` itself is never returned -- it names the absence of a
    button, so a caller sees an empty held set rather than a button called "noop".
    """
    if len(vector) > NOOP_INDEX and vector[NOOP_INDEX]:
        return ()
    return tuple(token for token, bit in zip(ACTION_BUTTONS, vector, strict=False) if bit)


def bind_buttons(
    buttons: Sequence[str], bindings: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """Translate semantic buttons into game-side input names.

    Unbound tokens are returned as-is so a receiver can still see the intent.
    """
    table = dict(DEFAULT_BUTTON_BINDINGS)
    if bindings:
        table.update(bindings)
    return tuple(table.get(token, token) for token in buttons)


def is_attack_like(buttons: Sequence[str]) -> bool:
    """True when ``buttons`` include an attack or a spell (the reward-penalty rule)."""
    return any(token in _ATTACK_LIKE for token in buttons)


@dataclass(frozen=True)
class ResolvedAction:
    """One action vector, resolved into the buttons it holds."""

    vector: tuple[int, ...]
    buttons: tuple[str, ...]
    inputs: tuple[str, ...]

    @property
    def is_noop(self) -> bool:
        """True when the action holds nothing: no bit set, or the noop mask set."""
        return not self.buttons

    @property
    def name(self) -> str:
        """A stable, human-readable label: ``"noop"``, or the set tokens joined by ``+``."""
        return "+".join(self.buttons) if self.buttons else "noop"

    def as_dict(self) -> dict[str, object]:
        return {
            "action": list(self.vector),
            "buttons": list(self.buttons),
            "inputs": list(self.inputs),
            "name": self.name,
        }


def _as_binary_vector(action: object) -> tuple[int, ...]:
    """Coerce an action to a length-:data:`ACTION_DIM` tuple of ``0``/``1``.

    Accepts a list, tuple or numpy array (what ``MultiBinary.sample()`` and wrappers
    hand back).  Anything of the wrong length, holding a non-binary value, or not a
    sequence at all is rejected with :class:`InvalidActionError` rather than coerced.
    """
    if isinstance(action, (str, bytes, bytearray)) or isinstance(action, Mapping):
        raise InvalidActionError(
            f"action must be a sequence of {ACTION_DIM} 0/1 values, "
            f"got {type(action).__name__}"
        )
    try:
        values = list(action)  # type: ignore[arg-type]
    except TypeError as exc:
        raise InvalidActionError(
            f"action must be a sequence of {ACTION_DIM} 0/1 values, "
            f"got {type(action).__name__}"
        ) from exc

    if len(values) != ACTION_DIM:
        raise InvalidActionError(
            f"action must have {ACTION_DIM} entries, got {len(values)}"
        )

    out: list[int] = []
    for index, value in enumerate(values):
        if isinstance(value, bool):
            out.append(int(value))
            continue
        # A numpy scalar (np.int8/np.int64) exposes ``.item()`` and a () shape.
        if hasattr(value, "item") and getattr(value, "shape", ()) == ():
            value = value.item()
        if isinstance(value, int):
            bit = value
        elif isinstance(value, float) and value.is_integer():
            bit = int(value)
        else:
            raise InvalidActionError(f"action[{index}] must be 0 or 1, got {value!r}")
        if bit not in (0, 1):
            raise InvalidActionError(f"action[{index}] must be 0 or 1, got {bit}")
        out.append(bit)
    return tuple(out)


def resolve_action(
    action: object, config: ActionConfig | None = None
) -> ResolvedAction:
    """Validate an action vector and resolve it into buttons and inputs."""
    cfg = config or ActionConfig()
    vector = _as_binary_vector(action)
    buttons = button_names(vector)
    return ResolvedAction(
        vector=vector,
        buttons=buttons,
        inputs=bind_buttons(buttons, cfg.button_bindings),
    )


def action_mask(state=None, *, mask_unavailable: bool = False) -> list[int]:
    """An *action* mask: ``1`` where the button is currently selectable, one per bit.

    This is not an observation mask.  Observation masks mark padded entities
    (:mod:`hk_rl_env.observation.spec`); this marks selectable buttons, and the two must
    not be conflated.

    With ``mask_unavailable`` False (the default) every button is selectable and the mask
    is all ones.  When True, the dash bit requires ``player.can_dash`` and the spell bit
    requires soul.  Both rules are labelled UNVERIFIED: the soul cost of a spell is game
    knowledge, not something the authorised sources state, so this is opt-in.

    The noop slot is never masked: doing nothing is always available.
    """
    mask = [1] * ACTION_DIM
    if not mask_unavailable or state is None or state.player is None:
        return mask
    player = state.player
    if player.can_dash is False:
        mask[ACTION_BUTTONS.index("dash")] = 0
    if player.mp is not None and player.mp <= 0:
        mask[ACTION_BUTTONS.index("spell")] = 0
    mask[NOOP_INDEX] = 1
    return mask
