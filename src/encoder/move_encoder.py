from __future__ import annotations
from typing import Union

import numpy as np
from numpy.typing import NDArray
from poke_env.battle import Battle, Pokemon, SideCondition
from poke_env.battle.pokemon_type import STANDARD_TYPES
from poke_env.battle.side_condition import SCREENS, HAZARDS
from poke_env.battle.stat import MOVABLE_STATS
from poke_env.calc import calculate_damage
from poke_env.data import GenData

from encoder.utils import (
    get_move_priority,
    is_hazard_remover,
    is_item_remover,
    pad_to_length,
    MAX_TEAM_SIZE,
)
from poke_env.battle.effect import Effect
from poke_env.battle.status import STATUS_STRINGS, STATUSES, Status
from poke_env.battle.move_category import MoveCategory
from poke_env.battle.move import Move

MOVE_CATEGORIES = (
    MoveCategory.PHYSICAL,
    MoveCategory.SPECIAL,
    MoveCategory.STATUS,
)

SIDE_CONDITIONS = HAZARDS + SCREENS + (SideCondition.TAILWIND,)

VOLATILE_STATUSES = (Effect.CONFUSION,)

BASE_FEATURES = ("ACCURACY", "TARGET")


MAX_BASE_POWER = 130

MOVE_DAMAGE_DIM = MAX_TEAM_SIZE * 2

CORE_FEATURES_DIM = len(BASE_FEATURES) + len(MOVE_CATEGORIES) + MOVE_DAMAGE_DIM
SECONDARY_EFFECTS_DIM = len(MOVABLE_STATS) * 2 + 6
ENCODED_MOVE_DIM = (
    CORE_FEATURES_DIM
    + len(STATUSES)
    + len(VOLATILE_STATUSES)
    + 1  # protect counter
    + SECONDARY_EFFECTS_DIM
)


class MoveEncoder:
    def __init__(self):
        pass

    @classmethod
    def encode_move(
        cls, move: Move, pkmn: Pokemon, battle: Battle
    ) -> NDArray[np.float32]:
        # Output shape: (ENCODED_MOVE_DIM,)
        return np.concatenate(
            [
                np.array([move.accuracy], dtype=np.float32),
                np.array([0.0 if move.target == "self" else 1.0], dtype=np.float32),
                cls._encode_category(move),
                cls._encode_self_stat_change(move),
                cls._encode_foe_stat_change(move),
                cls._encode_priority(move, battle),
                cls._encode_move_damage(move, pkmn, battle),
                cls._encode_item_remover(move),
                cls._encode_hazard_remover(move),
                cls._status_prob(move),
                cls._volatile_status_prob(move),
                cls._encode_secondary_effects(move),
            ]
        )

    @staticmethod
    def _encode_category(move: Move) -> NDArray[np.float32]:
        # Output shape: (len(MOVE_CATEGORIES),)
        return np.array(
            [1.0 if move.category == c else 0.0 for c in MOVE_CATEGORIES],
            dtype=np.float32,
        )

    @staticmethod
    def _encode_self_stat_change(move: Move) -> NDArray[np.float32]:
        # Output shape: (len(MOVABLE_STATS),)
        return (
            np.array(
                [move.boosts_self.get(s.name, 0) for s in MOVABLE_STATS],
                dtype=np.float32,
            )
            / 2.0
        )

    @staticmethod
    def _encode_foe_stat_change(move: Move) -> NDArray[np.float32]:
        # Output shape: (len(MOVABLE_STATS),)
        return (
            np.array(
                [move.boosts_target.get(s.name, 0) for s in MOVABLE_STATS],
                dtype=np.float32,
            )
            / 2.0
        )

    @staticmethod
    def _encode_priority(move: Move, battle: Battle) -> NDArray[np.float32]:
        # Output shape: (1,)
        return np.array([get_move_priority(move, battle)], dtype=np.float32)

    @staticmethod
    def _encode_move_damage(
        move: Move, attacker: Pokemon, battle: Battle
    ) -> NDArray[np.float32]:
        # Output shape: (MOVE_DAMAGE_DIM,)
        opponent_team = list(battle.opponent_team.values())
        result = np.empty(MOVE_DAMAGE_DIM, dtype=np.float32)

        for i, foe in enumerate(opponent_team):
            min_dmg, max_dmg = calculate_damage(
                attacker.identifier("p1"), foe.identifier("p2"), move, battle
            )
            result[i * 2] = min_dmg
            result[i * 2 + 1] = max_dmg

        return result

    @staticmethod
    def _encode_item_remover(move: Move) -> NDArray[np.float32]:
        # Output shape: (1,)
        return np.array([1.0 if is_item_remover(move) else 0.0], dtype=np.float32)

    def _encode_hazard_remover(move: Move) -> NDArray[np.float32]:
        # Output shape: (1,)
        return np.array([1.0 if is_hazard_remover(move) else 0.0], dtype=np.float32)

    @staticmethod
    def _status_prob(move: Move) -> NDArray[np.float32]:
        status, chance = None, 1.0
        if move.category == MoveCategory.STATUS:
            return np.array(
                [1.0 if s == move.status else 0.0 for s in STATUSES], dtype=np.float32
            )
        else:
            secs = move.secondary or []
            sts = next((s for s in secs if s.get("status") in STATUS_STRINGS), None)
            if sts:
                status = Status[sts["status"].upper()]  # could KeyError if mismatched
                chance = sts.get("chance", 100) / 100.0
            else:
                status = None
            return np.array(
                [chance if s == status else 0.0 for s in STATUSES], dtype=np.float32
            )

    @staticmethod
    def _volatile_status_prob(move: Move) -> NDArray[np.float32]:
        if move.volatile_status_chance:
            return np.array(
                [
                    (
                        move.volatile_status_chance.get("chance", 1.0)
                        if move.volatile_status_chance.get("effect") == s
                        else 0.0
                    )
                    for s in VOLATILE_STATUSES
                ],
                dtype=np.float32,
            )
        return np.array([0.0] * len(VOLATILE_STATUSES), dtype=np.float32)

    @staticmethod
    def _encode_secondary_effects(move: Move) -> NDArray[np.float32]:
        # Output shape: (SECONDARY_EFFECTS_DIM,)
        feats = (
            float(move.recoil),
            float(move.thaws_user),
            float(move.is_protect_counter),
            float(move.is_side_protect_move),
            float(move.self_switch),
            float(move.force_switch),
        )
        return np.array(
            feats,
            dtype=np.float32,
        )
