"""Task-specific physics validation rules."""

from .move_pillbottle_pad import MovePillbottlePadRule
from .blocks_ranking_rgb import BlocksRankingRGBRule
from .stack_bowls_three import StackBowlsThreeRule


RULES = {
    "blocks_ranking_rgb": BlocksRankingRGBRule,
    "move_pillbottle_pad": MovePillbottlePadRule,
    "move_pillbottle_pad_enhanced": MovePillbottlePadRule,
    "stack_bowls_three": StackBowlsThreeRule,
}


def create_rule(task_name: str):
    try:
        return RULES[task_name]()
    except KeyError as exc:
        supported = ", ".join(sorted(RULES))
        raise ValueError(
            f"No physics validation rule for {task_name!r}; supported tasks: {supported}"
        ) from exc
