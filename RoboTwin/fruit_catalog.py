"""Fruit models shared by scene generation and asset preparation."""

import numpy as np


FRUIT_SPECIES = {
    "apple": (("035_apple", 0), ("035_apple", 1), ("103_fruit", 0)),
    "pear": (("103_fruit", 1),),
    "orange": (("103_fruit", 2),),
    "lemon": (("103_fruit", 3),),
    "pineapple": (("103_fruit", 4),),
    "peach": (("103_fruit", 5),),
    "strawberry": (("103_fruit", 6),),
}

# Upright visual mesh dimensions in metres (horizontal width and vertical height).
FRUIT_HEIGHT_M = {
    "apple": 0.0744,
    "pear": 0.0919,
    "orange": 0.0790,
    "lemon": 0.0530,
    "pineapple": 0.2239,
    "peach": 0.0628,
    "strawberry": 0.0261,
}

FRUIT_WIDTH_M = {
    "apple": 0.075,
    "pear": 0.060,
    "orange": 0.075,
    "lemon": 0.065,
    "pineapple": 0.110,
    "peach": 0.070,
    "strawberry": 0.035,
}


def sample_fruits(count):
    """Sample distinct species uniformly, then one model per species."""
    result = []
    for name in np.random.choice(list(FRUIT_SPECIES), size=count, replace=False):
        name = str(name)
        variants = FRUIT_SPECIES[name]
        model, model_id = variants[np.random.choice(len(variants))]
        result.append((name, model, model_id))
    return result
