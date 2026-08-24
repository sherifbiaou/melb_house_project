"""Fixe les graines aléatoires (numpy, random, torch) pour la reproductibilité."""
from __future__ import annotations

import os
import random

import numpy as np


def fixer_graine(graine: int = 42) -> None:
    """Fixe toutes les graines aléatoires utilisées dans le projet.

    Args:
        graine: valeur de la graine (seed) à utiliser partout.
    """
    random.seed(graine)
    np.random.seed(graine)
    os.environ["PYTHONHASHSEED"] = str(graine)

    try:
        import torch

        torch.manual_seed(graine)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(graine)
    except ImportError:
        pass
