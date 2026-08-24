"""Configuration centralisée du logging pour tout le projet."""
from __future__ import annotations

import logging
import sys


def obtenir_logger(nom: str, niveau: int = logging.INFO) -> logging.Logger:
    """Retourne un logger configuré avec un format cohérent.

    Args:
        nom: nom du logger (généralement __name__ du module appelant).
        niveau: niveau de log (logging.INFO par défaut).

    Returns:
        Instance de logging.Logger prête à l'emploi.
    """
    logger = logging.getLogger(nom)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatteur = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatteur)
        logger.addHandler(handler)
        logger.setLevel(niveau)
    return logger
