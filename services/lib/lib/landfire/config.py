"""LANDFIRE config: version registry, fuel-model code map, and LFPS contact email.

Single source of truth for which LANDFIRE data-product versions are
served and which one is the default. `api`'s per-product request schemas
build their version enums from this, and `griddle`'s fetch handlers pull
their default `version` argument from it, so the two services can't drift
apart.
"""

from __future__ import annotations

import os

from dotenv import find_dotenv, load_dotenv

# This module can be imported before lib.config, so load .env here too.
load_dotenv(find_dotenv(usecwd=True))

# Contact email logged for LANDFIRE Product Service
LANDFIRE_USER_EMAIL = os.getenv("LANDFIRE_USER_EMAIL")

LANDFIRE_VERSIONS: dict[str, dict[str, list[str] | str]] = {
    "fbfm13": {
        "available": ["2023", "2024"],
        "lfps_available": ["2025"],
        "default": "2024",
    },
    "fbfm40": {
        "available": ["2019", "2020", "2022", "2023", "2024"],
        "lfps_available": ["2025"],
        "default": "2024",
    },
    "fccs": {
        "available": ["2023"],
        "lfps_available": ["2025"],
        "default": "2023",
    },
    "canopy": {
        "available": ["2024"],
        "lfps_available": ["2025"],
        "default": "2024",
        "layers": ["chm", "cbd", "cbh", "cc"],
    },
    "annual_disturbance": {
        "lfps_available": ["2025"],
        "default": "2025",
    },
    "fdist": {
        "lfps_available": ["2024", "2025"],
        "default": "2025",
    },
    "fvt": {
        "lfps_available": ["2024"],
        "default": "2024",
    },
    "fvc": {
        "lfps_available": ["2024"],
        "default": "2024",
    },
    "fvh": {
        "lfps_available": ["2024"],
        "default": "2024",
    },
    "bps": {
        "lfps_available": ["2020"],
        "default": "2020",
    },
}

# Most LANDFIRE_VERSIONS registry keys match their LFPS catalog acronym once
# upper-cased (e.g. "fbfm40" -> "FBFM40"). LFPS_ACRONYM_OVERRIDES lists the
# exceptions, where the LFPS acronym isn't derivable from the registry key.
LFPS_ACRONYM_OVERRIDES: dict[str, str] = {
    "annual_disturbance": "LDist",
    "fdist": "FDist",
    "chm": "CH",
}


def lfps_acronym(product: str) -> str:
    """The acronym LFPS's live catalog uses for `product`.

    A grouped product (one with `layers`) is represented by its first layer.
    Returns the override from LFPS_ACRONYM_OVERRIDES if the product is
    listed there; otherwise returns `product.upper()`.
    """
    layers = LANDFIRE_VERSIONS.get(product, {}).get("layers")
    if layers:
        product = layers[0]
    return LFPS_ACRONYM_OVERRIDES.get(product, product.upper())


# LANDFIRE's Seasonal Fuels product publishes four windows across the
# year, listed here in calendar order: early spring (ES), spring (SP),
# summer (SU), and fall (FA). Ordering code relies on this order.
SEASON_CODES: tuple[str, ...] = ("ES", "SP", "SU", "FA")


def _validatable_versions(product: str) -> list[str]:
    """Staged versions, or the LFPS versions for products with no staged data."""
    info = LANDFIRE_VERSIONS[product]
    return info.get("available", info["lfps_available"])


class UnknownLandfireVersionError(ValueError):
    """Raised when a requested LANDFIRE version isn't available for a product."""

    def __init__(self, product: str, version: str):
        self.product = product
        self.version = version
        available = _validatable_versions(product)
        super().__init__(
            f"{version!r} is not an available LANDFIRE {product!r} version. "
            f"Available versions: {', '.join(available)}."
        )


def validate_landfire_version(product: str, version: str) -> str:
    """Validate that `version` is available for `product`; return it unchanged.

    Raises :class:`UnknownLandfireVersionError` for an unavailable version.
    """
    if version not in _validatable_versions(product):
        raise UnknownLandfireVersionError(product, version)
    return version


# Non-burnable LANDFIRE fuel model codes, shared across FBFM40/FBFM13.
NB_CODE_MAP: dict[str, int] = {
    "NB1": 91,  # Urban/developed
    "NB2": 92,  # Snow/ice
    "NB3": 93,  # Agriculture
    "NB8": 98,  # Water
    "NB9": 99,  # Bare ground
}


# FDist codes are 100 * D_TYPE + 10 * D_SEVERITY + D_TIME.
VALID_FDIST_CODES: frozenset[int] = frozenset(
    100 * d_type + 10 * severity + d_time
    for d_type in range(1, 8)
    for severity in range(1, 4)
    for d_time in range(1, 4)
)
