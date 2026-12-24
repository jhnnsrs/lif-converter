"""What Leica's data sheets say of the parts LAS X names, where the file does not.

A value stands here only with a document for exactly that part. It fills a gap, is marked
``ASSUMED`` with the document as its reason, and never replaces what the file says. Left out,
though it would be easy to guess: how long a STED laser's pulses are, how often a white light
laser pulses, and the working distance of objectives Leica no longer lists.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from mikro.api.schema import KnownBy, NominalBasisInput, SpectrumInput


@dataclass(frozen=True)
class Sheet:
    """What one document says of one part, under the names mikro has for it."""

    source: str
    says: Mapping[str, Any] = field(default_factory=dict)


def filled(known: Mapping[str, Any], sheet: Sheet | None) -> dict[str, Any]:
    """The nominal values the file states, and those only the sheet has, with their basis."""
    stated = {name: value for name, value in known.items() if value is not None}
    if sheet is None:
        return stated
    added = {name: value for name, value in sheet.says.items() if name not in stated}
    if not added:
        return stated
    basis = tuple(
        NominalBasisInput(of=_camel(name), known_by=KnownBy.ASSUMED, reason=sheet.source)
        for name in added
    )
    return {**stated, **added, "basis": basis}


def _camel(name: str) -> str:
    first, *rest = name.split("_")
    return first + "".join(each.title() for each in rest)


#: The free working distance in mm, by article number. One with a correction ring has several:
#: it is the one Leica gives.
_OBJECTIVES: Mapping[str, float] = {
    "11506343": 0.66,  # HC PL APO CS2 20x/0.75 IMM
    "11506346": 0.30,  # HC PL APO CS2 63x/1.20 WATER
    "11506350": 0.14,  # HC PL APO CS2 63x/1.40 OIL
    "11506414": 0.17,  # HC PL APO 40x/0.95 DRY
    "11506417": 0.30,  # HC PL APO CS2 93x/1.30 GLYC
}


def objective_sheet(number: str | None) -> Sheet | None:
    distance = _OBJECTIVES.get(number or "")
    if distance is None:
        return None
    return Sheet(
        f"Leica's objective finder, {number}", {"working_distance": f"{distance:g} mm"}
    )


#: What a white light laser can be tuned over, by how the system's name begins.
_WHITE_LIGHT: tuple[tuple[str, int, int, str], ...] = (
    ("TCS SP8", 470, 670, "Leica's flyer of the TCS SP8 X"),
    ("STELLARIS 8", 440, 790, "Leica's poster of the STELLARIS 8 scan head"),
)


def white_light_sheet(system: str | None, wavelength_nm: float) -> Sheet | None:
    """The sheet of the white light laser of this system; none where it was set to what that
    one cannot give. A STELLARIS 5 has another."""
    for name, low, high, source in _WHITE_LIGHT:
        if (system or "").upper().startswith(name) and low <= wavelength_nm <= high:
            return Sheet(source, {"tunable": SpectrumInput(min=f"{low} nm", max=f"{high} nm")})
    return None
