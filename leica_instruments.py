"""Leica instrument models: which microscope recorded an image.

`leica_metadata` reads what LAS X wrote; this module decides what kind of instrument
wrote it. The family is read from the ``HardwareSetting`` attachment's ``SystemTypeName``
(``STELLARIS 5``), from the legacy ``SystemType`` scanner record on LAS AF files, and —
for widefield, first — from the setting definition being a camera one. Names are matched
loosely (case, spaces and dashes ignored). Anything not recognised is the generic
`LeicaInstrument`.

The model says two things: which way to read the light path (`light_path`: scanned, or
taken with a camera) and, for a point scanner Leica built as one design, which design it
is. That is an identifier on the path, so what every STELLARIS has inside is said once, on
its part, instead of drawn into each image.
What was set, and when, is put together in `leica_recording`.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

from mikro.api.schema import PartIdentifierInput, PartScope

from leica_legacy import (
    has_legacy_records,
    legacy_channels,
    legacy_scan,
    legacy_system_name,
)
from leica_metadata import (
    Bleach,
    LeicaAutofocus,
    LeicaChannel,
    LeicaScan,
    LeicaSystem,
    PowerLog,
    autofocus_runs,
    bleach_before,
    dimensions,
    leica_channels,
    leica_scan,
    leica_system,
    power_log,
    sequential_definitions,
    sequential_mode,
)
from leica_widefield import (
    WidefieldSetting,
    widefield_channels,
    widefield_setting,
)
from light_path import bleaching_light, confocal_light, image_light, widefield_light
from recorded import Light, identifier

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reading an image
# ---------------------------------------------------------------------------


def read_system(image_el: ET.Element) -> LeicaSystem | None:
    """The system, from the attachment or — on a LAS AF file — its scanner records."""
    system = leica_system(image_el)
    if system is not None and system.name is not None:
        return system
    legacy = legacy_system_name(image_el)
    if legacy is None:
        return system
    if system is None:
        return LeicaSystem(None, legacy, None, None, None)
    return dataclasses.replace(system, name=legacy)


def read_channels(image_el: ET.Element) -> list[LeicaChannel]:
    """`leica_channels`, completed from LAS AF records and camera settings where present.

    The completion reads layouts no real file has confirmed (see `leica_legacy`), so if
    it fails the channels stay as `leica_channels` read them: that costs the image its
    detectors, not its conversion.
    """
    channels = leica_channels(image_el)
    try:
        completed = legacy_channels(image_el, channels)
        cameras = widefield_channels(image_el, len(completed))
        return [
            dataclasses.replace(channel, widefield=camera) if camera is not None else channel
            for channel, camera in zip(completed, cameras)
        ]
    except Exception:
        logger.exception("Could not complete the channels from LAS AF or camera records")
        return channels


def normalised(name: str | None) -> str:
    """``TCS SP8 X`` → ``tcssp8x``: what the family tokens are matched against."""
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


# ---------------------------------------------------------------------------
# The models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LeicaInstrument:
    """An instrument model. This base is a point scanner; without tokens, the generic one."""

    key: str = "leica.confocal"
    tokens: tuple[str, ...] = ()

    def matches(self, system: LeicaSystem | None) -> bool:
        name = normalised(system.name if system else None)
        return bool(name) and any(token in name for token in self.tokens)

    def identifiers(
        self, system: LeicaSystem | None, scan: LeicaScan | None
    ) -> list[PartIdentifierInput]:
        """Which microscope it is: this one by its serial, the product, and the design."""
        return [
            *identifier(PartScope.UNIT, scan.system_serial_number if scan else None),
            *identifier(PartScope.PRODUCT, system.name if system else None),
            *identifier(PartScope.SCHEMATIC, self.key if self.tokens else None),
        ]

    def light(
        self,
        channel: LeicaChannel,
        system: LeicaSystem | None,
        scan: LeicaScan | None,
        widefield: WidefieldSetting | None = None,
        *,
        has_aobs: bool = False,
    ) -> Light | None:
        return confocal_light(
            channel, scan, self.identifiers(system, scan), has_aobs=has_aobs
        )


@dataclass(frozen=True)
class Widefield(LeicaInstrument):
    """A camera system: THUNDER imagers, DMi8 / DM6 widefield stands."""

    key: str = "leica.widefield"
    tokens: tuple[str, ...] = ("thunder", "dmi8", "dmi6000", "dm6", "dm4", "dm2500")

    def matches(self, system: LeicaSystem | None) -> bool:
        if system is None:
            return False
        source = (system.data_source or "").lower()
        return system.camera or "camera" in source or "wide" in source or super().matches(system)

    def identifiers(
        self, system: LeicaSystem | None, scan: LeicaScan | None
    ) -> list[PartIdentifierInput]:
        # A stand with a camera is no one design.
        return [each for each in super().identifiers(system, scan) if each.scope != PartScope.SCHEMATIC]

    def light(
        self,
        channel: LeicaChannel,
        system: LeicaSystem | None,
        scan: LeicaScan | None,
        widefield: WidefieldSetting | None = None,
        *,
        has_aobs: bool = False,
    ) -> Light | None:
        return widefield_light(channel, scan, widefield, self.identifiers(system, scan))


GENERIC = LeicaInstrument()
SP5 = LeicaInstrument("leica.tcs-sp5", ("sp5",))
# Widefield first: a camera definition decides whatever the system is called.
INSTRUMENTS: tuple[LeicaInstrument, ...] = (
    Widefield(),
    LeicaInstrument("leica.stellaris", ("stellaris",)),
    LeicaInstrument("leica.tcs-sp8", ("sp8",)),
    SP5,
)


def identify(system: LeicaSystem | None, legacy: bool = False) -> LeicaInstrument:
    """The model for this system; the generic one when nothing matches.

    `legacy` says the image has LAS AF records and no setting definition — an SP5 era
    file — which makes it an SP5 when its name does not say otherwise.
    """
    for instrument in INSTRUMENTS:
        if instrument.matches(system):
            return instrument
    if legacy:
        return SP5
    return GENERIC


# ---------------------------------------------------------------------------
# One image, read once
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LeicaAcquisition:
    """Everything one image says about the instrument, and the model that reads it."""

    instrument: LeicaInstrument
    system: LeicaSystem | None
    scan: LeicaScan | None
    widefield: WidefieldSetting | None
    #: When a sequential scan changed its setting (`leica_metadata.sequential_mode`).
    sequence: int | None = None
    #: Whether the file says that a scan was made in one go: all its detectors at once.
    at_once: bool = False
    #: The searches for the focus that ran, not those that were only set up.
    autofocus: LeicaAutofocus | None = None
    #: The bleaching right before it, by the FRAP wizard.
    bleach: Bleach | None = None
    #: What a laser was measured to give at each step of a wavelength scan.
    power_log: PowerLog | None = None

    @property
    def scanned(self) -> bool:
        return not isinstance(self.instrument, Widefield)

    def lights(self, channels: Sequence[LeicaChannel | None]) -> list[Light | None]:
        """What each channel's light went through, and how that was set."""
        aobs = has_aobs(channels)
        return [
            self.instrument.light(channel, self.system, self.scan, self.widefield, has_aobs=aobs)
            if channel is not None
            else None
            for channel in channels
        ]

    def bleaching(self, channels: Sequence[LeicaChannel | None]) -> Light | None:
        """What the bleaching before it shone."""
        if self.bleach is None or not self.scanned:
            return None
        return bleaching_light(
            self.bleach,
            self.scan,
            self.instrument.identifiers(self.system, self.scan),
            has_aobs=has_aobs(channels),
        )

    def image_light(self) -> Light:
        """The same of the whole image, where no channel names what it came through."""
        return image_light(self.scan, self.instrument.identifiers(self.system, self.scan))


def has_aobs(channels: Sequence[LeicaChannel | None]) -> bool:
    return any(
        line.aobs_intensity is not None
        for channel in channels
        if channel is not None
        for line in channel.lines
    )


def read_acquisition(image_el: ET.Element) -> LeicaAcquisition:
    """The image's instrument, read once. The parts read from unconfirmed layouts (LAS AF
    records, camera settings) degrade to absent rather than fail: the modern scan alone
    is what the converter had before there were models."""
    system = leica_system(image_el)
    scan = leica_scan(image_el)
    time = dimensions(image_el).get("T")
    legacy = False
    widefield = None
    try:
        system = read_system(image_el)
        if scan is None:
            scan = legacy_scan(image_el)
            legacy = scan is not None and has_legacy_records(image_el)
        widefield = widefield_setting(image_el)
    except Exception:
        logger.exception("Could not read the LAS AF or camera records")
    return LeicaAcquisition(
        instrument=identify(system, legacy),
        system=system,
        scan=scan,
        widefield=widefield,
        sequence=sequential_mode(image_el),
        at_once=scan is not None and not legacy and len(sequential_definitions(image_el)) < 2,
        autofocus=autofocus_runs(image_el),
        bleach=bleach_before(image_el, time.count) if time else None,
        power_log=power_log(image_el),
    )
