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
its part, instead of drawn into each image. The rest of the identification rides on the
``microscope`` device: ``instrument-model``, ``family``, ``variant``, ``system-type``,
``model``, ``stand``.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from mikro.api.schema import (
    LightPathInput,
    OptikitStateInput,
    PartIdentifierInput,
    PartScope,
    StageStateInput,
)

from converter_metadata import device, devices, identifier, setting
from leica_legacy import (
    has_legacy_records,
    legacy_channels,
    legacy_scan,
    legacy_system_name,
)
from leica_metadata import (
    LeicaChannel,
    LeicaScan,
    LeicaSystem,
    channel_devices,
    leica_channels,
    leica_scan,
    leica_system,
    nm,
    scanner_device,
)
from leica_widefield import (
    WidefieldChannel,
    WidefieldSetting,
    widefield_channels,
    widefield_setting,
)
from light_path import confocal_path, spectrum, widefield_path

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
    family: str = "Leica"
    tokens: tuple[str, ...] = ()

    def matches(self, system: LeicaSystem | None) -> bool:
        name = normalised(system.name if system else None)
        return bool(name) and any(token in name for token in self.tokens)

    def variant(self, system: LeicaSystem | None) -> str | None:
        """What the system name says beyond the family: ``X`` of ``TCS SP8 X``."""
        if system is None or system.name is None:
            return None
        for token in self.tokens:
            pattern = r"[\s\-_]*".join(re.escape(c) for c in token)
            match = re.search(pattern, system.name, flags=re.IGNORECASE)
            if match:
                return system.name[match.end() :].strip(" -_") or None
        return None

    def identifiers(
        self, system: LeicaSystem | None, scan: LeicaScan | None
    ) -> list[PartIdentifierInput]:
        """Which microscope it is: this one by its serial, the product, and the design."""
        return [
            *identifier(PartScope.UNIT, scan.system_serial_number if scan else None),
            *identifier(PartScope.PRODUCT, system.name if system else None),
            *identifier(PartScope.SCHEMATIC, self.key if self.tokens else None),
        ]

    def identity(self, system: LeicaSystem | None, scan: LeicaScan | None):
        """The ``microscope`` device: what the instrument is, as the file names it.

        None for an image that records neither (a snapshot): naming a model for it
        would be the converter's guess, not the file's.
        """
        if system is None and scan is None:
            return None
        stand = scan.microscope_model if scan else None
        name = system.name if system else None
        return device(
            "microscope",
            "microscope",
            setting("manufacturer", string="Leica Microsystems"),
            setting("model", string=name or stand),
            setting("stand", string=stand if name else None),
            setting("serial-number", string=scan.system_serial_number if scan else None),
            setting("instrument-model", string=self.key),
            setting("family", string=self.family),
            setting("variant", string=self.variant(system)),
            setting(
                "system-type",
                number=float(system.system_type)
                if system and system.system_type is not None
                else None,
            ),
            setting("data-source", string=system.data_source if system else None),
            setting("inverted", flag=scan.is_inverted if scan else None),
            setting("sted-capable", flag=scan.can_do_sted if scan else None),
            setting("sted-active", flag=scan.sted_active if scan else None),
        )

    def devices(
        self,
        system: LeicaSystem | None,
        scan: LeicaScan | None,
        widefield: WidefieldSetting | None = None,
    ) -> list:
        return devices(self.identity(system, scan), scanner_device(scan))

    def channel_devices(self, channel: LeicaChannel) -> list:
        return channel_devices(channel)

    def channel_path(
        self,
        channel: LeicaChannel,
        system: LeicaSystem | None,
        scan: LeicaScan | None,
        widefield: WidefieldSetting | None = None,
        position: StageStateInput | None = None,
    ) -> LightPathInput | None:
        return confocal_path(channel, scan, position, self.identifiers(system, scan))


@dataclass(frozen=True)
class Widefield(LeicaInstrument):
    """A camera system: THUNDER imagers, DMi8 / DM6 widefield stands."""

    key: str = "leica.widefield"
    family: str = "Widefield"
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

    def devices(
        self,
        system: LeicaSystem | None,
        scan: LeicaScan | None,
        widefield: WidefieldSetting | None = None,
    ) -> list:
        return devices(
            self.identity(system, scan),
            device(
                "camera",
                "camera",
                *(
                    setting(f"computational-clearing-{key}", string=value)
                    for key, value in (widefield.clearing if widefield else ())
                ),
            ),
        )

    def channel_devices(self, channel: LeicaChannel) -> list:
        camera = channel.widefield if isinstance(channel.widefield, WidefieldChannel) else None
        return devices(
            *channel_devices(channel),
            device(
                f"camera-{channel.index}",
                "camera",
                setting("contrasting-method", string=camera.contrasting_method if camera else None),
                # As text: LAS X does not say in which unit.
                setting("exposure", string=camera.exposure if camera else None),
                setting("wavelength", quantity=nm(camera.wavelength_nm) if camera else None),
                setting("name", string=camera.name if camera else None),
            ),
        )

    def channel_path(
        self,
        channel: LeicaChannel,
        system: LeicaSystem | None,
        scan: LeicaScan | None,
        widefield: WidefieldSetting | None = None,
        position: StageStateInput | None = None,
    ) -> LightPathInput | None:
        return widefield_path(channel, scan, widefield, position, self.identifiers(system, scan))


GENERIC = LeicaInstrument()
SP5 = LeicaInstrument("leica.tcs-sp5", "TCS SP5", ("sp5",))
# Widefield first: a camera definition decides whatever the system is called.
INSTRUMENTS: tuple[LeicaInstrument, ...] = (
    Widefield(),
    LeicaInstrument("leica.stellaris", "STELLARIS", ("stellaris",)),
    LeicaInstrument("leica.tcs-sp8", "TCS SP8", ("sp8",)),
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

    def devices(self) -> list:
        return self.instrument.devices(self.system, self.scan, self.widefield)

    def channel_microscope(
        self,
        channel: LeicaChannel | None,
        position: StageStateInput | None = None,
        *,
        measured: LeicaChannel | None = None,
    ) -> OptikitStateInput | None:
        """The channel anchor's microscope state: its light path, and what no element holds.

        ``measured`` is the channel a calculated image's photons came through, where that
        is another image's (`light_path.lifetime_channels`)."""
        lit = measured or channel
        if lit is None:
            return None
        path = self.instrument.channel_path(lit, self.system, self.scan, self.widefield, position)
        set_ = self.instrument.channel_devices(channel) if channel is not None else []
        seen = spectrum(lit)
        if path is None and seen is None and not set_:
            return None
        return OptikitStateInput(light_path=path, channel=seen, devices=tuple(set_) or None)


def read_acquisition(image_el: ET.Element) -> LeicaAcquisition:
    """The image's instrument, read once. The parts read from unconfirmed layouts (LAS AF
    records, camera settings) degrade to absent rather than fail: the modern scan alone
    is what the converter had before there were models."""
    system = leica_system(image_el)
    scan = leica_scan(image_el)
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
    )
