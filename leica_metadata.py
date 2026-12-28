"""Leica metadata: reading a LIF image's own XML into mikro inputs.

A LIF file is a UTF-16 XML header followed by raw memory blocks, and the header is
LAS X's own record of the acquisition — not a translation of it. Everything here walks
one image's ``Element`` (``LifImage.xml_element``) with plain ElementTree, so it can be
tested on a fragment of XML without a file, and so nothing passes through OME on the way.

Where the facts live, as checked against real files from an SP8 / STELLARIS:

* ``Data/Image/ImageDescription/Dimensions/DimensionDescription`` — one per axis
  (``DimID`` 1=X, 2=Y, 3=Z, 4=T, 10=M for the tiles of a tile scan). Lengths are in
  ``Unit`` (``m`` for a calibrated axis, ``Pixel`` for a snapshot), ``Length`` runs from
  the first element to the last, so the spacing is ``Length / (N - 1)``, and ``Origin``
  is the absolute position of the first element — the focus position for Z.
* ``…/Channels/ChannelDescription`` — one per channel: ``LUTName``, ``Resolution`` (bits),
  and ``ChannelProperty`` pairs naming the ``DetectorName``, the ``DyeName`` and the
  ``SequentialSettingIndex`` that recorded it. That last pair is the link from a channel
  to the hardware: see `leica_channels`.
* ``Attachment[@Name="HardwareSetting"]`` — the scan-wide ``ATL…SettingDefinition``
  (objective, pinhole, zoom, scan speed, averaging, stage), and under
  ``LDM_Block_Sequential/LDM_Block_Sequential_List`` one more per sequential setting,
  each with its active detectors, AOTF laser lines and spectral detection bands.
* ``Attachment[@Name="ViewerScaling"]`` — the display window LAS X last showed each
  channel in, as fractions of the full range.
* ``Attachment[@Name="TileScanInfo"]`` — the stage centre of every tile (read through
  ``LifImage.tilescan``, which parses the same element).

This module reads. What kind of microscope it is reading is decided in `leica_instruments`,
and what each channel's light went through is put together in `light_path`.

Absent facts stay absent, as in the OME converter: every reader here returns ``None``
for a missing or empty attribute, and a channel whose hardware link does not check out
carries only what its own ``ChannelDescription`` says.
"""

from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace

from mikro.api.schema import ObjectiveImmersion

from recorded import text

logger = logging.getLogger(__name__)

# Leica's dimension ids, as far as this converter reads them; λ is the emission scanned, Λ the
# excitation. Anything else (rotation, …) still reaches the array as an INDEX axis.
DIMENSION_LABEL = {1: "X", 2: "Y", 3: "Z", 4: "T", 5: "λ", 9: "Λ", 10: "M"}

# The LUT names LAS X ships, as the colour each draws a channel in. A user-defined LUT
# carries any other name, and has no colour this converter can claim — it falls through
# to the detection band, then to the palette.
LUT_RGB: dict[str, tuple[int, int, int]] = {
    "Gray": (255, 255, 255),
    "Grey": (255, 255, 255),
    "Red": (255, 0, 0),
    "Green": (0, 255, 0),
    "Blue": (0, 0, 255),
    "Cyan": (0, 255, 255),
    "Magenta": (255, 0, 255),
    "Yellow": (255, 255, 0),
}

# How Leica spells an immersion, in the objective's `Immersion` attribute and in its name.
LEICA_IMMERSION = {
    "OIL": ObjectiveImmersion.OIL,
    "WATER": ObjectiveImmersion.WATER,
    "W": ObjectiveImmersion.WATER,
    "GLYC": ObjectiveImmersion.GLYCEROL,
    "GLYCEROL": ObjectiveImmersion.GLYCEROL,
    "DRY": ObjectiveImmersion.AIR,
    "AIR": ObjectiveImmersion.AIR,
    "IMM": ObjectiveImmersion.MULTI,
}

# An AOTF line at this intensity or below is off. LAS X writes a closed line as zero, or
# as floating-point dust like 1.4e-16 — which is not a laser that fired.
LINE_OFF_PERCENT = 1e-6


# ---------------------------------------------------------------------------
# Attribute readers
# ---------------------------------------------------------------------------


def attr_text(element: ET.Element | None, name: str) -> str | None:
    if element is None:
        return None
    return text(element.get(name))


def attr_float(element: ET.Element | None, name: str) -> float | None:
    value = attr_text(element, name)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def attr_flag(element: ET.Element | None, name: str) -> bool | None:
    value = attr_text(element, name)
    if value is None:
        return None
    return value not in ("0", "false", "False")


def um(meters: float | None) -> str | None:
    """A length Leica wrote in metres, as a Length scalar string in micrometers."""
    if meters is None:
        return None
    # `:g` alone keeps six digits: a stage at 70668.645 um would lose its nanometres.
    return f"{meters * 1e6:.12g} um"


def nm(nanometers: float | None) -> str | None:
    """A wavelength Leica wrote in plain nanometres, as a Length scalar string."""
    if nanometers is None:
        return None
    return f"{nanometers:.10g} nm"


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------


IMPLAUSIBLE_SPACING_UM = 1e4


@dataclass(frozen=True)
class LeicaDimension:
    label: str
    count: int
    origin: float
    length: float
    unit: str

    @property
    def spacing_um(self) -> float | None:
        """Micrometers from one element to the next, or None when that is not a length.

        ``None`` for an axis in pixels (a snapshot), for a single element (there is no
        next one), and for a zero length — which is what Leica writes for an axis it did
        not calibrate rather than a claim that the elements coincide. The magnitude
        only: a z-stack recorded top-down has a negative ``Length``.

        Nor is it one at a centimetre and more: a phasor plot, and anything else that is no
        picture of the sample, says its pixels are 1 ``m`` apart.
        """
        if self.unit != "m" or self.count < 2 or self.length == 0:
            return None
        spacing = abs(self.length) / (self.count - 1) * 1e6
        return spacing if spacing < IMPLAUSIBLE_SPACING_UM else None


def dimensions(image_el: ET.Element) -> dict[str, LeicaDimension]:
    found: dict[str, LeicaDimension] = {}
    for dim in image_el.findall(
        "./Data/Image/ImageDescription/Dimensions/DimensionDescription"
    ):
        label = DIMENSION_LABEL.get(int(dim.get("DimID", "0")))
        if label is None or label in found:
            continue
        found[label] = LeicaDimension(
            label=label,
            count=int(dim.get("NumberOfElements", "1")),
            origin=attr_float(dim, "Origin") or 0.0,
            length=attr_float(dim, "Length") or 0.0,
            unit=dim.get("Unit", ""),
        )
    return found


# ---------------------------------------------------------------------------
# The scan
# ---------------------------------------------------------------------------


def hardware_setting(image_el: ET.Element) -> ET.Element | None:
    return image_el.find('./Data/Image/Attachment[@Name="HardwareSetting"]')


@dataclass(frozen=True)
class LeicaSystem:
    """Which instrument recorded the image, as the HardwareSetting attachment names it.

    ``name`` is the system (``STELLARIS 5``, ``TCS SP8 X``), not the stand: the stand is
    the scan's ``MicroscopeModel`` (``DMI8-CS``). ``camera`` says the setting definition
    is a camera one, which is what a widefield system writes whatever it is called.
    """

    system_type: int | None
    name: str | None
    data_source: str | None
    software: str | None
    hardware_server_version: str | None
    camera: bool = False


def leica_system(image_el: ET.Element) -> LeicaSystem | None:
    hardware = hardware_setting(image_el)
    if hardware is None:
        return None
    code = attr_float(hardware, "SystemType")
    top = scan_definition(image_el)
    return LeicaSystem(
        system_type=int(code) if code is not None and code.is_integer() else None,
        name=attr_text(hardware, "SystemTypeName"),
        data_source=attr_text(hardware, "DataSourceTypeName"),
        software=attr_text(hardware, "Software"),
        hardware_server_version=attr_text(hardware, "HardwareServerVersion"),
        camera=top is not None and top.tag == "ATLCameraSettingDefinition",
    )


def _is_setting_definition(element: ET.Element) -> bool:
    # ATLConfocalSettingDefinition on a point scanner, ATLCameraSettingDefinition on a
    # widefield stand: the same role under two names.
    return element.tag.startswith("ATL") and element.tag.endswith("SettingDefinition")


def scan_definition(image_el: ET.Element) -> ET.Element | None:
    """The scan-wide setting: what was true of the whole acquisition.

    A THUNDER writes an empty one that says ``SEE_SEQUENTIAL_BLOCK``: there it is the master of
    the sequential settings.
    """
    hardware = hardware_setting(image_el)
    if hardware is None:
        return None
    top = next((el for el in hardware if _is_setting_definition(el)), None)
    if top is None or top.find("SEE_SEQUENTIAL_BLOCK") is None:
        return top
    block = _sequential(hardware)
    master = None if block is None else block.find("./LDM_Block_Sequential_Master")
    return next((el for el in master if _is_setting_definition(el)), top) if master is not None else top


def _sequential(hardware: ET.Element) -> ET.Element | None:
    """The settings of a sequential acquisition; a camera's block has a name of its own."""
    scanned = hardware.find("./LDM_Block_Sequential")
    return scanned if scanned is not None else hardware.find("./LDM_Block_Widefield_Sequential")


def sequential_definitions(image_el: ET.Element) -> list[ET.Element]:
    """One setting per sequential step, in the order `SequentialSettingIndex` counts."""
    hardware = hardware_setting(image_el)
    if hardware is None:
        return []
    block = _sequential(hardware)
    listing = None if block is None else block.find("./LDM_Block_Sequential_List")
    if listing is None:
        return []
    return [el for el in listing if _is_setting_definition(el)]


#: `SequentialMode`: what the scan went through before it changed to the next setting.
BETWEEN_LINES, BETWEEN_FRAMES, BETWEEN_STACKS = 0, 1, 2


def sequential_mode(image_el: ET.Element) -> int | None:
    """When a sequential scan changed its setting; None for a scan in one go."""
    hardware = hardware_setting(image_el)
    if hardware is None or len(sequential_definitions(image_el)) < 2:
        return None
    mode = attr_float(hardware.find("./LDM_Block_Sequential"), "SequentialMode")
    return None if mode is None else int(mode)


@dataclass(frozen=True)
class Averages:
    """How often each line and frame was scanned for the one that was kept."""

    line: float | None = None
    line_accumulation: float | None = None
    frame: float | None = None
    frame_accumulation: float | None = None


def averages_of(setting_el: ET.Element | None, scan: Averages | None = None) -> Averages:
    """A setting's averages; where it says none, the scan's."""
    scan = scan or Averages()

    def said(name: str, else_: float | None) -> float | None:
        own = attr_float(setting_el, name)
        return else_ if own is None else own

    return Averages(
        line=said("LineAverage", scan.line),
        # Sic: LAS X writes the line one with an underscore.
        line_accumulation=said("Line_Accumulation", scan.line_accumulation),
        frame=said("FrameAverage", scan.frame),
        frame_accumulation=said("FrameAccumulation", scan.frame_accumulation),
    )


@dataclass(frozen=True)
class LeicaScan:
    """The scan-wide state, from the top setting definition."""

    microscope_model: str | None
    system_serial_number: str | None
    objective_name: str | None
    objective_number: str | None
    magnification: float | None
    numerical_aperture: float | None
    immersion: str | None
    refraction_index: float | None
    pinhole_m: float | None
    pinhole_airy: float | None
    zoom: float | None
    scan_speed: float | None
    scan_direction: str | None
    scan_mode: str | None
    pixel_dwell_time_s: float | None
    averages: Averages
    bit_size: float | None
    rotator_angle: float | None
    z_mode: str | None
    stage_x_m: float | None
    stage_y_m: float | None
    flip_x: bool | None
    flip_y: bool | None
    swap_xy: bool | None
    is_inverted: bool | None = None
    can_do_sted: bool | None = None
    sted_active: bool | None = None
    resonant: bool | None = None
    base_zoom: float | None = None
    # From one line to the next, averages and accumulations of it included.
    line_time_s: float | None = None
    # Where the objective's motorised correction collar stood, as LAS X writes it ("39.8 %").
    collar: str | None = None

    @property
    def engraved_magnification(self) -> float | None:
        """What the objective is sold as. `Magnification` moves with a motorised collar:
        97.65 on a 93x."""
        return magnification_of(self.objective_name) or self.magnification

    @property
    def immersion_kind(self) -> ObjectiveImmersion | None:
        if self.immersion:
            return LEICA_IMMERSION.get(self.immersion.upper())
        return None


def magnification_of(objective: str | None) -> float | None:
    # "HCX PL APO lambda blue 63.0x1.40 OIL UV", "HC PL APO 20x/0.70 IMM CORR"
    match = re.search(r"(\d+(?:\.\d+)?)\s*x", objective or "")
    return float(match.group(1)) if match else None


def recorded_stage_xy(top: ET.Element | None) -> tuple[float | None, float | None]:
    """The scan-wide stage position in metres, or ``(None, None)`` when none was recorded.

    LAS AF/X writes ``StagePosX="0" StagePosY="0" StagePosZ="0"`` on a system that does
    not read its stage out: in ``CFP synpo D #2 alt.lif`` every image carries exactly that,
    while its Z ``Origin`` is a real 24.3 mm and differs between images. A pair of exact
    zeros is that placeholder, not a position. Read as one, every image would be placed on
    top of every other, at a stage position the instrument never reported -- so it is
    unknown, and nothing is placed or stated from it.
    """
    x, y = attr_float(top, "StagePosX"), attr_float(top, "StagePosY")
    if x == 0.0 and y == 0.0:
        return None, None
    return x, y


def leica_scan(image_el: ET.Element) -> LeicaScan | None:
    top = scan_definition(image_el)
    if top is None:
        return None
    return LeicaScan(
        microscope_model=attr_text(top, "MicroscopeModel"),
        system_serial_number=attr_text(top, "SystemSerialNumber"),
        objective_name=attr_text(top, "ObjectiveName"),
        objective_number=attr_text(top, "ObjectiveNumber"),
        magnification=attr_float(top, "Magnification"),
        numerical_aperture=attr_float(top, "NumericalAperture"),
        immersion=attr_text(top, "Immersion"),
        refraction_index=attr_float(top, "RefractionIndex"),
        pinhole_m=attr_float(top, "Pinhole"),
        pinhole_airy=attr_float(top, "PinholeAiry"),
        zoom=attr_float(top, "Zoom"),
        scan_speed=attr_float(top, "ScanSpeed"),
        scan_direction=attr_text(top, "ScanDirectionXName"),
        scan_mode=attr_text(top, "ScanMode"),
        pixel_dwell_time_s=attr_float(top, "PixelDwellTime"),
        averages=averages_of(top),
        bit_size=attr_float(top, "BitSize"),
        rotator_angle=attr_float(top, "RotatorAngle"),
        z_mode=attr_text(top, "ZUseModeName"),
        stage_x_m=recorded_stage_xy(top)[0],
        stage_y_m=recorded_stage_xy(top)[1],
        flip_x=attr_flag(top, "FlipX"),
        flip_y=attr_flag(top, "FlipY"),
        swap_xy=attr_flag(top, "SwapXY"),
        is_inverted=attr_flag(top, "IsInverseMicroscopeModel"),
        can_do_sted=attr_flag(top, "CanDoSTED"),
        sted_active=attr_flag(top, "IsSTEDActive"),
        resonant=attr_flag(top, "IsResonantScanner"),
        base_zoom=attr_float(top, "BaseZoom"),
        line_time_s=attr_float(top, "LineTime") or None,
        collar=_collar(top),
    )


def _collar(top: ET.Element) -> str | None:
    position, unit = attr_text(top, "MotCorrPosition"), attr_text(top, "MotCorrUnit")
    return f"{position} {unit}" if position and unit else None


# ---------------------------------------------------------------------------
# Autofocus
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LeicaAutofocus:
    """The searches for the focus that ran for an image."""

    #: Where each found it, in metres; None for one that did not.
    found: tuple[float | None, ...]
    device: str | None = None  # what moved, e.g. "z-wide"
    system: str | None = None  # what searched, e.g. "AFC"
    range_m: float | None = None
    #: Which channels, times and positions it was set up for, in LAS X's own words.
    scope: tuple[str, ...] = ()


def autofocus_runs(image_el: ET.Element) -> LeicaAutofocus | None:
    """What `AutoFocusTracking` says ran. An `Autofocus-config` alone is only how it was set up:
    LAS X writes one for images that nothing was ever focused for."""
    tracking = next(
        (a for a in image_el.iter("Attachment") if a.get("Name") == "AutoFocusTracking"), None
    )
    runs = [] if tracking is None else tracking.findall("Run")
    if tracking is None or not runs:
        return None
    top = hardware_setting(image_el)
    config = None if top is None else next(top.iter("Autofocus-config"), None)
    words = (
        attr_text(config, name)
        for name in ("AFAnalyseTypeName", "WorkflowTimelapseName", "WorkflowXYName")
    )
    return LeicaAutofocus(
        found=tuple(
            attr_float(run, "FocusPos") if attr_flag(run, "Success") else None for run in runs
        ),
        device=attr_text(tracking, "ZDevice"),
        system=attr_text(config, "AFSubsystemName"),
        range_m=attr_float(config, "FocusRange") or None,
        scope=tuple(word for word in words if word),
    )


# ---------------------------------------------------------------------------
# What else ran, and what was made of it
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PowerLog:
    """What a laser that was tuned from step to step was measured to give, step by step."""

    laser: str
    wavelengths_nm: tuple[float, ...]
    power_w: tuple[float | None, ...]
    #: Of its second beam, which stays at one wavelength.
    fixed_w: tuple[float | None, ...]


def power_log(image_el: ET.Element) -> PowerLog | None:
    """The `LaserValues` attachment of a wavelength scan, where it has one entry per step."""
    log = image_el.find('./Data/Image/Attachment[@Name="LaserValues"]')
    lasers = [] if log is None else log.findall("Laser")
    if len(lasers) != 1:
        return None
    name = attr_text(lasers[0], "Name")
    steps = lasers[0].findall("./StagePosition/LaserValues")
    wavelengths = [attr_float(step, "Wavelength") for step in steps]
    if name is None or [attr_float(step, "Step") for step in steps] != list(range(len(steps))):
        return None  # several stage positions, or steps left out
    if not steps or not all(wavelengths):
        return None
    return PowerLog(
        name,
        tuple(w for w in wavelengths if w),
        tuple(attr_float(step, "Power") for step in steps),
        tuple(attr_float(step, "FixedLinePower") for step in steps),
    )


@dataclass(frozen=True)
class Bleach:
    """What the FRAP wizard did between the frames before an image and the image."""

    lines: tuple[LaserLine, ...]
    frames: int
    frame_s: float


def bleach_before(image_el: ET.Element, frames: int) -> Bleach | None:
    """The bleaching right before this image of ``frames`` frames, None for any other image.

    The FRAP wizard writes its whole plan into each of its images: so many frames before, so
    many that bleach, and those after. Which of them an image is, its frames say. A plan with
    several phases after the bleaching does not say which one came right after it.
    """
    plan = image_el.find("./Data/Image/Attachment/FRAPplus/Block_FRAP")
    if plan is None:
        return None
    phases = [
        (attr_float(phase, "FrameCount"), attr_float(phase, "Time"))
        for phase in plan.findall("./Block_FRAP_Time_List/Block_FRAP_Time_Info")
    ]
    if len(phases) != 3:
        return None
    (before, _), (count, each), (after, _) = phases
    info = plan.find("./Block_FRAP_Bleach_Info/LaserLineSettingArray")
    scan_el = scan_definition(image_el)
    lines = () if info is None or scan_el is None else _bleaching(info, scan_el)
    if after != frames or before == after or not count or not each or not lines:
        return None
    return Bleach(lines, int(count), each)


def was_processed(image_el: ET.Element) -> bool:
    """Whether LAS X says it calculated this image."""
    return image_el.find("./Data/Image/Attachment/ProcessingHistory") is not None


def calculated_from(image_el: ET.Element) -> str | None:
    """The `UniqueID` of the image LAS X calculated this one from by deconvolution."""
    history = image_el.find("./Data/Image/Attachment/ProcessingHistory")
    if history is None or not (attr_text(history, "ProcessingType") or "").startswith("Deconvolution"):
        return None
    sources = (attr_text(history, "SourceUniqueIDList") or "").split()
    return sources[0] if len(sources) == 1 else None


# ---------------------------------------------------------------------------
# Channels
# ---------------------------------------------------------------------------


# `LightSourceType`, where it says more than a colour.
MULTIPHOTON, SUPERCONTINUUM, STED, CARS = 3, 4, 5, 6
#: The lasers whose output is in watts where LAS X says so.
MEASURED = (MULTIPHOTON, STED, CARS)


@dataclass(frozen=True)
class LaserLine:
    wavelength_nm: float
    # How much of the laser its modulator let through.
    intensity_percent: float | None
    source: str | None
    # The AOBS setting for this line, where the AOBS is set for it at all. LAS X writes
    # -1 for a line the AOBS does not handle — on a STELLARIS, the 405 diode, which fires
    # with -1 while the white-light lines beside it carry 100. Those are the AOBS notches.
    aobs_intensity: float | None = None
    # The laser behind the line, from `LaserArray` ("WLL", "Diode 405").
    laser_name: str | None = None
    source_type: int | None = None
    repetition_hz: float | None = None
    # Why that is so, where the file states no rate but what it follows from.
    repetition_reason: str | None = None
    power_w: float | None = None
    # What the laser itself ran at, of what it can give, before the modulator.
    output_share: float | None = None
    # What dimmed it, as LAS X names it: "AOTF" or "EOM".
    modulator: str | None = None
    # What stood in a depletion beam to shape it ("Vortex 780").
    phase_plate: str | None = None
    # Of a pulsed depletion laser: what LAS X calls its STEDDelayTimeOffset, in seconds.
    # It does not say what from, so it is no time at which the pulse came.
    delay_offset_s: float | None = None

    @property
    def depletes(self) -> bool:
        return self.source_type == STED

    @property
    def tunable(self) -> bool:
        """Whether the wavelength was set rather than bought."""
        return self.source_type in (MULTIPHOTON, SUPERCONTINUUM, CARS)


@dataclass(frozen=True)
class LeicaDetector:
    name: str
    type: str | None
    gain: float | None
    offset: float | None
    mode: str | None
    dye: str | None
    band_nm: tuple[float, float] | None
    # Where the detector sits: "Internal" behind the pinhole (descanned), "TLD" behind
    # the sample (transmitted), "RLD"/"External" beside the objective (non-descanned).
    scan_type: str | None = None
    channel_number: int | None = None
    vendor_serial: str | None = None
    is_sted_detector: bool | None = None
    # When it counted within each laser period: (start, end) in seconds.
    gate_s: tuple[float, float] | None = None
    dead_time_s: float | None = None
    time_resolution_s: float | None = None

    @property
    def model(self) -> str | None:
        """``HyD S 1`` → ``HyD S``: its name without its position."""
        return re.sub(r"\s*\d+$", "", self.name or "").strip() or self.type

    @property
    def placement(self) -> str:
        """``descanned``, ``transmitted`` or ``non-descanned``."""
        kind = (self.scan_type or "").strip().lower()
        if kind == "tld":
            return "transmitted"
        if kind in ("rld", "external", "ndd", "nondescanned", "non-descanned"):
            return "non-descanned"
        return "descanned"


@dataclass(frozen=True)
class DisplayWindow:
    """A LAS X display window, as fractions of the channel's full range."""

    black: float
    white: float
    gamma: float | None

    @property
    def is_default(self) -> bool:
        # 0..1 at gamma 1 is what a window says when nobody set it.
        return self.black == 0.0 and self.white == 1.0 and self.gamma in (None, 1.0)


@dataclass(frozen=True)
class LeicaChannel:
    """One channel, joined to the hardware that recorded it where the file says which."""

    index: int
    lut: str | None
    bits: int | None
    dye: str | None
    setting_name: str | None
    detector: LeicaDetector | None
    lines: tuple[LaserLine, ...]
    pinhole_m: float | None
    pinhole_airy: float | None
    window: DisplayWindow | None
    # The main beam splitter where a filter wheel names one (TD 488/561/633, RSP 500):
    # what an SP5 or SP8 without an AOBS separates excitation from emission with.
    beam_splitter: str | None = None
    # The wavelength `pinhole_airy` was calculated for.
    airy_wavelength_nm: float | None = None
    # What the wheels before the detectors had in the beam, by the wheel, "Empty" included:
    # only those that kept a laser out of a detector, for this channel or another.
    blocking: tuple[tuple[str, str], ...] = ()
    # What the fluorophore emits at, where the file says so instead of a band.
    emission_nm: float | None = None
    # Which of the sequential settings recorded it, where the file says.
    step: int | None = None
    averages: Averages | None = None
    # A camera channel's own settings (leica_widefield.WidefieldChannel), or None.
    widefield: object | None = None

    @property
    def label(self) -> str | None:
        return self.dye or (self.detector.dye if self.detector else None)


def _strip_vendor(dye: str | None) -> str | None:
    # Leica's dye database names are "Leica/ALEXA 488"; the prefix is a namespace.
    return dye.removeprefix("Leica/") if dye else None


def _properties(channel_el: ET.Element) -> dict[str, str]:
    return {
        key: value
        for prop in channel_el.findall("./ChannelProperty")
        if (key := prop.findtext("Key")) and (value := prop.findtext("Value"))
    }


def _window(
    element: ET.Element | None, black: str, white: str, gamma: str
) -> DisplayWindow | None:
    if element is None:
        return None
    low, high = attr_float(element, black), attr_float(element, white)
    if low is None or high is None or high <= low:
        return None
    return DisplayWindow(low, high, attr_float(element, gamma))


def _active_detectors(setting_el: ET.Element) -> list[ET.Element]:
    return [
        detector
        for detector in setting_el.findall("./DetectorList/Detector")
        if detector.get("IsActive") == "1"
    ]


def _detector(setting_el: ET.Element, detector_el: ET.Element) -> LeicaDetector:
    band = None
    dye = attr_text(detector_el, "DyeName")
    # The spectral band is not on the detector but on the Spectro block, keyed by the
    # detector's `Channel` number — DetectionRangeBegin/End are something else (320/1
    # on every HyD checked).
    for multiband in setting_el.findall("./Spectro/MultiBand"):
        if multiband.get("Channel") == detector_el.get("Channel"):
            left = attr_float(multiband, "LeftWorld")
            right = attr_float(multiband, "RightWorld")
            if left is not None and right is not None and right > left:
                band = (left, right)
            # An SP8 names the dye with its band, not on the detector.
            dye = dye or attr_text(multiband, "DyeName")
            break
    channel = attr_float(detector_el, "Channel")
    return LeicaDetector(
        name=detector_el.get("Name", ""),
        type=attr_text(detector_el, "Type"),
        gain=attr_float(detector_el, "Gain"),
        offset=attr_float(detector_el, "Offset"),
        mode=attr_text(detector_el, "AcquisitionModeName"),
        dye=_strip_vendor(dye),
        band_nm=band,
        scan_type=attr_text(detector_el, "ScanType"),
        channel_number=int(channel) if channel is not None and channel.is_integer() else None,
        vendor_serial=attr_text(detector_el, "VendorSerial"),
        is_sted_detector=attr_flag(detector_el, "IsSTEDDetector"),
        gate_s=_gate(detector_el),
    )


def _gate(detector_el: ET.Element) -> tuple[float, float] | None:
    # LAS X writes the times of a gate that is off, too.
    if not attr_flag(detector_el, "IsTimeGateActivated"):
        return None
    start, end = (attr_float(detector_el, f"TimeGatePulse{which}") for which in ("Start", "End"))
    return (start * 1e-12, end * 1e-12) if start is not None and end and end > start else None


def _laser(
    setting_el: ET.Element, scan_el: ET.Element | None, source: str | None, wavelength: float
) -> ET.Element | None:
    """The laser a line is of. LAS X mostly writes the lasers of the scan alone, and not again
    with each of its steps."""
    # A source with one laser is that laser whatever its wavelength (the WLL says 0); a
    # source with several is the one at this line, or nobody.
    listed = setting_el.findall("./LaserArray/Laser")
    if not listed and scan_el is not None:
        listed = scan_el.findall("./LaserArray/Laser")
    lasers = [
        laser
        for laser in listed
        if source is not None and attr_text(laser, "LightSourceName") == source
    ]
    if len(lasers) == 1:
        return lasers[0]
    return next((laser for laser in lasers if attr_float(laser, "Wavelength") == wavelength), None)


def _repetition(aotf: ET.Element, laser: ET.Element | None) -> tuple[float | None, str | None]:
    """How often the laser fires, and why where that is worked out: a pulsed diode states it in Hz,
    a white light laser as its pulse picker's ratio, in MHz (the FLIM header beside a 40 measures
    39.01)."""
    if attr_flag(aotf, "CanDoPulseFreq"):
        return attr_float(aotf, "PulsFreq") or None, None
    ratio = attr_float(laser, "PulsePickerRatio")
    if not ratio:
        return None, None
    return ratio * 1e6, f"the laser's PulsePickerRatio of {ratio:g}, read as MHz"


def _output(laser: ET.Element | None) -> tuple[float | None, float | None]:
    """What the laser itself gave: its power in watts, and the share of what it can.

    `OutputPowerWatt` is only that of lasers that measure it. A white light laser writes its
    percentage there (85), an argon laser what follows from its dial, down to -11. One that was
    off when this was written down says nothing of what it gave when it was on.
    """
    if laser is None or attr_text(laser, "PowerState") == "Off":
        return None, None
    watts = attr_float(laser, "OutputPowerWatt") if _source_type(laser) in MEASURED else None
    share = attr_float(laser, "OutputPowerPercentage")
    return watts if watts and watts > 0 else None, share if share and 0 < share <= 1 else None


def _modulator(aotf: ET.Element) -> str:
    # Both are an `Aotf` element; only an EOM's says how it was optimised.
    return "AOTF" if aotf.get("IsEomOptimizedModeActive") is None else "EOM"


def _wheels(setting_el: ET.Element) -> dict[str, str]:
    """What each filter wheel had in the beam, by the wheel's name."""
    return {
        wheel: name
        for el in setting_el.findall("./FilterWheel/Wheel")
        if (wheel := attr_text(el, "FilterWheelName")) and (name := attr_text(el, "FilterName"))
    }


def _phase_plate(setting_el: ET.Element) -> str | None:
    """What shaped the depletion beam, where LAS X says which of its two ways it took."""
    wheels = _wheels(setting_el)
    way = wheels.get("STED Beam Selection", "").removeprefix("STED ")
    plate = wheels.get(f"STED Phase Filter {way}") if way else None
    return plate if plate and "vortex" in plate.lower() else None


#: A notch or an edge: "NF 488/561/633", "SMD1 NF 405/470", "MP1 SP 680".
BLOCKING = re.compile(r"\b(NF|SP) \d")


def _blocking(setting_el: ET.Element) -> tuple[tuple[str, str], ...]:
    """The two wheels before the detectors that hold what keeps laser light out."""
    return tuple(
        (wheel, name)
        for wheel, name in _wheels(setting_el).items()
        if wheel.startswith("Notch") or wheel == "Polarization FW"
    )


def _with_used_wheels(channels: list[LeicaChannel]) -> list[LeicaChannel]:
    """Without the wheels that kept no laser out of any channel."""
    used = {wheel for each in channels for wheel, name in each.blocking if BLOCKING.search(name)}
    return [
        replace(each, blocking=tuple(one for one in each.blocking if one[0] in used))
        for each in channels
    ]


def _source_type(element: ET.Element) -> int | None:
    code = attr_float(element, "LightSourceType")
    return None if code is None else int(code)


def _lines(
    setting_el: ET.Element, scan_el: ET.Element | None = None, log: PowerLog | None = None
) -> tuple[LaserLine, ...]:
    found = []
    for aotf in setting_el.findall("./AotfList/Aotf"):
        source = attr_text(aotf, "LightSourceName")
        for line in aotf.findall("./LaserLineSetting"):
            wavelength = attr_float(line, "LaserLine")
            intensity = attr_float(line, "IntensityDev")
            if wavelength and intensity is not None and intensity > LINE_OFF_PERCENT:
                aobs = attr_float(line, "AOBSIntensityDev")
                laser = _laser(setting_el, scan_el, source, wavelength)
                kind = _source_type(aotf)
                rate, reason = _repetition(aotf, laser)
                pulsed = kind == STED and attr_flag(laser, "CanDoPulsing")
                watts, share = _output(laser)
                found.append(
                    LaserLine(
                        wavelength,
                        intensity,
                        source,
                        aobs_intensity=aobs if aobs is not None and aobs >= 0 else None,
                        laser_name=attr_text(laser, "LaserName"),
                        source_type=kind,
                        repetition_hz=rate,
                        repetition_reason=reason,
                        power_w=watts,
                        output_share=share,
                        modulator=_modulator(aotf),
                        phase_plate=_phase_plate(setting_el) if kind == STED else None,
                        delay_offset_s=attr_float(setting_el, "STEDDelayTimeOffset") if pulsed else None,
                    )
                )
    if not any(line.depletes for line in found):
        found += _sted_lines(setting_el)
    return (*found, *_raman_lines(setting_el, log))


def _bleaching(lines_el: ET.Element, scan_el: ET.Element) -> tuple[LaserLine, ...]:
    """The lines of the FRAP wizard's bleaching. It names the light source of each by its
    `LightSourceType` alone; the scan's own record says which laser that is."""
    found = []
    for line in lines_el.findall("LaserLineSetting"):
        wavelength, intensity = attr_float(line, "LaserLine"), attr_float(line, "IntensityDev")
        if not wavelength or intensity is None or intensity <= LINE_OFF_PERCENT:
            continue
        kind = _source_type(line)
        aotf = next((el for el in scan_el.findall("./AotfList/Aotf") if _source_type(el) == kind), None)
        source = attr_text(aotf, "LightSourceName")
        laser = _laser(scan_el, None, source, wavelength)
        watts, share = _output(laser)
        aobs = attr_float(line, "AOBSIntensityDev")
        found.append(
            LaserLine(
                wavelength,
                intensity,
                source,
                aobs_intensity=aobs if aobs is not None and aobs >= 0 else None,
                laser_name=attr_text(laser, "LaserName"),
                source_type=kind,
                power_w=watts,
                output_share=share,
                modulator="AOTF" if aotf is None else _modulator(aotf),
            )
        )
    return tuple(found)


def _sted_lines(setting_el: ET.Element) -> list[LaserLine]:
    # Only on a setting that has STED on: a STELLARIS writes an empty depletion line (0)
    # into every setting whether it can deplete or not.
    if not attr_flag(setting_el, "IsSTEDActive"):
        return []
    return [
        LaserLine(wavelength, None, "STED", source_type=STED)
        for line in setting_el.findall("./STED_DepletionLine")
        if (wavelength := attr_float(line, "Wavelength"))
    ]


def _raman_lines(setting_el: ET.Element, log: PowerLog | None = None) -> list[LaserLine]:
    """The two beams of a CARS/SRS laser, which passes no AOTF: only its own record has them.

    That is how it stood when the setting was kept: for a wavelength scan at some wavelength,
    with its shutter closed. What was logged of it at every step says that it shone.
    """
    found = []
    for laser in setting_el.findall("./LaserArray/Laser"):
        if _source_type(laser) != CARS or attr_text(laser, "PowerState") != "On":
            continue
        logged = log is not None and log.laser == attr_text(laser, "LaserName")
        if not logged and not attr_flag(laser, "ShutterState"):
            continue
        tuned = attr_float(laser, "WavelengthDouble") or attr_float(laser, "Wavelength")
        for wavelength, power, share in (
            (
                log.wavelengths_nm[0] if logged and log else tuned,
                "OutputPowerWatt",
                "OutputPowerPercentage",
            ),
            (attr_float(laser, "PumpWavelength"), "PumpOutputPower", "PumpOutputPowerPercent"),
        ):
            if wavelength:
                found.append(
                    LaserLine(
                        wavelength,
                        None,
                        attr_text(laser, "LightSourceName"),
                        laser_name=attr_text(laser, "LaserName"),
                        source_type=CARS,
                        # Of a scan, only its log says it: this is of one step.
                        power_w=None if logged else attr_float(laser, power) or None,
                        output_share=None if logged else attr_float(laser, share) or None,
                    )
                )
    return found


# A wheel position is a beam splitter when the wheel or the filter says so. LAS AF/X
# name the main one "TD 488/561/633", "DD 488/561", "RSP 500", or the wheel
# "Beam Splitter"/"Excitation Beam Splitter".
BEAM_SPLITTER_WORDS = ("beam splitter", "beamsplitter", "dichroic")
# Not "SP": a short-pass filter is spelled that way too.
BEAM_SPLITTER_PREFIXES = ("TD ", "DD ", "RSP ")


def _beam_splitter(setting_el: ET.Element) -> str | None:
    for wheel in setting_el.findall("./FilterWheel/Wheel"):
        wheel_name = (attr_text(wheel, "FilterWheelName") or "").lower()
        filter_name = attr_text(wheel, "FilterName")
        if filter_name is None:
            continue
        if any(word in wheel_name for word in BEAM_SPLITTER_WORDS) or filter_name.startswith(
            BEAM_SPLITTER_PREFIXES
        ):
            return filter_name
    return None


def _pinhole(
    step: ET.Element | None, scan: ET.Element | None, detector: LeicaDetector | None, name: str
) -> float | None:
    """The pinhole a channel was read through: its step's, else the scan's, for LAS X writes a
    step's out only where it differs. Light that never went back to the scanner passed none."""
    own = attr_float(step, name)
    if own is not None or detector is None or detector.placement != "descanned":
        return own
    return attr_float(scan, name)


def leica_channels(image_el: ET.Element) -> list[LeicaChannel]:
    """One `LeicaChannel` per ``ChannelDescription``, in file order.

    The link to the hardware is the channel's own ``SequentialSettingIndex`` (which
    sequential setting recorded it — the scan-wide one when there are none) and
    ``DetectorName`` (which of that setting's active detectors). It is trusted only as
    far as it checks out: the detector has to exist, be active, and agree on the dye
    where both name one. A channel whose link fails carries no detector and no laser
    lines — a dataset described as recorded by the wrong detector is worse than one
    that does not say.

    Files without ``ChannelProperty`` links (older LAS AF) fall back to Leica's own
    convention, the i-th active detector across the sequential settings in order, and
    only when that count matches the channels exactly.
    """
    channel_els = image_el.findall(
        "./Data/Image/ImageDescription/Channels/ChannelDescription"
    )
    scan = scan_definition(image_el)
    steps = sequential_definitions(image_el) or ([scan] if scan is not None else [])

    scaling = image_el.findall(
        './Data/Image/Attachment[@Name="ViewerScaling"]/ChannelScalingInfo'
    )
    # Index-aligned only when there is one per channel: a single-channel image with four
    # scaling entries does not say which of them is its own.
    viewer = scaling if len(scaling) == len(channel_els) else []

    ordered = [(step, d) for step in steps for d in _active_detectors(step)]
    log = power_log(image_el)

    channels = []
    for index, channel_el in enumerate(channel_els):
        props = _properties(channel_el)
        dye = _strip_vendor(props.get("DyeName"))
        step = detector_el = None

        if "DetectorName" in props:
            try:
                step = steps[int(props.get("SequentialSettingIndex", "0"))]
            except (ValueError, IndexError):
                step = None
            if step is not None:
                detector_el = next(
                    (
                        d
                        for d in _active_detectors(step)
                        if d.get("Name") == props["DetectorName"]
                    ),
                    None,
                )
        elif len(ordered) == len(channel_els):
            step, detector_el = ordered[index]

        detector = _detector(step, detector_el) if detector_el is not None else None
        if detector is not None and dye and detector.dye and detector.dye != dye:
            logger.info(
                "Channel %s names dye %r but detector %s recorded %r; not attaching "
                "the detector.",
                index,
                dye,
                detector.name,
                detector.dye,
            )
            detector = None
        if detector is None:
            step = None

        window = _window(
            viewer[index] if viewer else None, "BlackValue", "WhiteValue", "GammaValue"
        )
        if window is None or window.is_default:
            window = _window(
                detector_el.find("./LutInfo") if detector is not None else None,
                "LutBlackValue",
                "LutWhiteValue",
                "LutGammaValue",
            )
        if window is not None and window.is_default:
            window = None

        resolution = attr_text(channel_el, "Resolution")
        channels.append(
            LeicaChannel(
                index=index,
                lut=attr_text(channel_el, "LUTName"),
                bits=int(resolution) if resolution and resolution.isdigit() else None,
                dye=dye,
                setting_name=attr_text(step, "UserSettingName"),
                detector=detector,
                lines=_lines(step, scan, log) if step is not None else (),
                pinhole_m=_pinhole(step, scan, detector, "Pinhole"),
                pinhole_airy=_pinhole(step, scan, detector, "PinholeAiry"),
                airy_wavelength_nm=_pinhole(
                    step, scan, detector, "EmissionWavelengthForPinholeAiryCalculation"
                ),
                window=window,
                beam_splitter=_beam_splitter(step) if step is not None else None,
                blocking=_blocking(step) if step is not None else (),
                step=steps.index(step) if step is not None else None,
                averages=averages_of(step, averages_of(scan)) if step is not None else None,
            )
        )
    return _with_used_wheels(channels)


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


def own_element(image_el: ET.Element) -> ET.Element:
    """The image's element without its ``Children``: what is true of this image alone.

    A folder element nests every image under it, so serialising one whole would copy its
    descendants' metadata into it — and a LIF's root folder holds the entire file.
    """
    copy = ET.Element(image_el.tag, image_el.attrib)
    copy.extend(child for child in image_el if child.tag != "Children")
    return copy


def image_record(
    file_name: str,
    file_id: str,
    path: str,
    unique_id: str | None,
    tile: int | None,
    image_el: ET.Element,
    **notes: str | None,
) -> str:
    """The image's XML element verbatim, as JSON: nothing LAS X recorded is lost to what
    this converter happens to read. ``notes``: what the converter had to assume of it."""
    return json.dumps(
        {
            "source_file": file_name,
            "source_file_id": file_id,
            "image_path": path,
            "unique_id": unique_id,
            "tile_index": tile,
            **{name: note for name, note in notes.items() if note is not None},
            "xml": ET.tostring(own_element(image_el), encoding="unicode"),
        }
    )
