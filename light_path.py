"""What one channel's light went through, from what LAS X wrote of it.

Only what the file states becomes an element, so a lamp it does not name is not there. Each says
what it did itself: a laser what it gave, the AOTF behind it how much of that it let through.
What every instrument of a design has besides belongs to that design's part.

The order they stand in is that of Leica's drawings of the SP8 and STELLARIS scan heads: only the
visible lines go through the AOBS, the UV, infrared and STED lasers join behind it. What a part is
sold as may be from its data sheet (`datasheets`).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import replace

from mikro.api.schema import (
    BeamSplitterInput,
    CameraInput,
    CameraNominalInput,
    ClaimKind,
    CustomInput,
    DetectorInput,
    DetectorMode,
    FilterInput,
    FilterNominalInput,
    LampInput,
    LaserInput,
    LightRole,
    ModulatorInput,
    ObjectiveImmersion,
    ObjectiveInput,
    ObjectiveNominalInput,
    PartIdentifierInput,
    PartScope,
    PathElementSubkind,
    PhasePlateInput,
    PinholeInput,
    ScannerInput,
    SourceNominalInput,
    SpectrumInput,
)

from datasheets import filled, objective_sheet, white_light_sheet
from leica_metadata import (
    BLOCKING,
    CARS,
    SUPERCONTINUUM,
    Bleach,
    LaserLine,
    LeicaChannel,
    LeicaDetector,
    LeicaScan,
    nm,
    um,
)
from leica_widefield import WidefieldChannel, WidefieldSetting
from recorded import (
    Light,
    PathBuilder,
    claim,
    identifier,
    seconds,
    slug,
    word,
)

EXCITATION, DEPLETION, EMISSION, ILLUMINATION, MANIPULATION = (
    LightRole.EXCITATION,
    LightRole.DEPLETION,
    LightRole.EMISSION,
    LightRole.ILLUMINATION,
    LightRole.MANIPULATION,
)


# ---- What every path has ----


def _objective(path: PathBuilder, scan: LeicaScan | None) -> str | None:
    if scan is None or not (
        scan.objective_name or scan.numerical_aperture or scan.magnification
    ):
        return None
    immersion = scan.immersion_kind
    return path.add(
        ObjectiveInput(
            id="objective",
            label=scan.objective_name and " ".join(scan.objective_name.split()),
            identifiers=tuple(identifier(PartScope.PRODUCT, scan.objective_number)),
            nominal=ObjectiveNominalInput(
                **filled(
                    {
                        "magnification": scan.engraved_magnification,
                        "numerical_aperture": scan.numerical_aperture,
                        "immersion": immersion.value if immersion else None,
                    },
                    objective_sheet(scan.objective_number),
                )
            ),
        ),
        # A percentage of its way, and no thickness of a coverslip.
        named={"MotCorrPosition": word(scan.collar)},
    )


def _medium(scan: LeicaScan | None) -> str | None:
    immersion = scan.immersion_kind if scan else None
    if immersion in (None, ObjectiveImmersion.MULTI):
        return None  # made for several: which one it was in is not said
    return immersion.value.lower()


def image_light(
    scan: LeicaScan | None, identifiers: Sequence[PartIdentifierInput] = ()
) -> Light:
    """What holds for the whole image, where no channel says more."""
    path = PathBuilder()
    _scanner(path, scan)
    path.way([path.sample(), _objective(path, scan)], medium=_medium(scan))
    return path.light(identifiers=identifiers)


# ---- A point scanner ----


#: What dims a laser, by what LAS X calls it.
_MODULATORS = {"AOTF": PathElementSubkind.AOM, "EOM": PathElementSubkind.EOM}


def _laser(path: PathBuilder, line: LaserLine, system: str | None) -> list[str]:
    """A laser line, and what stood in its beam alone: what dimmed it, what shaped it.

    An AOTF dims every line on its own, so it is a part per line, as the lines of a white light
    laser are.
    """
    name = f"laser-{line.wavelength_nm:.4g}"
    again = sum(each.id.split(".")[0] == name for each in path.elements)
    after = f".{again}" if again else ""
    wavelength = nm(line.wavelength_nm)
    let_through = line.intensity_percent
    # A tunable laser's wavelength is what it was set to, and no fact of the laser.
    nominal = filled(
        {"wavelength": None if line.tunable else wavelength},
        white_light_sheet(system, line.wavelength_nm)
        if line.source_type == SUPERCONTINUUM
        else None,
    )
    beam = [
        path.add(
            LaserInput(
                id=f"{name}{after}",
                label=line.laser_name or line.source,
                nominal=SourceNominalInput(**nominal) if nominal else None,
            ),
            wavelength=wavelength if line.tunable else None,
            power=f"{line.power_w:.9g} W" if line.power_w else None,
            intensity=round(line.output_share, 6) if line.output_share else None,
            named={"STEDDelayTimeOffset": seconds(line.delay_offset_s)},
        )
    ]
    if line.modulator and let_through is not None:
        beam.append(
            path.add(
                ModulatorInput(
                    id=f"{line.modulator.lower()}-{line.wavelength_nm:.4g}{after}",
                    label=line.modulator,
                    subkind=_MODULATORS.get(line.modulator),
                ),
                transmission=round(min(let_through / 100, 1), 6),
            )
        )
    if line.phase_plate:
        beam.append(
            path.add(
                PhasePlateInput(id=f"phase-plate{after}", label=line.phase_plate)
            )
        )
    return beam


def _scanner(path: PathBuilder, scan: LeicaScan | None) -> str | None:
    if scan is None:
        return None
    direction = (scan.scan_direction or "").lower()
    name = path.add(
        ScannerInput(
            id="scanner", behaviour="leica/resonant" if scan.resonant else None
        ),
        zoom=scan.zoom or None,
        bidirectional={"unidirectional": False, "bidirectional": True}.get(direction),
        named={
            "ScanSpeed": f"{scan.scan_speed:.9g} Hz" if scan.scan_speed else None,
            "RotatorAngle": scan.rotator_angle or None,
        },
    )
    if not path.set[name]:  # a stand's setting that says nothing of a scan
        path.elements.pop()
        del path.set[name]
        return None
    return name


def _splitter(
    path: PathBuilder, channel: LeicaChannel, has_aobs: bool
) -> tuple[str | None, list[LaserLine]]:
    """The main beam splitter, and the lines it sends to the sample: an AOBS those it was
    set for, a dichroic all. What comes back passes an AOBS whichever line it was."""
    notched = [line for line in channel.lines if line.aobs_intensity is not None]
    if notched or (
        has_aobs and channel.detector and channel.detector.placement == "descanned"
    ):
        return path.add(
            BeamSplitterInput(id="aobs", label="AOBS", behaviour="leica/aobs")
        ), notched
    if channel.beam_splitter:
        return path.add(
            BeamSplitterInput(id="beam-splitter", label=channel.beam_splitter)
        ), [line for line in channel.lines if not line.depletes]
    return None, []


#: What LAS X calls a detector's modes, and what it did in them.
_MODES = {
    "photoncounting": DetectorMode.COUNTING.value,
    "photonintegration": DetectorMode.INTEGRATING.value,
}


def _mode(detector: LeicaDetector) -> str | None:
    return _MODES.get(slug(detector.mode or "").replace("-", ""))


def counted_photons(channel: LeicaChannel) -> bool:
    """Whether a value of it is a number of photons. An average is none, nor is a count with
    an offset; accumulated lines and frames were added up, and are one still."""
    detector, averages = channel.detector, channel.averages
    return (
        detector is not None
        and _mode(detector) == DetectorMode.COUNTING.value
        # LAS X writes a zero as -0.0067, too.
        and abs(detector.offset or 0) < 0.05
        and averages is not None
        and averages.line == averages.frame == 1
    )


def _detector(path: PathBuilder, detector: LeicaDetector) -> str:
    mode = _mode(detector)
    return path.add(
        DetectorInput(
            id=slug(detector.name) or "detector",
            label=detector.name or None,
            behaviour=f"leica/{slug(detector.model)}" if detector.model else None,
            identifiers=tuple(identifier(PartScope.UNIT, detector.vendor_serial)),
        ),
        gain=detector.gain,
        offset=detector.offset,
        dead_time=seconds(detector.dead_time_s),
        time_resolution=seconds(detector.time_resolution_s),
        mode=word(mode),
        # What it is called where that does not say what it does.
        named=None if mode else {"AcquisitionModeName": word(detector.mode)},
    )


def _wheel(path: PathBuilder, wheel: str, name: str) -> str:
    """A filter wheel, and what it had in the beam."""
    held = None
    if BLOCKING.search(name):
        held = FilterInput(id=f"{slug(wheel)}-{slug(name)}", label=name)
    elif name != "Empty":
        held = CustomInput(
            id=f"{slug(name) or 'slot'}-content", label=name, custom_kind="unknown"
        )
    return path.changer(slug(wheel), name, held, label=wheel)


def confocal_light(
    channel: LeicaChannel,
    scan: LeicaScan | None,
    identifiers: Sequence[PartIdentifierInput] = (),
    *,
    has_aobs: bool = False,
    purpose: LightRole | None = None,
) -> Light | None:
    """Lines → splitter → scanner → objective → sample, and back as far as the detector sits:
    behind the pinhole, beside the objective, or on the sample's other side. Where the file
    names no detector, the way back is not known. ``has_aobs``: another channel was split by
    one. ``purpose``: what its lasers were for, where that is not to excite."""
    path = PathBuilder()
    detector = channel.detector
    if detector is None and not channel.lines:
        return None
    placement = detector.placement if detector else "descanned"
    medium = _medium(scan)
    system = next((i.value for i in identifiers if i.scope == PartScope.PRODUCT), None)

    splitter, split = _splitter(path, channel, has_aobs)
    scanner = _scanner(path, scan)
    objective = _objective(path, scan)
    sample = path.sample()
    for line in channel.lines:
        role = EXCITATION if purpose is None else purpose
        if line.depletes:
            role = DEPLETION
        elif placement == "transmitted" and line.source_type != CARS:
            role = ILLUMINATION
        path.way(
            [
                *_laser(path, line, system),
                splitter if line in split else None,
                scanner,
                objective,
                sample,
            ],
            role,
            medium=medium,
        )

    back: list[str | None] = [sample]
    if placement != "transmitted":
        back.append(objective)
    if placement == "descanned":
        back += [scanner, splitter]
        if channel.pinhole_m:
            back.append(
                path.add(
                    PinholeInput(id="pinhole"),
                    diameter=um(channel.pinhole_m),
                    **claim(
                        ClaimKind.PINHOLE_AIRY,
                        round(channel.pinhole_airy, 6) if channel.pinhole_airy else None,
                        of=nm(channel.airy_wavelength_nm or None),
                    ),
                )
            )
        # Behind the pinhole, where Leica's drawing of the scan head has its "Fluorifier disc".
        back += [_wheel(path, wheel, name) for wheel, name in channel.blocking]
    reader = None
    if detector is not None:
        reader = _detector(path, detector)
        if detector.band_nm:
            low, high = detector.band_nm
            back.append(
                path.add(
                    FilterInput(id=f"{reader}-band"),
                    band_min=nm(low),
                    band_max=nm(high),
                )
            )
        back.append(reader)
        role = ILLUMINATION if placement == "transmitted" else EMISSION
        path.way(back, role, medium=medium)

    return path.light(reader, identifiers)


def bleaching_light(
    bleach: Bleach,
    scan: LeicaScan | None,
    identifiers: Sequence[PartIdentifierInput] = (),
    *,
    has_aobs: bool,
) -> Light | None:
    """What a bleaching shone, on the way every laser of the microscope goes."""
    channel = LeicaChannel(
        index=0,
        lut=None,
        bits=None,
        dye=None,
        setting_name=None,
        detector=None,
        lines=bleach.lines,
        pinhole_m=None,
        pinhole_airy=None,
        window=None,
    )
    return confocal_light(channel, scan, identifiers, has_aobs=has_aobs, purpose=MANIPULATION)


# ---- A camera ----


def _lamps(path: PathBuilder, camera: WidefieldChannel | None) -> list[str]:
    return [
        path.add(
            LampInput(
                id=f"led-{nanometers:.4g}",
                label="LED",
                nominal=SourceNominalInput(wavelength=nm(nanometers), lamp_type="led"),
            ),
            intensity=None if share is None else round(share, 6),
        )
        for nanometers, share in (camera.leds if camera else ())
    ]


def _sensor(widefield: WidefieldSetting | None) -> CameraNominalInput | None:
    if widefield is None or not (widefield.pixel_m or widefield.size):
        return None
    width, height = widefield.size or (None, None)
    return CameraNominalInput(pixel_size=um(widefield.pixel_m), width=width, height=height)


def widefield_light(
    channel: LeicaChannel,
    scan: LeicaScan | None,
    widefield: WidefieldSetting | None,
    identifiers: Sequence[PartIdentifierInput] = (),
) -> Light | None:
    """LEDs → filter cube → objective → sample → objective → cube → filter wheel → camera. Any
    other lamp the file does not name."""
    path = PathBuilder()
    camera = (
        channel.widefield if isinstance(channel.widefield, WidefieldChannel) else None
    )
    medium = _medium(scan)
    cube = None
    if camera is not None and camera.cube:
        cube = path.add(
            FilterInput(
                id="filter-cube", label=camera.cube, behaviour="leica/filter-cube"
            )
        )
    objective = _objective(path, scan)
    name = widefield.camera if widefield else None
    gain = camera.gain if camera else None
    if cube is None and objective is None and name is None and gain is None:
        return None
    sample = path.sample()
    binning = re.match(r"\s*(\d+)", (widefield.binning if widefield else None) or "")
    sensor = path.add(
        CameraInput(id="camera", label=name, nominal=_sensor(widefield)),
        gain=gain,
        binning=int(binning[1]) if binning else None,
        # As written, where that does not say in what unit: with one it is the read's.
        named={
            "Exposure": word(camera.exposure)
            if camera and not camera.exposure_time
            else None
        },
    )
    method = (camera.contrasting_method if camera else None) or ""
    role = None
    if method.upper().startswith("FLUO"):
        role = EMISSION
        for lamp in _lamps(path, camera) or [None]:
            path.way([lamp, cube, objective, sample], EXCITATION, medium=medium)
    elif method:
        role = ILLUMINATION
    wheel = None
    if camera is not None and camera.emission_filter:
        band = camera.emission_band_nm
        wheel = path.add(
            FilterInput(
                id="emission-filter",
                label=camera.emission_filter,
                nominal=band
                and FilterNominalInput(bands=(SpectrumInput(min=nm(band[0]), max=nm(band[1])),)),
            )
        )
    path.way([sample, objective, cube, wheel, sensor], role, medium=medium)
    return path.light(sensor, identifiers)


# ---- A lifetime image ----


def lifetime_channels(
    raw_el: ET.Element, channels: Sequence[LeicaChannel]
) -> list[LeicaChannel]:
    """The channels a raw photon recording was made through, for the images LAS X calculated
    from it, which name no hardware of their own.

    ``channels`` are those of the image the recording belongs to; the header adds what only
    it measured. A detector that is none of theirs is known from the header alone.
    """
    raw = raw_el.find(".//SingleMoleculeDetection/Dataset/RawData")
    if raw is None:
        return []
    return [
        replace(_lifetime_channel(raw, detector, channels, index), step=step)
        for index, (step, detector) in enumerate(
            (step, detector)
            for step, item in enumerate(raw.findall("./Sequence/SequenceItem"))
            for detector in item.findall("./Detectors/Detectors")
        )
    ]


def _lifetime_channel(
    raw: ET.Element,
    detector_el: ET.Element,
    channels: Sequence[LeicaChannel],
    index: int,
) -> LeicaChannel:
    def number(element: ET.Element, name: str) -> float | None:
        try:
            return float(element.findtext(name) or "") or None
        except ValueError:
            return None

    name = (detector_el.findtext("Name") or "").strip()
    excitation, emission = (
        number(detector_el, "Excitation"),
        number(detector_el, "Emission"),
    )
    rate = number(detector_el, "LaserPulseFrequency") or number(
        raw, "LaserPulseFrequency"
    )
    line = LaserLine(excitation * 1e9, None, None) if excitation else None

    found = [c for c in channels if c.detector and c.detector.name == name]
    if len(found) > 1 and line is not None:  # one detector, read in several sequences
        found = [
            c
            for c in found
            if any(abs(x.wavelength_nm - line.wavelength_nm) < 0.5 for x in c.lines)
        ]
    if len(found) == 1:
        [channel] = found
    else:
        channel = LeicaChannel(
            index=index,
            lut=None,
            bits=None,
            dye=None,
            setting_name=None,
            detector=LeicaDetector(name, None, None, None, None, None, None),
            lines=(line,) if line else (),
            pinhole_m=None,
            pinhole_airy=None,
            window=None,
        )
    return replace(
        channel,
        emission_nm=emission * 1e9 if emission else None,
        detector=replace(
            channel.detector,
            dead_time_s=number(detector_el, "DeadTime"),
            time_resolution_s=number(raw, "ClockPeriod"),
        ),
        lines=tuple(
            replace(line, repetition_hz=rate, repetition_reason=None)
            if rate and not line.depletes
            else line
            for line in channel.lines
        ),
    )
