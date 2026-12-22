"""What one channel's light went through, from what LAS X wrote of it.

Only what the file states becomes an element, so a lamp it does not name is not there.
What every instrument of a design has besides belongs to that design's part.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import replace

from mikro.api.schema import (
    ApertureConfigInput,
    ChannelSpectrumInput,
    DetectorConfigInput,
    DetectorGateInput,
    FilterConfigInput,
    LightPathInput,
    LightRole,
    ObjectiveImmersion,
    ObjectiveNominalInput,
    PartIdentifierInput,
    PartScope,
    PathBeamSplitterInput,
    PathCameraInput,
    PathDetectorInput,
    PathFilterInput,
    PathLaserInput,
    PathObjectiveInput,
    PathPinholeInput,
    PathSampleInput,
    PathScannerInput,
    PathStageInput,
    ScannerConfigInput,
    SourceConfigInput,
    SourceNominalInput,
    SpectrumInput,
    StageConfigInput,
    StageStateInput,
    StatedPinholeInput,
)

from converter_metadata import PathBuilder, identifier, seconds, slug
from leica_metadata import (
    CARS,
    LaserLine,
    LeicaChannel,
    LeicaDetector,
    LeicaScan,
    nm,
    um,
)
from leica_widefield import WidefieldChannel, WidefieldSetting

EXCITATION, DEPLETION, EMISSION, ILLUMINATION = (
    LightRole.EXCITATION,
    LightRole.DEPLETION,
    LightRole.EMISSION,
    LightRole.ILLUMINATION,
)


def spectrum(channel: LeicaChannel) -> ChannelSpectrumInput | None:
    """What the channel excited and detected: the one line that excites, and the band."""
    camera = channel.widefield
    if isinstance(camera, WidefieldChannel):
        exciting, emission, band = [camera.excitation_nm], camera.emission_nm, None
    else:
        band = channel.detector.band_nm if channel.detector else None
        exciting = [line.wavelength_nm for line in channel.lines if not line.depletes]
        emission = sum(band) / 2 if band else channel.emission_nm
    excitation = exciting[0] if len(exciting) == 1 else None
    if excitation is None and emission is None:
        return None
    return ChannelSpectrumInput(
        excitation=nm(excitation),
        emission=nm(emission),
        detection=SpectrumInput(min=nm(band[0]), max=nm(band[1])) if band else None,
    )


# ---- What every path has ----


def _stage(path: PathBuilder, position: StageStateInput | None) -> str:
    return path.add(
        PathStageInput(
            id="stage",
            config=StageConfigInput(position=position) if position else None,
            holds=PathSampleInput(id="sample"),
        )
    )


def _objective(path: PathBuilder, scan: LeicaScan | None) -> str | None:
    if scan is None or not (
        scan.objective_name or scan.numerical_aperture or scan.magnification
    ):
        return None
    immersion = scan.immersion_kind
    return path.add(
        PathObjectiveInput(
            id="objective",
            label=scan.objective_name and " ".join(scan.objective_name.split()),
            identifiers=tuple(identifier(PartScope.PRODUCT, scan.objective_number))
            or None,
            nominal=ObjectiveNominalInput(
                magnification=scan.engraved_magnification,
                numerical_aperture=scan.numerical_aperture,
                immersion=immersion.value if immersion else None,
            ),
        )
    )


def _medium(scan: LeicaScan | None) -> str | None:
    immersion = scan.immersion_kind if scan else None
    if immersion in (None, ObjectiveImmersion.MULTI):
        return None  # made for several: which one it was in is not said
    return immersion.value.lower()


def image_path(
    scan: LeicaScan | None, position: StageStateInput | None
) -> LightPathInput | None:
    """What holds for the whole image, where no channel says more."""
    path = PathBuilder()
    objective = _objective(path, scan)
    if objective is None and position is None:
        return None
    path.way([_stage(path, position), objective], medium=_medium(scan))
    return path.path()


# ---- A point scanner ----


def _laser(path: PathBuilder, line: LaserLine) -> str:
    name = f"laser-{line.wavelength_nm:.4g}"
    again = sum(each.id.split(".")[0] == name for each in path.elements)
    wavelength = nm(line.wavelength_nm)
    intensity = line.intensity_percent
    return path.add(
        PathLaserInput(
            id=f"{name}.{again}" if again else name,
            label=line.laser_name or line.source,
            nominal=None if line.tunable else SourceNominalInput(wavelength=wavelength),
            config=SourceConfigInput(
                wavelength=wavelength if line.tunable else None,
                power=f"{line.power_w:.9g} W" if line.power_w else None,
                intensity=None
                if intensity is None
                else round(min(intensity / 100, 1), 6),
                repetition_rate=f"{line.repetition_hz / 1e6:.9g} MHz"
                if line.repetition_hz
                else None,
            ),
        )
    )


def _scanner(path: PathBuilder, scan: LeicaScan | None) -> str | None:
    if scan is None:
        return None
    averages = [n for n in (scan.line_average, scan.frame_average) if n is not None]
    direction = (scan.scan_direction or "").lower()
    config = ScannerConfigInput(
        zoom=scan.zoom or None,
        dwell_time=seconds(scan.pixel_dwell_time_s),
        averaging=int(averages[0] * averages[-1] if len(averages) > 1 else averages[0])
        if averages
        else None,
        bidirectional={"unidirectional": False, "bidirectional": True}.get(direction),
    )
    if not config.model_dump(exclude_none=True):
        return None
    return path.add(
        PathScannerInput(
            id="scanner",
            behaviour="leica/resonant" if scan.resonant else None,
            config=config,
        )
    )


def _splitter(
    path: PathBuilder, channel: LeicaChannel
) -> tuple[str | None, list[LaserLine]]:
    """The main beam splitter, and the lines it sends to the sample: an AOBS those it was
    set for, a dichroic all."""
    notched = [line for line in channel.lines if line.aobs_intensity is not None]
    if notched:
        return path.add(
            PathBeamSplitterInput(id="aobs", label="AOBS", behaviour="leica/aobs")
        ), notched
    if channel.beam_splitter:
        return path.add(
            PathBeamSplitterInput(id="beam-splitter", label=channel.beam_splitter)
        ), [line for line in channel.lines if not line.depletes]
    return None, []


def _detector(path: PathBuilder, detector: LeicaDetector) -> str:
    gate = detector.gate_s
    return path.add(
        PathDetectorInput(
            id="detector",
            label=detector.name or None,
            behaviour=f"leica/{slug(detector.model)}" if detector.model else None,
            identifiers=tuple(identifier(PartScope.UNIT, detector.vendor_serial))
            or None,
            config=DetectorConfigInput(
                gain=detector.gain,
                offset=detector.offset,
                gate=DetectorGateInput(
                    delay=seconds(gate[0]), width=seconds(gate[1] - gate[0])
                )
                if gate
                else None,
                dead_time=seconds(detector.dead_time_s),
                time_resolution=seconds(detector.time_resolution_s),
            ),
        )
    )


def confocal_path(
    channel: LeicaChannel,
    scan: LeicaScan | None,
    position: StageStateInput | None = None,
    identifiers: Sequence[PartIdentifierInput] = (),
) -> LightPathInput | None:
    """Lines → splitter → scanner → objective → sample, and back as far as the detector sits:
    behind the pinhole, beside the objective, or on the sample's other side."""
    path = PathBuilder()
    detector = channel.detector
    placement = detector.placement if detector else "descanned"
    medium = _medium(scan)

    splitter, split = _splitter(path, channel)
    scanner = _scanner(path, scan)
    objective = _objective(path, scan)
    stage = _stage(path, position)
    for line in channel.lines:
        role = EXCITATION
        if line.depletes:
            role = DEPLETION
        elif placement == "transmitted" and line.source_type != CARS:
            role = ILLUMINATION
        path.way(
            [
                _laser(path, line),
                splitter if line in split else None,
                scanner,
                objective,
                stage,
            ],
            role,
            medium=medium,
        )

    back: list[str | None] = [stage]
    if placement != "transmitted":
        back.append(objective)
    if placement == "descanned":
        back += [scanner, splitter]
        if channel.pinhole_m:
            back.append(
                path.add(
                    PathPinholeInput(
                        id="pinhole",
                        config=ApertureConfigInput(diameter=um(channel.pinhole_m)),
                    )
                )
            )
    if detector is not None:
        if detector.band_nm:
            low, high = detector.band_nm
            back.append(
                path.add(
                    PathFilterInput(
                        id="detection-band",
                        config=FilterConfigInput(
                            band=SpectrumInput(min=nm(low), max=nm(high))
                        ),
                    )
                )
            )
        back.append(_detector(path, detector))
    role = None
    if detector is not None:
        role = ILLUMINATION if placement == "transmitted" else EMISSION
    path.way(back, role, medium=medium)

    if len(path.elements) == 1:
        return None
    stated = []
    if channel.pinhole_m and channel.pinhole_airy and placement == "descanned":
        stated.append(
            StatedPinholeInput(
                pinhole="pinhole",
                airy=round(channel.pinhole_airy, 6),
                wavelength=nm(channel.airy_wavelength_nm or None),
            )
        )
    return path.path(identifiers, stated)


# ---- A camera ----


def widefield_path(
    channel: LeicaChannel,
    scan: LeicaScan | None,
    widefield: WidefieldSetting | None,
    position: StageStateInput | None = None,
    identifiers: Sequence[PartIdentifierInput] = (),
) -> LightPathInput | None:
    """Filter cube → objective → sample → objective → cube → camera. The file names no lamp."""
    path = PathBuilder()
    camera = (
        channel.widefield if isinstance(channel.widefield, WidefieldChannel) else None
    )
    medium = _medium(scan)
    cube = None
    if camera is not None and camera.cube:
        cube = path.add(
            PathFilterInput(
                id="filter-cube", label=camera.cube, behaviour="leica/filter-cube"
            )
        )
    objective = _objective(path, scan)
    name = widefield.camera if widefield else None
    gain = camera.gain if camera else None
    if cube is None and objective is None and name is None and gain is None:
        return None
    stage = _stage(path, position)
    binning = re.match(r"\s*(\d+)", (widefield.binning if widefield else None) or "")
    sensor = path.add(
        PathCameraInput(
            id="camera",
            label=name,
            config=DetectorConfigInput(
                gain=gain, binning=int(binning[1]) if binning else None
            ),
        )
    )
    method = (camera.contrasting_method if camera else None) or ""
    role = None
    if method.upper().startswith("FLUO"):
        role = EMISSION
        path.way([cube, objective, stage], EXCITATION, medium=medium)
    elif method:
        role = ILLUMINATION
    path.way([stage, objective, cube, sensor], role, medium=medium)
    return path.path(identifiers)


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
        _lifetime_channel(raw, detector, channels, index)
        for index, detector in enumerate(
            raw.findall("./Sequence/SequenceItem/Detectors/Detectors")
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
            replace(line, repetition_hz=rate) if rate and not line.depletes else line
            for line in channel.lines
        ),
    )
