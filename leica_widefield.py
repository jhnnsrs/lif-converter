"""Leica metadata for camera systems: THUNDER imagers and DMi8 / DM6 widefield stands.

A widefield acquisition writes an ``ATLCameraSettingDefinition`` where a point scanner
writes an ``ATLConfocalSettingDefinition``, so `leica_metadata` already reads its
objective and channel descriptions. What it does not read is the camera side:

* LAS AF (older DM6000 / DMI6000 files): ``ScannerSettingRecord`` identifiers
  ``CameraName`` and ``WFC <n> ExposureTime`` / ``Gain`` / ``WaveLength`` /
  ``UserDefName`` (sic, sometimes ``UesrDefName``), per channel ``n`` — the names
  Bio-Formats' ``LIFReader`` reads.
* LAS X: ``WideFieldChannelConfigurator/WideFieldChannelInfo`` per channel, carrying the
  filter cube (``FluoCubeName``), contrasting method, exposure and wavelengths, and the
  camera on the setting definition. Bio-Formats does not read these, so every name below
  is looked up tolerantly and anything not found stays absent. A THUNDER with a K8 camera
  says more, per channel: which of its LEDs were on (``ILLEDActiveState<n>``), what its fast
  filter wheel had in the beam, and in ``IndividualCameraInfo`` the exposure, the gain and
  the wavelengths. Units are not assumed: an exposure is recorded as the text LAS X wrote,
  but for the K8's, whose frame stamps leave no unit but seconds.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace

from leica_legacy import scanner_records
from leica_metadata import (
    attr_float,
    attr_text,
    scan_definition,
    sequential_definitions,
)

WFC_RECORD = re.compile(r"^WFC\s*(\d+)\s*(\w+)$")


@dataclass(frozen=True)
class WidefieldChannel:
    cube: str | None = None
    contrasting_method: str | None = None
    exposure: str | None = None
    gain: float | None = None
    excitation_nm: float | None = None
    emission_nm: float | None = None
    # A wavelength LAS AF recorded without saying which side of the cube it is on.
    wavelength_nm: float | None = None
    name: str | None = None
    # The LEDs that were on: the wavelength each is sold as, and its share of full power.
    leds: tuple[tuple[float, float | None], ...] = ()
    # What the fast filter wheel had before the camera, by centre and width: "590/50".
    emission_filter: str | None = None
    exposure_s: float | None = None

    @property
    def emission_band_nm(self) -> tuple[float, float] | None:
        """What the filter's name says it lets through. Not where that would be the LED itself:
        the "642/80" beside a 635 nm LED is no centre and width."""
        match = re.fullmatch(r"(\d{3,4})/(\d{1,3})", self.emission_filter or "")
        if not match:
            return None
        centre, width = float(match[1]), float(match[2])
        low, high = centre - width / 2, centre + width / 2
        return None if any(low <= led <= high for led, _ in self.leds) else (low, high)

    @property
    def exposure_time(self) -> str | None:
        """The exposure as a duration, where the file gives its unit."""
        if self.exposure_s:
            return f"{self.exposure_s * 1e3:.6g} ms"
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(us|ms|s)\s*", self.exposure or "")
        return f"{match[1]} {match[2]}" if match else None


@dataclass(frozen=True)
class WidefieldSetting:
    camera: str | None = None
    binning: str | None = None
    #: One pixel of its sensor, in metres, and how many there are across and down.
    pixel_m: float | None = None
    size: tuple[int, int] | None = None
    # Every attribute on the definition that names computational clearing (THUNDER's
    # ICC / LVCC), verbatim: what it is called varies, that it was on does not.
    clearing: tuple[tuple[str, str], ...] = ()


def _pick_text(element: ET.Element | None, *names: str) -> str | None:
    for name in names:
        value = attr_text(element, name)
        if value is not None:
            return value
    return None


def _wavelength(element: ET.Element | None, *names: str) -> float | None:
    # A wavelength that is not one (0 for "none", -1 for "unset") stays absent.
    for name in names:
        value = attr_float(element, name)
        if value is not None and 200 <= value <= 2000:
            return value
    return None


def camera_definition(image_el: ET.Element) -> ET.Element | None:
    top = scan_definition(image_el)
    return top if top is not None and top.tag == "ATLCameraSettingDefinition" else None


def widefield_setting(image_el: ET.Element) -> WidefieldSetting | None:
    top = camera_definition(image_el)
    records = scanner_records(image_el)
    if top is None and "CameraName" not in records:
        return None
    camera = _pick_text(top, "CameraName", "CameraModel")
    if camera is None and top is not None:
        camera = next(
            (
                value
                for el in top.iter()
                if (value := _pick_text(el, "CameraName", "CameraModel"))
            ),
            None,
        )
    clearing = (
        tuple(
            (key, value)
            for el in top.iter()
            for key, value in el.attrib.items()
            if "clearing" in key.lower() and value.strip()
        )
        if top is not None
        else ()
    )
    return WidefieldSetting(
        camera=camera or records.get("CameraName"),
        binning=_pick_text(top, "Binning", "BinningName"),
        clearing=clearing,
        pixel_m=attr_float(top, "TheoCamSensorPixelSizeX") or None,
        size=_sensor(top),
    )


def _sensor(top: ET.Element | None) -> tuple[int, int] | None:
    """How many pixels the camera has, where it was read without binning."""
    found = {
        (attr_float(el, "xDim"), attr_float(el, "yDim"))
        for el in (top.iter("CameraFormat") if top is not None else ())
        if attr_float(el, "Binning") == 1
    }
    [(x, y)] = found if len(found) == 1 else [(None, None)]
    return (int(x), int(y)) if x and y else None


def _leds(info: ET.Element) -> tuple[tuple[float, float | None], ...]:
    out = []
    for n in range(int(attr_float(info, "ILLEDMaxUsedChannels") or 0)):
        nm = _wavelength(info, f"ILLEDWavelength{n}")
        percent = attr_float(info, f"ILLEDIntensity{n}")
        if nm and attr_text(info, f"ILLEDActiveState{n}") == "1":
            out.append((nm, percent / 100 if percent and 0 < percent <= 100 else None))
    return tuple(out)


def _fast_filter(info: ET.Element) -> str | None:
    names = {
        name
        for el in info.iter("FastFilterWheelChannelInfo")
        if (name := attr_text(el, "FastFilterWheelChannelInfo_Name"))
    }
    return names.pop() if len(names) == 1 else None


def _channel_infos(image_el: ET.Element, top: ET.Element) -> list[ET.Element]:
    """The setting of each channel, in order. Those of a sequential block each have their own
    definition; the last of these may be the autofocus's, which made no channel."""
    found = list(top.iter("WideFieldChannelInfo"))
    if found:
        return found
    return [
        info
        for step in sequential_definitions(image_el)
        for camera in step.findall("WideFieldChannelConfigurator")
        if attr_text(camera, "ThisIsHSAutofocusInstance") != "1"
        for info in camera.iter("WideFieldChannelInfo")
    ]


def _modern_channel(info: ET.Element) -> WidefieldChannel:
    """One channel, from its own record and that of the camera that took it."""
    cameras = [el for el in info.iter("IndividualCameraInfo") if attr_text(el, "Active") == "1"]
    camera = cameras[0] if len(cameras) == 1 else None
    channel = _described(info)
    if camera is None:
        return channel
    return replace(
        channel,
        exposure_s=attr_float(camera, "ExposureTime") or None,
        gain=attr_float(camera, "Gain") if channel.gain is None else channel.gain,
        excitation_nm=channel.excitation_nm or _wavelength(camera, "ExcitationWavelength"),
        emission_nm=channel.emission_nm or _wavelength(camera, "EmissionWavelength"),
    )


def _described(info: ET.Element) -> WidefieldChannel:
    return WidefieldChannel(
        cube=_pick_text(info, "FluoCubeName", "FilterCubeName", "CubeName"),
        contrasting_method=_pick_text(info, "ContrastingMethodName", "ContrastingMethod"),
        exposure=_pick_text(info, "ExposureTime", "Exposure"),
        gain=attr_float(info, "Gain"),
        excitation_nm=_wavelength(info, "ExcitationWavelength", "ExcitationWaveLength"),
        emission_nm=_wavelength(info, "EmissionWavelength", "EmissionWaveLength"),
        name=_pick_text(info, "UserDefName", "ChannelName"),
        leds=_leds(info),
        emission_filter=_fast_filter(info),
    )


def _legacy_channels(image_el: ET.Element) -> list[WidefieldChannel]:
    grouped: dict[int, dict[str, str]] = {}
    for identifier, variant in scanner_records(image_el).items():
        match = WFC_RECORD.match(identifier)
        if match:
            grouped.setdefault(int(match.group(1)), {})[match.group(2)] = variant
    channels = []
    for _, values in sorted(grouped.items()):
        record = ET.Element("record", values)
        channels.append(
            WidefieldChannel(
                exposure=values.get("ExposureTime"),
                gain=attr_float(record, "Gain"),
                wavelength_nm=_wavelength(record, "WaveLength"),
                name=values.get("UserDefName") or values.get("UesrDefName"),
            )
        )
    return channels


def widefield_channels(image_el: ET.Element, count: int) -> list[WidefieldChannel | None]:
    """One entry per channel, index-aligned only when the file lists exactly `count`.

    Anything else would say which cube recorded which channel without knowing.
    """
    top = camera_definition(image_el)
    found = [_modern_channel(info) for info in _channel_infos(image_el, top)] if top is not None else []
    if not found:
        found = _legacy_channels(image_el)
    if len(found) != count:
        return [None] * count
    return list(found)
