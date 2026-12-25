"""How the recording of an image is put together: what LAS X's own headers say of the order of
things (`tests/data/README.md`), and when each frame was taken."""

import datetime
import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np
import pytest
from mikro.api.schema import KnownBy

from leica_instruments import GENERIC, LeicaAcquisition, read_acquisition, read_channels
from leica_metadata import (
    LaserLine,
    LeicaChannel,
    LeicaDimension,
    _repetition,
    autofocus_runs,
    dimensions,
)
from leica_recording import frames_of, recorded


class Stamped:
    """What `frames_of` reads of a LIF image: its dimensions and frame stamps."""

    def __init__(self, sizes, stamps):
        self.dims = tuple(sizes)
        self.sizes = dict(sizes)
        self.timestamps = (
            None
            if stamps is None
            else np.datetime64("2026-03-19T17:00:00", "ms") + 1000 * np.array(stamps, dtype="timedelta64[ms]")
        )


PLANE = {"Y": 8, "X": 8}


def utc(second):
    return datetime.datetime(2026, 3, 19, 17, 0, second, tzinfo=datetime.UTC)


def text(value):
    if value is None:
        return None
    if value.kind == "LIST":
        return [round(number, 3) for number in value.numbers]
    if value.kind == "LINEAR":
        return f"{value.axis}: {value.start.to_pint_string()} + {value.step.to_pint_string()}"
    return value.quantity.to_pint_string() if value.quantity is not None else value.text


def outline(block, depth=0):
    """A recording, a line per block."""
    if block.kind == "LOOP":
        what = ",".join(cut.axis for cut in block.over) if block.over else f"{block.name} x{block.times}"
    elif block.kind == "HOLD":
        what = " ".join(setting.part for setting in block.settings)
    elif block.kind == "READ":
        what = f"{block.part} -> {[cut.start for cut in block.into or ()]}"
    else:
        what = ""
    order = f" {block.how.value}" if getattr(block, "how", None) else ""
    order += f" {block.combined.value}" if getattr(block, "combined", None) else ""
    lines = [f"{'  ' * depth}{block.kind}{what and f' {what}'}{order}"]
    for inner in getattr(block, "do", None) or ():
        lines += outline(inner, depth + 1)
    return lines


def find(block, kind):
    if block.kind == kind:
        yield block
    for inner in getattr(block, "do", None) or ():
        yield from find(inner, kind)


def of(image, channels=None, **more):
    acquisition = read_acquisition(image.xml_element)
    dims = [d.lower() if d in "TCZYX" else d for d in image.dims]
    return recorded(
        dims if "c" in dims else ["c", *dims],
        image,
        None,
        acquisition,
        channels or read_channels(image.xml_element),
        dimensions(image.xml_element),
        (1.0, 2.0),
        **more,
    )


# --- when ---------------------------------------------------------------------------------


def test_it_starts_with_its_first_frame_and_says_that_it_is_utc():
    frames = frames_of(Stamped({"C": 3, **PLANE}, [5, 1, 3]), None)
    assert frames.started_at == utc(1)
    assert frames.starts.tolist() == [4, 0, 2]


@pytest.mark.parametrize("stamps", [None, []])
def test_an_unstamped_image_has_no_start(stamps):
    assert frames_of(Stamped(PLANE, stamps), None).started_at is None


def test_a_tile_has_its_own_frames():
    image = Stamped({"M": 3, "T": 2, "C": 2, **PLANE}, [0, 1, 4, 5, 10, 11, 14, 15, 20, 21, 24, 25])
    frames = frames_of(image, 1)
    assert (frames.axes, frames.started_at) == (("t",), utc(10))
    assert frames.starts.tolist() == [[0, 1], [4, 5]]


def test_frames_that_cannot_be_told_apart_have_no_times_of_their_own():
    image = Stamped({"T": 3, "C": 2, **PLANE}, [0, 5])
    assert (frames_of(image, None).started_at, frames_of(image, None).starts) == (utc(0), None)
    assert frames_of(Stamped({"M": 3, **PLANE}, [0]), 1).started_at is None


def test_a_scan_changed_between_stacks_is_stamped_in_the_order_it_was_taken():
    image = Stamped({"Z": 3, "C": 2, **PLANE}, [0, 1, 2, 10, 11, 12])
    assert frames_of(image, None, stacks_in_turn=True).starts.tolist() == [[0, 10], [1, 11], [2, 12]]


def test_an_image_that_says_nothing_only_has_its_start():
    nothing = LeicaAcquisition(GENERIC, None, None, None)
    how = recorded(["c", "y", "x"], Stamped(PLANE, [3]), None, nothing, [None], {}, None)
    assert (how.recorded_with, how.recording, how.started_at) == (None, None, utc(3))


# --- the order of things --------------------------------------------------------------------


def test_a_pinhole_is_set_to_a_width_and_comes_to_airy_units(opened):
    [image, *_] = opened("13752242")
    held = of(image).recording
    [pinhole] = [part for part in held.settings if part.kind == "PINHOLE"]
    assert pinhole.diameter and not pinhole.named
    [claim] = [claim for claim in held.stated if claim.part == pinhole.part]
    assert (claim.kind.value, claim.value.number > 0) == ("PINHOLE_AIRY", True)


def test_settings_changed_between_lines_are_in_every_line(opened):
    [image, *_] = opened("13752242")
    assert outline(of(image).recording) == [
        "HOLD scanner stage pinhole",
        "  LOOP y IN_TURN",
        "    HOLD laser-488 aotf-488",
        "      LOOP line average x2 MEAN",
        "        LOOP x TOGETHER",
        "          READ hyd-smd-2 -> [0]",
        "          READ hyd-5 -> [1]",
        "          READ pmt-trans -> [2]",
        "    HOLD laser-590 aotf-590",
        "      LOOP line average x2 MEAN",
        "        LOOP x",
        "          READ hyd-smd-4 -> [3]",
    ]


def test_settings_changed_between_frames_each_have_their_own_lines_and_averages(opened):
    [image, *_] = opened("18851060")
    how = of(image).recording
    [_, _, first, *rest] = outline(how)
    assert outline(how)[1] == "  BLOCK IN_TURN"
    assert first == "    HOLD laser-405 aotf-405 notch-fw-2 pmt-1-band"
    assert rest[:3] == ["      LOOP y", "        LOOP x", "          READ pmt-1 -> [0]"]
    # The first was not accumulated, the others three times each.
    assert "\n".join(rest).count("line accumulation x3") == 3
    assert [text(step.at) for step in how.do[0].do] == ["0 s", "6.625 s", "11.722 s", "16.914 s"]
    assert how.do[0].do[1].at.known_by.value == "MEASURED"


def test_settings_changed_between_stacks_each_go_through_the_stack(opened):
    image = next(i for i in opened("6348568") if "Z" in i.dims)
    tree = outline(of(image).recording)
    assert tree[:4] == [
        "HOLD scanner objective stage",
        "  BLOCK IN_TURN",
        "    HOLD laser-488 aotf-488 pinhole notch-fw-2 polarization-fw hyd-smd-3-band",
        "      LOOP z",
    ]
    assert tree.count("      LOOP z") == 3


def test_a_gated_detector_reads_once_per_pulse(opened):
    [image, *_] = opened("6348568")
    how = of(image).recording
    [_, sted, _] = find(how, "READ")
    assert (text(sted.at), text(sted.duration)) == ("900 ps", "4.7 ns")
    pixels = [loop for loop in find(how, "LOOP") if loop.over and loop.over[0].axis == "x"]
    assert {text(loop.every) for loop in pixels} == {"781.25 ns"}
    # The depletion laser is only held where it shone.
    lasers = [[s.part for s in step.settings if s.kind == "LASER"] for step in how.do[0].do]
    assert lasers == [["laser-488"], ["laser-580", "laser-775"], ["laser-640", "laser-775"]]
    # Its delay as LAS X names it: no pulse is said to have come then.
    [delay] = next(s.named for s in how.do[0].do[1].settings if s.part == "laser-775")
    assert (delay.name, text(delay.value)) == ("STEDDelayTimeOffset", "300 ps")


def test_a_pulse_rate_that_was_worked_out_says_from_what(opened):
    laser = ET.fromstring('<Laser PulsePickerRatio="40" />')
    assert _repetition(ET.fromstring("<Aotf />"), laser) == (
        40e6,
        "the laser's PulsePickerRatio of 40, read as MHz",
    )
    diode = ET.fromstring('<Aotf CanDoPulseFreq="1" PulsFreq="20000000" />')
    assert _repetition(diode, laser) == (20e6, None)

    [image, *_] = opened("6348568")

    def rate(*lines):
        channels = read_channels(image.xml_element)
        pulsed = [
            replace(line, repetition_hz=hertz, repetition_reason=reason)
            for line, (hertz, reason) in zip(channels[1].lines, lines, strict=False)
        ]
        channels = [channels[0], replace(channels[1], lines=tuple(pulsed)), channels[2]]
        [every] = [
            loop.every
            for loop in find(of(image, channels).recording, "LOOP")
            if loop.name == "pulse" and loop.every
        ]
        return text(every), every.known_by, every.reason

    assert rate((40e6, "why")) == ("25 ns", KnownBy.INFERRED, "why")
    assert rate((40e6, "why"), (40e6, None)) == ("25 ns", None, None)


def test_a_stack_says_where_and_when_each_plane_was(opened):
    image = next(i for i in opened("25007720") if "Z" in i.dims)
    how = of(image).recording
    [stage] = [s for s in how.settings if s.kind == "STAGE"]
    assert text(stage.z) == "z: -195.7247 um + 5.00011333333 um".replace("um", "µm")
    [planes] = how.do
    assert (planes.over[0].axis, text(planes.starts)[:2]) == ("z", [0, 3.614])


def test_a_spectrum_moves_the_band_of_its_detector(opened):
    image = next(i for i in opened("25007720") if "λ" in i.dims)
    [band] = [s for s in of(image).recording.settings if s.kind == "FILTER"]
    assert (text(band.band_min), text(band.band_max)) == ("λ: 410 nm + 5 nm", "λ: 415 nm + 5 nm")


def test_a_scanned_laser_was_measured_at_each_of_its_steps(opened):
    image = next(i for i in opened("18692967") if "Λ" in i.dims)
    how = of(image)
    assert how.stated is None
    tuned, fixed = [s for s in how.recording.settings if s.kind == "LASER"]
    assert text(tuned.wavelength).startswith("Λ: 787.85")
    assert (tuned.power.axes, tuned.power.unit, tuned.power.known_by) == (("Λ",), "W", KnownBy.MEASURED)
    assert (len(tuned.power.numbers), text(tuned.power)[:2], text(fixed.power)[:2]) == (27, [0.155, 0.149], [0.301, 0.301])


def test_a_spectrum_of_a_laser_that_is_not_named_is_what_the_file_claims(opened):
    image = next(i for i in opened("18692967") if "Λ" in i.dims)
    channels = [replace(channel, lines=()) for channel in read_channels(image.xml_element)]
    how = of(image, channels)
    assert [(claim.name, claim.value.axis) for claim in how.stated] == [("Excitation wavelength", "Λ")]


def test_an_led_an_exposure_and_a_filter_wheel_are_each_channels_own(opened):
    [image, *_] = opened("18886230")
    how = of(image)
    lamps = [e for e in how.recorded_with.elements if e.kind == "LAMP"]
    assert [e.id for e in lamps] == ["led-390", "led-475", "led-555", "led-635"]
    lit = [s for hold in find(how.recording, "HOLD") for s in hold.settings if s.kind == "LAMP"]
    assert [(s.part, s.intensity.number) for s in lit] == [
        ("led-390", 0.37), ("led-475", 0.2), ("led-555", 0.2), ("led-635", 0.1),
    ]
    reads = list(find(how.recording, "READ"))
    assert [text(read.duration) for read in reads] == ["70 ms", "200 ms", "150 ms", "250 ms"]
    assert reads[0].duration.known_by == KnownBy.INFERRED
    [wheel] = [e for e in how.recorded_with.elements if e.kind == "CHANGER"]
    inside = {e.id: e.nominal for e in how.recorded_with.elements if e.kind == "FILTER"}
    bands = [inside[slot.holds] and inside[slot.holds].bands[0] for slot in wheel.slots]
    assert [slot.name for slot in wheel.slots] == ["460/80", "535/70", "590/50", "642/80"]
    assert bands[0].min.to_pint_string() == "420 nm"
    assert bands[3] is None  # it would let its own LED through


def test_a_camera_takes_one_channel_after_the_other_through_its_cubes(opened):
    [image, *_] = opened("7225975")
    how = of(image)
    [cubes] = [e for e in how.recorded_with.elements if e.kind == "CHANGER"]
    assert [slot.name for slot in cubes.slots] == ["DAP", "GFP", "TXR", "Y5"]
    reads = list(find(how.recording, "READ"))
    assert {read.gives for read in reads} == {("y", "x")}
    changed = [text(s.slot) for hold in find(how.recording, "HOLD") for s in hold.settings if s.kind == "CHANGER"]
    assert changed == ["DAP", "GFP", "TXR", "Y5"]
    assert [(claim.name, text(claim.value)) for claim in how.stated] == [("Emission wavelength", [550, 525, 624, 700])]


def test_a_merged_image_was_recorded_tile_by_tile(opened):
    [image, *_] = opened("13752242")
    scan = Stamped({"M": 6, "C": 4, **PLANE}, range(24))
    how = of(image, merge_of=scan)
    assert how.started_at == utc(0)
    assert outline(how.recording)[1] == "  LOOP tile x6"
    # The stage was at each tile's place, not at the middle of them.
    assert "stage" not in [s.part for s in how.recording.settings]


# --- the focus ----------------------------------------------------------------------------


def focused(runs, config='<Autofocus-config FocusRange="1e-05" AFSubsystemName="AFC" />'):
    element = ET.fromstring(
        '<Element><Data><Image><Attachment Name="HardwareSetting">'
        f"<ATLCameraSettingDefinition>{config}</ATLCameraSettingDefinition></Attachment>"
        f'<Attachment Name="AutoFocusTracking" ZDevice="z-wide">{runs}</Attachment>'
        "</Image></Data></Element>"
    )
    nothing = LeicaAcquisition(GENERIC, None, None, None, autofocus=autofocus_runs(element))
    z = {"Z": LeicaDimension("Z", 1, 0.0009, 0.0, "m")}
    return recorded(["c", "y", "x"], Stamped(PLANE, [3]), None, nothing, [None], z, None)


def test_a_search_for_the_focus_is_a_routine_before_the_data():
    recording = focused('<Run Success="1" FocusPos="0.000909711" />').recording
    routine, data = recording.do
    assert (recording.how.value, routine.name, routine.parts) == ("IN_TURN", "Autofocus", ("stage",))
    assert text(routine.found[0].z) == "909.711 µm"
    assert routine.description == (
        "LAS X searched for the focus with AFC by moving z-wide over a range of 10 um."
    )
    # What it found is not where the stage was.
    assert (data.kind, text(data.settings[0].z)) == ("HOLD", "900 µm")
    assert text(data.at) == "0 s"


def test_a_search_that_failed_found_nothing():
    [routine, _] = focused('<Run Success="0" FocusPos="0" />').recording.do
    assert routine.found is None
    assert routine.description.endswith("It found none.")


def test_of_several_searches_it_is_not_said_when_each_was():
    recording = focused('<Run Success="1" FocusPos="0.0009" /><Run Success="0" />').recording
    [routine, _] = recording.do
    assert (recording.how.value, routine.found) == ("UNKNOWN", None)
    assert "2 times" in routine.description
    assert "1 of them found none" in routine.description


def test_a_search_that_was_only_set_up_is_not_recorded():
    assert focused("").recording.kind == "HOLD"


# --- a bleaching, and the time of a line --------------------------------------------------


def frap(frames, *, phases=((5, 1.29), (3, 1.29), (60, 2)), averaged=1):
    """An image of the FRAP wizard: ``frames`` frames, out of a plan of these phases."""
    times = "".join(f'<Block_FRAP_Time_Info FrameCount="{n}" Time="{each}" />' for n, each in phases)
    lasers = '''<LaserArray><Laser LaserName="OPSL 488" LightSourceName="Visible" LightSourceType="0"
        PowerState="On" Wavelength="488" /></LaserArray>'''
    element = ET.fromstring(f'''<Element><Data><Image>
      <ImageDescription><Dimensions>
        <DimensionDescription DimID="4" NumberOfElements="{frames}" Origin="0" Length="1" Unit="s" />
      </Dimensions><Channels><ChannelDescription BytesInc="0" /></Channels></ImageDescription>
      <Attachment Name="HardwareSetting" SystemTypeName="STELLARIS 8">
        <ATLConfocalSettingDefinition ScanSpeed="400" LineTime="0.0025" LineAverage="{averaged}"><AotfList>
          <Aotf LightSourceName="Visible" LightSourceType="0">
            <LaserLineSetting LaserLine="488" IntensityDev="2" AOBSIntensityDev="100" /></Aotf>
        </AotfList>{lasers}</ATLConfocalSettingDefinition>
      </Attachment>
      <Attachment Name="ContextDescription"><FRAPplus><Block_FRAP>
        <Block_FRAP_Time_List>{times}</Block_FRAP_Time_List>
        <Block_FRAP_Bleach_Info><LaserLineSettingArray>
          <LaserLineSetting LaserLine="488" IntensityDev="50" AOBSIntensityDev="100" LightSourceType="0" />
          <LaserLineSetting LaserLine="561" IntensityDev="0" LightSourceType="0" />
        </LaserLineSettingArray></Block_FRAP_Bleach_Info>
      </Block_FRAP></FRAPplus></Attachment></Image></Data></Element>''')
    line = LaserLine(488, 2, "Visible", aobs_intensity=100, laser_name="OPSL 488", modulator="AOTF")
    channel = LeicaChannel(0, None, None, None, None, None, (line,), None, None, None)
    image = Stamped({"T": frames, **PLANE}, range(frames))
    acquisition = read_acquisition(element)
    return recorded(["t", "c", "y", "x"], image, None, acquisition, [channel], dimensions(element), (1.0, 2.0))


def test_the_frames_after_a_bleaching_say_what_bleached():
    how = frap(60)
    bleach, data = how.recording.do
    assert (how.recording.how.value, bleach.role.value) == ("IN_TURN", "MANIPULATION")
    [laser, aotf] = bleach.settings
    assert (laser.part, aotf.part, aotf.transmission.number) == ("laser-488", "aotf-488", 0.5)
    assert (text(bleach.duration), bleach.duration.known_by) == ("3.87 s", KnownBy.INFERRED)
    assert bleach.duration.reason == "3 bleach frames of 1.29 s each, as set in LAS X"
    # The same laser, and the same AOTF, imaged after it.
    assert (data.kind, text(data.at)) == ("HOLD", "0 s")
    [dimmed] = [s for s in data.settings if s.kind == "MODULATOR"]
    assert (dimmed.part, dimmed.transmission.number) == ("aotf-488", 0.02)
    path = how.recorded_with
    assert [e.id for e in path.elements if e.kind in ("LASER", "MODULATOR")] == ["laser-488", "aotf-488"]
    [edge] = [e for e in path.edges if e.source == "aotf-488"]
    assert [role.value for role in edge.roles] == ["EXCITATION", "MANIPULATION"]


def test_the_frames_before_a_bleaching_and_a_plan_that_is_not_clear_say_nothing_of_one():
    assert frap(5).recording.kind == "HOLD"
    assert frap(5, phases=((5, 1.29), (3, 1.29), (5, 2))).recording.kind == "HOLD"
    assert frap(60, phases=((5, 1.29), (3, 1.29), (60, 2), (30, 10))).recording.kind == "HOLD"


def test_a_line_took_what_las_x_wrote_only_where_that_fits_the_speed():
    def every(how):
        [lines] = [loop for loop in find(how.recording, "LOOP") if loop.over and loop.over[0].axis == "y"]
        return text(lines.every)

    assert every(frap(5)) == "2.5 ms"
    assert every(frap(5, averaged=2)) is None
