"""Offline checks of the instrument models, one fixture per Leica family.

Only the STELLARIS fixture is shaped like a real file: its attributes, the 405 diode
firing with ``AOBSIntensityDev="-1"`` beside WLL lines at 100, and the ``LaserArray`` are
copied from a STELLARIS 5 header. The SP8, SP5 and widefield fixtures follow what LAS X
and LAS AF are documented to write (Bio-Formats' reader, for the LAS AF records), and so
can only confirm that reading; the checks that matter for those are the ones at the end,
that a layout they do not expect degrades rather than fails.
"""

from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import app as A
import leica_instruments as I
import leica_metadata as L

# --- fixtures ------------------------------------------------------------------------

DIMS = (
    '<DimensionDescription DimID="1" NumberOfElements="512" Origin="0"'
    ' Length="1.0e-04" Unit="m" BytesInc="1" BitInc="0" />'
    '<DimensionDescription DimID="2" NumberOfElements="256" Origin="0"'
    ' Length="0.5e-04" Unit="m" BytesInc="512" BitInc="0" />'
)


def channel(dye: str | None = None, detector: str | None = None, step: int = 0) -> str:
    props = ""
    if detector is not None:
        props += f"<ChannelProperty><Key>DetectorName</Key><Value>{detector}</Value></ChannelProperty>"
        props += f"<ChannelProperty><Key>SequentialSettingIndex</Key><Value>{step}</Value></ChannelProperty>"
    if dye is not None:
        props += f"<ChannelProperty><Key>DyeName</Key><Value>Leica/{dye}</Value></ChannelProperty>"
    return f'<ChannelDescription Resolution="8" LUTName="Green">{props}</ChannelDescription>'


def image(
    channels: str,
    hardware: str,
    attrs: str = 'SystemTypeName="STELLARIS 5" SystemType="13" DataSourceTypeName="Confocal"'
    ' Software="LAS X 4.9.0.30221"',
) -> ET.Element:
    return ET.fromstring(
        f"""
<Element Name="img"><Data><Image>
  <ImageDescription><Channels>{channels}</Channels><Dimensions>{DIMS}</Dimensions></ImageDescription>
  <Attachment Name="HardwareSetting" {attrs}>{hardware}</Attachment>
</Image></Data></Element>
"""
    )


def confocal(
    lines: str,
    detectors: str,
    extra: str = "",
    top: str = "",
    wheels: str = "",
    sted: str = "",
) -> str:
    """A scan-wide definition and one sequential step, as LAS X nests them."""
    step = f"""
<ATLConfocalSettingDefinition UserSettingName="S1" Pinhole="1.0E-04" PinholeAiry="1" {extra}>
  <FilterWheel>{wheels}</FilterWheel>
  <Spectro>
    <MultiBand Channel="1" LeftWorld="410" RightWorld="475" />
    <MultiBand Channel="3" LeftWorld="500" RightWorld="560" />
    <MultiBand Channel="4" LeftWorld="650" RightWorld="750" />
  </Spectro>
  <AotfList>{lines}</AotfList>
  {sted}
  <DetectorList>{detectors}</DetectorList>
  <LaserArray>
    <Laser LaserName="Diode 405" LightSourceName="UV Light" Wavelength="405" />
    <Laser LaserName="WLL" LightSourceName="SuperContVisible Light" Wavelength="0" />
  </LaserArray>
</ATLConfocalSettingDefinition>
"""
    return f"""
<ATLConfocalSettingDefinition MicroscopeModel="DMI8-CS" IsInverseMicroscopeModel="1"
    SystemSerialNumber="8200000630" ObjectiveName="HC PL APO CS2 63x/1.30 GLYC"
    Magnification="63" NumericalAperture="1.3" Immersion="GLYC" Zoom="1"
    IsResonantScanner="0" CanDoSTED="0" {top} />
<LDM_Block_Sequential><LDM_Block_Sequential_List>{step}</LDM_Block_Sequential_List></LDM_Block_Sequential>
"""


def detector(name: str, number: int, scan_type: str = "Internal", type_: str = "SiPM") -> str:
    return (
        f'<Detector Name="{name}" Type="{type_}" ScanType="{scan_type}" Channel="{number}"'
        f' IsActive="1" Gain="2.5" Offset="0" VendorSerial="1L00{number}"'
        f' AcquisitionModeName="PhotonCounting" />'
    )


STELLARIS_LINES = (
    '<Aotf LightSourceName="UV Light">'
    '<LaserLineSetting LaserLine="405" IntensityDev="10" AOBSIntensityDev="-1" /></Aotf>'
    '<Aotf LightSourceName="SuperContVisible Light" LightSourceType="4">'
    '<LaserLineSetting LaserLine="485" IntensityDev="10" AOBSIntensityDev="100" />'
    '<LaserLineSetting LaserLine="653" IntensityDev="30" AOBSIntensityDev="100" />'
    '<LaserLineSetting LaserLine="590" IntensityDev="0" AOBSIntensityDev="-1" /></Aotf>'
)


@pytest.fixture
def stellaris():
    return image(
        channel("ALEXA 405", "HyD S 1"),
        confocal(STELLARIS_LINES, detector("HyD S 1", 1) + detector("HyD X 2", 2)),
    )


def path_of(element: ET.Element, index: int = 0):
    acquisition, channels = I.read_acquisition(element), I.read_channels(element)
    return acquisition, channels[index], acquisition.channel_microscope(channels[index]).light_path


def by_id(path, element_id):
    return next(e for e in path.elements if e.id == element_id)


def way(path, start: str) -> list[str]:
    """The stations from here on, none twice."""
    found = [start]
    while hop := next((e for e in path.edges if e.source == found[-1] and e.target not in found), None):
        found.append(hop.target)
    return found


def role(path, source: str) -> list[str]:
    return [r.value for e in path.edges if e.source == source for r in e.roles or ()]


# --- identification -----------------------------------------------------------------


@pytest.mark.parametrize(
    "name, key, variant",
    [
        ("STELLARIS 5", "leica.stellaris", "5"),
        ("Stellaris 8 STED", "leica.stellaris", "8 STED"),
        ("TCS SP8 X", "leica.tcs-sp8", "X"),
        ("TCS-SP8", "leica.tcs-sp8", None),
        ("TCS SP8 STED 3X", "leica.tcs-sp8", "STED 3X"),
        ("tcs sp5 II", "leica.tcs-sp5", "II"),
        ("THUNDER Imager Live Cell", "leica.widefield", "Imager Live Cell"),
        ("DMi8", "leica.widefield", None),
        ("TCS SPE", "leica.confocal", None),
        (None, "leica.confocal", None),
    ],
)
def test_the_family_is_read_from_the_system_name(name, key, variant):
    system = L.LeicaSystem(None, name, "Confocal", None, None)
    instrument = I.identify(system)
    assert instrument.key == key
    assert instrument.variant(system) == variant


def test_a_camera_definition_is_widefield_whatever_its_name():
    system = L.LeicaSystem(None, "STELLARIS 5", "Confocal", None, None, camera=True)
    assert I.identify(system).key == "leica.widefield"


def test_the_system_is_the_model_and_the_stand_is_the_stand(stellaris):
    acquisition = I.read_acquisition(stellaris)
    assert acquisition.instrument.key == "leica.stellaris"
    [microscope, *_] = acquisition.devices()
    values = {s.name: s.text or s.number or s.flag for s in microscope.settings}
    assert values["model"] == "STELLARIS 5"
    assert values["stand"] == "DMI8-CS"
    assert values["instrument-model"] == "leica.stellaris"
    assert values["system-type"] == 13.0
    assert values["inverted"] is True


# --- point scanners --------------------------------------------------------------------

SP8 = 'SystemTypeName="TCS SP8 X" DataSourceTypeName="Confocal"'


def test_the_uv_diode_goes_around_the_aobs_the_white_light_through_it(stellaris):
    _, only, path = path_of(stellaris)
    assert [line.aobs_intensity for line in only.lines] == [None, 100.0, 100.0]
    back = ["stage", "objective", "scanner", "aobs", "pinhole", "detection-band", "detector"]
    assert way(path, "laser-405")[:4] == ["laser-405", "scanner", "objective", "stage"]
    assert way(path, "laser-485")[:3] == ["laser-485", "aobs", "scanner"]
    assert way(path, "stage") == back
    # The diode is sold at its wavelength, the white light laser was tuned to it.
    assert by_id(path, "laser-405").nominal and not by_id(path, "laser-485").nominal
    names = {(i.scope.value, i.value) for i in path.identifiers}
    assert names == {
        ("UNIT", "8200000630"), ("PRODUCT", "STELLARIS 5"), ("SCHEMATIC", "leica.stellaris"),
    }
    assert [i.value for i in by_id(path, "detector").identifiers] == ["1L001"]


def test_a_non_descanned_detector_takes_the_light_off_the_objective():
    element = image(
        channel(None, "HyD RLD 1"),
        confocal(
            '<Aotf LightSourceName="MP"><LaserLineSetting LaserLine="920" IntensityDev="20" /></Aotf>',
            detector("HyD RLD 1", 2, scan_type="RLD", type_="HyD"),
        ),
        'SystemTypeName="TCS SP8 DIVE"',
    )
    _, _, path = path_of(element)
    assert way(path, "stage") == ["stage", "objective", "detector"]


# --- SP5 (LAS AF records) ------------------------------------------------------------

SP5_RECORDS = """
<ScannerSetting>
  <ScannerSettingRecord Identifier="SystemType" Variant="TCS SP5" />
  <ScannerSettingRecord Identifier="dblPinhole" Variant="9.55E-05" />
  <ScannerSettingRecord Identifier="dblZoom" Variant="2" />
</ScannerSetting>
<FilterSetting>
  <FilterSettingRecord ObjectName="HCX PL APO CS 63.0x1.40 OIL UV" ClassName="CTurret"
      Attribute="Objective" Variant="HCX PL APO CS 63.0x1.40 OIL UV" />
  <FilterSettingRecord ObjectName="HCX PL APO CS 63.0x1.40 OIL UV" ClassName="CTurret"
      Attribute="NumericalAperture" Variant="1.4" />
  <FilterSettingRecord ObjectName="HCX PL APO CS 63.0x1.40 OIL UV" ClassName="CTurret"
      Attribute="OrderNumber" Variant="11506192" />
  <FilterSettingRecord ObjectName="PMT 2" ClassName="CDetectionUnit" Attribute="State"
      Data="2" Variant="Active" />
  <FilterSettingRecord ObjectName="HyD 3" ClassName="CDetectionUnit" Attribute="State"
      Data="3" Variant="Active" />
  <FilterSettingRecord ObjectName="PMT 1" ClassName="CDetectionUnit" Attribute="State"
      Data="1" Variant="Inactive" />
  <FilterSettingRecord ObjectName="PMT 2" ClassName="CDetectionUnit" Attribute="HighVoltage"
      Data="2" Variant="750" />
  <FilterSettingRecord ObjectName="PMT 2" ClassName="CSpectrophotometerUnit"
      Description="Band 2 (left)" Variant="500" />
  <FilterSettingRecord ObjectName="PMT 2" ClassName="CSpectrophotometerUnit"
      Description="Band 2 (right)" Variant="550" />
  <FilterSettingRecord ObjectName="HyD 3" ClassName="CSpectrophotometerUnit"
      Description="Band 3 (left)" Variant="580" />
  <FilterSettingRecord ObjectName="HyD 3" ClassName="CSpectrophotometerUnit"
      Description="Band 3 (right)" Variant="640" />
  <FilterSettingRecord ObjectName="XY" ClassName="CXYZStage" Attribute="XPos" Variant="0.0421" />
</FilterSetting>
<Aotf LightSourceName="Visible">
  <LaserLineSetting LaserLine="488" IntensityDev="12" />
  <LaserLineSetting LaserLine="561" IntensityDev="8" />
</Aotf>
"""


@pytest.fixture
def sp5():
    return image(channel() + channel(), SP5_RECORDS, attrs='Application="LAS AF"')


def test_an_sp5_is_read_from_its_las_af_records(sp5):
    acquisition = I.read_acquisition(sp5)
    assert acquisition.instrument.key == "leica.tcs-sp5"
    assert acquisition.system.name == "TCS SP5"
    scan = acquisition.scan
    assert (scan.magnification, scan.numerical_aperture, scan.immersion) == (63.0, 1.4, "OIL")
    assert scan.pinhole_m == pytest.approx(9.55e-05)
    assert scan.stage_x_m == pytest.approx(0.0421)

    first, second = I.read_channels(sp5)
    assert (first.detector.name, first.detector.band_nm, first.detector.gain) == (
        "PMT 2", (500.0, 550.0), 750.0
    )
    assert (second.detector.name, second.detector.band_nm) == ("HyD 3", (580.0, 640.0))
    assert [line.wavelength_nm for line in first.lines] == [488.0, 561.0]


def test_las_af_records_without_a_name_are_an_sp5(sp5):
    records = SP5_RECORDS.replace(
        '<ScannerSettingRecord Identifier="SystemType" Variant="TCS SP5" />', ""
    )
    acquisition = I.read_acquisition(image(channel() + channel(), records, attrs=""))
    assert acquisition.instrument.key == "leica.tcs-sp5"


def test_las_af_detectors_that_do_not_match_the_channels_are_not_attached(sp5):
    channels = I.read_channels(image(channel(), SP5_RECORDS, attrs=""))
    assert channels[0].detector is None
    assert channels[0].lines == ()


# --- widefield -----------------------------------------------------------------------

CAMERA = """
<ATLCameraSettingDefinition MicroscopeModel="DMI8" ObjectiveName="HC PL APO 20x/0.80 DRY"
    Magnification="20" NumericalAperture="0.8" Immersion="DRY" CameraName="DFC9000 GTC"
    ComputationalClearing="ICC">
  {channels}
</ATLCameraSettingDefinition>
"""
CUBES = """
<WideFieldChannelConfigurator>
  <WideFieldChannelInfo FluoCubeName="DFT51010" ContrastingMethodName="FLUO"
      ExposureTime="50 ms" EmissionWavelength="525" ExcitationWavelength="475" />
  <WideFieldChannelInfo FluoCubeName="DFT51010" ContrastingMethodName="FLUO"
      ExposureTime="80 ms" EmissionWavelength="610" ExcitationWavelength="555" />
</WideFieldChannelConfigurator>
"""
THUNDER = 'SystemTypeName="THUNDER Imager Live Cell" DataSourceTypeName="Camera"'


def test_a_widefield_channel_is_a_camera_behind_a_cube():
    element = image(
        channel("GFP") + channel("mCherry"), CAMERA.format(channels=CUBES), THUNDER
    )
    acquisition, _, path = path_of(element, 1)
    assert acquisition.instrument.key == "leica.widefield"
    assert way(path, "stage") == ["stage", "objective", "filter-cube", "camera"]
    assert role(path, "filter-cube") == ["EXCITATION", "EMISSION"]
    assert by_id(path, "camera").label == "DFC9000 GTC"
    # A stand with a camera is no one design.
    assert [i.scope.value for i in path.identifiers] == ["PRODUCT"]

    devices = {d.label: d for d in acquisition.devices()}
    clearing = {s.name: s.text for s in devices["camera"].settings}
    assert clearing["computational-clearing-ComputationalClearing"] == "ICC"


def test_an_image_that_names_nothing_gets_no_identity():
    element = ET.fromstring('<Element Name="snap"><Data><Image /></Data></Element>')
    acquisition = I.read_acquisition(element)
    assert acquisition.instrument is I.GENERIC
    assert acquisition.devices() == []


# --- degrading -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hardware, attrs",
    [
        # A truncated record set: records with nothing in them.
        ("<FilterSetting><FilterSettingRecord /><FilterSettingRecord ClassName='CDetectionUnit' />"
         "</FilterSetting><ScannerSetting><ScannerSettingRecord Identifier='dblPinhole' />"
         "</ScannerSetting>", ""),
        # Numbers that are not.
        (SP5_RECORDS.replace('Variant="9.55E-05"', 'Variant="abc"')
         .replace('Variant="500"', 'Variant="left"').replace('Data="2"', 'Data="two"'),
         'SystemType="x"'),
        # A camera definition with nothing in it.
        ("<ATLCameraSettingDefinition><WideFieldChannelConfigurator>"
         "<WideFieldChannelInfo EmissionWavelength='-1' />"
         "</WideFieldChannelConfigurator></ATLCameraSettingDefinition>", ""),
        # No SystemTypeName, a garbled confocal definition.
        ("<ATLConfocalSettingDefinition Magnification='x' IsResonantScanner='maybe'>"
         "<DetectorList><Detector Name='HyD 1' IsActive='1' Channel='one' /></DetectorList>"
         "<AotfList><Aotf><LaserLineSetting LaserLine='488' IntensityDev='5' AOBSIntensityDev='?' />"
         "</Aotf></AotfList></ATLConfocalSettingDefinition>", 'SystemType="13"'),
    ],
)
def test_an_unexpected_layout_degrades_instead_of_failing(hardware, attrs):
    element = image(channel() + channel(), hardware, attrs)
    acquisition = I.read_acquisition(element)
    assert isinstance(acquisition.instrument, I.LeicaInstrument)
    acquisition.devices()
    for each in I.read_channels(element):
        acquisition.channel_microscope(each)


def test_a_reader_that_raises_costs_the_detectors_not_the_image(monkeypatch, sp5):
    def broken(*args, **kwargs):
        raise RuntimeError("unexpected record")

    monkeypatch.setattr(I, "legacy_channels", broken)
    monkeypatch.setattr(I, "widefield_setting", broken)
    channels = I.read_channels(sp5)
    assert len(channels) == 2 and channels[0].detector is None
    assert I.read_acquisition(sp5).widefield is None


# --- the app ------------------------------------------------------------------------


def test_the_run_names_the_system_and_its_software(stellaris):
    fake_image = SimpleNamespace(
        tilescan=None, timestamps=None, sizes={}, path="img", name="img", uuid="u",
        dtype=np.dtype("uint8"),
    )
    state = A.series_optikit(
        SimpleNamespace(name="f.lif", id=1), fake_image, None, I.read_acquisition(stellaris), {}, None, None
    )
    by_label = {d.label: {s.name: s.text for s in d.settings} for d in state.devices}
    assert by_label["acquisition"]["software"] == "LAS X 4.9.0.30221"
    assert by_label["microscope"]["model"] == "STELLARIS 5"
