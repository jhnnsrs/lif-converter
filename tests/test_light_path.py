"""The light paths of public files (`tests/data/README.md`): what Leica's own headers say of
STED, of a FLIM recording and of a Raman laser, which no fixture here would get right."""

import tarfile
from pathlib import Path

import pytest
from liffile import LifFile

import app as M
from leica_instruments import read_acquisition, read_channels

DATA = Path(__file__).parent / "data" / "samples.tar.xz"


@pytest.fixture
def opened(tmp_path):
    def open_(prefix: str) -> list:
        with tarfile.open(DATA) as members:
            name = next(n for n in members.getnames() if n.startswith(prefix))
            members.extract(name, tmp_path, filter="data")
        return list(LifFile(tmp_path / name).images)

    return open_


def lit(image, index):
    acquisition = read_acquisition(image.xml_element)
    return acquisition.channel_microscope(read_channels(image.xml_element)[index])


def said(quantity):
    return quantity.to_pint_string()


def beams(path):
    roles = {e.source: [r.value for r in e.roles] for e in path.edges}
    return {
        said((e.nominal or e.config).wavelength): roles[e.id]
        for e in path.elements
        if e.kind == "LASER"
    }


def detector_of(path):
    return next(e for e in path.elements if e.kind == "DETECTOR")


def test_a_sted_step_has_a_depletion_beam_and_a_time_gate(opened):
    [first, *_] = opened("6348568")
    confocal, sted = lit(first, 0), lit(first, 1)
    assert beams(confocal.light_path) == {"488 nm": ["EXCITATION"]}
    assert beams(sted.light_path) == {"580 nm": ["EXCITATION"], "775 nm": ["DEPLETION"]}
    # The channel is matched to a dye by what excited it, not by what switched it off.
    assert said(sted.channel.excitation) == "580 nm"
    gate = detector_of(sted.light_path).config.gate
    assert (said(gate.delay), said(gate.width)) == ("900 ps", "4.7 ns")


def test_a_lifetime_image_came_through_the_microscope_its_photons_did(opened):
    images = opened("15105505_Figure5D")
    raws = [image for image in images if image.is_flim]
    images = [image for image in images if not image.is_flim]
    acquisitions = [read_acquisition(image.xml_element) for image in images]
    found = {
        image.name: M.lifetime_of(image, raws, images, acquisitions)
        for image in images
        if image.path.startswith("CathB6-GFP+mCherry_FLIM4/")
    }
    assert found["Phasor Plot"] is None  # no picture of the sample

    fast = found["Fast Flim"]
    path = fast.acquisition.channel_microscope(
        None, measured=fast.channels[0]
    ).light_path
    laser = next(e for e in path.elements if e.kind == "LASER")
    assert said(laser.config.repetition_rate).endswith("MHz")
    config = detector_of(path).config
    assert config.dead_time and config.time_resolution
    assert {"OBJECTIVE", "PINHOLE"} <= {e.kind for e in path.elements}


def test_both_beams_of_a_raman_laser_excite(opened):
    [first, *_] = opened("18692967")
    path = lit(first, 0).light_path
    assert beams(path) == {"795.8 nm": ["EXCITATION"], "1031.7 nm": ["EXCITATION"]}
    assert [r.value for r in path.edges[-1].roles] == [
        "ILLUMINATION"
    ]  # it sits behind the sample
