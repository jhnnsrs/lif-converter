"""The light paths of public files (`tests/data/README.md`): what Leica's own headers say of
STED, of a FLIM recording and of a Raman laser, which no fixture here would get right."""

import app as M
from leica_instruments import read_acquisition, read_channels


def lit(image, index):
    return read_acquisition(image.xml_element).lights(read_channels(image.xml_element))[index]


def said(value):
    return value.quantity.to_pint_string()


def beams(light):
    roles = {e.source: [r.value for r in e.roles] for e in light.path.edges}
    return {
        e.nominal.wavelength.to_pint_string()
        if e.nominal
        else said(light.set[e.id]["wavelength"]): roles[e.id]
        for e in light.path.elements
        if e.kind == "LASER"
    }


def test_a_sted_step_has_a_depletion_beam(opened):
    [first, *_] = opened("6348568")
    assert beams(lit(first, 0)) == {"488 nm": ["EXCITATION"]}
    assert beams(lit(first, 1)) == {"580 nm": ["EXCITATION"], "775 nm": ["DEPLETION"]}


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
    [light] = fast.acquisition.lights(fast.channels)
    [line] = fast.channels[0].lines
    assert 10e6 < line.repetition_hz < 100e6
    assert {"dead_time", "time_resolution"} <= light.set[light.detector].keys()
    assert {"OBJECTIVE", "PINHOLE"} <= {e.kind for e in light.path.elements}


def test_both_beams_of_a_raman_laser_excite(opened):
    [first, *_] = opened("18692967")
    light = lit(first, 0)
    assert beams(light) == {"795.8 nm": ["EXCITATION"], "1031.7 nm": ["EXCITATION"]}
    # It sits behind the sample.
    [last] = [e for e in light.path.edges if e.target == light.detector]
    assert (last.source, [r.value for r in last.roles]) == ("stage", ["ILLUMINATION"])


def test_a_way_back_is_only_there_with_a_detector(opened):
    [first, *_] = opened("18692967")
    assert lit(first, 1) is None  # LAS X names neither a detector nor a laser for it
