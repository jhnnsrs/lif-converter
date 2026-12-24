"""What is taken from Leica's data sheets: only of exactly that part, and marked as such."""

import pytest

from datasheets import filled, objective_sheet, white_light_sheet


def test_a_sheet_fills_a_gap_and_says_where_from():
    nominal = filled({"magnification": 63.0, "immersion": None}, objective_sheet("11506350"))
    assert nominal["magnification"] == 63.0 and "immersion" not in nominal
    assert nominal["working_distance"] == "0.14 mm"
    [basis] = nominal["basis"]
    assert (basis.of, basis.known_by) == ("workingDistance", "ASSUMED")
    assert basis.reason == "Leica's objective finder, 11506350"


def test_what_the_file_says_is_never_replaced():
    said = {"working_distance": "0.1 mm"}
    assert filled(said, objective_sheet("11506350")) == said
    assert filled(said, None) == said


@pytest.mark.parametrize("number", [None, "", "11506352"])
def test_an_objective_without_a_sheet_gets_nothing(number):
    assert objective_sheet(number) is None


@pytest.mark.parametrize(
    ("system", "wavelength", "low"),
    [
        ("TCS SP8", 488, 470),
        ("TCS SP8 X", 652, 470),
        ("STELLARIS 8", 587, 440),
        ("STELLARIS 5", 485, None),
        ("TCS SP8", 700, None),  # that laser is another
        (None, 488, None),
    ],
)
def test_the_range_is_that_of_the_system_s_own_white_light_laser(system, wavelength, low):
    sheet = white_light_sheet(system, wavelength)
    found = sheet and sheet.says["tunable"].min.to_pint_string()
    assert found == (low and f"{low} nm")
