"""What the battery needs to know of this converter, and where it knowingly says otherwise."""

import os
from pathlib import Path

import app as APP

ACTION = APP.convert_lif_file_to_datasets

#: The files `tests/data/README.md` lists, under the names given there.
SAMPLES = Path(os.environ["LIF_SAMPLES"]).expanduser() if os.environ.get("LIF_SAMPLES") else None
#: Packed with their header whole and their pixels zeroed.
BLANKED = frozenset(
    {
        "7225975_Figure_1D.lif",
        "13752242_20230828_SlFLS2-GFP_Flag-Mp10_Flag-alone_Remorin-RFP-3-3-3x.lif",
        "15105505_Figure5D.lif",
        "18851060_BIO407_260303_Group3_SP8_65536.lif",
        "18692967_Scerevisiae_aah1.lif",
        "6348568_U2OS_mitoEYFP_Ch1_mitoEYFP_Ch2_GRSF1_Ch3_J2_.lif",
        "15633822_CMP_BBDL_09152021.lif",
        "18886230_BIO407_G1_WF_Thunder_task_5.lif",
        "25007720_20260907_HSP40-iso1-iso2.lif",
    }
)

#: ``(sample, field)``, both as patterns, and why Bio-Formats is not followed there.
#: What the converter says instead is held by the ``ours`` half of the golden files.
KNOWN: dict[tuple[str, str], str] = {
    ("*", "channel.*.excitation_nm"): "Bio-Formats gives lines the XML has at zero intensity; ours is the one that fired",
    ("*", "stage_um.*"): "Bio-Formats swaps and mirrors by the scanner's flags, and puts one field of 15105505 in two places; "
    "ours follows the tile info (`swapped_stages`)",
    ("18851060_*", "channel.*.name"): "Bio-Formats shifts the dyes by one: its SiR is the blue channel",
    ("6348568_*", "channel.*.name"): "as above: the file's own name says channel 1 is mitoEYFP",
    ("6348568_*", "channel.*.pinhole_um"): "each sequential step has its own pinhole; Bio-Formats gives all the last one's",
    ("25007720_*", "channel.*.name"): "as 18851060: the dye is the second sequence's, and so the second channel's",
    ("7656540_*", "dtype"): "as 15105505",
    ("7656540_*", "pixel_um.*"): "as 15105505",
    ("25007720_*", "size"): "as 18692967",
    ("15105505_*", "dtype"): "Leica's DataType says which of these are floating point, and Bio-Formats does not read it",
    ("15105505_*", "pixel_um.*"): "a phasor plot is no picture of the sample: its pixels have no size",
    ("5702329_*", "channel.1.pinhole_um"): "transmitted light passed no pinhole",
    ("13752242_*", "channel.2.pinhole_um"): "as above",
    ("15105505_*", "channel.1.pinhole_um"): "as above",
    ("18692967_*", "channel.*.pinhole_um"): "as above",
    ("18692967_*", "size"): "a spectrum's 27 steps are an axis of their own, which Bio-Formats calls time",
}
