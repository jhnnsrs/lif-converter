# lif-converter

<!-- arkitekt:badge -->
[![Open in Arkitekt](https://arkitekt.live/img/badge/open-in-arkitekt.svg)](https://arkitekt.live/deeplink?orkestrator=%2Fdo%2Fv1%2Frepo.install%3Fsource%3Doci%253Aghcr.io%252Fjhnnsrs%252Flif-converter)
<!-- /arkitekt:badge -->

Converts Leica LIF (and LOF) files into mikro datasets **natively**: no Bio-Formats, no
JVM, no OME in between. One pyramided `ArrayDataset` per image. A tile scan gives one
dataset per tile.

It is the sibling of `ome-converter`, with the same output contract, and reads the file
with [liffile](https://pypi.org/project/liffile/):

- **Memory-mapped reads.** Each image's block is mapped where it lies in the file, chunked
  one plane at a time. Nothing is decoded into RAM, and the whole file is never copied to
  a scratch Zarr. Only pyramid level 1 (¼ of the base, ⅛ for a z-stack) is persisted,
  next to the download, so that the coarser levels do not each re-read the base.
- **Leica's own metadata.** The image's XML element goes on the image anchor verbatim,
  as its acquisition metadata (`format: "leica-lif"`). Each channel anchor gets its dye,
  its LUT, its sequential setting and its [light path](#light-paths).
  The image anchor pins no axis, so it holds over the whole image. It carries the stand,
  the scan settings no element of a light path holds, and the acquisition window, which runs from the first frame's time stamp to the last
  (UTC). A tile gets its own frames' window, and a merged image gets its scan's window, since
  LAS X stamps the merged image with the first tile's frames only. A time series also
  states each timepoint's own window on its `{t: i}` anchor, so irregular intervals
  survive. mikro derives the dataset's `acquisitionStart`/`acquisitionEnd` from these
  windows. `leica_metadata.py` documents where in the XML each of these lives.
- **Leica-derived display.** Each channel is drawn in its LAS X LUT colour and opens on
  the LAS X display window where one was saved, as a fraction of the recorded bit depth.
  Only otherwise does it fall back to p1/p99 of what the layer shows.
- **Tuned pyramids.** `levels=0` (the default) halves until the coarsest level is
  ≤ 512 px. That gives one level for a 512 px field and six for an 11k stitched image.

## Light paths

Each channel states what its light went through (`light_path.py`): the laser lines that
fired, the beam splitter, the scanner, the objective, the sample on the stage, and back to
the pinhole, the detection band and the detector. Every hop says what the light is there
for: excitation, depletion, emission or illumination.

- **Only what the file states is there.** A lamp LAS X does not name is left out. What every
  instrument of a design has inside belongs to that design's part in mikro, which the path
  names by its identifiers.
- **Lasers** carry their intensity and, where the file has them, power and repetition rate.
  A STED line has the role depletion. A tunable laser's wavelength is a setting, a fixed
  line's belongs to the laser.
- **Detectors** carry gain, offset and, where time gating was on, the gate. A non-descanned
  detector (RLD, DIVE) takes the light straight off the objective, a transmitted one (TLD)
  sits behind the sample.
- **The pinhole in Airy units** is stated beside the path, with the wavelength it was
  calculated for.
- **Lifetime images.** A raw TCSPC recording cannot be decompressed, so it is skipped. The
  images LAS X calculated from it are converted, with the light path of the image the
  recording was taken with and the repetition rate, dead time and time resolution of the
  recording. A phasor plot gets none: it is no picture of the sample.

A camera image goes filter cube → objective → sample → objective → cube → camera
(`leica_widefield.py`).

`leica_instruments.py` identifies the microscope, from `HardwareSetting@SystemTypeName` or,
on a LAS AF file, its `SystemType` scanner record. A camera setting definition always means
widefield.

| Model | Matches |
|---|---|
| `leica.stellaris` | STELLARIS |
| `leica.tcs-sp8` | TCS SP8 |
| `leica.tcs-sp5` | TCS SP5, and LAS AF 2.x files without an `ATL…SettingDefinition`, read from their `ScannerSettingRecord`/`FilterSettingRecord`s (`leica_legacy.py`) |
| `leica.widefield` | THUNDER, DMi8, DM6 and any camera definition |
| `leica.confocal` | anything else |

The path's identifiers are the system's serial number, its product name and, for the first
three, the model. The same facts are settings of the image anchor's `microscope` device.

Names are matched loosely, and only `STELLARIS 5` has been checked against real files. The
SP5-legacy names come from Bio-Formats' reader, and the modern widefield names are
unverified. If either reader meets a layout it does not expect, the image loses those
details but still converts.

## Placement and tile scans

Every calibrated image is registered into one micrometer world at its stage position.
That is the `TileScanInfo` centre of each tile, or of a merged image, falling back to
`StagePosX/Y`. A snapshot measured in pixels is not registered, and is staged in its own
pixel grid instead.

A tile scan is one LIF image with an `M` axis. Every tile is uploaded and registered. If
the file holds the merged image of those tiles, only the merged image gets a scene;
otherwise the tiles share one mosaic scene (up to 48 layers).

The merge is found **by geometry**: LAS X writes a merged image's centre as the mean of
its tiles' centres. Names are unreliable for this: `R1` / `R1_Merged` sit side by side,
but `pig overview/Series` is merged into `pig_overview_merged` at the root, and one file
can hold two `R1` scans in different folders. The name rule only applies where no
positions are recorded.

## The action

**Convert Leica LIF file to Datasets** (`convert_lif_file_to_datasets`) takes a mikro
`File`, plus `levels` (0 = auto), `method`, `stage_scene`, `world_name` and `snapshot` (on by default: each staged scene gets a maximum projection of its layers as its snapshot). Each staged scene is also set as the default scene of every dataset in it, so it is the scene a dataset opens in and where its thumbnail comes from. It returns the
datasets it made. If one image or tile fails, it is logged and the rest still convert.
Raw FLIM recordings, and XLEF/XLIF experiments (whose sidecar files are not uploaded),
are not converted.

## Checked against

`tests/golden` holds two readings of each real sample file: Bio-Formats', which this converter does
not use, and what the converter sent when it was last reviewed. The tests run the whole action and
compare every image: size, type, pixels, pixel size, objective, stage, time, and per channel its
name, wavelengths, exposure and pinhole. Where the two readers differ on purpose,
`tests/known.py` says why.

- `uv run pytest` checks ten public files packed in `tests/data` (SP8, STELLARIS 8, THUNDER, STED, FLIM,
  two-photon, Raman, spectral scans), most with their pixels zeroed.
- `LIF_SAMPLES=/folder uv run pytest` checks every file there that has a golden file.
- `uv run --with bffile python tests/make_golden.py FILE...` writes a golden file (needs Java).

## Developing

```sh
uv run pytest             # offline: no server, no file
uv run arkitekt check
uv run arkitekt plugin build -p linux/amd64
```
