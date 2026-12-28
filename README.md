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
- **Leica's own metadata.** The image's XML element is kept verbatim with the file, under
  the image's identifier (`setFileMetadata`, `format: "leica-lif"`), and each channel anchor
  gets its dye.
  What the microscope was and did is the dataset's [recording](#recordings).
  `leica_metadata.py` documents where in the XML each fact lives.
- **Leica-derived display.** Each channel is drawn in its LAS X LUT colour and opens on
  the LAS X display window where one was saved, as a fraction of the recorded bit depth.
  Only otherwise does it fall back to p1/p99 of what the layer shows.
- **Tuned pyramids.** `levels=0` (the default) halves until the coarsest level is
  ≤ 512 px. That gives one level for a 512 px field and six for an 11k stitched image.

## Recordings

A dataset says once what it was recorded with and how, over all its axes:

- **`recordedWith`** is the light path of all channels as one (`light_path.py`): the laser
  lines that fired, the beam splitter, the scanner, the objective, the sample on the stage,
  and back to the pinhole, the detection band and the detector. Every hop says what the light
  is there for: excitation, depletion, emission or illumination.
- **`recording`** is what was done, as blocks in blocks (`leica_recording.py`): loops over the
  frames, lines and pixels, what was held meanwhile, and which detector read which channel.
- **`startedAt`** is the first frame's time stamp (UTC); every other frame's is a `starts` of
  its loop, in seconds from there. A tile has its own frames' times. A merged image starts
  when its scan did, and was recorded in a loop over the tiles.

The order of the blocks is the order LAS X scanned in, from its `SequentialMode`:

| Setting changed | Blocks, from the outside in |
|---|---|
| between lines | frames, lines, settings in turn, pixels, detectors together |
| between frames | frames, settings in turn, lines, pixels, detectors together |
| between stacks | time, settings in turn, planes, lines, pixels, detectors together |
| a camera | frames, channels in turn, one read of the whole picture |

- **Only what the file states is there.** A lamp LAS X does not name is left out, and so is
  the way back to a detector it does not link to the channel. What every instrument of a
  design has inside belongs to that design's part in mikro, which the path names by its
  identifiers.
- **From data sheets** come a few things the parts are sold as (`datasheets.py`): the working
  distance of an objective, by its article number, and what the white light laser of an SP8 or a
  STELLARIS 8 can be tuned over. They are marked `ASSUMED`, with the document as the reason, and
  only fill what the file leaves open. The order of the parts is that of Leica's own drawings of
  the scan heads.
- **Said once.** What every setting had alike is held around all of them, with where the stage
  was. What only one of them had is held around that one.
- **Averages** of lines and frames are loops the data does not show, and say whether their turns
  were averaged (`MEAN`) or added up (`SUM`), as those of a laser's pulses are. An image calculated
  from the photons says neither.
- **Lasers** carry what they gave themselves: their share of full power, and watts where they
  measure them (two-photon, STED and Raman lasers). What dimmed a line is a part of its own behind
  it, an AOTF or an EOM, with how much it let through. A tunable laser's wavelength is a setting,
  a fixed line's belongs to the laser. A Raman laser tuned from step to step has the power it was
  measured to give at each (`LaserValues`).
  How often a white light laser pulsed is worked out from its pulse picker's ratio, and so marked
  `INFERRED`, with that as the reason; a rate the file states is not.
  A pulsed STED laser keeps its `STEDDelayTimeOffset` under that name: the file does not say from
  when it counts, nor how long a pulse lasts, so no time of a pulse is made of it.
- **Detectors** carry gain and offset, and whether they counted photons or integrated. Where one
  counted, and nothing was averaged, offset, merged or processed, the values are in `photon`.
  One with a time gate reads once per laser pulse, from when the gate opened for as long as it
  was open. A non-descanned detector (RLD, DIVE) takes
  the light straight off the objective, a transmitted one (TLD) sits behind the sample.
- **Filters.** The wheels that keep the lasers out of the detectors (`Notch FW`, `Polarization FW`)
  stand behind the pinhole, with what each had in the beam. A vortex plate shapes the STED beam it
  was in. Other wheels and sliders are left out: LAS X does not say where they stand.
- **Bleaching.** The images after the bleaching of a FRAP experiment begin with it: which lasers,
  how much of them, and for how long. Where in the picture is not said here: that is a region of
  the dataset.
- **Autofocus** is a routine before the data, with where it found the focus. That is not taken for
  where the stage was: the file does not say that it stayed there. Only a search that ran is
  there (`AutoFocusTracking`), never one that was only set up (`Autofocus-config`).
- **Spectra.** An emission scan moves the detector's band, an excitation scan the laser it
  names. Where the file does not say which part moved, the wavelength is only what it claims.
- **Lifetime images.** A raw TCSPC recording cannot be decompressed, so it is skipped. The
  images LAS X calculated from it are converted, with the recording of the image it was taken
  with, a read per laser pulse, and the dead time and time resolution of the detector. A phasor
  plot gets none: it is no picture of the sample.
- **Deconvolved images** are datasets derived from the image LAS X calculated them from, where that
  is in the file. How it was recorded, and where it is, they have from that one.
- **Line times** are only taken where `LineTime` fits the scan speed; in some files it does not.

A camera image goes LEDs → filter cube → objective → sample → objective → cube → filter wheel →
camera (`leica_widefield.py`), as far as the file names them. Cubes and filters that changed between
the channels stand in one turret or wheel. A THUNDER's exposures have no unit; its frame stamps
only fit seconds, so they are marked `INFERRED`.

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
three, the model.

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
