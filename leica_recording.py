"""How an image was recorded: its channels' light paths as one, and what the microscope did.

LAS X says which sequential setting made each channel, and whether it changed the setting
after every line, every frame or every stack. That is the order of the blocks here:

    between lines    frames > lines > settings in turn > pixels > detectors together
    between frames   frames > settings in turn > lines > pixels > detectors together
    between stacks   slower axes > settings in turn > planes > lines > pixels > …
    a camera         frames > channels in turn > one read of the whole picture

What every setting had alike is held around it all, with where the stage was; what one had of
its own is held around that one. An average is a loop the data does not show.
"""

from __future__ import annotations

import datetime
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from mikro.api.schema import (
    ClaimInput,
    ClaimKind,
    Combination,
    ConstantValueInput,
    HoldInput,
    HoldRole,
    KnownBy,
    LightPathInstrumentInput,
    LinearValueInput,
    ReadInput,
    RoutineInput,
    StageSettingsInput,
)

from leica_instruments import LeicaAcquisition
from leica_metadata import (
    BETWEEN_LINES,
    BETWEEN_STACKS,
    Averages,
    Bleach,
    LeicaAutofocus,
    LeicaChannel,
    LeicaDimension,
    LeicaScan,
    PowerLog,
    nm,
    um,
)
from recorded import (
    IN_TURN,
    MEAN,
    SUM,
    TOGETHER,
    UNKNOWN,
    Block,
    Do,
    Light,
    Set,
    along,
    around,
    combine,
    constant,
    grouped,
    instrument,
    kinds_of,
    linear,
    listed,
    merged,
    only,
    over,
    repeated,
    seconds,
    settings,
    share,
    steady,
    timed,
    word,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Recorded:
    """What `create_array_dataset` takes of how a dataset came to be."""

    recorded_with: LightPathInstrumentInput | None = None
    recording: Block | None = None
    started_at: datetime.datetime | None = None
    stated: tuple[ClaimInput, ...] | None = None


# ---- When ----


@dataclass(frozen=True)
class Frames:
    """The axes a frame is one position of, the slowest first, and when each was taken."""

    axes: tuple[str, ...] = ()
    #: Seconds since `started_at`, over the axes and then the channels (one for all of them
    #: where the image has no channel axis). None where there is not one stamp per frame.
    starts: np.ndarray | None = None
    started_at: datetime.datetime | None = None


def utc(stamp: np.datetime64) -> datetime.datetime:
    """A LIF time stamp as an aware datetime: FILETIMEs are UTC."""
    return stamp.astype("datetime64[us]").item().replace(tzinfo=datetime.UTC)


def frames_of(image: Any, tile: int | None, *, stacks_in_turn: bool = False) -> Frames:
    """When each frame of this image, or of this tile of it, was taken.

    LAS X stamps every frame (every plane but Y/X/S) with a FILETIME, in the image's dimension
    order; only a scan that went through its stack once per setting (``stacks_in_turn``) is
    stamped in the order it was taken. A tile is told apart only where there is one stamp per
    frame, and otherwise has no time rather than the whole scan's.
    """
    dims = [str(d) for d in image.dims if str(d) != "S"][:-2]
    axes = tuple(name_of(d) for d in dims if d not in "CM")
    stamps = getattr(image, "timestamps", None)
    if stamps is None or not len(stamps):
        return Frames(axes)
    stamps = np.asarray(stamps)
    sizes = {d: int(image.sizes[d]) for d in dims}
    grid = None
    if len(stamps) == math.prod(sizes.values()):
        stored = list(dims)
        if stacks_in_turn and "C" in dims and "Z" in dims:
            stored.remove("C")
            stored.insert(stored.index("Z"), "C")
        grid = stamps.reshape([sizes[d] for d in stored])
        wanted = [d for d in dims if d not in "CM"] + (["C"] if "C" in dims else [])
        if "M" in dims:
            wanted.insert(0, "M")
        grid = grid.transpose([stored.index(d) for d in wanted])
        if "C" not in dims:
            grid = grid[..., np.newaxis]
        if "M" in dims:
            # Without a tile it is all of them, one after the other: no frame's own time.
            stamps, grid = (grid[tile], grid[tile]) if tile is not None else (grid, None)
    elif tile is not None:
        return Frames(axes)
    known = stamps[~np.isnat(stamps)]
    if not known.size:
        return Frames(axes)
    first = known.min()
    if grid is not None:
        since = (grid - first) / np.timedelta64(1, "ns") * 1e-9
        grid = np.where(np.isnat(grid), np.nan, since)
    return Frames(axes, grid, utc(first))


def name_of(dim: str) -> str:
    """What `app.tile_array` calls one of the file's dimensions."""
    return dim.lower() if dim in "TCZYX" else dim


# ---- What was scanned besides the sample ----


def _spectral(
    light: Light,
    channel: LeicaChannel,
    dims: Sequence[str],
    leica_dims: Mapping[str, LeicaDimension],
    log: PowerLog | None = None,
) -> tuple[Light, dict[str, LinearValueInput]]:
    """The light of a channel whose wavelength was scanned: the band or the laser moves along
    that axis. The setting holds one position of it, the first or the last; where it holds
    neither, the scan is only what the file claims, by name. ``log``: what the laser was
    measured to give at each of its steps."""
    set_ = dict(light.set)
    claims: dict[str, LinearValueInput] = {}
    for axis, what in (("λ", "Emission wavelength"), ("Λ", "Excitation wavelength")):
        dim = leica_dims.get(axis)
        if axis not in dims or dim is None or dim.unit != "m" or dim.count < 2:
            continue
        start, step = dim.origin * 1e9, dim.length / (dim.count - 1) * 1e9
        ends = (start, start + step * (dim.count - 1))
        moved = linear(axis, nm(start) or "", nm(round(step, 9)) or "")
        band = channel.detector.band_nm if channel.detector else None
        filter_ = f"{light.detector}-band"
        if axis == "λ" and band and filter_ in set_ and _near(band[0], ends):
            set_[filter_] = {
                **set_[filter_],
                "band_min": moved,
                "band_max": linear(axis, nm(start + band[1] - band[0]) or "", nm(round(step, 9)) or ""),
            }
            continue
        scanned = [
            part
            for part, line in zip(_lasers(light), channel.lines, strict=False)
            if line.tunable and min(ends) - 1 <= line.wavelength_nm <= max(ends) + 1
        ]
        if axis == "Λ" and len(scanned) == 1:
            set_[scanned[0]] = {**set_[scanned[0]], "wavelength": moved}
            if log is not None and len(log.power_w) == dim.count:
                for part, line in zip(_lasers(light), channel.lines, strict=False):
                    given = log.power_w if part == scanned[0] else log.fixed_w
                    if line.laser_name == log.laser and any(given):
                        set_[part] = {**set_[part], "power": along(axis, given, "W", KnownBy.MEASURED)}
            continue
        claims[what] = moved
    return replace(light, set=set_), claims


def _near(value: float, ends: Sequence[float]) -> bool:
    return any(abs(value - end) < 0.5 for end in ends)


def _lasers(light: Light) -> list[str]:
    """Its lasers, in the order of the channel's lines."""
    return [element.id for element in light.path.elements if element.kind == "LASER"]


def _claims(
    channels: Sequence[LeicaChannel | None],
    scanned: Mapping[str, LinearValueInput],
    acquisition: LeicaAcquisition,
) -> tuple[ClaimInput, ...] | None:
    """The wavelengths the file states of a channel without any part that would show them, and
    what a THUNDER cleared from its images."""
    out = [
        ClaimInput(kind=ClaimKind.OTHER, name=name, value=value)
        for name, value in scanned.items()
    ]
    for name, value in acquisition.widefield.clearing if acquisition.widefield else ():
        out.append(ClaimInput(kind=ClaimKind.OTHER, name=name, value=word(value)))
    for name, field in (
        ("Emission wavelength", "emission_nm"),
        ("Excitation wavelength", "excitation_nm"),
    ):
        said = [
            next(
                (
                    value
                    for of in (channel, channel and channel.widefield)
                    if (value := getattr(of, field, None))
                ),
                None,
            )
            for channel in channels
        ]
        if name not in scanned and any(said):
            out.append(
                ClaimInput(kind=ClaimKind.OTHER, name=name, value=along("c", said, "nm"))
            )
    return tuple(out) or None


# ---- What was set, one step after the other ----


@dataclass
class Step:
    """The channels one setting made, all at once."""

    channels: list[int]
    set: Set
    averages: Averages


def _grouping(
    channels: Sequence[LeicaChannel | None], acquisition: LeicaAcquisition, frames: Frames
) -> tuple[list[list[int]], Any]:
    """Which channels were made together, and in what order those groups were."""
    everyone = list(range(len(channels)))
    if len(everyone) == 1:
        return [everyone], None
    steps = [channel.step if channel else None for channel in channels]
    if acquisition.scanned and acquisition.sequence is not None and None not in steps:
        return [
            [n for n in everyone if steps[n] == step] for step in sorted(set(steps))
        ], IN_TURN
    if frames.starts is not None and frames.starts.shape[-1] == len(everyone):
        first = frames.starts.reshape(-1, len(everyone))[0]
        if not np.isnan(first).any() and np.ptp(first) > 0:
            return [
                [n for n in everyone if first[n] == at] for at in sorted(set(first))
            ], IN_TURN
    if not acquisition.scanned:
        # One camera cannot take two at once; whether it went through the stack in between
        # is not said.
        return [[n] for n in everyone], UNKNOWN if "z" in frames.axes else IN_TURN
    if acquisition.at_once:
        return [everyone], TOGETHER
    return [[n] for n in everyone], UNKNOWN


def _reads(
    step: Step,
    channels: Sequence[LeicaChannel | None],
    lights: Sequence[Light | None],
    dims: Sequence[str],
    kinds: Mapping[str, str],
    gives: tuple[str, ...] | None,
    dwell: float | None,
    combined: Combination | None,
) -> list[Block]:
    """What a step's detectors read at once; those that count only at a time within every laser
    pulse, or time each photon after it, do so once per pulse."""
    each: list[Block] = []
    pulsed: list[Block] = []
    rates: list[tuple[float, str | None]] = []
    for n in step.channels:
        light, channel = lights[n], channels[n]
        detector = channel.detector if channel else None
        gate = detector.gate_s if detector else None
        counting = gate is not None or (detector and detector.time_resolution_s)
        part = light.detector if light else None
        own: Set = {part: light.set[part]} if light and part else {}
        start, width = (gate[0], gate[1] - gate[0]) if gate else (None, None)
        read = ReadInput(
            part=part,
            gives=gives,
            into=(only("c", n),) if "c" in dims and "c" not in (gives or ()) else None,
            settings=settings(own, kinds) or None,
            at=constant(seconds(start)),
            duration=constant(seconds(width if counting else dwell)) or _exposure(channel),
        )
        (pulsed if counting else each).append(read)
        if counting and channel:
            rates += [
                (x.repetition_hz, x.repetition_reason) for x in channel.lines if x.repetition_hz
            ]
    if pulsed:
        # Lasers that fire together do so at one rate; a slower one is the odd pulse picked.
        # Of two that say the same, the one that states it.
        rate, reason = max(rates, key=lambda one: (one[0], one[1] is None), default=(None, None))
        every = None
        if rate:
            every = ConstantValueInput(
                quantity=seconds(1 / rate),
                known_by=KnownBy.INFERRED if reason else None,
                reason=reason,
            )
        each.append(
            repeated(
                "pulse",
                None,
                pulsed,
                TOGETHER,
                every=every,
                combined=combined,
            )
        )
    return each


def _exposure(channel: LeicaChannel | None) -> ConstantValueInput | None:
    camera = channel.widefield if channel else None
    if camera is None or not camera.exposure_time:
        return None
    if not camera.exposure_s:
        return constant(camera.exposure_time)
    return ConstantValueInput(
        quantity=camera.exposure_time,
        known_by=KnownBy.INFERRED,
        reason=f"LAS X wrote {camera.exposure_s:.6g} without a unit, read as seconds",
    )


def recorded(
    dims: Sequence[str],
    image: Any,
    tile: int | None,
    acquisition: LeicaAcquisition,
    channels: Sequence[LeicaChannel | None],
    leica_dims: Mapping[str, LeicaDimension],
    centre: tuple[float, float] | None,
    *,
    merge_of: Any | None = None,
    packed: bool = False,
    calculated: bool = False,
) -> Recorded:
    """How this image, or this tile of it, was recorded.

    ``dims``: the dataset's axes. ``channels``: along its ``c``; those the photons came
    through, for an image calculated from them. ``centre``: where the stage was, in um.
    ``merge_of``: the scan whose tiles were stitched into it, which says when; ``packed``: its
    channels are the samples of one pixel; ``calculated``: from the photons, as a lifetime is,
    so no value of it is a sum or a mean of what was read.
    """
    summed, mean = (None, None) if calculated else (SUM, MEAN)
    stacks = acquisition.scanned and acquisition.sequence == BETWEEN_STACKS
    frames = frames_of(image, tile, stacks_in_turn=stacks)
    kept = tuple(axis for axis in frames.axes if axis in dims)
    if frames.starts is not None and kept != frames.axes:
        gone = tuple(n for n, axis in enumerate(frames.axes) if axis not in dims)
        frames = replace(frames, starts=frames.starts.min(axis=gone))
    frames = replace(frames, axes=kept)
    if merge_of is not None:
        # Stamped with its first tile's frames alone; the stage was at every tile's place.
        frames = Frames(kept, None, frames_of(merge_of, None).started_at)
        centre = None

    lights: list[Light | None] = []
    scanned: dict[str, LinearValueInput] = {}
    for channel, light in zip(channels, acquisition.lights(channels), strict=True):
        if light is not None and channel is not None:
            light, claims = _spectral(light, channel, dims, leica_dims, acquisition.power_log)
            scanned |= claims
        lights.append(light)
    bleaching = None
    if merge_of is None and any(lights) and "t" in dims:
        bleaching = acquisition.bleaching(channels)
    path, (*lights, bleaching) = combine([*lights, bleaching])
    around_all: Set = {"stage": _stage(dims, acquisition, leica_dims, centre)}
    if path is None:
        plain = acquisition.image_light()
        path, around_all = plain.path, merged([plain.set, around_all])
    stated = _claims(channels, scanned, acquisition)
    if len(path.elements) == 1 and not (
        around_all["stage"] or frames.axes or merge_of is not None or acquisition.autofocus
    ):
        return Recorded(started_at=frames.started_at, stated=stated)

    if packed:
        groups, order = [[0]], None
    else:
        groups, order = _grouping(channels, acquisition, frames)
    scan = acquisition.scan
    steps = [
        Step(
            group,
            merged(
                {part: own for part, own in lights[n].set.items() if part != lights[n].detector}
                for n in group
                if lights[n] is not None
            ),
            next(
                (c.averages for n in group if (c := channels[n]) and c.averages),
                scan.averages if scan else Averages(),
            ),
        )
        for group in groups
    ]
    common, own = share([step.set for step in steps])
    kinds = kinds_of(path)
    around_all = merged([common, around_all])

    dwell = scan.pixel_dwell_time_s if scan else None
    line, pixel = ([name_of(str(d)) for d in image.dims if str(d) != "S"])[-2:]
    pointwise = acquisition.scanned and "scanner" in kinds
    gives = (line, pixel) if not pointwise else None
    if packed:
        gives = ("c", line, pixel)

    def reads(step: Step) -> list[Block]:
        each = dwell if pointwise else None
        return _reads(step, channels, lights, dims, kinds, gives, each, summed)

    def pixels(step: Step) -> Block:
        """One line of a step, as often as it was averaged."""
        found = reads(step)
        gated = any(block.kind == "LOOP" for block in found)
        block = over(
            [pixel], found, TOGETHER, every=constant(seconds(dwell)) if gated else None
        )
        block = repeated(
            "line accumulation", step.averages.line_accumulation, block, combined=summed
        )
        return repeated("line average", step.averages.line, block, combined=mean)

    every_line = constant(seconds(_line_time(scan, len(steps))))

    def framed(averages: Averages, do: Do, how: Any = None) -> Block:
        """A frame, as often as it was averaged."""
        block = over([line], do, how, every=every_line)
        block = repeated(
            "frame accumulation", averages.frame_accumulation, block, combined=summed
        )
        times = averages.frame if averages.frame != UNLIMITED else None
        return repeated("frame average", times, block, combined=mean)

    def in_turn(blocks: Sequence[Block], ats: Sequence[Any]) -> list[Block]:
        return [
            around(set_, kinds, block, at=at)
            for set_, block, at in zip(own, blocks, ats, strict=True)
        ]

    unsaid = [None] * len(steps)
    outer, inner = _nested(frames, stacks and len(steps) > 1)
    if not pointwise:
        blocks = [grouped(reads(step), TOGETHER) for step in steps]
        do = in_turn(blocks, _ats(steps, frames, outer))
    elif len(steps) > 1 and acquisition.sequence == BETWEEN_LINES and order == IN_TURN:
        lines = in_turn([pixels(step) for step in steps], unsaid)
        do, order = [framed(steps[0].averages, lines, IN_TURN)], None
    else:
        blocks = [
            _stack(frames, inner, step, framed(step.averages, pixels(step)))
            for step in steps
        ]
        do = in_turn(blocks, _ats(steps, frames, outer))

    starts = None
    if frames.starts is not None and outer:
        starts = _earliest(frames.starts, keep=len(outer))
    tree = timed(outer, starts, do, order)
    if merge_of is not None:
        tree = repeated("tile", int(merge_of.sizes.get("M", 1)), tree)
    recording = around(around_all, kinds, tree)
    if acquisition.bleach is not None and bleaching is not None:
        recording = _bleached(acquisition.bleach, bleaching, kinds, recording)
    if acquisition.autofocus is not None and "stage" in kinds:
        recording = _focused(acquisition.autofocus, recording, frames.started_at is not None)
    return Recorded(instrument(path), recording, frames.started_at, stated)


def _line_time(scan: LeicaScan | None, steps: int) -> float | None:
    """The time from one line to the next, where what LAS X wrote of it is that: the lines a
    second, times how often each was taken. In some files it is not, and with several settings
    it does not say whose."""
    if scan is None or not scan.line_time_s or not scan.scan_speed or steps > 1:
        return None
    each = (scan.averages.line or 1) * (scan.averages.line_accumulation or 1)
    fits = math.isclose(scan.line_time_s * scan.scan_speed, each, rel_tol=0.01)
    return scan.line_time_s if fits else None


def _bleached(bleach: Bleach, light: Light, kinds: Mapping[str, str], recording: Block) -> Block:
    """The recording, with the bleaching that ran right before it: which lasers, and how much of
    them was let through. Where in the picture they were sent is a region of it."""
    lit = {part: own for part, own in light.set.items() if kinds[part] in ("LASER", "MODULATOR")}
    took = ConstantValueInput(
        quantity=seconds(bleach.frames * bleach.frame_s),
        known_by=KnownBy.INFERRED,
        reason=f"{bleach.frames} bleach frames of {seconds(bleach.frame_s)} each, as set in LAS X",
    )
    hold = HoldInput(
        role=HoldRole.MANIPULATION, settings=settings(lit, kinds), duration=took
    )
    return grouped([hold, grouped(recording, at=constant("0 s"))], IN_TURN)


def _focused(autofocus: LeicaAutofocus, recording: Block, dated: bool) -> Block:
    """The recording, with the search for the focus that ran before it.

    What it found is not taken for where the stage was: LAS X does not say it stayed there. Of
    several searches it does not say which came before which frame, so only that they ran.
    """
    runs = autofocus.found
    once = len(runs) == 1
    failed = sum(z is None for z in runs)
    said = [
        "LAS X searched for the focus" + ("" if once else f" {len(runs)} times"),
        autofocus.system and f"with {autofocus.system}",
        autofocus.device and f"by moving {autofocus.device}",
        autofocus.range_m and f"over a range of {um(autofocus.range_m)}",
    ]
    description = " ".join(part for part in said if part) + "."
    if autofocus.scope:
        description += f" Set up for {', '.join(autofocus.scope)}."
    if failed:
        description += " It found none." if once else f" {failed} of them found none."
    found = None
    if once and not failed:
        found = (StageSettingsInput(part="stage", z=constant(um(runs[0]), KnownBy.MEASURED)),)
    routine = RoutineInput(
        name="Autofocus", parts=("stage",), description=description, found=found
    )
    # `startedAt` is the first frame's stamp: the search was before it, however long it took.
    first = grouped(recording, at=constant("0 s")) if dated else recording
    return grouped([routine, first], IN_TURN if once else UNKNOWN)


#: How often LAS X says a frame was averaged that was recorded until somebody stopped it.
UNLIMITED = 16383


def _stage(
    dims: Sequence[str],
    acquisition: LeicaAcquisition,
    leica_dims: Mapping[str, LeicaDimension],
    centre: tuple[float, float] | None,
) -> dict[str, Any]:
    """Where the stage was, as far as the file says: the focus is recorded even where the stage
    is not (`leica_metadata.recorded_stage_xy`)."""
    out: dict[str, Any] = {}
    if centre is not None:
        out |= {
            axis: constant(f"{at:.12g} um") for axis, at in zip("xy", centre, strict=True)
        }
    z = leica_dims.get("Z")
    if z is not None and z.unit == "m":
        out["z"] = constant(um(z.origin))
        if "z" in dims and z.count > 1:
            out["z"] = linear("z", um(z.origin) or "", um(z.length / (z.count - 1)) or "")
    mode = acquisition.scan.z_mode if acquisition.scan else None
    if out.get("z") is not None and mode and mode != "nothing":
        out["named"] = {"ZUseModeName": word(mode)}
    return out


def _nested(frames: Frames, stacks: bool) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The axes around the steps, and those each step goes through by itself."""
    if not stacks or "z" not in frames.axes:
        return frames.axes, ()
    at = frames.axes.index("z")
    return frames.axes[:at], frames.axes[at:]


def _earliest(starts: np.ndarray, *, keep: int) -> np.ndarray:
    """The first start at each position of the first ``keep`` dimensions."""
    return starts.reshape(*starts.shape[:keep], -1).min(axis=-1)


def _ats(steps: Sequence[Step], frames: Frames, outer: tuple[str, ...]) -> list[Any]:
    """When each step began, from the start of the frame (or stack) it is a part of."""
    starts = frames.starts
    if starts is None or len(steps) == 1 or starts.shape[-1] == 1:
        return [None] * len(steps)
    first = _earliest(starts, keep=len(outer))
    out = []
    for step in steps:
        after = _earliest(starts[..., step.channels], keep=len(outer)) - first
        # The stamps are good to a millisecond or so.
        within = max(1e-3, 0.01 * float(np.nanmedian(after)))
        out.append(listed(after, outer, within=within))
    return out if any(np.ptp(starts, axis=-1).ravel() > 0) else [None] * len(steps)


def _stack(frames: Frames, axes: tuple[str, ...], step: Step, block: Block) -> Block:
    """A step's own way through these axes, and when it got to each position."""
    if not axes:
        return block
    starts = None
    if frames.starts is not None and frames.starts.shape[-1] > max(step.channels):
        own = frames.starts[..., step.channels].min(axis=-1)
        turns = own.reshape(-1, *own.shape[own.ndim - len(axes) :])
        turns = turns - turns.reshape(len(turns), -1).min(axis=1).reshape(
            -1, *[1] * len(axes)
        )
        starts = steady(turns, axes)
    return over(axes, block, starts=starts)
