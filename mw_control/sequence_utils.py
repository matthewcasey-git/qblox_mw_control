"""Utilities for building Q1ASM microwave pulse sequences."""

import logging
import math
from numbers import Real
from typing import Sequence

from .sequence_generator import SequenceProgram

logger = logging.getLogger(__name__)

_MIN_DURATION_NS = 4
_MAX_PULSE_CHUNK_NS = 50_000
_RAMP_STEP_NS = 40


def _duration_ns(name: str, value: Real, *, minimum: int = _MIN_DURATION_NS) -> int:
    """Validate a whole-number duration expressed in nanoseconds."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number of nanoseconds")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    duration = int(value)
    if duration != value:
        raise ValueError(f"{name} must be an integer number of nanoseconds")
    if duration < minimum:
        raise ValueError(f"{name} must be at least {minimum} ns")
    return duration


def _split_duration(duration: int, max_chunk: int = _MAX_PULSE_CHUNK_NS) -> list[int]:
    """Split a duration into near-equal chunks within the Q1ASM wait range."""
    count = (duration + max_chunk - 1) // max_chunk
    base, remainder = divmod(duration, count)
    chunks = [base + 1] * remainder + [base] * (count - remainder)
    if min(chunks) < _MIN_DURATION_NS:
        raise ValueError("duration cannot be split into valid Q1ASM wait chunks")
    return chunks


def add_square_pulse(
    seq_prog: SequenceProgram,
    amp: float,
    pulse_duration: float,
    pulse_separation: float,
    ramping_time: float,
    ramping_function: str,
    phase_update_between_pulses: int = 0,
    label: str = "DEFAULT",
) -> None:
    """Append a square pulse, optional ramps, and the following separation.

    Duration arguments are integer nanoseconds, as expected by ``SequenceProgram``.
    Long pulse holds are split into chunks no longer than 50,000 ns. Every emitted
    duration is at least 4 ns. When ramping is enabled, ramp durations are additional
    to the hold duration, matching the instruction sequence generated here.

    Args:
        seq_prog: Sequence builder to receive the instructions.
        amp: Amplitude value passed to the AWG offset instructions.
        pulse_duration: Hold duration in nanoseconds; must be an integer >= 4.
        pulse_separation: Following separation in nanoseconds; must be an integer >= 4.
        ramping_time: Ramp duration in nanoseconds. Zero disables ramping; otherwise
            it must be an integer >= 4 and no greater than ``pulse_duration``.
        ramping_function: Ramp shape, either ``"linear"`` or ``"sin2"``.
        phase_update_between_pulses: Value sent to the phase NCO instruction.
        label: Sequence section label passed to generated instructions.

    Raises:
        TypeError: If a duration is not numeric or the sequence builder is invalid.
        ValueError: If a duration, ramp shape, or pulse configuration is invalid.
    """
    pulse_ns = _duration_ns("pulse_duration", pulse_duration)
    separation_ns = _duration_ns("pulse_separation", pulse_separation)
    ramp_ns = _duration_ns("ramping_time", ramping_time, minimum=0)
    if ramp_ns > pulse_ns:
        raise ValueError("ramping_time cannot exceed pulse_duration")
    if ramp_ns and ramping_function not in {"linear", "sin2"}:
        raise ValueError("ramping_function must be 'linear' or 'sin2'")

    seq_prog.add_nco_instruction(
        phase_update_between_pulses,
        "phase",
        comment="Phase update to set pulse axis",
        label=label,
    )

    chunks = _split_duration(pulse_ns)
    if ramp_ns:
        add_ramping(seq_prog, amp, ramp_ns, True, ramping_function, label)

    seq_prog.add_awg_instruction(
        values=(amp, amp), instruction_type="offset", label=label
    )
    seq_prog.add_update_parameters(
        duration=chunks[0], comment="Pulse hold", label=label
    )
    for chunk in chunks[1:]:
        seq_prog.add_wait(
            duration=chunk, comment="Pulse hold continuation", label=label
        )

    if ramp_ns:
        add_ramping(seq_prog, amp, ramp_ns, False, ramping_function, label)
    seq_prog.add_awg_instruction(values=(0, 0), instruction_type="offset", label=label)
    seq_prog.add_update_parameters(
        duration=separation_ns, comment="Pulse separation", label=label
    )


def add_ramping(
    seq_prog: SequenceProgram,
    final_amp: float,
    ramping_duration: float,
    ramp_up: bool,
    ramping_function: str,
    label: str,
) -> None:
    """Append a linear or sin-squared ramp with the requested total duration.

    Args:
        seq_prog: Sequence builder to receive the instructions.
        final_amp: Target amplitude for ramp-up or starting amplitude for ramp-down.
        ramping_duration: Total ramp duration in integer nanoseconds, minimum 4 ns.
        ramp_up: True ramps from zero to ``final_amp``; false ramps down to zero.
        ramping_function: ``"linear"`` or ``"sin2"``.
        label: Sequence section label passed to generated instructions.

    Raises:
        ValueError: If duration or ramp shape is invalid.
    """
    duration_ns = _duration_ns("ramping_duration", ramping_duration)
    if ramping_function not in {"linear", "sin2"}:
        raise ValueError("ramping_function must be 'linear' or 'sin2'")

    interval_count = max((duration_ns + _RAMP_STEP_NS - 1) // _RAMP_STEP_NS, 1)
    base, remainder = divmod(duration_ns, interval_count)
    interval_durations = [base + 1] * remainder + [base] * (interval_count - remainder)
    if min(interval_durations) < _MIN_DURATION_NS:
        raise ValueError("ramp duration cannot be represented with valid Q1ASM updates")

    step_count = interval_count + 1
    for step in range(step_count):
        if ramp_up:
            current_amp = eval_ramping_function(
                step, step_count, final_amp, ramping_function
            )
        else:
            current_amp = eval_ramping_down_function(
                step, step_count, final_amp, ramping_function
            )
        seq_prog.add_awg_instruction(
            values=(current_amp, current_amp), instruction_type="offset", label=label
        )
        if step < interval_count:
            seq_prog.add_update_parameters(
                duration=interval_durations[step], comment="Ramping step", label=label
            )


def _validate_ramp(step: int, num_steps: int, function: str) -> None:
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 2:
        raise ValueError("num_steps must be an integer of at least 2")
    if isinstance(step, bool) or not isinstance(step, int) or not 0 <= step < num_steps:
        raise ValueError("step must be an integer in [0, num_steps)")
    if function not in {"linear", "sin2"}:
        raise ValueError("function must be 'linear' or 'sin2'")


def eval_ramping_function(
    step: int, num_steps: int, final_amp: float, function: str = "linear"
) -> int:
    """Return one integer amplitude value on a ramp from zero to ``final_amp``.

    Args:
        step: Zero-based ramp step, from 0 through ``num_steps - 1``.
        num_steps: Number of amplitude values; must be at least 2.
        final_amp: Final amplitude value.
        function: Ramp shape: ``"linear"`` or ``"sin2"``.

    Returns:
        Integer amplitude for this step.

    Raises:
        ValueError: If the step, step count, or function name is invalid.
    """
    _validate_ramp(step, num_steps, function)
    fraction = (step + 1) / num_steps
    if function == "linear":
        return int(final_amp * fraction)
    return int(final_amp * math.sin((math.pi / 2) * fraction) ** 2)


def eval_ramping_down_function(
    step: int, num_steps: int, final_amp: float, function: str = "linear"
) -> int:
    """Return one integer amplitude value on a ramp from ``final_amp`` to zero.

    Args:
        step: Zero-based ramp step, from 0 through ``num_steps - 1``.
        num_steps: Number of amplitude values; must be at least 2.
        final_amp: Starting amplitude value.
        function: Ramp shape: ``"linear"`` or ``"sin2"``.

    Returns:
        Integer amplitude for this step.

    Raises:
        ValueError: If the step, step count, or function name is invalid.
    """
    _validate_ramp(step, num_steps, function)
    fraction = (num_steps - step - 1) / num_steps
    if function == "linear":
        return int(final_amp * fraction)
    return int(final_amp * math.sin((math.pi / 2) * fraction) ** 2)


def setup_sequence(
    seq_prog: SequenceProgram, marker: int = 1, doMarkerSetting: bool = True
) -> None:
    """Create the standard PRE/MAIN/POST and trigger sections.

    Args:
        seq_prog: Sequence builder to initialize.
        marker: Integer marker value applied at the start of PRE, MAIN, and POST.
            Its hardware-specific range is not defined here.
        doMarkerSetting: If true, add the marker transitions in the standard sections.

    Returns:
        None. Mutates ``seq_prog`` by adding labels, markers, and update instructions.
    """

    labels = ("PRE", "MAIN", "POST", "TRIG_ONE", "TRIG_TWO", "TRIG_THREE", "STOP")
    for label in labels:
        seq_prog.add_label(label)

    if doMarkerSetting:
        for label in ("PRE", "MAIN", "POST"):
            seq_prog.set_marker(seq_prog, marker, label)

    for label in ("PRE", "MAIN", "POST"):
        seq_prog.add_update_parameters(4, label=label)

    if doMarkerSetting:
        for label in ("TRIG_ONE", "TRIG_TWO", "TRIG_THREE"):
            seq_prog.set_marker(seq_prog, 0, label)

    for label in ("TRIG_ONE", "TRIG_TWO", "TRIG_THREE"):
        seq_prog.add_update_parameters(4, label=label)


def add_pulse_jmps(
    seq_prog: SequenceProgram,
    pulse_register_index: int,
    critical_integers: Sequence[int],
    label: str,
) -> None:
    """Add threshold jumps selecting X+/Y+/X-/Y- pulse labels. This is used in RBM.

    Args:
        seq_prog: Sequence builder to receive the jump instructions.
        pulse_register_index: Register containing the pulse selector.
        critical_integers: Four integer thresholds in non-decreasing order.
        label: Sequence section label where the jumps are inserted.

    Raises:
        TypeError: If thresholds are not integers.
        ValueError: If there are not exactly four thresholds or they are unordered.
    """
    if len(critical_integers) != 4:
        raise ValueError("critical_integers must contain exactly four thresholds")
    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in critical_integers
    ):
        raise TypeError("critical_integers must contain integers")
    if list(critical_integers) != sorted(critical_integers):
        raise ValueError("critical_integers must be in non-decreasing order")

    destinations = ("X_PLUS", "Y_PLUS", "X_NEG", "Y_NEG")
    descriptions = ("Pulse is X+", "Pulse is Y+", "Pulse is X-", "Pulse is Y-")
    for threshold, destination, description in zip(
        critical_integers, destinations, descriptions
    ):
        seq_prog.insert_instruction(
            seq_prog.format_instructions(
                [
                    (
                        "jlt",
                        f"R{pulse_register_index}, {threshold}, @{destination}",
                        description,
                    )
                ]
            ),
            label=label,
        )
        if destination != "Y_NEG":
            seq_prog.add_nop(label=label)


def pulse_with_amp_shift(
    seq_prog: SequenceProgram,
    amp: float,
    pulse_duration: float,
    pulse_separation: float,
    label: str,
) -> None:
    """Append a pulse that steps from half amplitude to full amplitude.

    Args:
        seq_prog: Sequence builder to receive instructions.
        amp: Amplitude value used for the full pulse; half of it is used first.
        pulse_duration: Pulse duration in nanoseconds, split equally between steps.
        pulse_separation: Following separation in nanoseconds.
        label: Sequence section label.
    """
    a1 = int(amp)
    a2 = int(amp / 2)
    seq_prog.add_awg_instruction(
        values=(a2, a2), instruction_type="offset", label=label
    )
    seq_prog.add_update_parameters(
        duration=int(pulse_duration / 2), comment="Amplitude step", label=label
    )
    seq_prog.add_awg_instruction(
        values=(a1, a1), instruction_type="offset", label=label
    )
    seq_prog.add_update_parameters(
        duration=int(pulse_duration / 2), comment="Pulse hold", label=label
    )
    seq_prog.add_awg_instruction(values=(0, 0), instruction_type="offset", label=label)
    seq_prog.add_update_parameters(
        duration=int(pulse_separation), comment="Pulse separation", label=label
    )


def pulse_with_phase_shift(
    seq_prog: SequenceProgram,
    amp: float,
    pulse_duration: float,
    pulse_separation: float,
    label: str,
) -> None:
    """Append a pulse with a 180-degree phase delta at its midpoint.

    Args:
        seq_prog: Sequence builder to receive instructions.
        amp: Amplitude value passed to the AWG offset instructions.
        pulse_duration: Pulse duration in nanoseconds, split equally around the phase update.
        pulse_separation: Following separation in nanoseconds.
        label: Sequence section label.
    """
    seq_prog.add_awg_instruction(
        values=(amp, amp), instruction_type="offset", label=label
    )
    seq_prog.add_update_parameters(
        duration=int(pulse_duration / 2), comment="Pulse first half", label=label
    )
    seq_prog.add_nco_instruction(
        180, "phase_delta", comment="Phase shift mid pulse", label=label
    )
    seq_prog.add_update_parameters(
        duration=int(pulse_duration / 2), comment="Pulse second half", label=label
    )
    seq_prog.add_awg_instruction(values=(0, 0), instruction_type="offset", label=label)
    seq_prog.add_update_parameters(
        duration=int(pulse_separation), comment="Pulse separation", label=label
    )


def pulse_with_frequency_shift(
    seq_prog: SequenceProgram,
    amp: float,
    pulse_duration: float,
    pulse_separation: float,
    label: str,
) -> None:
    """Append a pulse with a midpoint frequency instruction change.

    Args:
        seq_prog: Sequence builder to receive instructions.
        amp: Amplitude value used for both pulse halves, with the first scaled by 0.65.
        pulse_duration: Pulse duration in nanoseconds, split equally between halves.
        pulse_separation: Following separation in nanoseconds.
        label: Sequence section label.

    Note:
        The frequency instruction values (123 and 246) are fixed in this helper;
        their physical units are not specified here.
    """
    a1 = int(amp * 0.65)
    a2 = int(amp)
    seq_prog.add_nco_instruction(
        123, "freq", comment="Freq shift mid pulse", label=label
    )
    seq_prog.add_awg_instruction(
        values=(a1, a1), instruction_type="offset", label=label
    )
    seq_prog.add_update_parameters(
        duration=int(pulse_duration / 2), comment="Pulse first half", label=label
    )
    seq_prog.add_nco_instruction(
        246, "freq", comment="Freq shift mid pulse", label=label
    )
    seq_prog.add_awg_instruction(
        values=(a2, a2), instruction_type="offset", label=label
    )
    seq_prog.add_update_parameters(
        duration=int(pulse_duration / 2), comment="Pulse second half", label=label
    )
    seq_prog.add_awg_instruction(values=(0, 0), instruction_type="offset", label=label)
    seq_prog.add_nco_instruction(123, "freq", comment="Freq shift reset", label=label)
    seq_prog.add_update_parameters(
        duration=int(pulse_separation), comment="Pulse separation", label=label
    )
