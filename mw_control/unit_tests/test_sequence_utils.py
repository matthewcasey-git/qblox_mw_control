"""Hardware-free unit tests for sequence-building utilities."""

import pytest

from ..sequence_generator import SequenceProgram
from ..sequence_utils import (
    _duration_ns,
    _split_duration,
    add_pulse_jmps,
    add_ramping,
    add_square_pulse,
    eval_ramping_down_function,
    eval_ramping_function,
)


class RecordingSequence:
    """Capture only the operations used by the tested helpers."""

    def __init__(self):
        self.updates = []
        self.waits = []
        self.awg = []
        self.nco = []
        self.instructions = []
        self.nops = 0

    def add_update_parameters(self, duration=4, **kwargs):
        self.updates.append(duration)

    def add_wait(self, duration, **kwargs):
        self.waits.append(duration)

    def add_awg_instruction(self, values, **kwargs):
        self.awg.append(values)

    def add_nco_instruction(self, *args, **kwargs):
        self.nco.append(args)

    def format_instructions(self, instructions):
        return instructions

    def insert_instruction(self, instructions, **kwargs):
        self.instructions.extend(instructions)

    def add_nop(self, **kwargs):
        self.nops += 1


@pytest.mark.parametrize(
    "duration",
    [4, 40, 50_000, 50_001, 65_535, 100_001],
)
def test_split_duration_preserves_total_and_valid_chunk_sizes(duration):
    chunks = _split_duration(duration)

    assert sum(chunks) == duration
    assert all(4 <= chunk <= 50_000 for chunk in chunks)


@pytest.mark.parametrize("value", [0, 1, 2, 3, 3.5, float("inf"), float("nan")])
def test_duration_validation_rejects_invalid_positive_durations(value):
    with pytest.raises((TypeError, ValueError)):
        _duration_ns("pulse_duration", value)


def test_duration_validation_allows_zero_only_when_requested():
    assert _duration_ns("ramping_time", 0, minimum=0) == 0
    with pytest.raises(ValueError):
        _duration_ns("pulse_duration", 0)


@pytest.mark.parametrize(
    "function,expected",
    [("linear", [25, 50, 75, 100]), ("sin2", [14, 49, 85, 100])],
)
def test_ramp_up_values(function, expected):
    values = [eval_ramping_function(i, 4, 100, function) for i in range(4)]
    assert values == expected


@pytest.mark.parametrize(
    "function,expected",
    [("linear", [75, 50, 25, 0]), ("sin2", [85, 49, 14, 0])],
)
def test_ramp_down_values(function, expected):
    values = [eval_ramping_down_function(i, 4, 100, function) for i in range(4)]
    assert values == expected


def test_unknown_ramp_shape_raises_clear_error():
    with pytest.raises(ValueError, match="linear.*sin2"):
        eval_ramping_function(0, 2, 100, "cubic")


def test_ramping_update_durations_sum_to_requested_duration():
    sequence = RecordingSequence()

    add_ramping(
        sequence,
        final_amp=1_000,
        ramping_duration=101,
        ramp_up=True,
        ramping_function="linear",
        label="MAIN",
    )

    assert sequence.updates == [34, 34, 33]
    assert sum(sequence.updates) == 101


def test_square_pulse_splits_long_hold_without_invalid_remainder():
    sequence = RecordingSequence()

    add_square_pulse(
        sequence,
        amp=100,
        pulse_duration=50_001,
        pulse_separation=20,
        ramping_time=0,
        ramping_function="linear",
        label="MAIN",
    )

    assert sequence.updates == [25_001, 20]
    assert sequence.waits == [25_000]
    assert sum(sequence.updates[:1] + sequence.waits) == 50_001


def test_square_pulse_rejects_ramp_longer_than_pulse():
    with pytest.raises(ValueError, match="cannot exceed"):
        add_square_pulse(RecordingSequence(), 100, 100, 20, 101, "linear", label="MAIN")


def test_jump_helper_requires_four_ordered_thresholds():
    with pytest.raises(ValueError, match="exactly four"):
        add_pulse_jmps(RecordingSequence(), 3, [1, 2, 3], "MAIN")
    with pytest.raises(ValueError, match="non-decreasing"):
        add_pulse_jmps(RecordingSequence(), 3, [1, 3, 2, 4], "MAIN")


def test_sequence_program_starts_with_init_label():
    sequence = SequenceProgram(synchronisation=False)

    assert sequence.seq_labels == ["INIT"]
    assert sequence.seq_prog.startswith("INIT:")
