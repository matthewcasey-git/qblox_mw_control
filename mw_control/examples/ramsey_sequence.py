"""Build a Ramsey sequence in PRE with a 15 us free-evolution delay.

The delay argument is in seconds. This example only generates and prints Q1ASM.

Run from the directory containing ``mw_control`` with:
    python -m mw_control.examples.ramsey_sequence
"""

from ..qblox_main import QBLOX


def main() -> None:
    qcm = QBLOX(dmgr=None, cluster_ip="", connect_cluster=False)
    qcm.set_label("PRE")
    qcm.set_frequency(125e6)
    qcm.set_amplitude(0.5)
    qcm.set_pulse_duration(500e-9)
    qcm.set_pulse_separation(1e-6)
    qcm.set_ramping(30e-9, "linear")

    qcm.ramsey(delay=15e-6, phase_shift=180)

    qcm.compile_sequence(log_code=False, execute_sequencer=False)
    qcm.log_code(print_code=True)


if __name__ == "__main__":
    main()
