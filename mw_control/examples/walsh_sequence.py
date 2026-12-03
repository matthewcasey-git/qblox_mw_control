"""Build a Walsh order 3 sequence to demonstrate phase-patterned pulses.

Run from the directory containing ``mw_control`` with:
    python -m mw_control.examples.walsh_sequence
"""

from ..qblox_main import QBLOX


def main() -> None:
    qcm = QBLOX(dmgr=None, cluster_ip="", connect_cluster=False)
    qcm.set_label("MAIN")
    qcm.set_frequency(130e6)
    qcm.set_amplitude(0.45)
    qcm.set_pulse_duration(400e-9)
    qcm.set_pulse_separation(1e-6)
    qcm.set_ramping(25e-9, "linear")

    qcm.walsh_n_pulses(num_pi_2=16, walsh_order=3)

    qcm.compile_sequence(log_code=False, execute_sequencer=False)
    qcm.log_code(print_code=True)


if __name__ == "__main__":
    main()
