"""Build two pulse groups with different amplitudes and phases.

The amplitude list uses normalized 0-1 values and is converted by the helper.
Zero inter-group delays keep this example on the currently supported path.

Run from the directory containing ``mw_control`` with:
    python -m mw_control.examples.multiple_pulse_groups
"""

from ..qblox_main import QBLOX


def main() -> None:
    qcm = QBLOX(dmgr=None, cluster_ip="", connect_cluster=False)
    qcm.set_label("MAIN")
    qcm.set_pulse_duration(500e-9)
    qcm.set_pulse_separation(1.5e-6)
    qcm.set_ramping(40e-9, "sin2")

    qcm.multiple_mw_pulses(
        num_pulses=[3, 5],
        amplitudes=[0.3, 0.65],
        phases=[0, 90],
        delays=[0, 0],
        validate_inputs=True,
    )

    qcm.compile_sequence(log_code=False, execute_sequencer=False)
    qcm.log_code(print_code=True)


if __name__ == "__main__":
    main()
