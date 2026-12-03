"""Create PRE and MAIN pulse trains with different microwave settings.

This demonstrates changing frequency, amplitude, pulse duration, separation,
and ramping between calls. It builds Q1ASM without connecting to hardware.

Run from the directory containing ``mw_control`` with:
    python -m mw_control.examples.pulse_sections
"""

from ..qblox_main import QBLOX


def main() -> None:
    qcm = QBLOX(dmgr=None, cluster_ip="", connect_cluster=False)

    qcm.set_label("PRE")
    qcm.set_frequency(110e6)
    qcm.set_amplitude(0.35)
    qcm.set_pulse_duration(400e-9)
    qcm.set_pulse_separation(1.2e-6)
    qcm.set_ramping(40e-9, "linear")
    qcm.mw_pulses(num_pulses=4)

    # Change the settings before creating the next section's pulse train.
    qcm.set_label("MAIN")
    qcm.set_frequency(112e6)
    qcm.set_amplitude(0.7)
    qcm.set_pulse_duration(600e-9)
    qcm.set_pulse_separation(1.8e-6)
    qcm.set_ramping(60e-9, "sin2")
    qcm.mw_pulses(num_pulses=6)

    qcm.compile_sequence(log_code=False, execute_sequencer=False)
    qcm.log_code(print_code=True)


if __name__ == "__main__":
    main()
