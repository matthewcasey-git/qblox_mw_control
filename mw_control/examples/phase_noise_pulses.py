"""Build microwave pulses with a phase-noise loop between updates.

The noise amplitude is normalized to 0-1 and the characteristic frequency is
in hertz. This example generates Q1ASM without connecting to hardware.

Run from the directory containing ``mw_control`` with:
    python -m mw_control.examples.phase_noise_pulses
"""

from ..qblox_main import QBLOX


def main() -> None:
    qcm = QBLOX(dmgr=None, cluster_ip="", connect_cluster=False)
    qcm.set_label("MAIN")
    qcm.set_frequency(140e6)
    qcm.set_amplitude(0.55)
    qcm.set_pulse_duration(4e-6)
    qcm.set_pulse_separation(5e-6)
    qcm.set_ramping(100e-9, "sin2")

    qcm.phase_noise_pulses(
        num_pulses=3,
        noise_amplitude=0.1,
        characteristic_nosie_frequency=2e6,
        stay_high=False,
        phase=0,
    )

    qcm.compile_sequence(log_code=False, execute_sequencer=False)
    qcm.log_code(print_code=True)


if __name__ == "__main__":
    main()
