"""Build a finite single-frequency tone without connecting to hardware.

Run from the directory containing ``mw_control`` with:
    python -m mw_control.examples.single_tone
"""

from ..qblox_main import QBLOX


def main() -> None:
    qcm = QBLOX(dmgr=None, cluster_ip="", connect_cluster=False)
    qcm.set_label("MAIN")
    qcm.set_frequency(123e6)
    qcm.set_amplitude(0.6)

    # ``time`` is in microseconds in single_frequency; 10 us becomes 10,000 ns.
    qcm.single_frequency(time=10)

    qcm.compile_sequence(log_code=False, execute_sequencer=False)
    qcm.log_code(print_code=True)


if __name__ == "__main__":
    main()
