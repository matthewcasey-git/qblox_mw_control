"""Build a seeded, single-qubit Clifford randomized-benchmarking sequence.

This is a sequence-generation dry run; it does not connect to a Qblox Cluster.

Run from the directory containing ``mw_control`` with:
    python -m mw_control.examples.randomized_benchmarking
"""

from ..qblox_main import QBLOX


def main() -> None:
    qcm = QBLOX(dmgr=None, cluster_ip="", connect_cluster=False)
    qcm.set_label("MAIN")
    qcm.set_shots(100)
    qcm.set_frequency(135e6)
    qcm.set_amplitude(0.4)
    qcm.set_pulse_duration(300e-9)
    qcm.set_pulse_separation(900e-9)
    qcm.set_ramping(20e-9, "linear")

    qcm.clifford_rbm(num_gates=20, seed=2026)

    qcm.compile_sequence(log_code=False, execute_sequencer=False)
    qcm.log_code(print_code=True)


if __name__ == "__main__":
    main()
