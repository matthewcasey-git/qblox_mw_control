"""This is a demo for how to generate qblox code without having to connect to hardware. See examples folder for more."""

from .qblox_main import QBLOX

# Instantiate QBLOX class but do not connect to hardware.
qcm = QBLOX("", "10.255.6.240", connect_cluster=False)

# Uses default module and sequencer
# Sets class parameters
qcm.set_frequency(123e6)
qcm.set_amplitude(1.0)
qcm.set_pulse_duration(10e-6)
qcm.set_pulse_separation(50e-6)
qcm.set_ramping(40e-9, ramping_function="linear")
qcm.set_label("MAIN")

# Adds q1asm code to output a single frequency
qcm.single_frequency()

# Compiles the code (ready to be sent to a connected device)
qcm.compile_sequence(simplify_code=False, execute_sequencer=False)
# print here is used instead of logger.log so it prints to command line
qcm.log_code(print_code=True)
