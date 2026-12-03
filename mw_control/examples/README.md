# QBLOX sequence examples

These examples use ``connect_cluster=False``. They build and print sequence
code only; they do not connect to or control hardware.

Run them from the directory that contains the ``mw_control`` folder, for
example:

```powershell
python -m mw_control.examples.single_tone
python -m mw_control.examples.pulse_sections
python -m mw_control.examples.ramsey_sequence
python -m mw_control.examples.multiple_pulse_groups
python -m mw_control.examples.walsh_sequence
python -m mw_control.examples.randomized_benchmarking
python -m mw_control.examples.phase_noise_pulses
```

The generated Q1ASM output is printed to the terminal. The scripts are
intended as starting points for reviewing sequence construction before using
a connected Cluster.
