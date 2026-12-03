# Tests

These tests exercise sequence generation without connecting to a Qblox Cluster.
Install pytest in your development environment if needed:

```powershell
python -m pip install pytest
```

From the directory containing the ``mw_control`` folder, run:

```powershell
python -m pytest mw_control/tests -q
```

A passing test is shown as a dot; a failure includes the assertion and traceback.
The first suite covers duration validation/splitting, ramp behavior, jump
threshold validation, and basic ``SequenceProgram`` initialization. More tests
can be added for ``QBLOX`` sequence builders and mocked Cluster interactions.
