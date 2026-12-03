"""Low-level control of Qblox Cluster hardware.

The :class:`QBLOXCluster` class wraps the Qblox Instruments Cluster API to
discover connected modules, prepare QCM sequencer programs, configure outputs,
and start sequencers. Sequence definitions are kept in memory and written to
``program_logs`` as JSON before they are uploaded.

This module requires the ``qblox-instruments`` and QCoDeS packages. Creating a
driver instance connects to the configured Cluster and may reset the hardware;
pass ``reset=False`` to skip that reset. Call :meth:`QBLOXCluster.close` when
the driver is no longer needed.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable

from qblox_instruments import Cluster, ClusterType
from qblox_instruments.qcodes_drivers.module import Module
from qcodes.instrument import find_or_create_instrument

logger = logging.getLogger(__name__)

NUM_SEQUENCERS = 6
DEFAULT_NCO_FREQUENCY_HZ = 10e6


class QBLOXCluster:
    """Manage a Qblox Cluster and its QCM sequencers.

    The driver discovers the connected modules, stores sequence data for each
    discovered QCM slot, and provides helpers for configuring and running
    sequencers. Construction opens the Cluster connection and, by default,
    resets the hardware.

    Args:
        device_ip: Cluster IP address. ``None`` requests a simulated Cluster.
        device_name: QCoDeS instrument name for this Cluster.
        reference: Cluster 10 MHz reference source, such as ``"internal"`` or
            ``"external"``.
        reset: Whether to reset the Cluster during construction.

    Raises:
        RuntimeError: If no QCM module is connected.
        QCoDeS or Qblox API exception: If connection or setup fails, the
            original exception is propagated after the Cluster is closed.

    Note:
        Current sequence upload helpers address the first discovered QCM's
        sequencers. Multi-QCM selection should be made explicit before relying
        on those helpers for a system with multiple QCMs.
    """

    def __init__(
        self,
        device_ip: str | None,
        device_name: str,
        reference: str = "internal",
        reset: bool = True,
    ) -> None:
        """Connect to a Cluster and initialize driver state.

        A successful construction owns the Cluster connection. The caller
        should call :meth:`close` when finished.

        Args:
            device_ip: Cluster address string passed as the QCoDeS instrument
                identifier. Use ``None`` to configure the simulated Cluster.
            device_name: String used as the QCoDeS instrument name.
            reference: Reference source string passed to the Qblox API; this
                codebase uses ``"internal"`` and ``"external"``.
            reset: If ``True``, reset the Cluster during initialization. If
                ``False``, leave its current hardware state unchanged.

        Raises:
            RuntimeError: If no QCM modules are discovered.
            QCoDeS or Qblox API exception: Setup errors are re-raised after
                attempting to close the Cluster connection.
        """
        self.device_ip = device_ip
        self.device_name = device_name
        self.reference = reference

        self.cluster = self.init_cluster(reference)
        try:
            if reset:
                self.cluster.reset()

            self.qcm_modules = self.cluster.get_connected_modules(
                lambda module: module.is_qcm_type
            )
            if not self.qcm_modules:
                raise RuntimeError(
                    f"No QCM modules are connected to Cluster {device_name!r} "
                    f"at {device_ip!r}."
                )

            self.qcm_module = next(iter(self.qcm_modules.values()))
            self.qcm_nco_freq = [DEFAULT_NCO_FREQUENCY_HZ] * NUM_SEQUENCERS
            self.num_qcms = len(self.qcm_modules)

            self.modules = self.cluster.get_connected_modules()
            self.module_num = len(self.modules)

            self.qcm_sequencers = [
                getattr(self.qcm_module, f"sequencer{i}") for i in range(NUM_SEQUENCERS)
            ]

            # Track first-upload behavior independently for every sequencer.
            self.first_program = [True] * NUM_SEQUENCERS

            self.sequences = {
                slot: {
                    sequencer: {
                        "waveforms": {},
                        "weights": {},
                        "acquisitions": {},
                        "program": "",
                    }
                    for sequencer in range(NUM_SEQUENCERS)
                }
                for slot in self.qcm_modules
            }
        except Exception:
            # Do not leak the connection if initialization leaves this object
            # unusable (for example, when no QCM is installed).
            logger.exception(
                "Failed to initialize Qblox Cluster %r at %r",
                device_name,
                device_ip,
            )
            try:
                self.cluster.close()
            except Exception:
                logger.exception(
                    "Failed to close Cluster %r after initialization failed",
                    device_name,
                )
            raise

    def init_cluster(self, reference: str) -> Cluster:
        """Create or retrieve this device's QCoDeS Cluster instrument.

        Args:
            reference: Reference source string passed to the Cluster API. The
                current driver configuration uses ``"internal"`` or
                ``"external"``.

        Returns:
            The connected (or simulated, when ``device_ip`` is ``None``)
            QCoDeS Cluster instrument.
        """
        temp_cluster: Cluster = find_or_create_instrument(
            Cluster,
            recreate=False,
            name=self.device_name,
            identifier=self.device_ip,
            dummy_cfg=(
                {
                    2: ClusterType.CLUSTER_QCM,
                    4: ClusterType.CLUSTER_QRM,
                    6: ClusterType.CLUSTER_QCM_RF,
                    8: ClusterType.CLUSTER_QRM_RF,
                    10: ClusterType.CLUSTER_QTM,
                    12: ClusterType.CLUSTER_QRC,
                }
                if self.device_ip is None
                else None
            ),
        )
        temp_cluster.reference_source(reference)
        logger.debug(temp_cluster.get_system_status())
        return temp_cluster

    def set_reference(self) -> None:
        self.cluster.reference_source(self.reference)

    def get_connected_modules(
        self, filter_fn: Callable[[Module], bool] | None = None
    ) -> dict[int, Module]:
        """Return present modules, optionally filtered by a predicate.

        Args:
            filter_fn: Optional callable that receives a Qblox ``Module`` and
                returns ``True`` to include it. If omitted, all present
                modules are included.

        Returns:
            A dictionary mapping each included module's Cluster slot index to
            its QCoDeS module object.
        """
        return {
            module.slot_idx: module
            for module in self.cluster.modules
            if module.present() and (filter_fn is None or filter_fn(module))
        }

    def print_cluster(self) -> None:
        """Log the current Cluster system status at debug level."""
        logger.debug(self.cluster.get_system_status())

    def run_sequence(
        self, module: int, sequencers: list[int], snapshot: bool = False
    ) -> None:
        """Upload, arm, and start the requested sequencers on a QCM.

        Args:
            module: Cluster slot index of the module, as used by
                ``self.modules``.
            sequencers: List of sequencer indices to upload and arm. This
                implementation has six sequencers, indexed from 0 through 5.
                An empty list performs no upload or start operation.
            snapshot: If ``True``, print an updated readable Cluster snapshot
                after the operation.

        Raises:
            KeyError: If ``module`` is not a connected slot index.
            RuntimeError: If sequence JSON writing or upload fails.
            Qblox API exception: Errors from arming, starting, or snapshot operations
                may propagate from the Qblox API.
        """
        current_module = self.modules[module]
        for sequencer in sequencers:
            self.create_json(module, sequencer)
            current_module.arm_sequencer(sequencer)

        if sequencers:
            # With no index, the Qblox API starts every armed sequencer.
            current_module.start_sequencer()

        if snapshot:
            self.cluster.print_readable_snapshot(update=True)

    def load_sequence(
        self, module: int, sequencers: list[int], snapshot: bool = False
    ) -> None:
        """Upload selected sequences without arming or starting them.

        Args:
            module: Cluster slot index of the QCM, as used by
                ``self.sequences``.
            sequencers: List of sequencer indices to upload; this implementation
                has indices 0 through 5.
            snapshot: If ``True``, print an updated readable Cluster snapshot
                after the uploads.

        Raises:
            RuntimeError: If sequence JSON writing or upload fails.
            KeyError: If ``module`` or a sequencer key is absent from the
                driver's sequence state.
        """
        for sequencer in sequencers:
            self.create_json(module, sequencer)

        if snapshot:
            self.cluster.print_readable_snapshot(update=True)

    def execute_sequencers(
        self, module: int, sequencers: list[int], snapshot: bool = False
    ) -> None:
        """Arm and start previously uploaded sequences on a module.

        Args:
            module: Cluster slot index of the module, as used by
                ``self.modules``.
            sequencers: List of previously loaded sequencer indices to arm.
                This implementation has six sequencers, indexed 0 through 5.
                An empty list performs no arm or start operation.
            snapshot: If ``True``, print an updated readable Cluster snapshot
                after the operation.

        Raises:
            KeyError: If ``module`` is not a connected slot index.
            Qblox API exception: Errors from arming, starting, or snapshot operations
                may propagate from the Qblox API.
        """
        current_module = self.modules[module]
        for sequencer in sequencers:
            current_module.arm_sequencer(sequencer)

        if sequencers:
            current_module.start_sequencer()

        if snapshot:
            self.cluster.print_readable_snapshot(update=True)

    def assign_qcm_waveforms(
        self, module: int, sequencer: int, waveforms: dict
    ) -> None:
        """Store waveform definitions for a later sequence upload.

        Args:
            module: QCM Cluster slot index, which must be a key in
                ``self.sequences``.
            sequencer: Sequencer index, from 0 through 5 in this driver.
            waveforms: Dictionary stored under the sequence's ``"waveforms"``
                field and later passed to the Qblox sequence update API. This
                method does not validate the dictionary's contents; its
                structure must match the Qblox API's sequence schema.

        Raises:
            KeyError: If ``module`` or ``sequencer`` is not in the stored
                sequence state.
        """
        self.sequences[module][sequencer]["waveforms"] = waveforms

    def assign_qcm_sequence_program(
        self, module: int, sequencer: int, sequence_program: str
    ) -> None:
        """Store Q1ASM source for a later sequence upload.

        Args:
            module: QCM Cluster slot index, which must be a key in
                ``self.sequences``.
            sequencer: Sequencer index, from 0 through 5 in this driver.
            sequence_program: Q1ASM program text stored under the sequence's
                ``"program"`` field. Assembly syntax is not checked here.

        Raises:
            KeyError: If ``module`` or ``sequencer`` is not in the stored
                sequence state.
        """
        self.sequences[module][sequencer]["program"] = sequence_program

    def create_json(
        self, module: int, sequencer: int, filename: str | None = None
    ) -> str:
        """Write a sequence JSON file and upload it to the selected sequencer.

        Args:
            module: QCM Cluster slot index used to select stored sequence data.
            sequencer: Sequencer index, from 0 through 5 in this driver.
            filename: Optional output filename. A relative name is written
                under the module's ``program_logs`` directory; an absolute
                path is used as provided. If omitted, a name is generated from
                the device name, module slot, and sequencer index.

        Returns:
            Path to the JSON file that was written and uploaded.

        Raises:
            RuntimeError: If the JSON file cannot be written or the sequence
                cannot be uploaded. The original error is chained as the cause.
            KeyError: If ``module`` or ``sequencer`` is not in stored sequence
                state.
        """
        if filename is None:
            filename = f"{self.device_name} - M{module}S{sequencer}.json"
        folderpath = os.path.join(os.path.dirname(__file__), "program_logs")
        filepath = os.path.join(folderpath, filename)

        try:
            os.makedirs(folderpath, exist_ok=True)
            with open(filepath, "w", encoding="utf-8") as file:
                json.dump(self.sequences[module][sequencer], file, indent=4)
        except (OSError, TypeError, ValueError) as exc:
            logger.exception(
                "Failed to write sequence JSON to %r for module %s sequencer %s",
                filepath,
                module,
                sequencer,
            )
            raise RuntimeError(
                f"Could not write sequence JSON to {filepath!r}"
            ) from exc

        try:
            self.load_json(filepath, module, sequencer)
        except Exception as exc:
            logger.exception(
                "Failed to upload sequence JSON %r to module %s sequencer %s",
                filepath,
                module,
                sequencer,
            )
            raise RuntimeError(
                f"Could not upload sequence for module {module}, sequencer {sequencer}"
            ) from exc

        return filepath

    def load_json(
        self, filename: str | os.PathLike[str], module: int, sequencer: int
    ) -> None:
        """Load a sequence JSON file and assign it to a sequencer.

        The first successful upload to a sequencer erases its existing program
        and installs the assembler output immediately. Later uploads preserve
        existing program state according to the Qblox driver API - this implements 'double buffering' preloading.

        Args:
            filename: Absolute file path, or a path relative to this Python
                module's directory. The JSON object must contain keyword fields
                accepted by the Qblox sequencer's ``update_sequence`` method.
            module: QCM Cluster slot index used to update the driver's cached
                sequence data after upload.
            sequencer: Sequencer index used for the upload; this driver has
                indices 0 through 5.

        Raises:
            OSError: If the file cannot be read.
            json.JSONDecodeError: If the file is not valid JSON.
            RuntimeError: If the Qblox API rejects the sequence.
            KeyError: If ``module`` or ``sequencer`` is missing from driver
                state.
        """
        filepath = (
            os.fspath(filename)
            if os.path.isabs(filename)
            else os.path.join(os.path.dirname(__file__), filename)
        )
        try:
            with open(filepath, "r", encoding="utf-8") as file:
                loaded_sequence = json.load(file)
        except OSError:
            logger.exception("Failed to read sequence JSON from %r", filepath)
            raise
        except json.JSONDecodeError:
            logger.exception("Invalid sequence JSON in %r", filepath)
            raise

        try:
            self.qcm_sequencers[sequencer].update_sequence(
                **loaded_sequence,
                erase_existing=self.first_program[sequencer],
                immediate_asm_install=self.first_program[sequencer],
            )
        except Exception as exc:
            logger.exception(
                "Qblox rejected sequence for module %s sequencer %s",
                module,
                sequencer,
            )
            raise RuntimeError(
                f"Qblox rejected sequence for module {module}, sequencer {sequencer}"
            ) from exc

        self.sequences[module][sequencer] = loaded_sequence
        self.first_program[sequencer] = False

    def config_cont_qcm(
        self, module: int, sequencer: int, all: bool = False, waveform_idx: int = 0
    ):
        """Configure continuous AWG mode for the sequencer(s) on the specified module only if it's a QCM.

        If the module is not present or not a QCM-type module the function will
        log a warning and return without applying any configuration.

        Args:
            module: Cluster slot index looked up in ``self.modules``.
            sequencer: Sequencer index to configure when ``all`` is ``False``;
                this driver exposes indices 0 through 5.
            all: If ``True``, configure all six sequencers on the module and
                ignore ``sequencer``.
            waveform_idx: Integer waveform index passed to the Qblox
                continuous-mode waveform selector. Its accepted range is
                determined by the Qblox API.

        """
        try:
            target_module = self.modules[module]
        except KeyError:
            logger.warning(
                f"Module {module} not found in connected modules; skipping continuous QCM config"
            )
            return

        if not getattr(target_module, "is_qcm_type", False):
            logger.warning(
                f"Module {module} is not a QCM module; skipping continuous QCM config"
            )
            return

        # Use the module's sequencer(s) for configuration
        if all:
            for i in range(6):
                seq = getattr(target_module, f"sequencer{i}")
                seq.cont_mode_en_awg_path0(True)
                seq.cont_mode_waveform_idx_awg_path0(waveform_idx)
        else:
            seq = getattr(target_module, f"sequencer{sequencer}")
            seq.cont_mode_en_awg_path0(True)
            seq.cont_mode_waveform_idx_awg_path0(waveform_idx)

    def config_awg_qcm(
        self, module: int, sequencer: int, all: bool = False, sync: bool = True
    ):
        """Configure AWG mode for sequencers on the specified module only if it's a QCM.

        If the module is not present or not a QCM-type module the function will
        log a warning and return without applying any configuration.

        Args:
            module: Cluster slot index looked up in ``self.modules``.
            sequencer: Sequencer index to configure when ``all`` is ``False``;
                this driver exposes indices 0 through 5.
            all: If ``True``, configure all six sequencers and ignore
                ``sequencer``.
            sync: If ``True``, enable the sequencer's Qblox ``sync_en`` setting
                before enabling AWG modulation. If ``False``, leave that
                setting untouched.

        """

        try:
            target_module = self.modules[module]
        except KeyError:
            logger.warning(
                f"Module {module} not found in connected modules; skipping AWG config"
            )
            return

        # Check whether the module is a QCM-type module
        if not getattr(target_module, "is_qcm_type", False):
            logger.warning(f"Module {module} is not a QCM module; skipping AWG config")
            return

        # Configures the sequencers in the given QCM module to AWG mode
        sequencers = [getattr(target_module, f"sequencer{i}") for i in range(6)]

        if all:
            for i in range(6):
                if sync:
                    sequencers[i].sync_en(
                        True
                    )  # IMPORTANT! This is how we sync up the different sequencers so they all start at the same time.
                sequencers[i].mod_en_awg(
                    True
                )  # IMPORTANT! This is where we enable modulation of the awg envelope with whatever frequency the nco is set to.
        else:
            if sync:
                sequencers[sequencer].sync_en(True)
            sequencers[sequencer].mod_en_awg(True)

    def set_nco_qcm(self, module: int, sequencer: int, freq: float | None = None):
        """Set the NCO frequency on a QCM sequencer if the module is present and is a QCM.

        Validates the module index and that the module is QCM-type. Also validates
        the frequency is within the allowed range (-5e8 .. +5e8). Logs warnings
        and returns without applying changes on failure.

        If no frequency is provided it defaults to the driver's tracked value,
        initially 10 MHz. Frequency values are in hertz and this implementation
        accepts values from -500 MHz through +500 MHz, inclusive.

        Args:
            module: Cluster slot index looked up in ``self.modules``.
            sequencer: Sequencer index, from 0 through 5 in this driver.
            freq: Optional frequency in hertz. Values are converted to ``float``
                and must be within the inclusive range -500e6 to +500e6. If
                omitted, the tracked frequency for this sequencer is applied.

        """
        # Safely get the target module
        try:
            target_module = self.modules[module]
        except KeyError:
            logger.warning(
                f"Module {module} not found in connected modules; skipping NCO frequency set"
            )
            return

        # Ensure the module is a QCM-type
        if not getattr(target_module, "is_qcm_type", False):
            logger.warning(
                f"Module {module} is not a QCM module; skipping NCO frequency set"
            )
            return

        # Validate frequency bounds
        if freq is None:
            freq = self.qcm_nco_freq[
                sequencer
            ]  # Use internal tracking of NCO frequency if not provided
        try:
            freq_val = float(freq)
        except (TypeError, ValueError):
            logger.warning(
                f"Invalid frequency value provided: {freq}; skipping NCO frequency set"
            )
            return

        if not (-5e8 <= freq_val <= 5e8):
            logger.warning(
                f"Frequency {freq_val} out of allowed range (-5e8 .. 5e8); skipping NCO frequency set"
            )
            return

        # Apply NCO frequency to the specified sequencer on the target module
        try:
            seq = getattr(target_module, f"sequencer{sequencer}")
            seq.nco_freq(freq_val)
            self.qcm_nco_freq[sequencer] = (
                freq_val  # Update internal tracking of NCO frequency
            )
        except (TypeError, RuntimeError):
            logger.warning(
                f"Failed to set NCO frequency on module {module} sequencer {sequencer}"
            )
            return

    def reset_outputs(self, module: int) -> None:
        """Disconnect all configured outputs on a connected module."""
        self.modules[module].disconnect_outputs()

    def connect_qcm_seq(
        self, module: int, sequencer: int, connections: str, reset_outputs: bool = True
    ):
        """Connect a QCM sequencer using the provided connection string(s).

        The `connections` string may be a single connection or a comma-separated
        list of connections. Each connection must be either:
          - <direction><channel>
          - <direction><I-channel>_<Q-channel>
        where ``<direction>`` is ``in``, ``out``, or ``io``, and channel
        indices are decimal non-negative integers. The physical channel ranges
        are defined by the Qblox API and are not checked by this method.

        Args:
            module: Cluster slot index looked up in ``self.modules``.
            sequencer: Sequencer index passed to the Qblox connection API; this
                driver exposes indices 0 through 5.
            connections: Non-empty connection token or comma-separated tokens,
                for example ``"out0"`` or ``"out0_1, out2"``. Tokens must
                match the formats above.
            reset_outputs: If ``True``, disconnect the module's current output
                routes before applying the new sequencer connections.

        Returns:
            ``None``. Invalid connection text, a missing module, or a
            non-QCM module is logged and skipped. The Qblox API may reject
            otherwise well-formed but unsupported connections.
        """
        # Safely get the target module
        try:
            target_module = self.modules[module]
        except KeyError:
            logger.warning(
                f"Module {module} not found in connected modules; skipping connect_qcm_seq"
            )
            return

        # Ensure the module is a QCM-type
        if not getattr(target_module, "is_qcm_type", False):
            logger.warning(
                f"Module {module} is not a QCM module; skipping connect_qcm_seq"
            )
            return

        # Validate connections string
        if not isinstance(connections, str) or not connections.strip():
            logger.warning(
                "Invalid connections string provided; expected non-empty string; skipping connect_qcm_seq"
            )
            return

        single_pattern = re.compile(r"^(in|out|io)(\d+)$")
        pair_pattern = re.compile(r"^(in|out|io)(\d+)_(\d+)$")

        conn_list = [c.strip() for c in connections.split(",") if c.strip()]
        if not conn_list:
            logger.warning(
                "No valid connection entries found; skipping connect_qcm_seq"
            )
            return

        for entry in conn_list:
            if not (single_pattern.match(entry) or pair_pattern.match(entry)):
                logger.warning(
                    f"Connection '{entry}' does not match required format; skipping connect_qcm_seq"
                )
                return

        # All validations passed — perform disconnect/connect
        try:
            if reset_outputs:
                target_module.disconnect_outputs()
            target_module.connect_sequencer(sequencer, connections)
        except RuntimeError:
            logger.warning(
                f"Failed to connect sequencer {sequencer} on module {module} with connections '{connections}'"
            )
            return

    def close(self) -> None:
        """Close the QCoDeS Cluster connection."""
        self.cluster.close()

    def enable_LINQ(self, LINQ_ID: int = 16, LINQ_sequencer: int = 5) -> None:
        """Route a QCM sequencer to the requested LINQ identifier.

        The method clears the Cluster router before adding the local route.

        Args:
            LINQ_ID: Integer LINQ identifier passed to ``set_local_route``.
                The identifier's valid range is defined by the Qblox API.
            LINQ_sequencer: QCM sequencer index used for the route; this driver
                exposes indices 0 through 5.
        """
        self.cluster.clear_router()
        linq_sequencer = self.qcm_sequencers[LINQ_sequencer]
        self.qcm_module.set_local_route(LINQ_ID, [linq_sequencer])
        logger.log(self.qcm_module.get_router_config())
