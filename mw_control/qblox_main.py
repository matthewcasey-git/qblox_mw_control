"""High-level Qblox microwave-sequence builder and Cluster controller.

``QBLOX`` stores microwave settings, builds Q1ASM sequences, and optionally
connects to a Qblox Cluster through :class:`QBLOXCluster`. Pulse-building
methods modify the in-memory sequence; :meth:`compile_sequence` finalizes it
and, when connected, loads or runs it on the selected sequencer.
"""

import logging

import numpy as np

from .qblox_cluster import QBLOXCluster
from .rbm.rbm_utils import (
    dense_to_sparse,
    generate_random_sequence,
    oitg_rbm_estimation,
    set_clifford_rbm_LUT,
)
from .sequence_generator import SequenceProgram
from .sequence_utils import (
    add_pulse_jmps,
    add_ramping,
    add_square_pulse,
    setup_sequence,
)

logger = logging.getLogger(__name__)


class QBLOX:
    """Build Q1ASM microwave sequences and optionally control a Qblox Cluster.

    The object can be constructed without a hardware connection for
    sequence-generation use. When connected, construction also configures the
    default output map; that operation can stop running sequencers on the
    selected QCM.
    """

    def __init__(self, dmgr, cluster_ip, connect_cluster: bool = True):
        """Initialise the sequence builder and optionally connect to hardware.

        Args:
            dmgr: Device-manager object retained on this instance. This class
                does not otherwise use it in its current implementation.
            cluster_ip: Cluster address passed to :class:`QBLOXCluster` when
                ``connect_cluster`` is true.
            connect_cluster: If true, connect to the Cluster and configure its
                default output mappings. If false, initialize sequence-building
                state without creating ``current_cluster``.

        Raises:
            Exception: Connection or output-configuration failures from the
                Qblox driver may propagate.
        """

        # Cluster Parameters
        self.dmgr = dmgr
        self.cluster_ip = cluster_ip
        self.cluster_name = "QBLOX_MW_Control"
        self.single_qubit_sequencer = 0
        self.current_sequencer = 0
        self.qcm_index = 2
        self.reference = "external"
        self.trigger_address = 1
        self.current_trigger = 1
        self.outputs_set = False
        self.marker_channel = 1
        self.LINQ_id = 16
        self.cluster_connected = False

        # Microwave Parameters
        self.pulse_amplitude = 1.0
        self.max_amplitude = 1.0
        self.pulse_duration = 0.0  # ns
        self.pulse_separation = 0.0  # ns
        self.current_frequency = 123e6  # hz
        self.num_shots = 1
        self.switch = True
        self.ramping_time = 0.0  # ns
        self.ramping_function = "linear"
        self.phase = 0.0  # degrees
        self.wait_after_trigger = 0
        self.waveform_length = 4000
        self.duty_cycling = False

        # Registers
        # RBM Control
        self.rbm_initial_seed_register_index = 0
        self.rbm_xorshift_output_register_index = 1
        self.rbm_xorshift_working_register_index = 2
        self.rbm_current_gate_index_register_index = 3
        self.rbm_loop_register_index = 4
        self.rbm_recovery_gate_marker_register_index = 5
        self.rbm_gate_pulse_1 = 6
        self.rbm_gate_pulse_2 = 7
        self.rbm_gate_pulse_3 = 8
        self.rbm_gate_pulse_4 = 9
        self.rbm_pulse_tracker = 10
        self.rbm_LUT_address_register_index = 60
        self.rbm_LUT_jump_address_register_index = 61

        # Noise
        self.noise_initial_seed_register_index = 11
        self.noise_xorshift_output_register_index = 12
        self.noise_xorshift_working_register_index = 13
        self.noise_amplitude_register_index = 14
        self.noise_value_register_index = 15
        self.noise_time_register_index = 16
        self.noise_zero_value_register_index = 17

        # Additional
        self.wait_loop_register_index = 20
        self.shots_counter_register_index = 21
        self.pulse_loop_register_index = 22
        self.LINQ_register = 23
        self.echo_counter_register = 24

        # Synchronisation
        self.sequencer_sync = [False, False, False, False, False, False]

        # Sequence Program
        self.seq_prog = SequenceProgram(
            synchronisation=self.sequencer_sync[self.current_sequencer]
        )
        self.current_label = "MAIN"
        setup_sequence(self.seq_prog)
        self.next_label_dict = {
            "INIT": "TRIG_ONE",
            "TRIG_ONE": "PRE",
            "PRE": "TRIG_TWO",
            "TRIG_TWO": "MAIN",
            "MAIN": "TRIG_THREE",
            "TRIG_THREE": "POST",
            "POST": "STOP",
        }
        self.trigger_label_dict = {
            "PRE": "TRIG_ONE",
            "MAIN": "TRIG_TWO",
            "POST": "TRIG_THREE",
        }
        self.label_tracker = ["PRE", "MAIN", "POST"]

        # Output Map for 6 Sequencers
        self.output_map = ["0_1", "0_1", "0_1", "0_1", "0_1", "0_1"]

        if connect_cluster:
            self.cluster_connected = True
            self.current_cluster = QBLOXCluster(
                self.cluster_ip, self.cluster_name, reference=self.reference
            )
            self.configure_output_maps()
            logger.info(
                "QBLOX Initialized: Connected to cluster at IP " + self.cluster_ip
            )

    def sequencer_setup(self, module: int = -1, sequencer: int = -1, awg: bool = True):
        """Configure one sequencer's mode and apply its tracked NCO frequency.

        Args:
            module: Cluster slot index. ``-1`` selects ``self.qcm_index``.
            sequencer: Sequencer index. ``-1`` selects
                ``self.single_qubit_sequencer``; this driver tracks six
                sequencers, indexed 0 through 5.
            awg: If true, enable AWG mode. If false, enable continuous AWG mode
                using waveform index 0.

        Returns:
            ``None``. Requires a connected Cluster; Qblox API errors may
            propagate.
        """
        if module == -1:
            module = self.qcm_index
        if sequencer == -1:
            sequencer = self.single_qubit_sequencer

        sync = self.sequencer_sync[sequencer]

        if awg:
            self.current_cluster.config_awg_qcm(module, sequencer, sync=sync)

        else:
            self.current_cluster.config_cont_qcm(module, sequencer, False, 0)

        self.current_cluster.set_nco_qcm(module, sequencer)

    def configure_output_maps(self, module: int = 2):
        """The mapping from all 6 qcm sequencers to the output ports needs to be done before any experiment is run.
            If it is done while a sequencer is running (even if that sequencer is not involved) this will stop that sequencer.

        Args:
            module: Cluster slot index of the QCM to configure; defaults to 2.

        Returns:
            ``None``. Disconnects the module's existing outputs, then applies
            the six entries in ``self.output_map``. This can stop running
            sequencers on that module.
        """

        self.current_cluster.reset_outputs(module=module)
        for i in range(6):
            self.output_mapping(
                module=module,
                sequencer=i,
                output_channel=self.output_map[i],
                reset_outputs=False,
            )

        self.outputs_set = True

    def output_mapping(
        self,
        module: int = 2,
        sequencer: int = 0,
        output_channel: str = "0_1",
        reset_outputs: bool = True,
    ):
        """Map a sequencer's output path to the requested QCM channel pair.

        Args:
            module: Cluster slot index of the QCM; defaults to 2.
            sequencer: Sequencer index to connect, from 0 through 5.
            output_channel: Two channel indices joined by an underscore, such
                as ``"0_1"`` or ``"2_3"``. The method prefixes this with
                ``"out"`` before passing it to the Cluster driver.
            reset_outputs: If true, disconnect current module outputs before
                applying this mapping.

        Returns:
            ``None``. Cluster API errors may propagate or be logged by the
            lower-level driver.
        """
        output = str("out" + str(output_channel))
        self.current_cluster.connect_qcm_seq(
            module, sequencer, output, reset_outputs=reset_outputs
        )

    def setup_triggering(self):
        """Enable external trigger input and apply ``self.trigger_address``.

        Requires a connected Cluster.
        """
        self.current_cluster.cluster.ext_trigger_input_trigger_en(True)
        self.current_cluster.cluster.ext_trigger_input_trigger_address(
            self.trigger_address
        )

    def set_triggering_address(self, address: int):
        """Store an external trigger address and apply it to the Cluster.

        Args:
            address: Integer trigger address passed to the Qblox trigger
                address setting. Its valid range is defined by the Qblox API.

        Returns:
            ``None``. Requires a connected Cluster.
        """
        self.trigger_address = address
        self.setup_triggering()

    def add_triggering(self, trigger_label: str, final_label: str):
        """Insert a wait-for-trigger instruction into a sequence section.

        Args:
            trigger_label: Sequence label at which to insert the trigger wait.
            final_label: Accepted for compatibility, but currently unused by
                this method.

        Returns:
            ``None``. If connected, also configures external triggering. A
            positive ``self.wait_after_trigger`` adds Q1ASM wait instructions.
        """

        # Only does this if a cluster is connected
        if self.cluster_connected:
            self.setup_triggering()

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    ("wait_trigger", "1, 4", "Complete Triggering"),
                ]
            ),
            label=trigger_label,
        )

        # This may need checking again after code update.
        if self.wait_after_trigger > 0:
            self.seq_prog.add_label("waitLoop")
            wait_interval = 10000  # This is how much each wait will be - combine total wait out of many of these
            num_waits = int(self.wait_after_trigger) // wait_interval
            final_wait = self.wait_after_trigger % wait_interval

            if self.wait_after_trigger < wait_interval:
                self.seq_prog.add_wait(duration=final_wait, label=trigger_label)
            else:
                self.seq_prog.add_wait(duration=10000, label="waitLoop")
                self.seq_prog.initialize_register(
                    20, num_waits, "Wait Loop Counter", "init", True
                )
                self.seq_prog.add_loop(
                    "waitLoop", 20, "Wait Loop after Trigger", "waitLoop", True
                )
                self.seq_prog.add_wait(duration=final_wait, label="waitLoop")
                self.seq_prog.add_jump("waitLoop", trigger_label)

    def complete_sequence(self, log_code: bool = True, simplify_code=False):
        """Add trigger sections, shot looping, and stop instructions. This will add all the jumps between sections after the code thats been entered.
        It will also add the wait_triggers to the sections of the code that have been added to.

        Args:
            log_code: Currently unused; this method does not print or log the
                sequence based on this value.
            simplify_code: If true, clear the tracked sequence labels before
                finalizing, which suppresses automatic trigger insertion. This is used when you just want to run a signal outide of an artiq experiment.

        Returns:
            ``None``. Mutates the in-memory ``seq_prog``; when duty cycling is
            enabled, it adds LINQ send-value instructions.
        """
        if simplify_code:
            self.label_tracker = []

        if self.cluster_connected:
            for label in self.label_tracker:
                self.add_triggering(self.trigger_label_dict[label], label)

        # This loops back based on shots
        self.seq_prog.initialize_register(
            register_index=self.shots_counter_register_index,
            value=self.num_shots,
            comment="shots counter",
            label="INIT",
        )

        """
        Here we need to turn on sequencer 6 for duty cycling. This occurs in POST before the loop.
        We also need to turn off sequencer 6 at the end of TRIG 1.
        This occurs just before we jump to PRE, but after we wait for the trigger from Kasli.
        """

        if self.duty_cycling:
            self.seq_prog.add_send_value(
                id=self.LINQ_id,
                value=0,
                comment="Turn off Duty",
                label="TRIG_ONE",
                wait=200,
            )
            self.seq_prog.add_send_value(
                id=self.LINQ_id, value=1, comment="Turn on Duty", label="POST", wait=200
            )  # I've edited this from TRIG_THREE -> POST for consistency with diagram.

        """ We want to put wait_sync at the end of each section.

            This matters especially when we are using multiple sequencers.
            Currently all sequencers will perform marker setting, so we want to make sure that they
            arrive at the starts of each section at the same time.
            If markers are set at different times, in principle this shouldn't cause any problems because we only
            detect edges, so if all sequencers set marker to zero, then only the first one that actually switches
            the value from 1 -> 0 has any effect. Same principle applies for rising edges.

            Because each TRIG ends with a wait for Kasli to send a ttl pulse, the movements from TRIG -> PRE/MAIN/POST
            will be synchronised. But we ideally want the movements from PRE/MAIN/POST -> TRIG to also be synchronised.
            """

        # self.seq_prog.add_wait_sync("PRE")
        # self.seq_prog.add_wait_sync("MAIN")
        # self.seq_prog.add_wait_sync("POST")

        self.seq_prog.add_loop(
            "TRIG_ONE", self.shots_counter_register_index, "Loop for shots", "POST"
        )

        self.seq_prog.add_jump("TRIG_ONE", "INIT")
        self.seq_prog.add_jump("PRE", "TRIG_ONE")
        self.seq_prog.add_jump("TRIG_TWO", "PRE")
        self.seq_prog.add_jump("MAIN", "TRIG_TWO")
        self.seq_prog.add_jump("TRIG_THREE", "MAIN")
        self.seq_prog.add_jump("POST", "TRIG_THREE")
        self.seq_prog.add_jump("STOP", "POST")

        self.seq_prog.add_stop()  # set marker to 0

        self.label_tracker = ["PRE", "MAIN", "POST"]

    def compile_sequence(
        self,
        log_code: bool = True,
        simplify_code: bool = False,
        execute_sequencer: bool = True,
        duty_cycling: bool = False,
    ):
        """Finalize the sequence and optionally load or run it on hardware.

        Args:
            log_code: If true, print the generated Q1ASM text.
            simplify_code: Passed to :meth:`complete_sequence` to suppress
                automatic trigger sections.
            execute_sequencer: If true, upload and start the current
                sequencer; otherwise upload it without starting.
            duty_cycling: If true, add LINQ instructions to the completed
                sequence.

        Returns:
            ``None``. If no Cluster is connected, only the in-memory sequence
            is finalized. Hardware errors may propagate.
        """

        self.duty_cycling = duty_cycling
        self.complete_sequence(simplify_code=simplify_code)

        if log_code:
            self.log_code()

        if self.cluster_connected:
            print(self.current_sequencer)
            self.sequencer_setup(self.qcm_index, self.current_sequencer)
            self.current_cluster.assign_qcm_sequence_program(
                self.qcm_index, self.current_sequencer, self.seq_prog.seq_prog
            )

            if execute_sequencer:
                self.current_cluster.run_sequence(
                    self.qcm_index, [self.current_sequencer]
                )
            else:
                self.current_cluster.load_sequence(
                    self.qcm_index, [self.current_sequencer]
                )

    def execute_sequencers(self, sequencers: list, qcm_index: int = 2):
        """If working with multiple sequencers then you may want to compile the sequencers separately then run at the same time.

            Use this function to run a list of sequencers

        Args:
            sequencers: List of integer sequencer indices to arm and start.
            qcm_index: Cluster slot index of the QCM containing those
                sequencers; defaults to 2.

        Returns:
            ``None``. Requires a connected Cluster; errors from the lower-level
            driver may propagate.
        """

        self.current_cluster.execute_sequencers(qcm_index, sequencers)

    def validate_and_convert_parameters(
        self,
        amplitude,
        num_shots,
        num_pulses,
        pulse_duration,
        pulse_separation,
        ramping_time,
        ramping_function,
        phase_shift=0,
    ):
        """Convert pulse parameters to the integer units used by Q1ASM.

        Args:
            amplitude: Normalized amplitude in the range 0 to 1, converted to
                the driver's integer amplitude scale (multiplied by 32766).
            num_shots: Shot count converted to an integer; the code warns when
                it is outside 0 to 2**32 - 1.
            num_pulses: Pulse count converted to an integer; the code warns
                when it is outside 0 to 2**32 - 1.
            pulse_duration: Duration in seconds, converted to integer
                nanoseconds.
            pulse_separation: Separation in seconds, converted to integer
                nanoseconds.
            ramping_time: Ramp duration in seconds, converted to integer
                nanoseconds.
            ramping_function: String naming the ramp shape; this method
                recognizes ``"linear"`` and ``"sin2"``.
            phase_shift: Phase in degrees converted to the Q1ASM integer scale
                using 1e9 units per 360 degrees.

        Returns:
            Tuple of converted amplitude, shot count, pulse count, pulse
            duration, pulse separation, ramp duration, ramp shape, and phase
            integer, in that order. Out-of-range values are logged but are not
            clamped by this method.
        """

        try:
            if amplitude < -1 or amplitude > 1:
                logger.warning(f"Amplitude {amplitude} out of allowed range [0, 1]")
            amplitude = int(amplitude * 32766)
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid amplitude value: {amplitude}")

        # Shots
        try:
            if num_shots < 0 or num_shots >= 2**32:
                logger.warning(
                    f"num_shots ({num_shots}) out of allowed range [0, 2**32-1]"
                )
            num_shots_i = int(num_shots)
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid num_shots value: {num_shots}")

        # Number of Pulses
        try:
            if num_pulses < 0 or num_pulses >= 2**32:
                logger.warning(
                    f"num_pulses ({num_pulses}) out of allowed range [0, 2**32-1]"
                )
            num_pulses_i = int(num_pulses)
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid num_pulses value: {num_pulses}")

        # Pulse Duration
        try:
            pulse_duration_ns = int(pulse_duration * 1e9)
            if pulse_duration_ns < 0 or pulse_duration_ns >= 2**16:
                logger.warning(
                    f"pulse_duration (ns) {pulse_duration_ns} out of allowed range [0, 2**16-1]"
                )
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid pulse_duration value: {pulse_duration}")

        # Pulse Separation
        try:
            pulse_separation_ns = int(pulse_separation * 1e9)
            if pulse_separation_ns < 0 or pulse_separation_ns >= 2**16:
                logger.warning(
                    f"pulse_separation (ns) {pulse_separation_ns} out of allowed range [0, 2**16-1]"
                )
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid pulse separation value: {pulse_separation}")

        # Ramping Time
        try:
            ramping_time_ns = int(ramping_time * 1e9)
            if ramping_time_ns < 0 or ramping_time_ns >= 2**16:
                logger.warning(
                    f"ramping_time (ns) {ramping_time_ns} out of allowed range [0, 2**16-1]"
                )
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid ramping_time value: {ramping_time}")

        # Ramping Function
        try:
            ramping_function = str(ramping_function)
            if ramping_function not in ["linear", "sin2"]:
                logger.warning(
                    f"ramping_function {ramping_function} out of allowed values ['linear', 'sin2']"
                )
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid ramping_function value: {ramping_function}")

        # Phase Shift Between Pulses
        try:
            # phase_shift_radians = math.pi * phase_shift / 180
            phase_shift_integer_map = int((phase_shift / 360) * 10**9)
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid phase shift value: {phase_shift}")

        return (
            amplitude,
            num_shots_i,
            num_pulses_i,
            pulse_duration_ns,
            pulse_separation_ns,
            ramping_time_ns,
            ramping_function,
            phase_shift_integer_map,
        )

    def add_shots_loop(self, label: str = "trigger_one"):
        """Insert Q1ASM register initialization and shot-loop instructions.

        Args:
            label: Sequence section label where the loop test is inserted.
                Defaults to ``"trigger_one"``.

        Returns:
            ``None``. Uses ``self.num_shots`` for the loop count.
        """

        self.seq_prog.initialize_register(
            register_index=self.shot_counter_register_index,
            value=self.num_shots - 1,
            comment="shots counter",
            label="INIT",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jlt",
                        f"R{self.shots_counter_register_index}, 1, @stop",
                        "Loop over shots",
                    ),
                ]
            ),
            label=label,
        )

    def log_code(self, print_code=False):
        """Print the current sequence program text; takes no parameters."""
        logger.debug(self.seq_prog.__str__())
        if print_code:
            print(self.seq_prog.__str__())

    def get_status(self):
        """Return the connected Cluster's system-status text."""
        return str(self.current_cluster.get_system_status())

    def close(self):
        """Close the current Cluster connection; takes no parameters."""
        self.current_cluster.close()

    def ping(self):
        return "QBLOX RPC Connection Successful"

    def get_temperatures(self):
        """Read temperature values from the selected QCM and Cluster backplane.

        Returns:
            Dictionary with ``fpga_temp``, ``carrier_temp``, ``afe_temp``, and
            ``backplane_0_temp`` through ``backplane_2_temp`` values as
            returned by the Qblox API. Units and sensor calibration follow that
            API.
        """
        return {
            "fpga_temp": self.current_cluster.cluster.get_current_fpga_temperature(
                self.qcm_index
            ),
            "carrier_temp": self.current_cluster.cluster.get_current_carrier_temperature(
                self.qcm_index
            ),
            "afe_temp": self.current_cluster.cluster.get_current_afe_temperature(
                self.qcm_index
            ),
            "backplane_0_temp": self.current_cluster.cluster.get_current_bp_temperature_0(),
            "backplane_1_temp": self.current_cluster.cluster.get_current_bp_temperature_1(),
            "backplane_2_temp": self.current_cluster.cluster.get_current_bp_temperature_2(),
        }

    def set_marker(self, marker: int):
        """Store the marker-channel value.

        Args:
            marker: Integer marker value.
        """
        self.marker_channel = marker

    # Class Parameter Setters

    def set_amplitude(self, amplitude: float):
        """Set the normalized microwave pulse amplitude.

        Args:
            amplitude: Numeric amplitude from 0 to 1. The value is converted
                to the integer scale by multiplying by 32766. Values above
                ``max_amplitude`` are capped at that configured maximum;
                invalid or negative values are logged and ignored.

        Returns:
            ``None``. Stores the scaled integer in ``self.pulse_amplitude``.
        """
        try:
            amplitude_i = int(amplitude * 32766)
            if amplitude_i < 0 or amplitude_i > 32766:
                raise ValueError(
                    f"Invalid amplitude value (bound positive): {amplitude}"
                )
            if amplitude > self.max_amplitude:
                logger.warning(
                    f"Amplitude set to higher than the maximum allowed value: {self.max_amplitude}"
                )
                amplitude_i = int(self.max_amplitude * 32766)
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid amplitude value (type error): {amplitude}")
            return

        self.pulse_amplitude = amplitude_i

    def set_shots(self, num_shots: int):
        """Set the shot count used when completing a sequence.

        Args:
            num_shots: Shot-count value stored as supplied. This setter does
                not validate or convert it.
        """
        self.num_shots = num_shots

    def set_ramping(self, ramping_time: float, ramping_function: str):
        """Set pulse ramp duration and ramp shape.

        Args:
            ramping_time: Duration in seconds, converted to integer
                nanoseconds. The Q1ASM duration field is 16-bit; an
                out-of-range result is logged.
            ramping_function: Shape name. The setter stores ``"linear"`` or
                ``"sin2"`` and leaves the current shape unchanged for other
                strings.
        """
        try:
            ramping_time_ns = int(ramping_time * 1e9)
            if ramping_time_ns < 0 or ramping_time_ns >= 2**16:
                logger.warning(
                    f"ramping_time (ns) {ramping_time_ns} out of allowed range [0, 2**16-1]"
                )
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid ramping_time value: {ramping_time}")

        self.ramping_time = ramping_time_ns
        if ramping_function in ["linear", "sin2"]:
            self.ramping_function = ramping_function

    def set_pulse_duration(self, pulse_duration: float):
        """Set the pulse duration used by pulse-building methods.

        Args:
            pulse_duration: Duration in seconds, converted to integer
                nanoseconds. The method logs values outside 4 to 2**16 - 1 ns.
        """
        try:
            pulse_duration_ns = int(pulse_duration * 1e9)
            if pulse_duration_ns < 4 or pulse_duration_ns >= 2**16:
                logger.warning(
                    f"pulse_duration (ns) {pulse_duration_ns} out of allowed range [4, 2**16-1]. The argument to this function should be in SECONDS."
                )
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid pulse_duration value: {pulse_duration}")

        self.pulse_duration = pulse_duration_ns

    def set_pulse_separation(self, pulse_separation: float):
        """Set the interval between generated pulses.

        Args:
            pulse_separation: Interval in seconds, converted to integer
                nanoseconds. The method logs values outside 4 to 2**16 - 1 ns.
        """
        try:
            pulse_separation_ns = int(pulse_separation * 1e9)
            if pulse_separation_ns < 4 or pulse_separation_ns >= 2**16:
                logger.warning(
                    f"pulse_separation (ns) {pulse_separation_ns} out of allowed range [4, 2**16-1]"
                )
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid pulse separation value: {pulse_separation}")

        self.pulse_separation = pulse_separation_ns

    def set_switch(self, switch: bool):
        """Store the microwave switch flag.

        Args:
            switch: Boolean state to store. When false, this method also sets
                ``self.pulseamplitude`` to zero.
        """
        self.switch = switch
        if not switch:
            self.pulse_amplitude = 0

    def reset_seq_prog(self, doMarkerSetting: bool = True):
        """Replace the current sequence with a fresh program skeleton.

        Args:
            doMarkerSetting: Passed to ``setup_sequence`` to control its
                marker setup instructions.

        Returns:
            ``None``. Uses the sync setting for the current sequencer.
        """
        self.seq_prog = SequenceProgram(
            synchronisation=self.sequencer_sync[self.current_sequencer]
        )
        setup_sequence(self.seq_prog, self.marker_channel, doMarkerSetting)

    def set_label(self, label: str):
        """Set the current sequence section label.

        Args:
            label: Section-label string used by subsequent unlabelled sequence
                builder calls. New labels are added to ``label_tracker``.
        """
        # All un-labelled method calls will be placed in this section.
        self.current_label = label

        if label not in self.label_tracker:
            self.label_tracker.append(label)

    def set_delay(self, delay: float):
        """Store a delay value converted from seconds to integer nanoseconds.

        Args:
            delay: Non-negative duration in seconds. Invalid or negative
                values are logged and leave the previous stored value intact.
        """
        try:
            delay_ns = int(delay * 1e9)
            if delay_ns < 0:
                raise ValueError(f"Invalid amplitude value (bound positive): {delay}")
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid amplitude value (type error): {delay}")
            return

        self.delay = delay_ns

    def set_current_trigger(self, listening_address: int = 1):
        """Set the trigger address used by sequence wait instructions.

        Args:
            listening_address: Integer trigger address stored in
                ``self.current_trigger``; defaults to 1. The method does not
                validate the address or configure the hardware trigger input.
        """

        self.current_trigger = listening_address

    def set_outputs(
        self,
        sequencer: int,
        I: int,
        Q: int,
        qcm_index: int = 2,
        reset_outputs: bool = False,
    ):
        """Set a QCM sequencer's output mapping before running sequences.

        Args:
            sequencer: Sequencer index to connect, from 0 through 5.
            I: Integer channel index used as the first channel in the pair.
            Q: Integer channel index used as the second channel in the pair.
            qcm_index: Cluster slot index of the QCM; defaults to 2.
            reset_outputs: If true, disconnect the module's existing outputs
                before applying this mapping.

        Returns:
            ``None``. Sets ``outputs_set`` after requesting the mapping. Output
            changes should be completed before starting sequencers because the
            lower-level mapping operation can stop running sequencers.
        """

        output_channel = str(I) + "_" + str(Q)
        self.output_mapping(
            module=qcm_index,
            sequencer=sequencer,
            output_channel=output_channel,
            reset_outputs=reset_outputs,
        )
        self.outputs_set = True

    def set_sequencer(self, sequencer: int):
        """Select the sequencer used by subsequent sequence-building calls.

        Args:
            sequencer: Integer sequencer index; this class stores six indices,
                0 through 5. This setter does not validate the value.
        """
        self.current_sequencer = sequencer

    def set_phase(self, phase: float):
        """Set the stored NCO phase in degrees.

        Args:
            phase: Numeric phase from 0 through 360 degrees, inclusive.
                Values outside that interval are logged and ignored.
        """

        try:
            if phase < 0 or phase > 360:
                raise ValueError
            self.phase = phase

        except ValueError:
            logger.log("Invalid phase: " + str(phase))

    def get_phase(self, q1asm_units: bool = False):
        """Return the stored phase in degrees or Q1ASM phase units.

        Args:
            q1asm_units: If true, convert degrees to the integer scale using
                1e9 units per full turn; otherwise return the stored degree
                value.

        Returns:
            Phase value as a float in degrees, or an integer when
            ``q1asm_units`` is true.
        """

        if q1asm_units:
            try:
                phase_int = int((self.phase / 360) * 1e9)
                return phase_int
            except ValueError:
                print("Failed conversion to q1asm phase units.")

        else:
            return self.phase

    # Frequency Setters (for nco)

    def set_nco_frequency(
        self, frequency: float, qcm_index: int = -1, sequencer: int = -1
    ):
        """Set the tracked NCO frequency for a sequencer before runtime.

        Args:
            frequency: Frequency in hertz stored in the Cluster driver's NCO
                frequency list.
            qcm_index: QCM slot index. ``-1`` resolves to ``self.qcm_index``;
                the resolved value is currently not used by this method.
            sequencer: Sequencer index in the frequency list. ``-1`` selects
                ``self.single_qubit_sequencer``.

        Returns:
            ``None``. This updates driver state and does not send an immediate
            hardware command or add Q1ASM.
        """

        # This is used for setting nco frequency before runtime via the cluster. It does not go through Q1ASM.
        # Frequency is in Hz

        if qcm_index == -1:
            qcm_index = self.qcm_index
        if sequencer == -1:
            sequencer = self.single_qubit_sequencer

        self.current_cluster.qcm_nco_freq[sequencer] = frequency

    def set_frequency(self, frequency: float):
        """Set the sequence's current NCO frequency and append an update.

        Args:
            frequency: Frequency in hertz. It is stored and converted by
                :meth:`convert_frequency` when the Q1ASM instruction is added.
        """
        # This changes the current cluster frequency and adds a update into the Q1ASM code.
        # Sets the sequencer's NCO frequency dynamically.
        self.current_frequency = frequency
        self.add_frequency_update()

    def convert_frequency(self, frequency: float):
        """Convert hertz to the integer representation used by ``set_freq``.

        Args:
            frequency: Frequency in hertz. The current implementation accepts
                0 through +500 MHz and maps 1 MHz to 4,000,000 units.

        Returns:
            Converted integer, or ``None`` after logging an invalid input.
        """

        try:
            frequency_i = int((frequency / 1e6) * 4e6)
            if frequency_i < 0 or frequency_i > 2e9:
                raise ValueError(
                    f"Invalid frequency value (see qblox documentation): {frequency}"
                )
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid frequency value (type error): {frequency}")
            return

        return frequency_i

    def add_frequency_update(self, label: str = "DEFAULT"):
        """Insert a Q1ASM NCO frequency update into a sequence section.

        Args:
            label: Sequence-section label. ``"DEFAULT"`` selects the current
                ``self.current_label``.

        Returns:
            ``None``. Uses ``self.current_frequency`` in hertz.
        """
        if label == "DEFAULT":
            label = self.current_label

        frequency = self.convert_frequency(self.current_frequency)

        logger.debug(frequency)
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    ("set_freq", frequency, "frequency update"),
                ]
            ),
            label=label,
        )

    def reset_nco_phase(
        self, nco_phase: float, label: str = "DEFAULT"
    ):  # phase in degrees
        """Insert a Q1ASM NCO phase-reset instruction.

        Args:
            nco_phase: Phase in degrees. It is reduced modulo 360 and converted
                to the Q1ASM phase scale.
            label: Sequence-section label; ``"DEFAULT"`` selects the current
                label.

        Returns:
            ``None``. Also updates the stored phase value.
        """
        if label == "DEFAULT":
            label = self.current_label

        nco_phase = nco_phase % 360
        self.phase = nco_phase

        nco_phase = round(nco_phase * 1e9 / 360)

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    ("reset_ph", nco_phase, "phase update"),
                ]
            ),
            label=label,
        )

    # Usable Microwave Functions

    def single_frequency(
        self,
        label: str = "DEFAULT",
        time: float = 0,
        no_section_trigger: bool = False,
        no_wait_trigger: bool = False,
    ):
        """Play a single-frequency pulse of specified duration and amp.

        Validates the time duration (converted to ns) is within [0, 2**16-1] and
        scales the amplitude appropriately. Logs and returns on invalid input.

        time - specificed in us. Max 65.536
        no_trigger - to keep an indefinite tone a wait_trigger is added. Use this when adding the tone to a section where a trigger already exists to keep the tone running. (example - duty cycle when the tone is in TRIG_ONE. You dont need to trigger this)
        """

        try:
            time_ns = int(time * 1000)
        except (TypeError, ValueError, OverflowError):
            logger.warning(f"Invalid time: {time}")
            return

        if label == "DEFAULT":
            label = self.current_label
        if label not in self.label_tracker and not no_section_trigger:
            self.label_tracker.append(label)

        ######################################################
        # The sequence is simple so no need for a function
        self.seq_prog.add_awg_instruction(
            values=(self.pulse_amplitude, self.pulse_amplitude),
            instruction_type="offset",
            label=label,
        )
        self.seq_prog.add_update_parameters(label=label)

        # If the tone is only needed for a certain time a loop is added. Max time is 65536ns.
        if time > 0 and time < 65536:
            self.seq_prog.add_wait(duration=time_ns, label=label)
        else:
            if not no_wait_trigger:
                # Wait for trigger (unlimited time)
                self.seq_prog.insert_instruction(
                    self.seq_prog.format_instructions(
                        [
                            ("wait_trigger", str(self.current_trigger) + ", 4", None),
                        ]
                    ),
                    label=label,
                )

        self.seq_prog.add_awg_instruction(
            values=(0, 0), instruction_type="offset", label=label
        )
        self.seq_prog.set_marker(0, label=label, comment="Marker Down")
        # set_marker(self.seq_prog, 0, label=label, comment="Marker down")
        self.seq_prog.add_update_parameters(label=label)

    def play_waveform(
        self, label: str = "DEFAULT", waveform: int = 0, waveform_length: int = 1000
    ):
        """Plays a waform stored in the qcm.

        waveform: integer index of the waveform. see waveforms.py"""
        # Plays a waveform.
        if label == "DEFAULT":
            label = self.current_label
        if label not in self.label_tracker:
            self.label_tracker.append(label)

        self.seq_prog.add_play([waveform, waveform], waveform_length, label=label)
        self.seq_prog.add_update_parameters(label=label)

    def clifford_rbm(
        self,
        num_gates: int,
        desired_net_clifford=None,
        seed=int(1e9),
        label: str = "DEFAULT",
    ):
        """Performs real time clifford randomised benchmarking.

        num_gates - number of cliffords to perform. it does this for self.num_shots
        desired_net_clifford - integer of the clifford index you want to be the net rotation
        seed - starting number for xorshift rng

        """
        if label == "DEFAULT":
            label = self.current_label
        if label not in self.label_tracker:
            self.label_tracker.append(label)

        ######################################################
        # Setup the sequence program.
        logger.debug("Setting up Clifford RBM...")
        logger.debug(f"Number of shots: {self.num_shots}")
        logger.debug(f"Number of gates: {num_gates}")
        logger.debug(f"Pulse duration (ns): {self.pulse_duration}")
        logger.debug(f"Inter pulse duration (ns): {self.pulse_separation}")
        logger.debug(f"Amplitude: {self.pulse_amplitude}")
        logger.debug(f"Ramping time (ns): {self.ramping_time}")

        rbm_amplitude = self.pulse_amplitude
        rbm_pulse_duration = self.pulse_duration
        rbm_pulse_separation = self.pulse_separation
        rbm_ramping_time = self.ramping_time
        rbm_ramping_function = self.ramping_function
        rbm_seed = int(seed)

        # Initial seed value to the program this gets stored in the output register of the xorshift algorithm.
        self.seq_prog.initialize_register(
            register_index=self.rbm_initial_seed_register_index,
            value=rbm_seed,
            comment="initial seed value",
            label="INIT",
        )

        # Initialise the shots.
        self.seq_prog.initialize_register(
            register_index=self.shots_counter_register_index,
            value=self.num_shots,
            comment="initial shots",
            label="INIT",
        )

        ######################################################
        # SETUP CLIFFORD LUT
        set_clifford_rbm_LUT(
            self.seq_prog,
            label="gateLUT",
            register=self.rbm_current_gate_index_register_index,
        )

        # MAIN SECTION:
        ######################################################
        self.seq_prog.initialize_register(
            register_index=self.rbm_loop_register_index,
            value=num_gates - 1,
            comment="gate iterations counter",
            label="MAIN",
        )
        self.seq_prog.initialize_register(
            register_index=self.rbm_recovery_gate_marker_register_index,
            value=1,
            comment="recovery gate played marker",
            label="MAIN",
        )
        self.seq_prog.initialize_register(
            register_index=self.rbm_xorshift_output_register_index,
            value=f"R{self.rbm_initial_seed_register_index}",
            comment="move initial seed into current working register",
            label="MAIN",
        )
        self.seq_prog.reset_phase("MAIN")

        # Jump from MAIN to XORSHIFT to begin RBM
        self.seq_prog.add_jump("xorshift", "MAIN")

        # XORSHIFT SECTION:
        ######################################################
        # This is the pseudorandom sequence generation section.
        self.seq_prog.add_label("xorshift")

        # This applied the algorithm to the given seed. It used the working register to store intermediate values and the output register to store the result which is then used to determine the next gate.
        self.seq_prog.add_xorshift_rng_subroutine(
            output_register_index=self.rbm_xorshift_output_register_index,
            working_register_index=self.rbm_xorshift_working_register_index,
            label="xorshift",
        )

        # This takes the result of the random number generation, maps it to a register
        self.seq_prog.remap_xorshift_rng_result_and_goto_shift(
            seed_register_index=self.rbm_xorshift_output_register_index,
            output_register_index=self.rbm_current_gate_index_register_index,
            working_register_index=self.rbm_xorshift_working_register_index,
            map_onto="24",  # We have 24 gates in the single qubit Clifford group so we map the output of the RNG onto 24 values which correspond to those gates in the LUT.
            shift_label="shift",
            label="xorshift",
        )

        ########################################################################################
        # SHIFT for LUT INDEXING
        self.seq_prog.add_label("shift")
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "asl",
                        f"R{self.rbm_current_gate_index_register_index}, 1, R{self.rbm_current_gate_index_register_index}",
                        "Multiply gate index register by 2 to get correct index for LUT as each gate takes up 2 registers in the LUT",
                    ),
                ]
            ),
            label="shift",
        )
        self.seq_prog.add_nop(label="shift")
        self.seq_prog.initialize_register(
            register_index=self.rbm_LUT_address_register_index,
            value="@gateLUT",
            comment="Base address of gate LUT",
            label="shift",
        )
        self.seq_prog.add_nop(label="shift")
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "add",
                        f"R{self.rbm_current_gate_index_register_index}, R{self.rbm_LUT_address_register_index}, R{self.rbm_LUT_jump_address_register_index}",
                        "Offset by the start of the gate LUT to get the correct register index for the current gate",
                    ),
                ]
            ),
            label="shift",
        )
        self.seq_prog.add_nop(label="shift")
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jmp",
                        f"R{self.rbm_LUT_jump_address_register_index}",
                        "Jump to the register that contains the current gate's pulse sequence in the LUT",
                    ),
                ]
            ),
            label="shift",
        )

        ########################################################################################
        # EXTRACT PI/2 PULSES
        self.seq_prog.add_label("extract")
        self.seq_prog.add_unpack_bytes_subroutine(
            src_register_index=self.rbm_current_gate_index_register_index,
            dest_register_indices=[
                self.rbm_gate_pulse_1,
                self.rbm_gate_pulse_2,
                self.rbm_gate_pulse_3,
                self.rbm_gate_pulse_4,
            ],  # Stores the Pi/2 pulse sequence that makes up the current gate.
            label="extract",
            indentation=True,
        )
        self.seq_prog.add_jump(jump_to="PULSE1", label="extract")

        # PI/2 PULSES SECTION:
        ######################################################
        x_pos_phase_shift = 0
        y_pos_phase_shift = 90
        x_neg_phase_shift = 180
        y_neg_phase_shift = 270

        self.seq_prog.add_label("X_PLUS")
        self.seq_prog.add_label("Y_PLUS")
        self.seq_prog.add_label("X_NEG")
        self.seq_prog.add_label("Y_NEG")

        # USED FOR DIAGNOSTICS
        # add_square_pulse(self.seq_prog, round(rbm_amplitude/4), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, x_pos_phase_shift, "X_PLUS")
        # add_square_pulse(self.seq_prog, round(3*rbm_amplitude/4), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, x_neg_phase_shift, "X_NEG")
        # add_square_pulse(self.seq_prog, round(rbm_amplitude/2), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, y_pos_phase_shift, "Y_PLUS")
        # add_square_pulse(self.seq_prog, round(rbm_amplitude), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, y_neg_phase_shift, "Y_NEG")

        add_square_pulse(
            self.seq_prog,
            round(rbm_amplitude),
            rbm_pulse_duration,
            rbm_pulse_separation,
            rbm_ramping_time,
            rbm_ramping_function,
            x_pos_phase_shift,
            "X_PLUS",
        )
        add_square_pulse(
            self.seq_prog,
            round(rbm_amplitude),
            rbm_pulse_duration,
            rbm_pulse_separation,
            rbm_ramping_time,
            rbm_ramping_function,
            x_neg_phase_shift,
            "X_NEG",
        )
        add_square_pulse(
            self.seq_prog,
            round(rbm_amplitude),
            rbm_pulse_duration,
            rbm_pulse_separation,
            rbm_ramping_time,
            rbm_ramping_function,
            y_pos_phase_shift,
            "Y_PLUS",
        )
        add_square_pulse(
            self.seq_prog,
            round(rbm_amplitude),
            rbm_pulse_duration,
            rbm_pulse_separation,
            rbm_ramping_time,
            rbm_ramping_function,
            y_neg_phase_shift,
            "Y_NEG",
        )

        self.seq_prog.add_jump(jump_to=f"R{self.rbm_pulse_tracker}", label="X_PLUS")
        self.seq_prog.add_jump(jump_to=f"R{self.rbm_pulse_tracker}", label="X_NEG")
        self.seq_prog.add_jump(jump_to=f"R{self.rbm_pulse_tracker}", label="Y_PLUS")
        self.seq_prog.add_jump(jump_to=f"R{self.rbm_pulse_tracker}", label="Y_NEG")

        # RUN CURRENT GATE:
        ######################################################

        # PULSE1
        self.seq_prog.add_label("PULSE1")
        self.seq_prog.initialize_register(
            register_index=self.rbm_pulse_tracker,
            value="@PULSE2",
            comment="next pulse ---> PULSE2",
            label="PULSE1",
        )
        add_pulse_jmps(self.seq_prog, self.rbm_gate_pulse_1, [1, 2, 3, 4], "PULSE1")
        self.seq_prog.add_jump(
            jump_to="PULSE2", label="PULSE1"
        )  # No Pulse case - just jump to next pulse

        # PULSE2
        self.seq_prog.add_label("PULSE2")
        self.seq_prog.initialize_register(
            register_index=self.rbm_pulse_tracker,
            value="@PULSE3",
            comment="next pulse ---> PULSE3",
            label="PULSE2",
        )
        add_pulse_jmps(self.seq_prog, self.rbm_gate_pulse_2, [1, 2, 3, 4], "PULSE2")
        self.seq_prog.add_jump(
            jump_to="PULSE3", label="PULSE2"
        )  # No Pulse case - just jump to next pulse

        # PULSE3
        self.seq_prog.add_label("PULSE3")
        self.seq_prog.initialize_register(
            register_index=self.rbm_pulse_tracker,
            value="@PULSE4",
            comment="next pulse ---> PULSE4",
            label="PULSE3",
        )
        add_pulse_jmps(self.seq_prog, self.rbm_gate_pulse_3, [1, 2, 3, 4], "PULSE3")
        self.seq_prog.add_jump(
            jump_to="PULSE4", label="PULSE3"
        )  # No Pulse case - just jump to next pulse

        # PULSE4
        self.seq_prog.add_label("PULSE4")
        self.seq_prog.initialize_register(
            register_index=self.rbm_pulse_tracker,
            value="@NEXT",
            comment=" ---> NEXT",
            label="PULSE4",
        )
        add_pulse_jmps(self.seq_prog, self.rbm_gate_pulse_4, [1, 2, 3, 4], "PULSE4")
        self.seq_prog.add_jump(
            jump_to="NEXT", label="PULSE4"
        )  # No Pulse case - just jump to next pulse

        # NEXT
        self.seq_prog.add_label("NEXT")
        # This adds a delay between gates if you want to check the output on an oscilloscope. You can remove this for faster gate sequences.
        # self.seq_prog.add_wait(duration=30000, label="NEXT")
        # self.seq_prog.add_wait(duration=30000, label="NEXT")
        # self.seq_prog.add_wait(duration=30000, label="NEXT")

        self.seq_prog.add_loop(
            "xorshift",
            self.rbm_loop_register_index,
            "Loop for number of gates",
            "NEXT",
            True,
        )
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jlt",
                        f"R{self.rbm_recovery_gate_marker_register_index}, 1, @TRIG_THREE",
                        "Recovery gate has already been played. Move to POST.",
                    ),
                ]
            ),
            label="NEXT",
        )
        self.seq_prog.add_jump(jump_to="recovery", label="NEXT")

        # RECOVERY:
        ######################################################
        self.seq_prog.add_label("recovery")

        generate_random_sequence(seed=seed, sequence_length=num_gates - 1)

        sequence_of_gates = oitg_rbm_estimation(
            seed=seed,
            number_of_gates=num_gates,
            desired_net_clifford=desired_net_clifford,
        )
        recovery_gate = sequence_of_gates[-1]
        mapped_recovery_gate = dense_to_sparse(recovery_gate)

        logger.debug(f"Recovery gate: {recovery_gate}")
        logger.debug(f"Recovery gate mapped to LUT: {mapped_recovery_gate}")
        self.seq_prog.initialize_register(
            register_index=self.rbm_current_gate_index_register_index,
            value=mapped_recovery_gate,
            comment="recovery gate",
            label="recovery",
        )
        self.seq_prog.initialize_register(
            register_index=self.rbm_loop_register_index,
            value=1,
            comment="Reset loop to 1 so that it doesn't fail when we try to use it to play the recovery gate",
            label="recovery",
        )
        self.seq_prog.initialize_register(
            register_index=self.rbm_recovery_gate_marker_register_index,
            value=0,
            comment="recovery gate played marker --> PLAYED",
            label="recovery",
        )
        self.seq_prog.add_jump(jump_to="shift", label="recovery")

    def mw_pulses(
        self, num_pulses: int, label: str = "DEFAULT", no_tracking: bool = False
    ):
        """Performs simple microwave pulses

        num_pulses - integer number of pulses to perform

        """
        if label == "DEFAULT":
            label = self.current_label
            pulses_label = "PULSES_" + label
        if label not in self.label_tracker and not no_tracking:
            self.label_tracker.append(label)

        # Construct the sequence program for a series of pulses
        # These pulses have equal amp, duration and separation.
        # There is the option to add a NCO phase shift between pulses (e.g. for frequency calibration).

        ##########################################################################
        # SEQUENCE PROGRAM CONSTRUCTION
        ##########################################################################

        # Setup the loop
        self.seq_prog.initialize_register(
            self.pulse_loop_register_index,
            num_pulses,
            "Pulses Loop Counter",
            label,
            True,
        )
        self.seq_prog.add_label(pulses_label)
        self.seq_prog.add_jump(pulses_label, label)

        add_square_pulse(
            self.seq_prog,
            self.pulse_amplitude,
            self.pulse_duration,
            self.pulse_separation,
            self.ramping_time,
            self.ramping_function,
            self.phase,
            pulses_label,
        )
        self.seq_prog.add_loop(
            pulses_label,
            self.pulse_loop_register_index,
            "Loop to run pulses",
            pulses_label,
            True,
        )
        if label != "POST":
            self.seq_prog.add_jump(self.next_label_dict[label], pulses_label)
        else:
            self.seq_prog.add_loop(
                "TRIG_ONE",
                self.shots_counter_register_index,
                "Loop for shots",
                pulses_label,
            )
            self.seq_prog.add_jump("STOP", pulses_label)

    def multiple_mw_pulses(
        self,
        num_pulses: list,
        amplitudes: list,
        phases: list,
        label: str = "DEFAULT",
        delays: list | None = None,
        validate_inputs: bool = False,
    ):
        """Added pulses to a section is limited in that you can only loop once. This section allows you to jump to another loop of pulses after the first one.

        This takes a list of M amplitudes and phases and # pulses to act as the parameters for each of the M loops of # pulses.

            num_pulses - list of number of pulses in each set.
            amplitudes - list of amplitudes. one for each loop
            phases - list phases. one for each loop.
            delays - list of delays to be implemented at the end of each SET of pulses. If we don't want delays, the default is a list of None.
            validate_inputs - if you run this function without having used the class setters the values will need to be mapped to qblox parameter ranges. so make this True.
        """

        if label == "DEFAULT":
            label = self.current_label

        if delays is None:
            delays = [0] * len(num_pulses)  # so by default we don't have any delays.

        # Initialise register to hold pulse loop number
        self.seq_prog.initialize_register(
            self.pulse_loop_register_index,
            num_pulses[0],
            "Pulses Loop Counter",
            label,
            True,
        )

        previous_label = label

        if validate_inputs:
            amplitudes = [int(i * 32766) for i in amplitudes]

        for i in range(len(num_pulses)):
            current_pulses_loop_label = "PULSES_" + label + "_" + str(i)
            self.seq_prog.add_jump(
                jump_to=current_pulses_loop_label, label=previous_label
            )
            self.seq_prog.add_label(current_pulses_loop_label)
            self.pulse_amplitude = amplitudes[i]
            self.phase = phases[i]
            add_square_pulse(
                self.seq_prog,
                self.pulse_amplitude,
                self.pulse_duration,
                self.pulse_separation,
                self.ramping_time,
                self.ramping_function,
                self.phase,
                current_pulses_loop_label,
            )
            self.seq_prog.add_loop(
                current_pulses_loop_label,
                self.pulse_loop_register_index,
                "Loop to run pulses",
                current_pulses_loop_label,
                True,
            )
            if i < len(num_pulses) - 1:
                self.seq_prog.initialize_register(
                    self.pulse_loop_register_index,
                    num_pulses[i + 1],
                    "Pulses Loop Counter Update",
                    current_pulses_loop_label,
                    True,
                )
            if delays[i] != 0:
                self.add_multiple_delays(
                    i,
                    delays[i],
                    label=label,
                    current_pulses_loop_label=current_pulses_loop_label,
                )
                current_pulses_loop_label = "DELAYS_" + label + "_" + str(i)
            previous_label = current_pulses_loop_label

        if label != "POST":
            self.seq_prog.add_jump(self.next_label_dict[label], previous_label)
        else:
            self.seq_prog.add_loop(
                "TRIG_ONE",
                self.shots_counter_register_index,
                "Loop for shots",
                previous_label,
            )
            self.seq_prog.add_jump("STOP", previous_label)

    def mw_pulse(self, label="DEFAULT", update_frequency=True, phase: float = 0):
        """Inserts a single microwave pulse"""

        if label == "DEFAULT":
            label = self.current_label
        if label not in self.label_tracker:
            self.label_tracker.append(label)

        if update_frequency:
            self.add_frequency_update(label=label)

        self.set_phase(phase)

        add_square_pulse(
            self.seq_prog,
            self.pulse_amplitude,
            self.pulse_duration,
            self.pulse_separation,
            self.ramping_time,
            self.ramping_function,
            self.phase,
            label,
        )

    def ramsey(
        self,
        delay: float,
        label="DEFAULT",
        update_frequency=True,
        phase_shift: float = 0,
    ):
        """Adds a ramsey sequency into the code. This is a PI/2 followed by a delay followed by a - PI/2.
        For a standard Ramsey where the second pulse restores the qubit back to its initial state (in the absence of dephasing), phase_shift should be 180.
        If you use this function, this has to be the last thing that is done per shot. For added complexity (like additional pulses after the ramsey), use multiple_mw_pulses.

        delay: s

        """

        if label == "DEFAULT" and self.current_label != "POST":
            label = self.current_label
        else:
            print("Invalid Label")
            return

        next_label_dict = {"PRE": "MAIN", "MAIN": "POST"}

        if label not in self.label_tracker:
            self.label_tracker.append(label)

        if label not in self.label_tracker:
            self.label_tracker.append(next_label_dict)

        self.set_delay(delay)
        self.mw_pulse(label=label, phase=0)
        self.phase = phase_shift
        self.add_delay(self.delay, label=label, add_pulse_after_wait=True)

    def ramsey_echo(
        self,
        delay: float,
        num_echos: int,
        label="DEFAULT",
        ramsey_phase_shift: int = 180,
        echo_phase_shift: int = 180,
    ):
        """Adds a ramsey sequence with a PI echo in the middle"""

        # Makes it so you enter echos and not number of split sections.
        num_echos += 1

        if label == "DEFAULT" and self.current_label != "POST":
            label = self.current_label
        else:
            print("Invalid Label")
            return

        next_label_dict = {"PRE": "MAIN", "MAIN": "POST"}

        if label not in self.label_tracker:
            self.label_tracker.append(label)

        if label not in self.label_tracker:
            self.label_tracker.append(next_label_dict)

        # Initialise number of echos in original section
        self.seq_prog.initialize_register(
            self.echo_counter_register, num_echos, "Echo Counter", label, True
        )

        # Set the delay and evaluate delay per section
        self.set_delay(delay)
        self.delay = int(self.delay / num_echos)
        delay_interval = 10000  # This is how much each wait will be - combine total wait out of many of these
        num_delays = int(self.delay) // delay_interval

        # Add delay section to loop and create delay
        self.mw_pulse(label=label, phase=0)
        self.add_delay(
            self.delay, label=label, add_pulse_after_wait=False, jump_to_next=False
        )

        # Do PI Echo Pulse
        self.phase = echo_phase_shift
        add_square_pulse(
            self.seq_prog,
            self.pulse_amplitude,
            2 * self.pulse_duration,
            self.pulse_separation,
            self.ramping_time,
            self.ramping_function,
            self.phase,
            "waitLoop",
        )

        # Reset wait loop
        self.seq_prog.initialize_register(
            self.wait_loop_register_index,
            num_delays,
            "Wait Loop Counter",
            "waitLoop",
            True,
        )

        # Loop for number of echos
        self.seq_prog.add_loop(
            "waitLoop", self.echo_counter_register, "Loop over echos", "waitLoop", True
        )

        # End with return PI/2 Pulse
        self.phase = ramsey_phase_shift
        add_square_pulse(
            self.seq_prog,
            self.pulse_amplitude,
            self.pulse_duration,
            self.pulse_separation,
            self.ramping_time,
            self.ramping_function,
            self.phase,
            "waitLoop",
        )

        # Add jump from waitLoop to next section
        final_label = self.next_label_dict[label]
        self.seq_prog.add_jump(final_label, "waitLoop")
        self.seq_prog.add_jump("waitLoop", label)

    def add_delay(
        self,
        wait: int,
        label: str = "DEFAULT",
        add_pulse_after_wait: bool = False,
        jump_to_next: bool = True,
    ):
        """A single delay instruction is limited in qblox to 65us. This can be added to a section and followed by other commands.

        To extend this length use this function. This will break down the total delay into sub 10us delays. The only problem here is that the code will have to leave the current block and execute in the new section. This means it can only return to the subsequent block. Therefore the long delay must be the last part of the section.

        wait: ns
        label: section of program to add wait to

        """
        print(wait)
        if label == "DEFAULT":
            label = self.current_label
        if label not in self.label_tracker:
            self.label_tracker.append(label)

        wait_interval = 10000  # This is how much each wait will be - combine total wait out of many of these
        num_waits = int(wait) // wait_interval
        final_wait = wait % wait_interval

        final_label = self.next_label_dict[label]

        if wait < wait_interval:
            self.seq_prog.add_wait(duration=final_wait, label=label)
            if add_pulse_after_wait:
                add_square_pulse(
                    self.seq_prog,
                    self.pulse_amplitude,
                    self.pulse_duration,
                    self.pulse_separation,
                    self.ramping_time,
                    self.ramping_function,
                    self.phase,
                    label,
                )
        else:
            self.seq_prog.add_label("waitLoop")
            self.seq_prog.add_wait(duration=10000, label="waitLoop")
            self.seq_prog.initialize_register(
                self.wait_loop_register_index,
                num_waits,
                "Wait Loop Counter",
                label,
                True,
            )
            self.seq_prog.add_loop(
                "waitLoop",
                self.wait_loop_register_index,
                "Wait Loop after Trigger",
                "waitLoop",
                True,
            )
            self.seq_prog.add_wait(duration=final_wait, label="waitLoop")
            if add_pulse_after_wait:
                add_square_pulse(
                    self.seq_prog,
                    self.pulse_amplitude,
                    self.pulse_duration,
                    self.pulse_separation,
                    self.ramping_time,
                    self.ramping_function,
                    self.phase,
                    "waitLoop",
                )
            if jump_to_next:
                self.seq_prog.add_jump(final_label, "waitLoop")
                self.seq_prog.add_jump("waitLoop", label)

    def add_multiple_delays(self, pulse_index: int, wait: int, label: str = "DEFAULT"):
        """This is the same as add_delay, but when we have a sequence of multiple sets of pulses that may have delays in between.
        This is supposed to be used with multiple_mw_pulses
        """

        current_pulses_loop_label = "PULSES_" + label + "_" + str(pulse_index)

        wait_interval = 10000  # This is how much each wait will be - combine total wait out of many of these
        num_waits = int(wait) // wait_interval
        final_wait = wait % wait_interval

        if wait < wait_interval:
            self.seq_prog.add_wait(duration=final_wait, label=current_pulses_loop_label)
        else:
            current_delays_loop_label = "DELAYS_" + label + "_" + str(pulse_index)
            self.seq_prog.initialize_register(
                self.wait_loop_register_index,
                num_waits,
                "Wait Loop Counter For Pulse " + str(pulse_index),
                current_pulses_loop_label,
                True,
            )  # check this line, may be weird with labelling.
            self.seq_prog.add_jump(
                jump_to=current_delays_loop_label, label=current_pulses_loop_label
            )
            self.seq_prog.add_label(current_delays_loop_label)

            self.seq_prog.add_wait(duration=10000, label=current_delays_loop_label)
            self.seq_prog.add_loop(
                current_pulses_loop_label,
                self.wait_loop_register_index,
                "Wait Loop after Trigger",
                current_delays_loop_label,
                True,
            )
            self.seq_prog.add_wait(duration=final_wait, label=current_pulses_loop_label)

        # The jump back out of this section to PULSES_label_i is handled in multiple_mw_pulses.

    def amplitude_calibration(self, num_pi_2: int, label: str = "DEFAULT"):
        """This involves a multiple of four PI/2 rotations about a fixed axis. To calibrate the pulse amplitude you do an increasing number of these and measure the deviation from the identity.

        The ion should return to 0 after these rotations.

        num_pi_2: the number of PI/2 pulses. This must be a multiple of four."""

        if num_pi_2 % 4 != 0:
            logger.warning(
                f"Invalid number of pulses for amplitude calibration: {num_pi_2}"
            )
            return

        self.mw_pulses(num_pi_2, label=label)

    def frequency_calibration(
        self, num_pairs: int, label: str = "DEFAULT", do_final_y: bool = False
    ):
        """
        Frequency miscalibration causes a rotation of the bloch sphere in the rotating frame.
        We identify this by driving two PI/2 pulses separated by a 180 degree shift. If the frequency is perfectly calibrated the state you return to its original spot.
        If there is a frequency error the qubit will have a net rotation about Y.
        We do a sequence of increasing number of pairs of PI/2 pulses. We add a PI/2 about Y at the end to again bring the state down to the equator and manifest the error as a deviation from P = 1/2.
        The sequence code is re-uploaded with every sequence length. Below provides the code to do a PI/2 - PI/2

        """

        if label == "DEFAULT":
            label = self.current_label
            pulses_label = "PULSES_" + label
        if label not in self.label_tracker:
            self.label_tracker.append(label)

        # Setup the loop
        self.seq_prog.initialize_register(
            self.pulse_loop_register_index,
            num_pairs,
            "Pulses Loop Counter",
            label,
            True,
        )
        self.seq_prog.add_label(pulses_label)
        self.seq_prog.add_jump(pulses_label, label)

        self.phase = 0
        add_square_pulse(
            self.seq_prog,
            self.pulse_amplitude,
            self.pulse_duration,
            self.pulse_separation,
            self.ramping_time,
            self.ramping_function,
            self.phase,
            pulses_label,
        )
        self.phase = 180
        add_square_pulse(
            self.seq_prog,
            self.pulse_amplitude,
            self.pulse_duration,
            self.pulse_separation,
            self.ramping_time,
            self.ramping_function,
            self.phase,
            pulses_label,
        )

        self.seq_prog.add_loop(
            pulses_label,
            self.pulse_loop_register_index,
            "Loop to run pulses",
            pulses_label,
            True,
        )

        if do_final_y:
            # Add Y PI/2 to return to the equator so error is relative to 0.5
            self.phase = 90
            add_square_pulse(
                self.seq_prog,
                self.pulse_amplitude,
                self.pulse_duration,
                self.pulse_separation,
                self.ramping_time,
                self.ramping_function,
                self.phase,
                pulses_label,
            )

        if label != "POST":
            self.seq_prog.add_jump(self.next_label_dict[label], pulses_label)
        else:
            self.seq_prog.add_loop(
                "TRIG_ONE",
                self.shots_counter_register_index,
                "Loop for shots",
                pulses_label,
            )
            self.seq_prog.add_jump("STOP", pulses_label)

    def add_update(self, label: str = "DEFAULT"):
        """Adds an empty update instruction to that section of the code. This is so you can make that section require a trigger even when no microwaves happen."""

        if label == "DEFAULT":
            label = self.current_label
        if label not in self.label_tracker:
            self.label_tracker.append(label)

        self.seq_prog.add_update_parameters(label=label)

    def phase_noise_tone(
        self,
        label: str = "DEFAULT",
        noise_amplitude=0.1,
        characteristic_nosie_frequency=None,
    ):
        """By using the XORSHIFT RNG this attempts to add phase noise to a signal by updating the phase on some characteristic timescale.

        The idea is this gives a controllable phase noise spectra, where the amplitude of the RNG determines the noise power.

        XORSHIFT leaves a value 0 < x < 2**32 in a register. This needs to be mapped onto a phase. This phase will be defined over -A < phi < A, where A can be adjusted.

        noise_amplitude - the amplitude of random phase oscillations (e.g. noise_amplitude * 2PI)
        characteristic_noise_frequency - rate of random phase updates

        """

        if label == "DEFAULT":
            label = self.current_label
        if label not in self.label_tracker:
            self.label_tracker.append(label)

        self.seq_prog.add_awg_instruction(
            values=(self.pulse_amplitude, self.pulse_amplitude),
            instruction_type="offset",
            label=label,
        )
        self.seq_prog.add_update_parameters(label=label)

        # Turn characteristic noise frequency to a delay.
        if (
            characteristic_nosie_frequency == None
            or characteristic_nosie_frequency > 2e6
        ):
            characteristic_delay = 200
        else:
            # Set delay to 1/f minus the RNG time
            characteristic_delay = int(
                (1 / (characteristic_nosie_frequency) - 164e-9) * 1e9
            )

        # This signal will run indefinitely. So jump to a loop to run RNG, map to phase, update phase and loop.
        seed = 0

        # Initial seed value to the program this gets stored in the output register of the xorshift algorithm.
        self.seq_prog.initialize_register(
            register_index=self.noise_initial_seed_register_index,
            value=seed,
            comment="initial seed value",
            label=label,
        )

        # Initialise noise amplitude. This converts the input to the range 0 < x < 1e9.
        noise_amplitude = int(noise_amplitude * 1e9)
        self.seq_prog.initialize_register(
            register_index=self.noise_amplitude_register_index,
            value=noise_amplitude,
            comment="noise amplitude",
            label=label,
        )

        self.seq_prog.copy_register(
            register_index_paste=self.noise_xorshift_output_register_index,
            register_index_copy=self.noise_initial_seed_register_index,
            comment="copy noise rng seed",
            label=label,
        )

        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=0,
            comment="initial noise value",
            label=label,
        )

        self.seq_prog.add_jump("NOISE", label)

        self.seq_prog.add_label("NOISE")

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "set_ph",
                        f"R{self.noise_value_register_index}",
                        "Sets phase to random phase",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_update_parameters(label="NOISE")

        if characteristic_delay > 0:
            self.seq_prog.add_wait(duration=characteristic_delay, label="NOISE")

        self.seq_prog.add_xorshift_rng_subroutine(
            output_register_index=self.noise_xorshift_output_register_index,
            working_register_index=self.noise_xorshift_working_register_index,
            label="NOISE",
        )

        self.seq_prog.copy_register(
            register_index_paste=self.noise_value_register_index,
            register_index_copy=self.noise_xorshift_output_register_index,
            comment="noise amplitude",
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "mulu32h",
                        f"R{self.noise_value_register_index}, R{self.noise_amplitude_register_index}, R{self.noise_xorshift_working_register_index}",
                        "Convert RNG to phase noise amplitude.",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_nop(label="NOISE")

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "sub",
                        f"R{self.noise_xorshift_working_register_index}, R{self.noise_amplitude_register_index}, R{self.noise_value_register_index}",
                        "Map mapped RNG to -A < x < A",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_nop(label="NOISE")

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "cmp",
                        f"R{self.noise_value_register_index}, {0}",
                        "Phase is greater than 0",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    ("jge", "@NOISE", "Phase is greater than 0"),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_nop(label="NOISE")

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "add",
                        f"1000000000, R{self.noise_value_register_index}, R{self.noise_value_register_index}",
                        "Phase < 0 so add to 1e9",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_nop(label="NOISE")

        self.seq_prog.add_jump("NOISE", label="NOISE")

    def phase_noise_pulses(
        self,
        num_pulses: int,
        noise_amplitude=0.1,
        characteristic_nosie_frequency=1e4,
        label: str = "DEFAULT",
        stay_high: bool = False,
        phase: int = 0,
    ):
        """Sets up a loop to perform MW pulses while jumping into a phase noise loop during each pulse"""

        if label == "DEFAULT":
            label = self.current_label

        self.seq_prog.add_label("UP")
        self.seq_prog.add_label("NOISE")
        self.seq_prog.add_label("DOWN")

        # To get the noise at a characteristic frequency we need to know the execution time of each loop. This takes 180ns between set_ph in the noise loop.

        # Turn characteristic noise frequency to a delay.
        if characteristic_nosie_frequency > 6e6:
            characteristic_delay = 0
        else:
            # Set delay to 1/f minus the RNG time
            characteristic_delay = int(
                (1 / (characteristic_nosie_frequency) - 180e-9) * 1e9
            )

        loop_time_ns = int((1 / characteristic_nosie_frequency) * 1e9)
        num_noise_loops = int(self.pulse_duration / loop_time_ns)

        # Initialise number of pulses
        self.seq_prog.initialize_register(
            self.pulse_loop_register_index,
            num_pulses,
            "Pulses Loop Counter",
            label,
            True,
        )

        # Initial seed value to the program this gets stored in the output register of the xorshift algorithm.
        self.seq_prog.initialize_register(
            register_index=self.noise_initial_seed_register_index,
            value=1,
            comment="initial seed value",
            label=label,
        )

        # Initialise noise amplitude. This converts the input to the range 0 < x < 1e9.
        noise_amplitude = int(noise_amplitude * 1e9)
        self.seq_prog.initialize_register(
            register_index=self.noise_amplitude_register_index,
            value=noise_amplitude,
            comment="noise amplitude",
            label=label,
        )

        self.seq_prog.copy_register(
            register_index_paste=self.noise_xorshift_output_register_index,
            register_index_copy=self.noise_initial_seed_register_index,
            comment="copy noise rng seed",
            label=label,
        )

        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=0,
            comment="initial noise value",
            label=label,
        )

        self.seq_prog.initialize_register(
            register_index=self.noise_time_register_index,
            value=num_noise_loops,
            comment="Number of Noise Loops",
            label=label,
        )

        self.seq_prog.copy_register(
            register_index_paste=self.wait_loop_register_index,
            register_index_copy=self.noise_time_register_index,
            comment="copy noise loops",
            label="UP",
        )

        self.set_phase(phase)
        zero_phase = self.get_phase(q1asm_units=True)
        self.seq_prog.initialize_register(
            register_index=self.noise_zero_value_register_index,
            value=zero_phase,
            comment="zero noise value",
            label=label,
        )

        if stay_high:
            self.seq_prog.add_awg_instruction(
                values=(self.pulse_amplitude, self.pulse_amplitude),
                instruction_type="offset",
                label="UP",
            )
            self.seq_prog.add_update_parameters(
                duration=4, comment="Update Amplitude", label="UP"
            )
            self.seq_prog.add_awg_instruction(
                values=(self.pulse_amplitude, self.pulse_amplitude),
                instruction_type="offset",
                label="DOWN",
            )
            self.seq_prog.add_update_parameters(
                duration=self.pulse_separation,
                comment="Hold for pulse separation",
                label="DOWN",
            )

        else:
            add_ramping(
                self.seq_prog,
                final_amp=self.pulse_amplitude,
                ramping_duration=self.ramping_time,
                ramp_up=True,
                ramping_function=self.ramping_function,
                label="UP",
            )
            # self.seq_prog.add_awg_instruction(values=(self.pulse_amplitude, self.pulse_amplitude), instruction_type="offset", label="UP")

            add_ramping(
                self.seq_prog,
                final_amp=self.pulse_amplitude,
                ramping_duration=self.ramping_time,
                ramp_up=False,
                ramping_function=self.ramping_function,
                label="DOWN",
            )
            self.seq_prog.add_awg_instruction(
                values=(0, 0), instruction_type="offset", label="DOWN"
            )
            self.seq_prog.add_update_parameters(
                duration=self.pulse_separation,
                comment="Hold for pulse separation",
                label="DOWN",
            )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jlt",
                        f"R{self.wait_loop_register_index},{1},@DOWN",
                        "Check Loop",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "sub",
                        f"R{self.wait_loop_register_index},1,R{self.wait_loop_register_index}",
                        "Decrement loop register",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "set_ph",
                        f"R{self.noise_value_register_index}",
                        "Sets phase to random phase",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_update_parameters(label="NOISE")

        if characteristic_delay > 0:
            self.seq_prog.add_wait(duration=characteristic_delay, label="NOISE")

        self.seq_prog.add_xorshift_rng_subroutine(
            output_register_index=self.noise_xorshift_output_register_index,
            working_register_index=self.noise_xorshift_working_register_index,
            label="NOISE",
        )

        self.seq_prog.add_nop(label="NOISE")

        self.seq_prog.copy_register(
            register_index_paste=self.noise_value_register_index,
            register_index_copy=self.noise_xorshift_output_register_index,
            comment="noise amplitude",
            label="NOISE",
        )

        self.seq_prog.add_nop(label="NOISE")

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "mulu32h",
                        f"R{self.noise_value_register_index},R{self.noise_amplitude_register_index},R{self.noise_xorshift_working_register_index}",
                        "Convert RNG to phase noise amplitude.",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_nop(label="NOISE")

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "sub",
                        f"R{self.noise_xorshift_working_register_index},R{self.noise_amplitude_register_index},R{self.noise_value_register_index}",
                        "Map mapped RNG to -A < x < A",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_nop(label="NOISE")

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "add",
                        f"R{self.noise_value_register_index},R{self.noise_zero_value_register_index},R{self.noise_value_register_index}",
                        "Shift by zero value",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_nop(label="NOISE")

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "cmp",
                        f"R{self.noise_value_register_index}, {0}",
                        "Phase is greater than 0",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    ("jge", "@NOISE", "Phase is greater than 0"),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_nop(label="NOISE")

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "add",
                        f"1000000000,R{self.noise_value_register_index},R{self.noise_value_register_index}",
                        "Phase < 0 so add to 1e9",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_nop(label="NOISE")

        self.seq_prog.add_jump("NOISE", label="NOISE")
        self.seq_prog.add_jump("UP", label)
        self.seq_prog.add_jump("NOISE", "UP")
        # self.seq_prog.add_loop("UP", self.pulse_loop_register_index, "Loop Pulses", label="DOWN")
        self.seq_prog.add_jump("UP", "DOWN")

    def phase_noise_rbm(
        self,
        num_gates: int,
        desired_net_clifford=None,
        seed=int(1e9),
        label: str = "DEFAULT",
        noise_amplitude=0.1,
        characteristic_nosie_frequency=1e4,
        stay_high: bool = False,
    ):
        """This runs the same structure as the rbm code above but introduces phase noise into each of the pulses."""

        if label == "DEFAULT":
            label = self.current_label
        if label not in self.label_tracker:
            self.label_tracker.append(label)

        ######################################################
        # Setup the sequence program.
        logger.debug("Setting up Clifford RBM...")
        logger.debug(f"Number of shots: {self.num_shots}")
        logger.debug(f"Number of gates: {num_gates}")
        logger.debug(f"Pulse duration (ns): {self.pulse_duration}")
        logger.debug(f"Inter pulse duration (ns): {self.pulse_separation}")
        logger.debug(f"Amplitude: {self.pulse_amplitude}")
        logger.debug(f"Ramping time (ns): {self.ramping_time}")

        rbm_seed = int(seed)

        # Initial seed value to the program this gets stored in the output register of the xorshift algorithm.
        self.seq_prog.initialize_register(
            register_index=self.rbm_initial_seed_register_index,
            value=rbm_seed,
            comment="initial seed value",
            label="INIT",
        )

        ######################################################
        # SETUP CLIFFORD LUT
        set_clifford_rbm_LUT(
            self.seq_prog,
            label="gateLUT",
            register=self.rbm_current_gate_index_register_index,
        )

        # MAIN SECTION:
        ######################################################
        self.seq_prog.initialize_register(
            register_index=self.rbm_loop_register_index,
            value=num_gates - 1,
            comment="gate iterations counter",
            label="MAIN",
        )
        self.seq_prog.initialize_register(
            register_index=self.rbm_recovery_gate_marker_register_index,
            value=1,
            comment="recovery gate played marker",
            label="MAIN",
        )
        self.seq_prog.initialize_register(
            register_index=self.rbm_xorshift_output_register_index,
            value=f"R{self.rbm_initial_seed_register_index}",
            comment="move initial seed into current working register",
            label="MAIN",
        )
        self.seq_prog.reset_phase("MAIN")

        # XORSHIFT SECTION:
        ######################################################
        # This is the pseudorandom sequence generation section.
        self.seq_prog.add_label("xorshift")

        # This applied the algorithm to the given seed. It used the working register to store intermediate values and the output register to store the result which is then used to determine the next gate.
        self.seq_prog.add_xorshift_rng_subroutine(
            output_register_index=self.rbm_xorshift_output_register_index,
            working_register_index=self.rbm_xorshift_working_register_index,
            label="xorshift",
        )

        # This takes the result of the random number generation, maps it to a register
        self.seq_prog.remap_xorshift_rng_result_and_goto_shift(
            seed_register_index=self.rbm_xorshift_output_register_index,
            output_register_index=self.rbm_current_gate_index_register_index,
            working_register_index=self.rbm_xorshift_working_register_index,
            map_onto="24",  # We have 24 gates in the single qubit Clifford group so we map the output of the RNG onto 24 values which correspond to those gates in the LUT.
            shift_label="shift",
            label="xorshift",
        )

        ########################################################################################
        # SHIFT for LUT INDEXING
        self.seq_prog.add_label("shift")
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "asl",
                        f"R{self.rbm_current_gate_index_register_index}, 1, R{self.rbm_current_gate_index_register_index}",
                        "Multiply gate index register by 2 to get correct index for LUT as each gate takes up 2 registers in the LUT",
                    ),
                ]
            ),
            label="shift",
        )
        self.seq_prog.add_nop(label="shift")
        self.seq_prog.initialize_register(
            register_index=self.rbm_LUT_address_register_index,
            value="@gateLUT",
            comment="Base address of gate LUT",
            label="shift",
        )
        self.seq_prog.add_nop(label="shift")
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "add",
                        f"R{self.rbm_current_gate_index_register_index}, R{self.rbm_LUT_address_register_index}, R{self.rbm_LUT_jump_address_register_index}",
                        "Offset by the start of the gate LUT to get the correct register index for the current gate",
                    ),
                ]
            ),
            label="shift",
        )
        self.seq_prog.add_nop(label="shift")
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jmp",
                        f"R{self.rbm_LUT_jump_address_register_index}",
                        "Jump to the register that contains the current gate's pulse sequence in the LUT",
                    ),
                ]
            ),
            label="shift",
        )

        ########################################################################################
        # EXTRACT PI/2 PULSES
        self.seq_prog.add_label("extract")
        self.seq_prog.add_unpack_bytes_subroutine(
            src_register_index=self.rbm_current_gate_index_register_index,
            dest_register_indices=[
                self.rbm_gate_pulse_1,
                self.rbm_gate_pulse_2,
                self.rbm_gate_pulse_3,
                self.rbm_gate_pulse_4,
            ],  # Stores the Pi/2 pulse sequence that makes up the current gate.
            label="extract",
            indentation=True,
        )
        self.seq_prog.add_jump(jump_to="PULSE1", label="extract")

        # NOISY PULSE
        ######################################################
        self.seq_prog.add_label("UP")
        self.seq_prog.add_label("NOISE")
        self.seq_prog.add_label("DOWN")

        # To get the noise at a characteristic frequency we need to know the execution time of each loop. This takes 180ns between set_ph in the noise loop.
        # Some of the initialising will need to be done in label and some will need to be done in each pulse section (i.e noise loop length)

        # Turn characteristic noise frequency to a delay.
        if characteristic_nosie_frequency > 6e6:
            characteristic_delay = 0
        else:
            # Set delay to 1/f minus the RNG time
            characteristic_delay = int(
                (1 / (characteristic_nosie_frequency) - 180e-9) * 1e9
            )

        loop_time_ns = int((1 / characteristic_nosie_frequency) * 1e9)
        num_noise_loops = int(self.pulse_duration / loop_time_ns)

        # Initial seed value to the program this gets stored in the output register of the xorshift algorithm.
        self.seq_prog.initialize_register(
            register_index=self.noise_initial_seed_register_index,
            value=0,
            comment="initial seed value",
            label=label,
        )

        # Initialise noise amplitude. This converts the input to the range 0 < x < 1e9.
        noise_amplitude = int(noise_amplitude * 1e9)
        self.seq_prog.initialize_register(
            register_index=self.noise_amplitude_register_index,
            value=noise_amplitude,
            comment="noise amplitude",
            label=label,
        )

        self.seq_prog.copy_register(
            register_index_paste=self.noise_xorshift_output_register_index,
            register_index_copy=self.noise_initial_seed_register_index,
            comment="copy noise rng seed",
            label=label,
        )

        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=0,
            comment="initial noise value",
            label=label,
        )

        self.seq_prog.initialize_register(
            register_index=self.noise_time_register_index,
            value=num_noise_loops,
            comment="Number of Noise Loops",
            label=label,
        )

        self.seq_prog.copy_register(
            register_index_paste=self.wait_loop_register_index,
            register_index_copy=self.noise_time_register_index,
            comment="copy noise loops",
            label="UP",
        )

        if stay_high:
            self.seq_prog.add_awg_instruction(
                values=(self.pulse_amplitude, self.pulse_amplitude),
                instruction_type="offset",
                label="UP",
            )
            self.seq_prog.add_update_parameters(
                duration=4, comment="Update Amplitude", label="UP"
            )
            self.seq_prog.add_awg_instruction(
                values=(self.pulse_amplitude, self.pulse_amplitude),
                instruction_type="offset",
                label="DOWN",
            )
            self.seq_prog.add_update_parameters(
                duration=self.pulse_separation,
                comment="Hold for pulse separation",
                label="DOWN",
            )

        else:
            add_ramping(
                self.seq_prog,
                final_amp=self.pulse_amplitude,
                ramping_duration=self.ramping_time,
                ramp_up=True,
                ramping_function=self.ramping_function,
                label="UP",
            )
            # self.seq_prog.add_awg_instruction(values=(self.pulse_amplitude, self.pulse_amplitude), instruction_type="offset", label="UP")

            add_ramping(
                self.seq_prog,
                final_amp=self.pulse_amplitude,
                ramping_duration=self.ramping_time,
                ramp_up=False,
                ramping_function=self.ramping_function,
                label="DOWN",
            )
            self.seq_prog.add_awg_instruction(
                values=(0, 0), instruction_type="offset", label="DOWN"
            )
            self.seq_prog.add_update_parameters(
                duration=self.pulse_separation,
                comment="Hold for pulse separation",
                label="DOWN",
            )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jlt",
                        f"R{self.wait_loop_register_index}, {1}, @DOWN",
                        "Check Loop",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "sub",
                        f"R{self.wait_loop_register_index}, 1, R{self.wait_loop_register_index}",
                        "Decrement loop register",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "set_ph",
                        f"R{self.noise_value_register_index}",
                        "Sets phase to random phase",
                    ),
                ]
            ),
            label="NOISE",
        )

        if characteristic_delay > 0:
            self.seq_prog.add_wait(duration=characteristic_delay, label="NOISE")

        self.seq_prog.add_xorshift_rng_subroutine(
            output_register_index=self.noise_xorshift_output_register_index,
            working_register_index=self.noise_xorshift_working_register_index,
            label="NOISE",
        )

        self.seq_prog.copy_register(
            register_index_paste=self.noise_value_register_index,
            register_index_copy=self.noise_xorshift_output_register_index,
            comment="noise amplitude",
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "muluh32",
                        f"R{self.noise_value_register_index} , R{self.noise_amplitude_register_index}, R{self.noise_xorshift_working_register_index}",
                        "Convert RNG to phase noise amplitude.",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "sub",
                        f"R{self.noise_xorshift_working_register_index}, R{self.noise_amplitude_register_index}, R{self.noise_value_register_index}",
                        "Map mapped RNG to -A < x < A",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "add",
                        f"R{self.noise_value_register_index}, R{self.noise_zero_value_register_index}, R{self.noise_value_register_index}",
                        "Shift by zero value",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jge",
                        f"R{self.noise_value_register_index}, {0}, @NOISE",
                        "Phase is greater than 0",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "add",
                        f"1000000000, R{self.noise_value_register_index}, R{self.noise_value_register_index}",
                        "Phase < 0 so add to 1e9",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_jump("NOISE", label="NOISE")
        self.seq_prog.add_jump("NOISE", "UP")
        self.seq_prog.add_jump(f"R{self.rbm_pulse_tracker}", "DOWN")

        # Now all has been added to main jump from MAIN to XORSHIFT to begin RBM
        self.seq_prog.add_jump("xorshift", "MAIN")

        # PI/2 PULSES SECTION:
        ######################################################
        x_pos_phase_shift = 0
        y_pos_phase_shift = 90
        x_neg_phase_shift = 180
        y_neg_phase_shift = 270

        self.seq_prog.add_label("X_PLUS")
        self.seq_prog.add_label("Y_PLUS")
        self.seq_prog.add_label("X_NEG")
        self.seq_prog.add_label("Y_NEG")

        # USED FOR DIAGNOSTICS
        # add_square_pulse(self.seq_prog, round(rbm_amplitude/4), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, x_pos_phase_shift, "X_PLUS")
        # add_square_pulse(self.seq_prog, round(3*rbm_amplitude/4), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, x_neg_phase_shift, "X_NEG")
        # add_square_pulse(self.seq_prog, round(rbm_amplitude/2), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, y_pos_phase_shift, "Y_PLUS")
        # add_square_pulse(self.seq_prog, round(rbm_amplitude), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, y_neg_phase_shift, "Y_NEG")

        # NORMAL SQUARE PULSE
        # add_square_pulse(self.seq_prog, round(rbm_amplitude), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, x_pos_phase_shift, "X_PLUS")
        # add_square_pulse(self.seq_prog, round(rbm_amplitude), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, x_neg_phase_shift, "X_NEG")
        # add_square_pulse(self.seq_prog, round(rbm_amplitude), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, y_pos_phase_shift, "Y_PLUS")
        # add_square_pulse(self.seq_prog, round(rbm_amplitude), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, y_neg_phase_shift, "Y_NEG")

        # PHASE UPDATES ONLY
        self.seq_prog.add_nco_instruction(
            x_pos_phase_shift,
            "phase",
            comment="Phase update to set pulse axis",
            label="X_PLUS",
        )
        self.set_phase(x_pos_phase_shift)
        self.seq_prog.initialize_register(
            register_index=self.noise_zero_value_register_index,
            value=self.get_phase(q1asm_units=True),
            comment="zero value is x_pos",
            label="X_PLUS",
        )
        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=self.get_phase(q1asm_units=True),
            comment="current value is x_pos",
            label="X_PLUS",
        )

        self.seq_prog.add_nco_instruction(
            y_pos_phase_shift,
            "phase",
            comment="Phase update to set pulse axis",
            label="Y_PLUS",
        )
        self.set_phase(y_pos_phase_shift)
        self.seq_prog.initialize_register(
            register_index=self.noise_zero_value_register_index,
            value=self.get_phase(q1asm_units=True),
            comment="zero value is y_pos",
            label="Y_PLUS",
        )
        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=self.get_phase(q1asm_units=True),
            comment="current value is y_pos",
            label="Y_PLUS",
        )

        self.seq_prog.add_nco_instruction(
            x_neg_phase_shift,
            "phase",
            comment="Phase update to set pulse axis",
            label="X_NEG",
        )
        self.set_phase(x_neg_phase_shift)
        self.seq_prog.initialize_register(
            register_index=self.noise_zero_value_register_index,
            value=self.get_phase(q1asm_units=True),
            comment="zero value is x_neg",
            label="X_NEG",
        )
        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=self.get_phase(q1asm_units=True),
            comment="current value is x_neg",
            label="X_NEG",
        )

        self.seq_prog.add_nco_instruction(
            y_neg_phase_shift,
            "phase",
            comment="Phase update to set pulse axis",
            label="Y_NEG",
        )
        self.set_phase(y_neg_phase_shift)
        self.seq_prog.initialize_register(
            register_index=self.noise_zero_value_register_index,
            value=self.get_phase(q1asm_units=True),
            comment="zero value is y_neg",
            label="Y_NEG",
        )
        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=self.get_phase(q1asm_units=True),
            comment="current value is y_neg",
            label="Y_NEG",
        )

        # Jump from pulse to UP
        self.seq_prog.add_jump(jump_to="UP", label="X_PLUS")
        self.seq_prog.add_jump(jump_to="UP", label="X_NEG")
        self.seq_prog.add_jump(jump_to="UP", label="Y_PLUS")
        self.seq_prog.add_jump(jump_to="UP", label="Y_NEG")

        # RUN CURRENT GATE:
        ######################################################

        # PULSE1
        self.seq_prog.add_label("PULSE1")
        self.seq_prog.initialize_register(
            register_index=self.rbm_pulse_tracker,
            value="@PULSE2",
            comment="next pulse ---> PULSE2",
            label="PULSE1",
        )
        add_pulse_jmps(self.seq_prog, self.rbm_gate_pulse_1, [1, 2, 3, 4], "PULSE1")
        self.seq_prog.add_jump(
            jump_to="PULSE2", label="PULSE1"
        )  # No Pulse case - just jump to next pulse

        # PULSE2
        self.seq_prog.add_label("PULSE2")
        self.seq_prog.initialize_register(
            register_index=self.rbm_pulse_tracker,
            value="@PULSE3",
            comment="next pulse ---> PULSE3",
            label="PULSE2",
        )
        add_pulse_jmps(self.seq_prog, self.rbm_gate_pulse_2, [1, 2, 3, 4], "PULSE2")
        self.seq_prog.add_jump(
            jump_to="PULSE3", label="PULSE2"
        )  # No Pulse case - just jump to next pulse

        # PULSE3
        self.seq_prog.add_label("PULSE3")
        self.seq_prog.initialize_register(
            register_index=self.rbm_pulse_tracker,
            value="@PULSE4",
            comment="next pulse ---> PULSE4",
            label="PULSE3",
        )
        add_pulse_jmps(self.seq_prog, self.rbm_gate_pulse_3, [1, 2, 3, 4], "PULSE3")
        self.seq_prog.add_jump(
            jump_to="PULSE4", label="PULSE3"
        )  # No Pulse case - just jump to next pulse

        # PULSE4
        self.seq_prog.add_label("PULSE4")
        self.seq_prog.initialize_register(
            register_index=self.rbm_pulse_tracker,
            value="@NEXT",
            comment=" ---> NEXT",
            label="PULSE4",
        )
        add_pulse_jmps(self.seq_prog, self.rbm_gate_pulse_4, [1, 2, 3, 4], "PULSE4")
        self.seq_prog.add_jump(
            jump_to="NEXT", label="PULSE4"
        )  # No Pulse case - just jump to next pulse

        # NEXT
        self.seq_prog.add_label("NEXT")
        # This adds a delay between gates if you want to check the output on an oscilloscope. You can remove this for faster gate sequences.
        # self.seq_prog.add_wait(duration=30000, label="NEXT")
        # self.seq_prog.add_wait(duration=30000, label="NEXT")
        # self.seq_prog.add_wait(duration=30000, label="NEXT")

        self.seq_prog.add_loop(
            "xorshift",
            self.rbm_loop_register_index,
            "Loop for number of gates",
            "NEXT",
            True,
        )
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jlt",
                        f"R{self.rbm_recovery_gate_marker_register_index}, 1, @TRIG_THREE",
                        "Recovery gate has already been played. Move to POST.",
                    ),
                ]
            ),
            label="NEXT",
        )
        self.seq_prog.add_jump(jump_to="recovery", label="NEXT")

        # RECOVERY:
        ######################################################
        self.seq_prog.add_label("recovery")

        generate_random_sequence(seed=seed, sequence_length=num_gates - 1)

        sequence_of_gates = oitg_rbm_estimation(
            seed=seed,
            number_of_gates=num_gates,
            desired_net_clifford=desired_net_clifford,
        )
        recovery_gate = sequence_of_gates[-1]
        mapped_recovery_gate = dense_to_sparse(recovery_gate)

        logger.debug(f"Recovery gate: {recovery_gate}")
        logger.debug(f"Recovery gate mapped to LUT: {mapped_recovery_gate}")
        self.seq_prog.initialize_register(
            register_index=self.rbm_current_gate_index_register_index,
            value=mapped_recovery_gate,
            comment="recovery gate",
            label="recovery",
        )
        self.seq_prog.initialize_register(
            register_index=self.rbm_loop_register_index,
            value=1,
            comment="Reset loop to 1 so that it doesn't fail when we try to use it to play the recovery gate",
            label="recovery",
        )
        self.seq_prog.initialize_register(
            register_index=self.rbm_recovery_gate_marker_register_index,
            value=0,
            comment="recovery gate played marker --> PLAYED",
            label="recovery",
        )
        self.seq_prog.add_jump(jump_to="shift", label="recovery")

    def amplitude_noise_tone(
        self,
        label: str = "DEFAULT",
        noise_amplitude=0.1,
        characteristic_nosie_frequency=None,
    ):
        """By using the XORSHIFT RNG this attempts to add amplitude noise to a signal by updating the amplitude on some characteristic timescale.

        The idea is this gives a controllable phase noise spectra, where the amplitude of the RNG determines the noise power.

        XORSHIFT leaves a value 0 < x < 2**32 in a register. This needs to be mapped onto a amplitude. This amplitude will be defined over -A < a < A, where A can be adjusted.

        noise_amplitude - the amplitude of random phase oscillations (e.g. noise_amplitude * 2PI)
        characteristic_noise_frequency - rate of random phase updates"""

        if label == "DEFAULT":
            label = self.current_label
        if label not in self.label_tracker:
            self.label_tracker.append(label)

        self.seq_prog.add_awg_instruction(
            values=(self.pulse_amplitude, self.pulse_amplitude),
            instruction_type="offset",
            label=label,
        )
        self.seq_prog.add_update_parameters(label=label)

        # Turn characteristic noise frequency to a delay.
        if characteristic_nosie_frequency > 6e6:
            characteristic_delay = 0
        else:
            # Set delay to 1/f minus the RNG time
            characteristic_delay = int(
                (1 / (characteristic_nosie_frequency) - 180e-9) * 1e9
            )

        # This signal will run indefinitely. So jump to a loop to run RNG, map to phase, update phase and loop.
        seed = 0

        # Initial seed value to the program this gets stored in the output register of the xorshift algorithm.
        self.seq_prog.initialize_register(
            register_index=self.noise_initial_seed_register_index,
            value=seed,
            comment="initial seed value",
            label=label,
        )

        # Initialise noise amplitude. This converts the input to the range 0 < x < 1e9.
        noise_amplitude = int(noise_amplitude * 32766)
        self.seq_prog.initialize_register(
            register_index=self.noise_amplitude_register_index,
            value=noise_amplitude,
            comment="noise amplitude",
            label=label,
        )

        self.seq_prog.copy_register(
            register_index_paste=self.noise_xorshift_output_register_index,
            register_index_copy=self.noise_initial_seed_register_index,
            comment="copy noise rng seed",
            label=label,
        )

        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=self.pulse_amplitude,
            comment="initial noise value",
            label=label,
        )

        self.seq_prog.initialize_register(
            register_index=self.noise_zero_value_register_index,
            value=self.pulse_amplitude,
            comment="zero noise value",
            label=label,
        )

        self.seq_prog.add_jump("NOISE", label)

        self.seq_prog.add_label("NOISE")

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "set_awg_offs",
                        f"R{self.noise_value_register_index}",
                        "Sets amplitude to random about its current",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_update_parameters(label="NOISE")

        if characteristic_delay > 0:
            self.seq_prog.add_wait(duration=characteristic_delay, label="NOISE")

        self.seq_prog.add_xorshift_rng_subroutine(
            output_register_index=self.noise_xorshift_output_register_index,
            working_register_index=self.noise_xorshift_working_register_index,
            label="NOISE",
        )

        self.seq_prog.copy_register(
            register_index_paste=self.noise_value_register_index,
            register_index_copy=self.noise_xorshift_output_register_index,
            comment="noise amplitude",
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "mulu32h",
                        f"R{self.noise_value_register_index}, R{self.noise_amplitude_register_index}, R{self.noise_xorshift_working_register_index}",
                        "Convert RNG to phase noise amplitude.",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "sub",
                        f"R{self.noise_xorshift_working_register_index}, R{self.noise_amplitude_register_index}, R{self.noise_value_register_index}",
                        "Map mapped RNG to -A < x < A",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "add",
                        f"R{self.noise_value_register_index}, R{self.noise_zero_value_register_index}, R{self.noise_value_register_index}",
                        "Shift by zero value",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_jump("NOISE", label="NOISE")

    def amplitude_noise_pulses(
        self,
        num_pulses: int,
        noise_amplitude=0.1,
        characteristic_nosie_frequency=1e6,
        label: str = "DEFAULT",
        stay_high: bool = False,
        phase: int = 0,
    ):
        """Sets up a loop to perform MW pulses while jumping into a amplitude noise loop during each pulse"""

        if label == "DEFAULT":
            label = self.current_label

        self.seq_prog.add_label("UP")
        self.seq_prog.add_label("NOISE")
        self.seq_prog.add_label("DOWN")

        # To get the noise at a characteristic frequency we need to know the execution time of each loop. This takes 180ns between set_awg_offs in the noise loop.

        # Turn characteristic noise frequency to a delay.
        if characteristic_nosie_frequency > 6e6:
            characteristic_delay = 0
        else:
            # Set delay to 1/f minus the RNG time
            characteristic_delay = int(
                (1 / (characteristic_nosie_frequency) - 180e-9) * 1e9
            )

        loop_time_ns = int((1 / characteristic_nosie_frequency) * 1e9)
        num_noise_loops = int(self.pulse_duration / loop_time_ns)

        # Initialise number of pulses
        self.seq_prog.initialize_register(
            self.pulse_loop_register_index,
            num_pulses,
            "Pulses Loop Counter",
            label,
            True,
        )

        # Initial seed value to the program this gets stored in the output register of the xorshift algorithm.
        self.seq_prog.initialize_register(
            register_index=self.noise_initial_seed_register_index,
            value=0,
            comment="initial seed value",
            label=label,
        )

        # Initialise noise amplitude. This converts the input to the range 0 < x < 1e9.
        noise_amplitude = int(noise_amplitude * 32766)
        self.seq_prog.initialize_register(
            register_index=self.noise_amplitude_register_index,
            value=noise_amplitude,
            comment="noise amplitude",
            label=label,
        )

        self.seq_prog.copy_register(
            register_index_paste=self.noise_xorshift_output_register_index,
            register_index_copy=self.noise_initial_seed_register_index,
            comment="copy noise rng seed",
            label=label,
        )

        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=self.pulse_amplitude,
            comment="initial noise value",
            label=label,
        )

        self.seq_prog.initialize_register(
            register_index=self.noise_zero_value_register_index,
            value=self.pulse_amplitude,
            comment="zero noise value",
            label=label,
        )

        self.seq_prog.initialize_register(
            register_index=self.noise_time_register_index,
            value=num_noise_loops,
            comment="Number of Noise Loops",
            label=label,
        )

        self.seq_prog.copy_register(
            register_index_paste=self.wait_loop_register_index,
            register_index_copy=self.noise_time_register_index,
            comment="copy noise loops",
            label="UP",
        )

        self.set_phase(phase)
        self.seq_prog.add_nco_instruction(
            phase, "phase", comment="Phase update to set pulse axis", label="UP"
        )

        if stay_high:
            self.seq_prog.add_awg_instruction(
                values=(self.pulse_amplitude, self.pulse_amplitude),
                instruction_type="offset",
                label="UP",
            )
            self.seq_prog.add_update_parameters(
                duration=4, comment="Update Amplitude", label="UP"
            )
            self.seq_prog.add_awg_instruction(
                values=(self.pulse_amplitude, self.pulse_amplitude),
                instruction_type="offset",
                label="DOWN",
            )
            self.seq_prog.add_update_parameters(
                duration=self.pulse_separation,
                comment="Hold for pulse separation",
                label="DOWN",
            )

        else:
            add_ramping(
                self.seq_prog,
                final_amp=self.pulse_amplitude,
                ramping_duration=self.ramping_time,
                ramp_up=True,
                ramping_function=self.ramping_function,
                label="UP",
            )
            # self.seq_prog.add_awg_instruction(values=(self.pulse_amplitude, self.pulse_amplitude), instruction_type="offset", label="UP")

            add_ramping(
                self.seq_prog,
                final_amp=self.pulse_amplitude,
                ramping_duration=self.ramping_time,
                ramp_up=False,
                ramping_function=self.ramping_function,
                label="DOWN",
            )
            self.seq_prog.add_awg_instruction(
                values=(0, 0), instruction_type="offset", label="DOWN"
            )
            self.seq_prog.add_update_parameters(
                duration=self.pulse_separation,
                comment="Hold for pulse separation",
                label="DOWN",
            )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jlt",
                        f"R{self.wait_loop_register_index}, {1}, @DOWN",
                        "Check Loop",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "sub",
                        f"R{self.wait_loop_register_index}, 1, R{self.wait_loop_register_index}",
                        "Decrement loop register",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "set_awg_offs",
                        f"R{self.noise_value_register_index}, R{self.noise_value_register_index}",
                        "Sets phase to random phase",
                    ),
                ]
            ),
            label="NOISE",
        )

        if characteristic_delay > 0:
            self.seq_prog.add_wait(duration=characteristic_delay, label="NOISE")

        self.seq_prog.add_xorshift_rng_subroutine(
            output_register_index=self.noise_xorshift_output_register_index,
            working_register_index=self.noise_xorshift_working_register_index,
            label="NOISE",
        )

        self.seq_prog.copy_register(
            register_index_paste=self.noise_value_register_index,
            register_index_copy=self.noise_xorshift_output_register_index,
            comment="noise amplitude",
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "muluh32",
                        f"R{self.noise_value_register_index}, R{self.noise_amplitude_register_index}, R{self.noise_xorshift_working_register_index}",
                        "Convert RNG to phase noise amplitude.",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "sub",
                        f"R{self.noise_xorshift_working_register_index}, R{self.noise_amplitude_register_index}, R{self.noise_value_register_index}",
                        "Map mapped RNG to -A < x < A",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "add",
                        f"R{self.noise_value_register_index}, R{self.noise_zero_value_register_index}, R{self.noise_value_register_index}",
                        "Shift by zero value",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_jump("NOISE", label="NOISE")
        self.seq_prog.add_jump("UP", label)
        self.seq_prog.add_jump("NOISE", "UP")
        self.seq_prog.add_loop(
            "UP", self.pulse_loop_register_index, "Loop Pulses", label="DOWN"
        )
        self.seq_prog.add_jump("STOP", "DOWN")

    def amplitude_noise_rbm(
        self,
        num_gates: int,
        desired_net_clifford=None,
        seed=int(1e9),
        label: str = "DEFAULT",
        noise_amplitude=0.1,
        characteristic_nosie_frequency=1e6,
        stay_high: bool = False,
    ):
        """This runs the same structure as the rbm code above but introduces amplitude noise into each of the pulses."""

        if label == "DEFAULT":
            label = self.current_label
        if label not in self.label_tracker:
            self.label_tracker.append(label)

        ######################################################
        # Setup the sequence program.
        logger.debug("Setting up Clifford RBM...")
        logger.debug(f"Number of shots: {self.num_shots}")
        logger.debug(f"Number of gates: {num_gates}")
        logger.debug(f"Pulse duration (ns): {self.pulse_duration}")
        logger.debug(f"Inter pulse duration (ns): {self.pulse_separation}")
        logger.debug(f"Amplitude: {self.pulse_amplitude}")
        logger.debug(f"Ramping time (ns): {self.ramping_time}")

        rbm_seed = int(seed)

        # Initial seed value to the program this gets stored in the output register of the xorshift algorithm.
        self.seq_prog.initialize_register(
            register_index=self.rbm_initial_seed_register_index,
            value=rbm_seed,
            comment="initial seed value",
            label="INIT",
        )

        ######################################################
        # SETUP CLIFFORD LUT
        set_clifford_rbm_LUT(
            self.seq_prog,
            label="gateLUT",
            register=self.rbm_current_gate_index_register_index,
        )

        # MAIN SECTION:
        ######################################################
        self.seq_prog.initialize_register(
            register_index=self.rbm_loop_register_index,
            value=num_gates - 1,
            comment="gate iterations counter",
            label="MAIN",
        )
        self.seq_prog.initialize_register(
            register_index=self.rbm_recovery_gate_marker_register_index,
            value=1,
            comment="recovery gate played marker",
            label="MAIN",
        )
        self.seq_prog.initialize_register(
            register_index=self.rbm_xorshift_output_register_index,
            value=f"R{self.rbm_initial_seed_register_index}",
            comment="move initial seed into current working register",
            label="MAIN",
        )
        self.seq_prog.reset_phase("MAIN")

        # XORSHIFT SECTION:
        ######################################################
        # This is the pseudorandom sequence generation section.
        self.seq_prog.add_label("xorshift")

        # This applied the algorithm to the given seed. It used the working register to store intermediate values and the output register to store the result which is then used to determine the next gate.
        self.seq_prog.add_xorshift_rng_subroutine(
            output_register_index=self.rbm_xorshift_output_register_index,
            working_register_index=self.rbm_xorshift_working_register_index,
            label="xorshift",
        )

        # This takes the result of the random number generation, maps it to a register
        self.seq_prog.remap_xorshift_rng_result_and_goto_shift(
            seed_register_index=self.rbm_xorshift_output_register_index,
            output_register_index=self.rbm_current_gate_index_register_index,
            working_register_index=self.rbm_xorshift_working_register_index,
            map_onto="24",  # We have 24 gates in the single qubit Clifford group so we map the output of the RNG onto 24 values which correspond to those gates in the LUT.
            shift_label="shift",
            label="xorshift",
        )

        ########################################################################################
        # SHIFT for LUT INDEXING
        self.seq_prog.add_label("shift")
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "asl",
                        f"R{self.rbm_current_gate_index_register_index}, 1, R{self.rbm_current_gate_index_register_index}",
                        "Multiply gate index register by 2 to get correct index for LUT as each gate takes up 2 registers in the LUT",
                    ),
                ]
            ),
            label="shift",
        )
        self.seq_prog.add_nop(label="shift")
        self.seq_prog.initialize_register(
            register_index=self.rbm_LUT_address_register_index,
            value="@gateLUT",
            comment="Base address of gate LUT",
            label="shift",
        )
        self.seq_prog.add_nop(label="shift")
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "add",
                        f"R{self.rbm_current_gate_index_register_index}, R{self.rbm_LUT_address_register_index}, R{self.rbm_LUT_jump_address_register_index}",
                        "Offset by the start of the gate LUT to get the correct register index for the current gate",
                    ),
                ]
            ),
            label="shift",
        )
        self.seq_prog.add_nop(label="shift")
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jmp",
                        f"R{self.rbm_LUT_jump_address_register_index}",
                        "Jump to the register that contains the current gate's pulse sequence in the LUT",
                    ),
                ]
            ),
            label="shift",
        )

        ########################################################################################
        # EXTRACT PI/2 PULSES
        self.seq_prog.add_label("extract")
        self.seq_prog.add_unpack_bytes_subroutine(
            src_register_index=self.rbm_current_gate_index_register_index,
            dest_register_indices=[
                self.rbm_gate_pulse_1,
                self.rbm_gate_pulse_2,
                self.rbm_gate_pulse_3,
                self.rbm_gate_pulse_4,
            ],  # Stores the Pi/2 pulse sequence that makes up the current gate.
            label="extract",
            indentation=True,
        )
        self.seq_prog.add_jump(jump_to="PULSE1", label="extract")

        # NOISY PULSE
        ######################################################
        self.seq_prog.add_label("UP")
        self.seq_prog.add_label("NOISE")
        self.seq_prog.add_label("DOWN")

        # To get the noise at a characteristic frequency we need to know the execution time of each loop. This takes 180ns between set_ph in the noise loop.
        # Some of the initialising will need to be done in label and some will need to be done in each pulse section (i.e noise loop length)

        # Turn characteristic noise frequency to a delay.
        if characteristic_nosie_frequency > 6e6:
            characteristic_delay = 0
        else:
            # Set delay to 1/f minus the RNG time
            characteristic_delay = int(
                (1 / (characteristic_nosie_frequency) - 180e-9) * 1e9
            )

        loop_time_ns = int((1 / characteristic_nosie_frequency) * 1e9)
        num_noise_loops = int(self.pulse_duration / loop_time_ns)

        # Initial seed value to the program this gets stored in the output register of the xorshift algorithm.
        self.seq_prog.initialize_register(
            register_index=self.noise_initial_seed_register_index,
            value=0,
            comment="initial seed value",
            label=label,
        )

        # Initialise noise amplitude. This converts the input to the range 0 < x < 1e9.
        noise_amplitude = int(noise_amplitude * 32766)
        self.seq_prog.initialize_register(
            register_index=self.noise_amplitude_register_index,
            value=noise_amplitude,
            comment="noise amplitude",
            label=label,
        )

        self.seq_prog.copy_register(
            register_index_paste=self.noise_xorshift_output_register_index,
            register_index_copy=self.noise_initial_seed_register_index,
            comment="copy noise rng seed",
            label=label,
        )

        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=0,
            comment="initial noise value",
            label=label,
        )

        self.seq_prog.initialize_register(
            register_index=self.noise_time_register_index,
            value=num_noise_loops,
            comment="Number of Noise Loops",
            label=label,
        )

        self.seq_prog.copy_register(
            register_index_paste=self.wait_loop_register_index,
            register_index_copy=self.noise_time_register_index,
            comment="copy noise loops",
            label="UP",
        )

        if stay_high:
            self.seq_prog.add_awg_instruction(
                values=(self.pulse_amplitude, self.pulse_amplitude),
                instruction_type="offset",
                label="UP",
            )
            self.seq_prog.add_update_parameters(
                duration=4, comment="Update Amplitude", label="UP"
            )
            self.seq_prog.add_awg_instruction(
                values=(self.pulse_amplitude, self.pulse_amplitude),
                instruction_type="offset",
                label="DOWN",
            )
            self.seq_prog.add_update_parameters(
                duration=self.pulse_separation,
                comment="Hold for pulse separation",
                label="DOWN",
            )

        else:
            add_ramping(
                self.seq_prog,
                final_amp=self.pulse_amplitude,
                ramping_duration=self.ramping_time,
                ramp_up=True,
                ramping_function=self.ramping_function,
                label="UP",
            )
            # self.seq_prog.add_awg_instruction(values=(self.pulse_amplitude, self.pulse_amplitude), instruction_type="offset", label="UP")

            add_ramping(
                self.seq_prog,
                final_amp=self.pulse_amplitude,
                ramping_duration=self.ramping_time,
                ramp_up=False,
                ramping_function=self.ramping_function,
                label="DOWN",
            )
            self.seq_prog.add_awg_instruction(
                values=(0, 0), instruction_type="offset", label="DOWN"
            )
            self.seq_prog.add_update_parameters(
                duration=self.pulse_separation,
                comment="Hold for pulse separation",
                label="DOWN",
            )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jlt",
                        f"R{self.wait_loop_register_index}, {1}, @DOWN",
                        "Check Loop",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "sub",
                        f"R{self.wait_loop_register_index}, 1, R{self.wait_loop_register_index}",
                        "Decrement loop register",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "set_awg_offs",
                        f"R{self.noise_value_register_index}, R{self.noise_value_register_index}",
                        "Sets amplitude to random amplitude",
                    ),
                ]
            ),
            label="NOISE",
        )

        if characteristic_delay > 0:
            self.seq_prog.add_wait(duration=characteristic_delay, label="NOISE")

        self.seq_prog.add_xorshift_rng_subroutine(
            output_register_index=self.noise_xorshift_output_register_index,
            working_register_index=self.noise_xorshift_working_register_index,
            label="NOISE",
        )

        self.seq_prog.copy_register(
            register_index_paste=self.noise_value_register_index,
            register_index_copy=self.noise_xorshift_output_register_index,
            comment="noise amplitude",
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "muluh32",
                        f"R{self.noise_value_register_index} , R{self.noise_amplitude_register_index}, R{self.noise_xorshift_working_register_index}",
                        "Convert RNG to phase noise amplitude.",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "sub",
                        f"R{self.noise_xorshift_working_register_index}, R{self.noise_amplitude_register_index}, R{self.noise_value_register_index}",
                        "Map mapped RNG to -A < x < A",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "add",
                        f"R{self.noise_value_register_index}, R{self.noise_zero_value_register_index}, R{self.noise_value_register_index}",
                        "Shift by zero value",
                    ),
                ]
            ),
            label="NOISE",
        )

        self.seq_prog.add_jump("NOISE", label="NOISE")
        self.seq_prog.add_jump("NOISE", "UP")
        self.seq_prog.add_jump(f"R{self.rbm_pulse_tracker}", "DOWN")

        # Now all has been added to main jump from MAIN to XORSHIFT to begin RBM
        self.seq_prog.add_jump("xorshift", "MAIN")

        # PI/2 PULSES SECTION:
        ######################################################
        x_pos_phase_shift = 0
        y_pos_phase_shift = 90
        x_neg_phase_shift = 180
        y_neg_phase_shift = 270

        self.seq_prog.add_label("X_PLUS")
        self.seq_prog.add_label("Y_PLUS")
        self.seq_prog.add_label("X_NEG")
        self.seq_prog.add_label("Y_NEG")

        # USED FOR DIAGNOSTICS
        # add_square_pulse(self.seq_prog, round(rbm_amplitude/4), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, x_pos_phase_shift, "X_PLUS")
        # add_square_pulse(self.seq_prog, round(3*rbm_amplitude/4), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, x_neg_phase_shift, "X_NEG")
        # add_square_pulse(self.seq_prog, round(rbm_amplitude/2), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, y_pos_phase_shift, "Y_PLUS")
        # add_square_pulse(self.seq_prog, round(rbm_amplitude), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, y_neg_phase_shift, "Y_NEG")

        # NORMAL SQUARE PULSE
        # add_square_pulse(self.seq_prog, round(rbm_amplitude), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, x_pos_phase_shift, "X_PLUS")
        # add_square_pulse(self.seq_prog, round(rbm_amplitude), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, x_neg_phase_shift, "X_NEG")
        # add_square_pulse(self.seq_prog, round(rbm_amplitude), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, y_pos_phase_shift, "Y_PLUS")
        # add_square_pulse(self.seq_prog, round(rbm_amplitude), rbm_pulse_duration, rbm_pulse_separation, rbm_ramping_time, rbm_ramping_function, y_neg_phase_shift, "Y_NEG")

        # PHASE UPDATES ONLY
        self.seq_prog.add_nco_instruction(
            x_pos_phase_shift,
            "phase",
            comment="Phase update to set pulse axis",
            label="X_PLUS",
        )
        self.set_phase(x_pos_phase_shift)
        self.seq_prog.initialize_register(
            register_index=self.noise_zero_value_register_index,
            value=self.pulse_amplitude,
            comment="zero value is pulse amplitude",
            label="X_PLUS",
        )
        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=self.pulse_amplitude,
            comment="current value is pulse amplitude",
            label="X_PLUS",
        )

        self.seq_prog.add_nco_instruction(
            y_pos_phase_shift,
            "phase",
            comment="Phase update to set pulse axis",
            label="Y_PLUS",
        )
        self.set_phase(y_pos_phase_shift)
        self.seq_prog.initialize_register(
            register_index=self.noise_zero_value_register_index,
            value=self.pulse_amplitude,
            comment="zero value is pulse amplitude",
            label="Y_PLUS",
        )
        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=self.pulse_amplitude,
            comment="current value is pulse amplitude",
            label="Y_PLUS",
        )

        self.seq_prog.add_nco_instruction(
            x_neg_phase_shift,
            "phase",
            comment="Phase update to set pulse axis",
            label="X_NEG",
        )
        self.set_phase(x_neg_phase_shift)
        self.seq_prog.initialize_register(
            register_index=self.noise_zero_value_register_index,
            value=self.pulse_amplitude,
            comment="zero value is pulse amplitude",
            label="X_NEG",
        )
        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=self.pulse_amplitude,
            comment="current value is pulse amplitude",
            label="X_NEG",
        )

        self.seq_prog.add_nco_instruction(
            y_neg_phase_shift,
            "phase",
            comment="Phase update to set pulse axis",
            label="Y_NEG",
        )
        self.set_phase(y_neg_phase_shift)
        self.seq_prog.initialize_register(
            register_index=self.noise_zero_value_register_index,
            value=self.pulse_amplitude,
            comment="zero value is pulse amplitude",
            label="Y_NEG",
        )
        self.seq_prog.initialize_register(
            register_index=self.noise_value_register_index,
            value=self.pulse_amplitude,
            comment="current value is pulse amplitude",
            label="Y_NEG",
        )

        # Jump from pulse to UP
        self.seq_prog.add_jump(jump_to="UP", label="X_PLUS")
        self.seq_prog.add_jump(jump_to="UP", label="X_NEG")
        self.seq_prog.add_jump(jump_to="UP", label="Y_PLUS")
        self.seq_prog.add_jump(jump_to="UP", label="Y_NEG")

        # RUN CURRENT GATE:
        ######################################################

        # PULSE1
        self.seq_prog.add_label("PULSE1")
        self.seq_prog.initialize_register(
            register_index=self.rbm_pulse_tracker,
            value="@PULSE2",
            comment="next pulse ---> PULSE2",
            label="PULSE1",
        )
        add_pulse_jmps(self.seq_prog, self.rbm_gate_pulse_1, [1, 2, 3, 4], "PULSE1")
        self.seq_prog.add_jump(
            jump_to="PULSE2", label="PULSE1"
        )  # No Pulse case - just jump to next pulse

        # PULSE2
        self.seq_prog.add_label("PULSE2")
        self.seq_prog.initialize_register(
            register_index=self.rbm_pulse_tracker,
            value="@PULSE3",
            comment="next pulse ---> PULSE3",
            label="PULSE2",
        )
        add_pulse_jmps(self.seq_prog, self.rbm_gate_pulse_2, [1, 2, 3, 4], "PULSE2")
        self.seq_prog.add_jump(
            jump_to="PULSE3", label="PULSE2"
        )  # No Pulse case - just jump to next pulse

        # PULSE3
        self.seq_prog.add_label("PULSE3")
        self.seq_prog.initialize_register(
            register_index=self.rbm_pulse_tracker,
            value="@PULSE4",
            comment="next pulse ---> PULSE4",
            label="PULSE3",
        )
        add_pulse_jmps(self.seq_prog, self.rbm_gate_pulse_3, [1, 2, 3, 4], "PULSE3")
        self.seq_prog.add_jump(
            jump_to="PULSE4", label="PULSE3"
        )  # No Pulse case - just jump to next pulse

        # PULSE4
        self.seq_prog.add_label("PULSE4")
        self.seq_prog.initialize_register(
            register_index=self.rbm_pulse_tracker,
            value="@NEXT",
            comment=" ---> NEXT",
            label="PULSE4",
        )
        add_pulse_jmps(self.seq_prog, self.rbm_gate_pulse_4, [1, 2, 3, 4], "PULSE4")
        self.seq_prog.add_jump(
            jump_to="NEXT", label="PULSE4"
        )  # No Pulse case - just jump to next pulse

        # NEXT
        self.seq_prog.add_label("NEXT")
        # This adds a delay between gates if you want to check the output on an oscilloscope. You can remove this for faster gate sequences.
        # self.seq_prog.add_wait(duration=30000, label="NEXT")
        # self.seq_prog.add_wait(duration=30000, label="NEXT")
        # self.seq_prog.add_wait(duration=30000, label="NEXT")

        self.seq_prog.add_loop(
            "xorshift",
            self.rbm_loop_register_index,
            "Loop for number of gates",
            "NEXT",
            True,
        )
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jlt",
                        f"R{self.rbm_recovery_gate_marker_register_index}, 1, @TRIG_THREE",
                        "Recovery gate has already been played. Move to POST.",
                    ),
                ]
            ),
            label="NEXT",
        )
        self.seq_prog.add_jump(jump_to="recovery", label="NEXT")

        # RECOVERY:
        ######################################################
        self.seq_prog.add_label("recovery")

        generate_random_sequence(seed=seed, sequence_length=num_gates - 1)

        sequence_of_gates = oitg_rbm_estimation(
            seed=seed,
            number_of_gates=num_gates,
            desired_net_clifford=desired_net_clifford,
        )
        recovery_gate = sequence_of_gates[-1]
        mapped_recovery_gate = dense_to_sparse(recovery_gate)

        logger.debug(f"Recovery gate: {recovery_gate}")
        logger.debug(f"Recovery gate mapped to LUT: {mapped_recovery_gate}")
        self.seq_prog.initialize_register(
            register_index=self.rbm_current_gate_index_register_index,
            value=mapped_recovery_gate,
            comment="recovery gate",
            label="recovery",
        )
        self.seq_prog.initialize_register(
            register_index=self.rbm_loop_register_index,
            value=1,
            comment="Reset loop to 1 so that it doesn't fail when we try to use it to play the recovery gate",
            label="recovery",
        )
        self.seq_prog.initialize_register(
            register_index=self.rbm_recovery_gate_marker_register_index,
            value=0,
            comment="recovery gate played marker --> PLAYED",
            label="recovery",
        )
        self.seq_prog.add_jump(jump_to="shift", label="recovery")

    def walsh_1_pulses(self, num_pi_2: int, label: str = "DEFAULT"):
        """The walsh 1 sequence can be used to cancel DC offsets in a pulse sequence. It is comprised of a amplitude sign flip half way through the sequence.

        Here this does N/2 PI/2 gates along X followed by N/2 -PI/2 gates along X to implement an identity.
        """

        if num_pi_2 % 4 != 0:
            logger.warning(
                f"Invalid number of pulses for amplitude calibration: {num_pi_2}"
            )
            return

        num_pulses_list = [int(num_pi_2 / 2), int(num_pi_2 / 2)]
        amplitudes = [self.pulse_amplitude, self.pulse_amplitude]
        phases = [0, 180]
        self.multiple_mw_pulses(
            num_pulses_list, amplitudes=amplitudes, phases=phases, label=label
        )

    def walsh_n_pulses(self, num_pi_2: int, walsh_order: int, label: str = "DEFAULT"):
        """An extension to walsh 1 where you can implement a walsh n structure in a sequence of PI/2 pulses.

        The walsh functions are piecewise and take values +-1 - this corresponds to +- phase/amplitude.

        Walsh 0 - No Cancel
        Walsh 1 - Cancels DC
        Walsh 3 - Cancels DC + Linear
        Walsh 7 - Cancels DC + Linear + Quadratic
        Walsh 15 - Cancels DC + Linear + Quadratic + Cubic

        """

        walsh0 = [1]
        walsh1 = [1, -1]
        walsh3 = [1, -1, -1, 1]
        walsh7 = [1, -1, -1, 1, -1, 1, 1, -1]
        walsh15 = [1, -1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1, -1, -1, 1]
        walsh = [walsh0, walsh1, walsh3, walsh7, walsh15]
        current_walsh = walsh[int(np.emath.logn(2, walsh_order + 1))]

        num_sections = walsh_order + 1

        if num_pi_2 % num_sections != 0:
            logger.warning(
                f"Invalid number of pulses for amplitude calibration: {num_pi_2}"
            )
            return

        if walsh_order not in [0, 1, 3, 7, 15]:
            logger.warning("Invalid walsh order. Needs to be in: 0, 1, 3, 7, 15")
            return

        num_pulses_list = [int(num_pi_2 / num_sections) for i in range(num_sections)]
        amplitudes = [self.pulse_amplitude for i in range(num_sections)]
        phases = [0 if x == 1 else 180 for x in current_walsh]

        self.multiple_mw_pulses(num_pulses_list, amplitudes, phases)

    def duty_cycle(self, label: str = "DEFAULT"):
        """Sets up sequence code for sequencer to become a duty cycle sequencer. This is a sequencer which is triggered by other sequencers by changing the value of a register using the LINQ protocol.
        The register used for this LINQ trigger is defined as a class parameter."""

        if label == "DEFAULT":
            label = self.current_label

        ######################################################
        # Setup ON Section

        self.seq_prog.add_label("ON")
        self.seq_prog.set_marker(
            marker_value=0, label="ON", comment="Marker Low for Duty"
        )
        self.seq_prog.add_awg_instruction(
            values=(self.pulse_amplitude, self.pulse_amplitude),
            instruction_type="offset",
            label="ON",
        )
        self.seq_prog.add_update_parameters(label="ON")

        # This suspends RT underflow
        self.seq_prog.add_wait(duration=0, label="ON")
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "fb_pop_data",
                        f"{self.LINQ_id}, R{self.LINQ_register}",
                        "Pop Data from LINQ Queue",
                    ),
                ]
            ),
            label="ON",
        )
        self.seq_prog.add_wait(duration=100, label="ON")

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jlt",
                        f"R{self.LINQ_register}, 1, @OFF",
                        "Jump to Off if register is 0",
                    ),
                ]
            ),
            label="ON",
        )
        self.seq_prog.add_jump("ON", "ON")

        ######################################################
        # Setup OFF Setion
        self.seq_prog.add_label("OFF")
        self.seq_prog.set_marker(
            marker_value=0, label="OFF", comment="Marker Low for Duty"
        )
        self.seq_prog.add_awg_instruction(
            values=(0, 0), instruction_type="offset", label="OFF"
        )
        self.seq_prog.add_update_parameters(label="OFF")

        # This suspends RT underflow
        self.seq_prog.add_wait(duration=0, label="OFF")
        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "fb_pop_data",
                        f"{self.LINQ_id}, R{self.LINQ_register}",
                        "Pop Data from LINQ Queue",
                    ),
                ]
            ),
            label="OFF",
        )
        self.seq_prog.add_wait(duration=100, label="OFF")

        self.seq_prog.insert_instruction(
            self.seq_prog.format_instructions(
                [
                    (
                        "jge",
                        f"R{self.LINQ_register}, 1, @ON",
                        "Jump to ON if register is 1",
                    ),
                ]
            ),
            label="OFF",
        )

        self.seq_prog.add_jump("OFF", "OFF")

        self.seq_prog.add_jump("ON", "MAIN")

        self.current_cluster.enable_LINQ(self.LINQ_id)
