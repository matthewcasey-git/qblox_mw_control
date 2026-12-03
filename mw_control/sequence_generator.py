from collections import OrderedDict
from typing import Literal


class SequenceProgram:
    """
    A class to generate and manage sequence programs for Q1ASM.

    Attributes
    ----------
    MAX_REGISTER_INDEX : int
        Maximum index for registers.
    MAX_REGISTER_VALUE : int
        Maximum value for registers.
    MIN_REGISTER_VALUE : int
        Minimum value for registers.
    waveform_mapping : dict
        Mapping of waveform labels to indices.
    seq_prog : str
        The sequence program as a string.
    seq_labels : list
        List of labels in the sequence program.

    Methods
    -------
    seq_prog_to_ordered_dict(seq_prog: str) -> OrderedDict
        Converts a sequence program string to an OrderedDict.
    ordered_dict_to_seq_prog(seq_dict: OrderedDict, indentation: bool = True) -> str
        Converts an OrderedDict to a sequence program string.
    insert_instruction(instructions: str, label: str | None = None, indentation: bool = True) -> None
        Inserts instructions into the sequence program under a specified label.
    trim_sequence_program() -> None
        Trims the sequence program by removing extra newlines.
    add_label(label: str, place_after: str | None = None, position: Literal["last", "first"] = "last") -> None
        Adds a label to the sequence program.
    add_wait_sync(label: str | None = None, indentation: bool = True) -> None
        Adds a wait_sync instruction to the sequence program.
    add_wait(duration: int, comment: str | None = None, label: str | None = None, indentation: bool = True) -> None
        Adds a wait instruction to the sequence program.
    reset_phase(label: str | None = None, indentation: bool = True) -> None
        Adds reset phase instructions to the sequence program.
    add_loop(goto_label: str, iterator_register_index: int, comment: str | None = None, label: str | None = None, indentation: bool = True) -> None
        Adds a loop instruction to the sequence program.
    add_value_to_register(register_index: int, value: int | str, comment: str | None = None, label: str | None = None, indentation: bool = True) -> None
        Adds a value to a specified register.
    initialize_register(register_index: int, value: int | str, comment: str | None = None, label: str | None = None, indentation: bool = True) -> None
        Initializes a specified register with a value.
    add_pulse_to_all_triggers(label: str | None = None, indentation: bool = True) -> None
        Adds pulse instructions to all triggers.
    add_nco_instruction(value: float | int | str, instruction_type: Literal["freq", "phase", "phase_delta"], comment: str | None = None, label: str | None = None, indentation: bool = True) -> None
        Adds an NCO instruction (frequency, phase, or phase delta) to the sequence program.
    add_awg_instruction(values: tuple[int | str, int | str], instruction_type: Literal["offset", "gain"], comment: str | None = None, label: str | None = None, indentation: bool = True) -> None
        Adds an AWG instruction (offset or gain) to the sequence program.
    add_stop(reset_awg_offs: bool = True, indentation: bool = True) -> None
        Adds a stop instruction to the sequence program.
    add_nop(label: str | None = None, indentation: bool = True) -> None
        Adds a NO OPERATION instruction to the sequence program.
    add_jump(jump_to: int | str, label: str | None = None, indentation: bool = True) -> None
        Adds a jump instruction to the sequence program.
    add_update_parameters(duration: int = 4, comment: str | None = "updating batched parameters", label: str | None = None, indentation: bool = True) -> None
        Adds an update parameters instruction to the sequence program.
    add_play(values: list, play_time: int = 4, label: str | None = None, indentation: bool = True) -> None
        Adds a play instruction to the sequence program.
    add_subroutine(waveform_label: str, register_index: int, label: str, play_time: int = 4, indentation: bool = True) -> None
        Adds a subroutine to the sequence program.
    add_xorshift_rng_subroutine(output_register_index: int, working_register_index: int, place_after: str | None = None, indentation: bool = True) -> None
        Adds a xorshift RNG subroutine to the sequence program.
    remap_xorshift_rng_result_and_goto_shift(seed_register_index: int, output_register_index: int, working_register_index: int, map_onto: Literal["24", "32"] = "24", shift_label: str = "shift", label: str | None = None, indentation: bool = True) -> None
        Remaps the xorshift RNG result and adds a jump to the shift label.
    indent(text: str) -> str
        Indents a given text.
    format_instructions(instructions: tuple[str, str | None, str | None] | list[tuple[str, str | None, str | None]], name_width: int = 15, args_width: int = 19, indentation: bool = True) -> str
        Formats instructions for the sequence program.
    __str__() -> str
        Returns the sequence program as a string.
    """

    MAX_REGISTER_INDEX = 63
    MAX_REGISTER_VALUE = 32_767
    MIN_REGISTER_VALUE = -MAX_REGISTER_VALUE - 1

    def __init__(
        self,
        waveform_mapping: None | dict[str, int] = None,
        indentation: bool = True,
        synchronisation: bool = True,
    ) -> None:
        self.waveform_mapping = waveform_mapping
        self.seq_prog = ""
        self.seq_labels = []
        self.add_label("INIT")
        if synchronisation:
            self.add_wait_sync(indentation=indentation)
        self.reset_phase(indentation=indentation)

    @classmethod
    def seq_prog_to_ordered_dict(cls, seq_prog: str) -> OrderedDict:
        """
        Convert a sequence program string into an ordered dictionary.

        Parameters
        ----------
        seq_prog : str
            The sequence program as a string, where each line represents
            an instruction or a label. Labels end with a colon (:).

        Returns
        -------
        OrderedDict
            An ordered dictionary where the keys are labels and the values
            are lists of instructions under each label.
        """
        lines = seq_prog.split("\n")
        lines = [line.strip() for line in lines]

        seq_dict = OrderedDict()
        current_label = None

        for line in lines:
            if line.endswith(":"):
                current_label = line[:-1]
                seq_dict[current_label] = []
            elif current_label is not None:
                seq_dict[current_label].append(line)

        return seq_dict

    @classmethod
    def ordered_dict_to_seq_prog(
        cls, seq_dict: OrderedDict, indentation: bool = True
    ) -> str:
        """
        Convert an OrderedDict of sequences into a formatted string representation.

        Parameters
        ----------
        seq_dict : OrderedDict
            An ordered dictionary where keys are labels and values are lists of instructions.
        indentation : bool, optional
            If True, each instruction will be indented with a tab. Defaults to True.

        Returns
        -------
        str
            A string representation of the sequence program with labels and instructions.
        """
        seq_prog = ""
        for label, instructions in seq_dict.items():
            seq_prog += f"{label}:\n"
            for instruction in instructions:
                if indentation:
                    seq_prog += f"\t{instruction}\n"
                else:
                    seq_prog += f"{instruction}\n"
        return seq_prog.strip()

    @classmethod
    def indent(cls, text: str) -> str:
        """
        Indent each line of the given text with a tab character.

        Parameters
        ----------
        text : str
            The text to be indented.

        Returns
        -------
        str
            The indented text.
        """
        return "\t" + text.replace("\n", "\n\t")

    @classmethod
    def format_instructions(
        cls,
        instructions: (
            tuple[str, str | None, str | None]
            | list[tuple[str, str | None, str | None]]
        ),
        name_width: int = 15,
        args_width: int = 19,
        indentation: bool = True,
    ) -> str:
        """
        Format a list or a single tuple of instructions into a string with specified widths for name and arguments, optionally adding indentation.

        Parameters
        ----------
        instructions : tuple of (str, str or None, str or None) or list of tuple of (str, str or None, str or None)
            A single instruction tuple or a list of instruction tuples. Each tuple contains:
            - name (str): The name of the instruction.
            - args (str or None): The arguments for the instruction, if any.
            - comment (str or None): An optional comment for the instruction.
        name_width : int, optional
            The width to format the instruction name. Defaults to 15.
        args_width : int, optional
            The width to format the instruction arguments. Defaults to 19.
        indentation : bool, optional
            Whether to indent the formatted instructions. Defaults to True.

        Returns
        -------
        str
            The formatted instructions as a string.
        """
        if isinstance(instructions, list):
            formatted_instructions = "\n".join(
                f"{name:<{name_width}} {args if args else '':<{args_width}} {'# ' + comment if comment else ''}".rstrip()
                for name, args, comment in instructions
            )
        else:
            name, args, comment = instructions
            formatted_instructions = f"{name:<{name_width}} {args if args else '':<{args_width}} {'# ' + comment if comment else ''}".rstrip()
        if indentation:
            return cls.indent(formatted_instructions)
        return formatted_instructions

    def insert_instruction(
        self,
        instructions: str,
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Insert a new instruction into the sequence program at the specified label.

        Parameters
        ----------
        instructions : str
            The instruction(s) to be inserted. Multiple instructions should be separated by newlines.
        label : str or None, optional
            The label where the instruction(s) should be inserted. If None, the last label in the sequence program is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.

        Raises
        ------
        ValueError
            If no labels are available in the sequence program.
        ValueError
            If the specified label is not a section of the sequence program.
        """
        if label is None:
            if not self.seq_labels:
                raise ValueError("No labels available in the sequence program")
            label = self.seq_labels[-1]

        if label not in self.seq_labels:
            raise ValueError(f"{label} is not a section of the sequence program")

        # Convert seq_prog to OrderedDict
        seq_prog_dict = self.seq_prog_to_ordered_dict(self.seq_prog)

        # Insert the new instruction
        list_instructions: list[str] = [
            line.strip() for line in instructions.strip().split("\n")
        ]
        seq_prog_dict[label] += list_instructions

        # Convert OrderedDict back to seq_prog
        self.seq_prog = self.ordered_dict_to_seq_prog(seq_prog_dict, indentation)

    def trim_sequence_program(self) -> None:
        """
        Trim the sequence program by removing leading and trailing newline characters,
        and replacing multiple consecutive newlines with a single newline.

        This method modifies the `seq_prog` attribute in place.
        """
        self.seq_prog = self.seq_prog.strip("\n").replace("\n\n", "\n")

    def add_label(
        self,
        label: str,
        place_after: str | None = None,
        position: Literal["last", "first"] = "last",
    ) -> None:
        """
        Add a label to the sequence program.

        Parameters
        ----------
        label : str
            The label to be added.
        place_after : str or None, optional
            The label after which the new label should be placed. If None, the position parameter is used. Default is None.
        position : {'last', 'first'}, optional
            The position where the label should be added if place_after is None. Default is 'last'.

        Raises
        ------
        ValueError
            If the label is already used in the sequence program.
        ValueError
            If place_after is specified and not found in the sequence program.
        ValueError
            If position is neither 'first' nor 'last'.
        """
        if label in self.seq_labels:
            raise ValueError(
                f"{label} is already used as a section in the sequence program"
            )

        if isinstance(place_after, str) and (place_after not in self.seq_labels):
            raise ValueError(f"{place_after} is not a section of the sequence program")

        if position not in ["first", "last"]:
            raise ValueError(f"{position=} is neither 'first' nor 'last'.")

        match (len(self.seq_labels), place_after, position):
            case (0, _, _):
                self.seq_labels.append(label)
                self.seq_prog = f"{label}:"
            case (_, None, "first"):
                self.seq_labels.insert(0, label)
                self.seq_prog = f"{label}:\n{self.seq_prog}"
            case (_, None, "last"):
                self.seq_labels.append(label)
                self.seq_prog = f"{self.seq_prog}\n{label}:"
            case (_, _, _):
                place_after_index = self.seq_labels.index(place_after)
                self.seq_labels.insert(place_after_index + 1, label)
                label_index = self.seq_labels.index(label)

                if label_index == 0:
                    self.seq_prog = f"{label}:\n{self.seq_prog}"
                elif label_index == len(self.seq_labels) - 1:
                    self.seq_prog = f"{self.seq_prog}\n{label}:"
                else:
                    before, matched_label, after = self.seq_prog.partition(
                        f"{self.seq_labels[label_index + 1]}:"
                    )
                    self.seq_prog = f"{before}\n{label}:\n{matched_label}{after}"

        self.trim_sequence_program()

    def add_wait_sync(
        self,
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Add a wait_sync instruction to the sequence program.

        Parameters
        ----------
        label : str or None, optional
            The label under which the instruction should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.
        """
        instruction = self.format_instructions(
            ("wait_sync", "4", "wait for synchronization"), indentation=indentation
        )
        self.insert_instruction(instruction, label=label, indentation=indentation)

    def add_wait(
        self,
        duration: int,
        comment: str | None = None,
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Add a wait instruction to the sequence program.

        Parameters
        ----------
        duration : int
            The duration for the wait instruction.
        comment : str or None, optional
            An optional comment for the instruction. Default is None.
        label : str or None, optional
            The label under which the instruction should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.
        """
        instruction = self.format_instructions(
            ("wait", f"{duration}", comment), indentation=indentation
        )
        self.insert_instruction(instruction, label=label, indentation=indentation)

    def reset_phase(self, label: str | None = None, indentation: bool = True) -> None:
        """
        Add reset phase instructions to the sequence program.

        Parameters
        ----------
        label : str or None, optional
            The label under which the instructions should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.
        """
        instructions = self.format_instructions(
            [
                ("reset_ph", None, "reset absolute phase and time to 0"),
                ("upd_param", "4", "update all parameters and wait 4ns"),
            ],
            indentation=indentation,
        )
        self.insert_instruction(instructions, label=label, indentation=indentation)

    def add_loop(
        self,
        goto_label: str,
        iterator_register_index: int,
        comment: str | None = None,
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Add a loop instruction to the sequence program.

        Parameters
        ----------
        goto_label : str
            The label to which the loop should jump.
        iterator_register_index : int
            The index of the register used as the loop iterator.
        comment : str or None, optional
            An optional comment for the instruction. Default is None.
        label : str or None, optional
            The label under which the instruction should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.

        Raises
        ------
        ValueError
            If the register index is invalid.
        ValueError
            If the goto_label is not found in the sequence program.
        ValueError
            If the register is not used in the sequence program.
        """
        if not (0 <= iterator_register_index <= self.MAX_REGISTER_INDEX):
            raise ValueError(f"Invalid register position: {iterator_register_index}")

        register_name = f"R{iterator_register_index}"

        if not comment:
            comment = f"if val({register_name}-1)>0: go to '{goto_label}' and continue from there again"
        instruction = self.format_instructions(
            ("loop", register_name + ",@" + goto_label, comment),
            indentation=indentation,
        )
        self.insert_instruction(instruction, label=label, indentation=indentation)

    def add_value_to_register(
        self,
        register_index: int,
        value: int | str,
        comment: str | None = None,
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Add a value to a specified register.

        Parameters
        ----------
        register_index : int
            The index of the register.
        value : int | str
            The value to be added to the register.
        comment : str or None, optional
            An optional comment for the instruction. Default is None.
        label : str or None, optional
            The label under which the instruction should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.

        Raises
        ------
        ValueError
            If the register index is invalid.
        """
        if not (0 <= register_index <= self.MAX_REGISTER_INDEX):
            raise ValueError(f"Invalid register position: {register_index}")
        register_name = f"R{register_index}"

        if not comment:
            comment = f"add {value} to register {register_name}"
        instruction = self.format_instructions(
            ("add", f"{register_name},{value},{register_name}", comment),
            indentation=indentation,
        )
        self.insert_instruction(instruction, label=label, indentation=indentation)

    def initialize_register(
        self,
        register_index: int,
        value: int | str,
        comment: str | None = None,
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Initialize a specified register with a value.

        Parameters
        ----------
        register_index : int
            The index of the register.
        value : int or str
            The value to initialize the register with.
        comment : str or None, optional
            An optional comment for the instruction. Default is None.
        label : str or None, optional
            The label under which the instruction should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.
        """
        register_name = f"R{register_index}"
        instruction = self.format_instructions(
            ("move", f"{value},{register_name}", comment), indentation=indentation
        )
        self.insert_instruction(instruction, label=label, indentation=indentation)

    def copy_register(
        self,
        register_index_paste: int,
        register_index_copy: int | str,
        comment: str | None = None,
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Initialize a specified register with a value.

        Parameters
        ----------
        register_index_paste : int
            The index of the register to paste the value from register_index_copy.
        register_index_copy : int
            The index of the register to copy from.
        comment : str or None, optional
            An optional comment for the instruction. Default is None.
        label : str or None, optional
            The label under which the instruction should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.
        """
        register_name_copy = f"R{register_index_copy}"
        register_name_paste = f"R{register_index_paste}"
        instruction = self.format_instructions(
            ("move", f"{register_name_copy},{register_name_paste}", comment),
            indentation=indentation,
        )
        self.insert_instruction(instruction, label=label, indentation=indentation)

    def add_pulse_to_all_triggers(
        self, label: str | None = None, indentation: bool = True
    ) -> None:
        """
        Add pulse instructions to all triggers.

        Parameters
        ----------
        label : str or None, optional
            The label under which the instructions should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.
        """
        instructions = self.format_instructions(
            [
                ("set_mrk", "15", "turn all markers channels ON"),
                (
                    "upd_param",
                    "800",
                    None,
                ),  # Needs to be quite wide for artiq to catch it
                ("set_mrk", "0", "turn all markers channels OFF"),
                ("upd_param", "4", None),
            ],
            indentation=indentation,
        )
        self.insert_instruction(instructions, label=label, indentation=indentation)

    def add_nco_instruction(
        self,
        value: float | str,
        instruction_type: Literal["freq", "phase", "phase_delta"],
        comment: str | None = None,
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Add an NCO instruction (frequency, phase, or phase delta) to the sequence program.

        Parameters
        ----------
        values : tuple of (int or str, int or str)
            The values for the NCO instruction.
        instruction_type : {'freq', 'phase', 'phase_delta'}
            The type of NCO instruction.
        comment : str or None, optional
            An optional comment for the instruction. Default is None.
        label : str or None, optional
            The label under which the instruction should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.

        Raises
        ------
        ValueError
            If the instruction_type is neither 'freq', 'phase', nor 'phase_delta'.
        ValueError
            If the values are not within the valid range or not valid registers.
        """
        if instruction_type not in ["freq", "phase", "phase_delta"]:
            raise ValueError(
                f"{instruction_type=} is neither 'freq', 'phase', nor 'phase_delta'."
            )

        if (isinstance(value, str)) and not value.startswith("R"):
            raise ValueError(f"{value=} must either be a valid register or an int.")

        min_freq, max_freq = -500, 500
        freq_to_digital_units_conv_factor = 2e9 / 500
        phase_degrees_to_digital_units_conv_factor = 1e9 / 360

        def freq_to_du(frequency: float) -> int:
            return int(frequency * freq_to_digital_units_conv_factor)

        def phase_to_du(phase: float) -> int:
            return int(phase * phase_degrees_to_digital_units_conv_factor)

        match instruction_type:
            case "freq":
                if isinstance(value, float | int) and not (
                    min_freq <= value <= max_freq
                ):
                    raise ValueError(
                        f"Frequency must be within the range [{min_freq}, {max_freq}] MHz."
                    )
                if isinstance(value, float | int):
                    du_val = freq_to_du(value)
                instr = self.format_instructions(
                    ("set_freq", str(du_val), comment), indentation=indentation
                )
            case "phase" | "phase_delta":
                q1_instr = "set_ph" if instruction_type == "phase" else "set_ph_delta"

                if isinstance(value, float | int) and not (-360 <= value <= 360):
                    raise ValueError("Phase must be within the range [0, 360]°.")
                if isinstance(value, float | int):
                    if value < 0:
                        value += 360
                    du_val = phase_to_du(value)

                instr = self.format_instructions(
                    (q1_instr, str(du_val), comment), indentation=indentation
                )
        self.insert_instruction(instr, label=label, indentation=indentation)

    def add_awg_instruction(
        self,
        values: tuple[int | str, int | str],
        instruction_type: Literal["offset", "gain"],
        comment: str | None = None,
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Add an AWG instruction (offset or gain) to the sequence program.

        Parameters
        ----------
        values : tuple of (int or str, int or str)
            The values for the AWG instruction.
        instruction_type : {'offset', 'gain'}
            The type of AWG instruction.
        comment : str or None, optional
            An optional comment for the instruction. Default is None.
        label : str or None, optional
            The label under which the instruction should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.

        Raises
        ------
        ValueError
            If the instruction_type is neither 'offset' nor 'gain'.
        ValueError
            If the values are not within the valid range or not valid registers.
        """
        if instruction_type not in ["offset", "gain"]:
            raise ValueError(f"{instruction_type=} is neither 'offset' nor 'gain'.")

        for value in values:
            if (isinstance(value, int)) and not (
                self.MIN_REGISTER_VALUE <= value <= self.MAX_REGISTER_VALUE
            ):
                raise ValueError(
                    f"{values=} must be within the range [{self.MIN_REGISTER_VALUE}, {self.MAX_REGISTER_VALUE}]."
                )

            if (isinstance(value, str)) and not value.startswith("R"):
                raise ValueError(f"{value=} must either be a valid register or an int.")

        match instruction_type:
            case "offset":
                instruction_cmd = "set_awg_offs"
            case "gain":
                instruction_cmd = "set_awg_gain"

        instruction = self.format_instructions(
            (instruction_cmd, f"{values[0]},{values[1]}", comment),
            indentation=indentation,
        )
        self.insert_instruction(instruction, label=label, indentation=indentation)

    def add_stop(
        self,
        reset_awg_offs: bool = True,
        indentation: bool = True,
        add_stop: bool = False,
    ) -> None:
        """
        Add a stop instruction to the sequence program.

        Parameters
        ----------
        reset_awg_offs : bool, optional
            Whether to reset AWG offsets to 0 before stopping. Default is True.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.
        """

        instr_list = [
            ("set_mrk", "0", "set marker low as sequence ends"),
            ("upd_param", "4", "update all parameters and wait 4ns"),
            ("stop", None, "stop the sequencer"),
        ]
        if reset_awg_offs:
            instr_list.insert(0, ("set_awg_offs", "0,0", "set AWG offset to 0"))
        instruction = self.format_instructions(
            instr_list,
            indentation=indentation,
        )
        if add_stop:
            self.add_label("STOP")
        self.insert_instruction(instruction, label="STOP", indentation=indentation)

    def add_nop(self, label: str | None = None, indentation: bool = True) -> None:
        """
        Add a NO OPERATION instruction to the sequence program.

        Parameters
        ----------
        label : str or None, optional
            The label under which the instruction should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.
        """
        instruction = self.format_instructions(
            ("nop", None, None), indentation=indentation
        )
        self.insert_instruction(instruction, label=label, indentation=indentation)

    def add_jump(
        self,
        jump_to: int | str,
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Add a jump instruction to the sequence program.

        Parameters
        ----------
        jump_to : int or str
            The register index or label to jump to.
        label : str or None, optional
            The label under which the instruction should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.

        Raises
        ------
        ValueError
            If the register index is invalid.
        """
        if isinstance(jump_to, int):
            if not (0 <= jump_to <= self.MAX_REGISTER_INDEX):
                raise ValueError(f"Invalid register position: {jump_to}")
            jump_to = f"R{jump_to}"
            jump_type = "register"
        else:
            jump_type = "register"
            if not jump_to.startswith("R"):
                jump_to = "@" + jump_to
                jump_type = "label"
        instruction = self.format_instructions(
            ("jmp", jump_to, f"jump to {jump_type} {jump_to}"), indentation=indentation
        )
        self.insert_instruction(instruction, label=label, indentation=indentation)

    def add_update_parameters(
        self,
        duration: int = 4,
        comment: str | None = "updating latched parameters",
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Add an update parameters instruction to the sequence program.

        Parameters
        ----------
        duration : int, optional
            The duration for the update parameters instruction. Default is 4.
        comment : str or None, optional
            An optional comment for the instruction. Default is "updating batched parameters".
        label : str or None, optional
            The label under which the instruction should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.
        """
        instruction = self.format_instructions(
            ("upd_param", str(duration), comment), indentation=indentation
        )
        self.insert_instruction(instruction, label=label, indentation=indentation)

    def add_play(
        self,
        values: list,
        play_time: int = 4,
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Add a play instruction to the sequence program.

        Parameters
        ----------
        values : list
            The values for the play instruction.
        play_time : int, optional
            The play time for the instruction. Default is 4.
        comment : str or None, optional
            An optional comment for the instruction. Default is None.
        label : str or None, optional
            The label under which the instruction should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.
        """
        comment = (
            f"play waveform {values[0]} on path0 and waveform {values[1]} on path1"
        )
        instruction = self.format_instructions(
            ("play", f"{values[0]},{values[1]},{play_time}", comment),
            indentation=indentation,
        )
        self.insert_instruction(instruction, label=label, indentation=indentation)

    def add_subroutine(
        self,
        waveform_label: str,
        register_index: int,
        label: str,
        play_time: int = 4,
        indentation: bool = True,
    ) -> None:
        """
        Add a subroutine to the sequence program.

        Parameters
        ----------
        waveform_label : str
            The label of the waveform.
        register_index : int
            The index of the register.
        label : str
            The label under which the subroutine should be added.
        play_time : int, optional
            The play time for the subroutine. Default is 4.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.

        Raises
        ------
        ValueError
            If the waveform mapping dictionary is not provided.
        ValueError
            If the register index is invalid.
        """
        if not self.waveform_mapping:
            raise ValueError("Waveform mapping dictionary is not provided.")
        if not (0 <= register_index <= self.MAX_REGISTER_INDEX):
            raise ValueError(f"Invalid register position: {register_index}")

        idx = self.waveform_mapping.get(waveform_label)

        if waveform_label not in self.seq_labels:
            register_name = f"R{register_index}"
            self.add_label(waveform_label)
            instructions = self.format_instructions(
                [
                    (
                        "add",
                        f"{register_name},1,{register_name}",
                        "increase register for subroutines",
                    ),
                    (
                        "play",
                        f"{idx},{idx},{play_time}",
                        "subroutine instructions here",
                    ),
                    ("jmp", f"{register_name}", "jump back to instructions"),
                ],
                indentation=indentation,
            )
            self.insert_instruction(
                instructions, label=waveform_label, indentation=indentation
            )

        self.add_jump(
            jump_to=waveform_label,
            label=label,
            indentation=indentation,
        )

    def add_xorshift_rng_subroutine(
        self,
        output_register_index: int,
        working_register_index: int,
        # place_after: str | None = None,
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Add a subroutine for a xorshift random number generator to the instruction set.

        This subroutine performs a series of bitwise operations to generate a pseudo-random number
        using the xorshift algorithm. The result is stored in the specified output register.

        Parameters
        ----------
        output_register_index : int
            The index of the register where the random number will be stored.
        working_register_index : int
            The index of the register used for intermediate calculations.
        indentation : bool, optional
            Whether to indent the instructions. Defaults to True.

        Returns
        -------
        None
        """
        r_out = f"R{output_register_index}"
        r_work = f"R{working_register_index}"

        # self.add_label("xorshift", place_after=place_after)
        xor = ("xor", f"{r_out},{r_work},{r_out}", None)
        nop = ("nop", None, None)
        instructions = self.format_instructions(
            [
                ("asl", f"{r_out},13,{r_work}", None),
                nop,
                xor,
                nop,
                ("lsr", f"{r_out},17,{r_work}", None),
                nop,
                xor,
                nop,
                ("asl", f"{r_out},5,{r_work}", None),
                nop,
                xor,
            ],
            indentation=indentation,
        )
        self.insert_instruction(instructions, label=label, indentation=indentation)

    def remap_xorshift_rng_result_and_goto_shift(
        self,
        seed_register_index: int,
        output_register_index: int,
        working_register_index: int,
        map_onto: Literal["24", "32"] = "24",
        shift_label: str = "shift",
        label: str | None = None,
        indentation: bool = True,
    ) -> None:
        """
        Remap the xorshift RNG result and add a jump to the shift label.

        Parameters
        ----------
        seed_register_index : int
            The index of the seed register.
        output_register_index : int
            The index of the output register.
        working_register_index : int
            The index of the working register used for intermediate calculations.
        map_onto : {'24', '32'}, optional
            The range to map the result onto. Default is '24'.
        shift_label : str, optional
            The label to jump to after remapping. Default is 'shift'.
        label : str or None, optional
            The label under which the instruction should be added. If None, the last label is used. Default is None.
        indentation : bool, optional
            Whether to maintain indentation in the sequence program. Default is True.
        """
        r_seed = f"R{seed_register_index}"
        r_out = f"R{output_register_index}"
        r_work = f"R{working_register_index}"
        shift = "@" + shift_label
        nop = ("nop", None, None)

        match map_onto:
            case "24":
                if not output_register_index:
                    raise ValueError(
                        "output_register_index is required for mapping result onto [0, 23]"
                    )
                p = int((2**29 - 1) / 3)
                self.insert_instruction(
                    self.format_instructions(
                        [
                            nop,
                            (
                                "lsr",
                                f"{r_seed},29,{r_out}",
                                "isolating the first 3 bits",
                            ),
                            nop,
                            (
                                "asl",
                                f"{r_out},2,{r_out}",
                                "making room for 00 01 and 10",
                            ),
                            nop,
                            (
                                "and",
                                f"{r_seed},{2**29 - 1},{r_work}",
                                "isolating the last 29 bits",
                            ),
                            nop,
                            # starting the case disjonction, and conditional jumps
                            ("jlt", f"{r_work},{p},{shift}", "00 case"),
                            nop,
                            ("add", f"{r_out},1,{r_out}", None),
                            nop,
                            ("jlt", f"{r_work},{2 * p},{shift}", "01 case"),
                            nop,
                            ("add", f"{r_out},1,{r_out}", None),
                            nop,
                            (
                                "jmp",
                                f"{shift}",
                                "Next extract the pulses from the assigned gate",
                            ),
                        ]
                    ),
                    label=label,
                    indentation=indentation,
                )

            case "32":
                if not output_register_index:
                    raise ValueError(
                        "output_register_index is required for mapping result onto [0, 31]"
                    )
                self.insert_instruction(
                    self.format_instructions(
                        [
                            nop,
                            ("and", f"{r_seed},{31},{r_out}", "map onto range [0, 31]"),
                            nop,
                        ]
                    ),
                    label=label,
                    indentation=indentation,
                )

    def set_marker(
        self, marker_value: int, label: str | None = None, comment: str | None = None
    ) -> None:
        """Adds set marker instruction"""

        self.insert_instruction(
            self.format_instructions(
                [
                    ("set_mrk", str(marker_value), comment),
                ]
            ),
            label=label,
        )

    def add_send_register(
        self,
        register: int,
        id: int,
        wait: int = 4,
        label: str | None = None,
        comment: str | None = None,
    ) -> None:
        """Inserts an instruction to send a register via LINQ"""

        self.insert_instruction(
            self.format_instructions(
                [
                    ("fb_com_data", f"{id}, R{register}, {wait}", comment),
                ]
            ),
            label=label,
        )

    def add_send_value(
        self,
        value: int,
        id: int,
        wait: int = 4,
        label: str | None = None,
        comment: str | None = None,
    ) -> None:
        """Inserts an instruction to send a value via LINQ"""

        self.insert_instruction(
            self.format_instructions(
                [
                    ("fb_com_data", f"{id}, {value}, {wait}", comment),
                ]
            ),
            label=label,
        )

    def add_unpack_bytes_subroutine(
        self,
        src_register_index: int,
        dest_register_indices: list[int],
        label: str = "unpack",
        indentation: bool = True,
    ) -> None:
        """
        Add a subroutine that extracts the four 8-bit fields from a 32-bit value
        stored in register R<src_register_index> and stores them (as 0..3) into the
        four destination registers in dest_register_indices (order: byte31..24, 23..16, 15..8, 7..0).

        Implementation:
        - AND the source register with masks: 0xFF000000, 0x00FF0000, 0x0000FF00, 0x000000FF
        - ASR (arithmetic shift right) each masked value by 24, 16, 8, 0 bits respectively,
            storing the result in the corresponding destination register.

        Parameters
        ----------
        src_register_index : int
            Index of the register containing the packed 32-bit integer.
        dest_register_indices : list[int]
            List of four register indices to receive the extracted bytes (must be length 4).
            dest_register_indices[0] receives bits 31..24, dest_register_indices[1] receives 23..16, etc.
        label : str
            Label name to use for the subroutine (default "unpack").
        indentation : bool
            Passed to format_instructions / insert_instruction for consistent formatting.
        """
        if len(dest_register_indices) != 4:
            raise ValueError(
                "dest_register_indices must be a list of exactly 4 register indices."
            )
        for r in [src_register_index] + dest_register_indices:
            if not (0 <= r <= self.MAX_REGISTER_INDEX):
                raise ValueError(
                    f"register index {r} out of range (0..{self.MAX_REGISTER_INDEX})"
                )

        r_src = f"R{src_register_index}"
        r_dests = [f"R{ri}" for ri in dest_register_indices]

        # masks and shifts for bytes: 31..24, 23..16, 15..8, 7..0
        masks = [0xFF000000, 0x00FF0000, 0x0000FF00, 0x000000FF]
        shifts = [24, 16, 8, 0]

        instrs = []
        # For each byte: and src, mask, dest; asr dest,shift,dest
        for mask, shift, dest in zip(masks, shifts, r_dests):
            instrs.append(("and", f"{r_src},{mask},{dest}", f"isolate byte for {dest}"))
            instrs.append(("nop", None, None))
            # only add asr if shift > 0
            if shift > 0:
                instrs.append(
                    (
                        "asr",
                        f"{dest},{shift},{dest}",
                        f"shift down {shift} bits into LSB",
                    )
                )
            else:
                instrs.append(("nop", None, f"{dest} already in LSB"))

        # Optionally, if you want to validate the result is within 0..3 at runtime,
        # you could add checks here (e.g. and with 0xFF then jlt/jmp tests). For now
        # we assume the packed bytes are in 0..3 as per your packing scheme.

        # format and insert
        instructions = self.format_instructions(instrs, indentation=indentation)
        self.insert_instruction(instructions, label=label, indentation=indentation)

    def __str__(self) -> str:
        self.trim_sequence_program()
        return self.seq_prog
