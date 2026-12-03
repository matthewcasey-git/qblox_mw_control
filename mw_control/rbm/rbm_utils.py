from multiprocessing import Pool

import numpy as np
from oitg.circuits import clifford

from ..sequence_generator import SequenceProgram
from .one_qubit_clifford_group import SingleQubitClifford as SQC

MOD32 = np.int64(4294967296)  # 2**32
SHIFT29 = np.int64(29)
SHIFT17 = np.int64(17)
SHIFT13 = np.int64(13)
SHIFT5 = np.int64(5)


def pack_to_32bit(values: list):
    """Pack four rotation codes into a 32-bit register value.

    Args:
        values: Four integer rotation codes. The current implementation accepts
            values from 0 through 4 inclusive and stores each in an 8-bit slot.

    Returns:
        The packed integer, with the first code in the most-significant byte.

    Raises:
        ValueError: If the input does not contain four values or a value is outside
            the implemented range."""
    if len(values) != 4:
        raise ValueError("Input must be a list of exactly 4 numbers.")

    result = 0
    for i, v in enumerate(values):
        if not (0 <= v <= 4):
            raise ValueError("Each value must be between 0 and 4.")

        shift = (3 - i) * 8  # place first element in highest 8 bits
        result |= (v & 0xFF) << shift

    return result


def pad_gate(gate: list):
    """Pad a gate in place to four rotation entries using identity code 4.

    Args:
        gate: Mutable list of rotation codes. The list is modified directly.

    Returns:
        The same list object, padded to length four when it was shorter. Longer
        lists are returned unchanged."""

    # This function takes a gate represented as a list of integers and pads it with 4s (the identity) to make it 4 rotations long for storage in the registers.
    while len(gate) < 4:
        gate.append(4)
    return gate


def dense_to_sparse(d: int):
    """Map a dense Clifford index to the corresponding sparse table index.

    Args:
        d: Dense integer index. The intended input range is 0 through 23.

    Returns:
        The index mapped into the sparse 0-to-31 layout, leaving every fourth
        sparse entry unused."""
    k = d // 3  # block index (0–7)
    r = d % 3  # remainder (0–2)
    return (k << 2) + r


def set_clifford_rbm_LUT(seq_prog: SequenceProgram, label: str = "init", register=3):
    """Append a 32-entry lookup table for single-qubit Clifford rotations.

    Args:
        seq_prog: Sequence builder that receives register initializations,
            jumps, and no-op instructions.
        label: Label for the lookup-table section; defaults to ``"init"``.
        register: Register index used to store each packed Clifford gate.

    Returns:
        None. Mutates ``seq_prog``."""

    # This function gets the clifford set from oitg cliffords.
    # This is a list of 24 gates where each gate is comprised of a set of pi/2 rotations about either X or Y.
    # Each gate is a list of integers from 0 to 3 where the integer determines the rotation as follows:
    # 0 --> X Pi/2
    # 1 --> Y Pi/2
    # 2 --> X -Pi/2
    # 3 --> Y -Pi/2
    # 4 --> Identity (no pulse)
    # Each register can store 32 bits. In the oitg clifford set the longest gate set is 4 rotations.
    # The 32 bits is broken down into 4 x 8 bits where each 8 bit segment stores one rotation.
    # Due to how the remapping works we build the LUT over the range 0-31 and skip certain values to get the correct mapping of RNG output to gates. This means we have some empty space in our LUT which we fill with NOPs.

    clifford_set = clifford._clifford_1q_xypm_implementations
    seq_prog.add_label(label)

    clifford_index = 0
    for i in range(32):
        if i % 4 != 3:
            seq_prog.initialize_register(
                register_index=register,
                value=pack_to_32bit(pad_gate(clifford_set[clifford_index])),
                comment=str(pad_gate(clifford_set[clifford_index])),
                label=label,
            )
            seq_prog.add_jump(jump_to="extract", label=label)
            clifford_index += 1
        else:
            seq_prog.add_nop(label=label)
            seq_prog.add_nop(label=label)


def matrix_sequence_multiplication(seq_matrices: list[np.ndarray]) -> np.ndarray:
    """Multiply a sequence of matrices from left to right.

    Args:
        seq_matrices: Non-empty matrices in application order. Multiplication is
            accumulated as ``result @ next_matrix``.

    Returns:
        The resulting matrix. An empty sequence is not handled by this function."""

    s = seq_matrices[0]
    for i in seq_matrices[1:]:
        s = np.dot(s, i)
    return s


def parallel_matrix_multiply(matrices: list[np.ndarray], num_workers: int = 4):
    """Multiply a matrix sequence by processing chunks in worker processes.

    Args:
        matrices: Non-empty matrices to multiply in sequence.
        num_workers: Number of worker processes used to divide the sequence.

    Returns:
        The combined product returned by the chunk workers and final reduction.

    Note:
        The current chunking behavior depends on the matrix count and worker count;
        this documentation does not imply that all combinations are supported."""

    # divide the matrices into as many chunks as there are workers
    chunk_size = len(matrices) // num_workers
    chunks = [matrices[i : i + chunk_size] for i in range(0, len(matrices), chunk_size)]

    with Pool(processes=num_workers) as pool:
        chunks_results = pool.map(matrix_sequence_multiplication, chunks)

    return matrix_sequence_multiplication(chunks_results)


def wrap32(x: np.int64) -> np.int64:
    """Wrap an integer into the unsigned 32-bit range using NumPy arithmetic.

    Args:
        x: Integer-like NumPy value to wrap.

    Returns:
        The value modulo 2**32 as ``numpy.int64``."""

    x = np.int64(x)
    x = x % MOD32
    return x


def xorshift(seed: np.int64) -> np.int64:
    """Advance the 32-bit xorshift pseudorandom-number state once.

    Args:
        seed: Current generator state, wrapped to 32 bits before and after shifts.

    Returns:
        The next state as ``numpy.int64``."""

    seed = wrap32(seed)
    seed ^= wrap32(seed << SHIFT13)
    seed ^= seed >> SHIFT17
    seed ^= wrap32(seed << SHIFT5)
    return wrap32(seed)


def generate_random_sequence(
    seed: np.int64, sequence_length: int, restrict_to_24_values: bool = True
) -> list[int]:
    """Generate Clifford indices from the xorshift pseudorandom sequence.

    Args:
        seed: Initial generator state.
        sequence_length: Number of indices to return.
        restrict_to_24_values: If true, map the random values onto the 24 supported
            single-qubit Clifford indices. If false, return the low five bits,
            which can include indices 24 through 31.

    Returns:
        A list of integer indices of length ``sequence_length``."""

    seed = wrap32(seed)
    rng_sequence = []
    p = np.int64((2**29 - 1) // 3)

    LUT = {
        0: 0,
        1: 1,
        2: 2,
        4: 3,
        5: 4,
        6: 5,
        8: 6,
        9: 7,
        10: 8,
        12: 9,
        13: 10,
        14: 11,
        16: 12,
        17: 13,
        18: 14,
        20: 15,
        21: 16,
        22: 17,
        24: 18,
        25: 19,
        26: 20,
        28: 21,
        29: 22,
        30: 23,
    }

    while len(rng_sequence) < sequence_length:
        seed = xorshift(seed)

        if restrict_to_24_values:
            top3 = int(seed >> SHIFT29)  # now always 0..7
            first_three_bits = top3 << 2
            last_bits = int(seed - ((seed >> SHIFT29) << SHIFT29))

            if last_bits < int(p):
                gate_idx = LUT[first_three_bits]
            elif last_bits < 2 * int(p):
                gate_idx = LUT[first_three_bits + 1]
            else:
                gate_idx = LUT[first_three_bits + 2]
        else:
            gate_idx = int(seed & np.int64(31))

        rng_sequence.append(gate_idx)

    return rng_sequence


def randomized_benchmarking_sequence(
    seed: int,
    number_of_gates: int,
    desired_net_clifford: int | None = None,
    interleaving_clifford: int | None = None,
    parallel: bool = True,
    num_workers: int = 4,
) -> list[int]:
    rb_clifford_indices: list[int] = generate_random_sequence(
        seed=seed,
        sequence_length=number_of_gates - 1,  # the last gate is the recovery gate
    )

    """Generate random Clifford gates followed by a recovery Clifford.

    Args:
        seed: Initial pseudorandom-number-generator state.
        number_of_gates: Requested total gate count, including the recovery gate.
        desired_net_clifford: Optional integer Clifford index for the requested
            net operation. The current truthiness check treats zero as unset.
        interleaving_clifford: Optional integer Clifford index inserted between
            random gates. The current truthiness check treats zero as unset.
        parallel: If true, multiply the gate matrices using worker processes.
        num_workers: Worker-process count used when ``parallel`` is true.

    Returns:
        Integer Clifford indices, including the final recovery gate."""

    # Add interleaving Clifford gates if applicable
    if interleaving_clifford:
        # [G1, G2, ..., Gn-1, Gn] -> [G1, Itl, G2, Itl, ..., Gn-1, Itl, Gn]
        # last gate is Gn, not the interleaving gate
        rb_clif_ind_intl: np.ndarray = np.empty(2 * len(rb_clifford_indices) - 1)
        rb_clif_ind_intl[0::2] = rb_clifford_indices
        rb_clif_ind_intl[1::2] = interleaving_clifford
        rb_clifford_indices = rb_clif_ind_intl.tolist()  # type: ignore

    # Calculate the net Clifford gate index
    # rb_clifford_indices list is ordered in time of application, therefore we have
    # |ψ'⟩ = Gn...G2⋅G1|ψ⟩ , meaning that the net gate is the product of the gates in reverse order
    seq_gates = [SQC(i).pauli_transfer_matrix for i in rb_clifford_indices]
    reversed_seq_gates = list(reversed(seq_gates))
    if not parallel:
        net_gate = matrix_sequence_multiplication(reversed_seq_gates)
    else:
        net_gate = parallel_matrix_multiply(reversed_seq_gates, num_workers=num_workers)
    # net_gate = np.linalg.multi_dot(list(reversed(seq_gates)))
    net_gate_index = SQC.get_clifford_index_from_PLT(net_gate)

    # Determine the recovery gate index
    recovery_gate_index = SQC.get_inverse_clifford_index(net_gate_index)

    if desired_net_clifford:
        # Determine the final gate index
        recovery_gate_index = SQC.get_clifford_index_from_PLT(
            SQC(desired_net_clifford).pauli_transfer_matrix
            @ SQC(recovery_gate_index).pauli_transfer_matrix
        )

    rb_clifford_indices.append(recovery_gate_index)
    return rb_clifford_indices


def oitg_rbm_estimation(
    seed: int,
    number_of_gates: int,
    desired_net_clifford: int | None = None,
    parallel: bool = False,
    num_workers: int = 1,
) -> list[int]:
    rb_clifford_indices: list[int] = generate_random_sequence(
        seed=seed,
        sequence_length=number_of_gates - 1,  # the last gate is the recovery gate
    )

    """Estimate the recovery Clifford using this module's OITG-compatible path.

    Args:
        seed: Initial pseudorandom-number-generator state.
        number_of_gates: Requested total gate count, including the recovery gate.
        desired_net_clifford: Optional integer Clifford index for the requested
            net operation. The current truthiness check treats zero as unset.
        parallel: If true, multiply gate matrices using worker processes.
        num_workers: Worker-process count used when ``parallel`` is true.

    Returns:
        Integer Clifford indices, including the recovery gate.

    Note:
        The current implementation prints the recovery index and regenerates the
        random sequence after its initial generation."""

    # Calculate the net Clifford gate index
    # rb_clifford_indices list is ordered in time of application, therefore we have
    # |ψ'⟩ = Gn...G2⋅G1|ψ⟩ , meaning that the net gate is the product of the gates in reverse order
    # get_all_rbm_ptm_hash()
    rb_clifford_indices = generate_random_sequence(
        seed=seed, sequence_length=number_of_gates - 1
    )

    # print(rb_clifford_indices)
    seq_gates = [SQC(i).pauli_transfer_matrix for i in rb_clifford_indices]
    reversed_seq_gates = list(reversed(seq_gates))

    if not parallel:
        net_gate = matrix_sequence_multiplication(reversed_seq_gates)
    else:
        net_gate = parallel_matrix_multiply(reversed_seq_gates, num_workers=num_workers)
    # net_gate = np.linalg.multi_dot(list(reversed(seq_gates)))

    net_gate_index = SQC.get_clifford_index_from_PLT(net_gate)

    # Determine the recovery gate index
    recovery_gate_index = SQC.get_inverse_clifford_index(net_gate_index)
    print(recovery_gate_index)

    if desired_net_clifford:
        # Determine the final gate index
        recovery_gate_index = SQC.get_clifford_index_from_PLT(
            SQC(desired_net_clifford).pauli_transfer_matrix
            @ SQC(recovery_gate_index).pauli_transfer_matrix
        )

    rb_clifford_indices.append(recovery_gate_index)
    return rb_clifford_indices


def get_all_rbm_ptm_hash() -> list[int]:
    """Print the hash associated with each single-qubit Clifford PTM.

    Returns:
        ``None``. Hashes are printed to standard output."""

    seq_gates = [SQC(i).pauli_transfer_matrix for i in range(24)]

    for gate in seq_gates:
        print(SQC.get_hash_from_PLT(gate))

    return None
