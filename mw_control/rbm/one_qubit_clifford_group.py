import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal
from zlib import crc32

import numpy as np


class Clifford(ABC):
    # class variables
    _LUT = None

    @abstractmethod
    def __init__(self, index: int) -> None:
        """
        Abstract method that must be implemented by subclasses.
        Should initialize the Clifford operation given its unique ID.
        """
        pass

    @property
    @abstractmethod
    def pauli_transfer_matrix(self) -> np.ndarray:
        """
        Abstract property that must be implemented by subclasses.
        Should return the Pauli transfer matrix for the Clifford operation.
        """
        pass

    @property
    @abstractmethod
    def index(self) -> int:
        """
        Abstract property that must be implemented by subclasses.
        Should return the unique ID of the Clifford operation.
        """
        pass

    @classmethod
    @abstractmethod
    def get_clifford_index_from_PLT(cls, pauli_transfer_matrix: np.ndarray) -> int:
        """
        Abstract method that must be implemented by subclasses.
        Should return the unique ID of a Clifford operation given its Pauli transfer matrix.
        """
        pass

    def __mul__(self, other):
        """
        Multiplies two Clifford operations using their Pauli transfer matrices.

        Parameters
        ----------
        other : Clifford
            Another Clifford gate.

        Returns
        -------
        Clifford
            The result of the multiplication.
        """
        net_op = self.pauli_transfer_matrix @ other.pauli_transfer_matrix
        idx = self.get_clifford_index_from_PLT(net_op)
        return self.__class__(idx)


class SingleQubitClifford(Clifford):
    # UPDATED: Changed the single qubit clifford set to match the one in oitg clifford.py
    # class constants
    GRP_SIZE = 24

    # loading the Clifford gates lookup table, previously generated
    p_module_dir = Path(__file__).resolve().parent
    p_clifford_lookup_table = p_module_dir / "single_qubit_clifford_rbm_LUT.json"

    # loading the lookup table from the JSON file
    with p_clifford_lookup_table.open("r") as f:
        _LUT: dict[int, dict[str, Any]] = json.load(f)

    # converting the string keys to integers for indexing
    _LUT = {int(k): v for k, v in _LUT.items()}

    # convert the Pauli Transfer Matrix (PTM) from list to NumPy array
    for idx, entry in _LUT.items():
        _LUT[idx]["ptm"] = np.array(entry["ptm"])

    assert len(_LUT) == GRP_SIZE

    # create a hash table to map the hash value to the index
    _hash_to_index: dict[int, int] = {entry["hash"]: idx for idx, entry in _LUT.items()}

    # indices of the π/2 Clifford gates
    _pi_half_indices = [13, 15, 16, 21]

    _gates_names_dict = {
        0: "I",
        1: "X_π/2 @ Y_-π/2 @ X_-π/2",
        2: "X_π/2 @ X_π/2 @ Y_π/2 @ Y_π/2",
        3: "X_π/2 @ Y_π/2 @ X_-π/2",
        4: "X_π",
        5: "X_π/2 @ Y_-π/2 @ X_π/2",
        6: "Y_π",
        7: "X_π/2 @ Y_π/2 @ X_π/2",
        8: "Y_π/2 @ X_π/2",
        9: "X_π @ Y_-π/2",
        10: "Y_π/2 @ X_-π/2",
        11: "Y_π/2",
        12: "Y_-π/2 @ X_-π/2",
        13: "X_π @ Y_π/2",
        14: "Y_-π/2 @ X_π/2",
        15: "Y_-π/2",
        16: "X_-π/2 @ Y_-π/2",
        17: "X_-π/2",
        18: "X_-π/2 @ Y_π/2",
        19: "X_-π/2 @ Y_π/2 @ Y_π/2",
        20: "X_π/2 @ Y_-π/2",
        21: "X_π/2 @ Y_π/2 @ Y_π/2",
        22: "X_π/2 @ Y_π/2",
        23: "X_π/2",
    }

    @classmethod
    def get_clifford_index_from_PLT(cls, pauli_transfer_matrix: np.ndarray) -> int:
        """
        Return the unique ID (index) of a Clifford gate, given its Pauli Transfer Matrix (PTM).

        This method computes a unique identifier for a Clifford operation by hashing its
        Pauli Transfer Matrix (PTM). The hash is then used to look up the corresponding
        unique ID in the hash table.

        Parameters
        ----------
        pauli_transfer_matrix : np.ndarray
            The Pauli Transfer Matrix (PTM) of the Clifford operation.

        Returns
        -------
        int
            The unique ID of the Clifford operation.

        Notes
        -----
        The PTM is cast to integers before hashing to ensure consistency. The hash table
        `_HASH_TABLE` is used to map the hash value to the unique ID.
        """
        # casting to int is not necessary, but it is done to ensure
        unique_hash = crc32(pauli_transfer_matrix.astype(int))
        idx = cls._hash_to_index[unique_hash]
        return idx

    @classmethod
    def get_hash_from_PLT(cls, pauli_transfer_matrix: np.ndarray) -> int:
        """
        Return the unique ID (index) of a Clifford gate, given its Pauli Transfer Matrix (PTM).

        This method computes a unique identifier for a Clifford operation by hashing its
        Pauli Transfer Matrix (PTM). The hash is then used to look up the corresponding
        unique ID in the hash table.

        Parameters
        ----------
        pauli_transfer_matrix : np.ndarray
            The Pauli Transfer Matrix (PTM) of the Clifford operation.

        Returns
        -------
        int
            The unique ID of the Clifford operation.

        Notes
        -----
        The PTM is cast to integers before hashing to ensure consistency. The hash table
        `_HASH_TABLE` is used to map the hash value to the unique ID.
        """
        # casting to int is not necessary, but it is done to ensure
        unique_hash = crc32(pauli_transfer_matrix.astype(int))
        return unique_hash

    @classmethod
    def get_inverse_clifford_index(
        cls, id: int, mode: Literal["index", "hash"] = "index"
    ) -> int:
        """
        Return the index of the inverse Clifford gate.

        This method retrieves the index of the inverse Clifford gate based on the provided
        identifier. The identifier can be either an index or a hash value, specified by the mode.

        Parameters
        ----------
        id : int
            The identifier of the Clifford gate. It can be either an index or a hash value.
        mode : {"index", "hash"}, optional
            The mode specifying the type of the identifier. It can be either "index" or "hash".
            Default is "index".

        Returns
        -------
        int
            The index of the inverse Clifford gate.

        Raises
        ------
        ValueError
            If the mode is not "index" or "hash".
        """
        if mode == "index":
            index = id
            return cls._LUT[index]["inverse_gate_index"]
        elif mode == "hash":
            hash = id
            index = cls._hash_to_index[hash]
            return cls._LUT[index]["inverse_gate_index"]
        else:
            raise ValueError("Invalid mode. Must be either 'index' or 'hash'.")

    def __init__(self, index: int) -> None:
        assert index < self.GRP_SIZE
        self._index = index
        self._pauli_transfer_matrix = SingleQubitClifford._LUT[index]["ptm"]

    @property
    def index(self) -> int:
        """Returns the unique ID of the Clifford operation."""
        return self._index

    @property
    def pauli_transfer_matrix(self) -> np.ndarray:
        """
        Returns the Pauli Transfer Matrix (PTM) representation of the Clifford operation.

        Returns
        -------
        np.ndarray
            The Pauli Transfer Matrix (PTM) as a NumPy array.
        """
        return self._pauli_transfer_matrix

    @property
    def inverse_gate_index(self) -> int:
        """
        Returns the unique ID of the inverse Clifford operation.

        Returns
        -------
        int
            The unique ID of the inverse Clifford operation.
        """
        return self.get_inverse_clifford_index(self.index, mode="index")
