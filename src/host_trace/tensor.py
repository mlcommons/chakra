from typing import Any

from .errors import HostTraceError

_MIN_TENSOR_FIELDS = 5
_VALID_TENSOR_FIELDS = 6


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class HostTensor:
    """
    Represents a tensor with its associated properties.

    Attributes:
        tensor_data (Any): Data of the tensor including tensor_id, storage_id, offset, number of elements, and
            size of each element in bytes.

    Note:
        For more details on the tensor data structure, refer to:
        https://github.com/pytorch/pytorch/blob/7cd48df2dae7e2194438b162968c47d1f05bf20e/torch/csrc/profiler/
        standalone/execution_trace_observer.cpp#L400
    """

    def __init__(self, tensor_data: Any) -> None:
        """
        Initialize a HostTensor object with the provided tensor data.

        Args:
            tensor_data (Any): Data of the tensor including tensor_id, storage_id, offset, number of elements,
                and size of each element in bytes.
        """
        self.tensor_data = tensor_data

    def _field(self, index: int, name: str) -> int:
        if not isinstance(self.tensor_data, list):
            raise HostTraceError(f"tensor data must be a list to read {name}, got {type(self.tensor_data).__name__}")
        if len(self.tensor_data) < _MIN_TENSOR_FIELDS:
            raise HostTraceError(
                f"tensor data has {len(self.tensor_data)} element(s); need at least {_MIN_TENSOR_FIELDS} to read {name}"
            )
        value = self.tensor_data[index]
        if not _is_int(value):
            raise HostTraceError(f"tensor field {name} at index {index} must be an int, got {value!r}")
        return value

    def is_valid(self) -> bool:
        """
        Check if the tensor data is valid.

        Returns
            bool: True if tensor_data is a list of exactly six integers, False otherwise.
        """
        return (
            isinstance(self.tensor_data, list)
            and len(self.tensor_data) == _VALID_TENSOR_FIELDS
            and all(_is_int(item) for item in self.tensor_data)
        )

    @property
    def tensor_id(self) -> int:
        """
        Return the tensor ID.

        Returns
            int: Tensor ID.
        """
        return self._field(0, "tensor_id")

    @property
    def storage_id(self) -> int:
        """
        Return the storage ID.

        Returns
            int: Storage ID.
        """
        return self._field(1, "storage_id")

    @property
    def offset(self) -> int:
        """
        Return the offset.

        Returns
            int: Offset value.
        """
        return self._field(2, "offset")

    @property
    def num_elem(self) -> int:
        """
        Return the number of elements in the tensor.

        Returns
            int: Number of elements.
        """
        return self._field(3, "num_elem")

    @property
    def elem_bytes(self) -> int:
        """
        Return the size of each element in bytes.

        Returns
            int: Size of each element in bytes.
        """
        return self._field(4, "elem_bytes")

    def has_valid_storage_id(self) -> bool:
        """
        Check if the tensor has a valid storage ID.

        Returns
            bool: True if the storage ID is greater than 0, False otherwise.
        """
        return self.storage_id > 0
