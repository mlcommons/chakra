from typing import Any

import pytest
from chakra.src.host_trace.errors import HostTraceError
from chakra.src.host_trace.tensor import HostTensor
from hypothesis import given, settings
from hypothesis import strategies as st

_TENSOR_PROPERTIES = ("tensor_id", "storage_id", "offset", "num_elem", "elem_bytes")


def test_host_tensor_initialization() -> None:
    """Test initialization of HostTensor object."""
    tensor_data = [1, 2, 3, 4, 5, 6]
    tensor = HostTensor(tensor_data)
    assert tensor.tensor_data == tensor_data


def test_host_tensor_is_valid() -> None:
    """Test the is_valid method of HostTensor."""
    valid_data = [1, 2, 3, 4, 5, 6]
    invalid_data_1 = [1, 2, 3, 4, 5]  # Less than 6 elements
    invalid_data_2 = [1, 2, 3, 4, 5, 6, 7]  # More than 6 elements
    invalid_data_3 = [1, 2, 3, 4, 5, "a"]  # Non-integer element
    invalid_data_4 = [True, 2, 3, 4, 5, 6]
    invalid_data_5 = [1, 2, 3, 4, 5, False]

    assert HostTensor(valid_data).is_valid() is True
    assert HostTensor(invalid_data_1).is_valid() is False
    assert HostTensor(invalid_data_2).is_valid() is False
    assert HostTensor(invalid_data_3).is_valid() is False
    assert HostTensor(invalid_data_4).is_valid() is False
    assert HostTensor(invalid_data_5).is_valid() is False


def test_host_tensor_properties() -> None:
    """Test property methods of HostTensor."""
    tensor_data = [1, 2, 3, 4, 5, 6]
    tensor = HostTensor(tensor_data)

    assert tensor.tensor_id == 1
    assert tensor.storage_id == 2
    assert tensor.offset == 3
    assert tensor.num_elem == 4
    assert tensor.elem_bytes == 5


def test_host_tensor_properties_work_with_device_string() -> None:
    tensor = HostTensor([10, 20, 0, 128, 4, "cuda:0"])
    assert tensor.tensor_id == 10
    assert tensor.storage_id == 20
    assert tensor.offset == 0
    assert tensor.num_elem == 128
    assert tensor.elem_bytes == 4
    assert tensor.has_valid_storage_id() is True


def test_host_tensor_has_valid_storage_id() -> None:
    """Test has_valid_storage_id method of HostTensor."""
    valid_storage_id_data = [1, 2, 3, 4, 5, 6]
    invalid_storage_id_data = [1, 0, 3, 4, 5, 6]  # storage_id = 0

    valid_tensor = HostTensor(valid_storage_id_data)
    invalid_tensor = HostTensor(invalid_storage_id_data)

    assert valid_tensor.has_valid_storage_id() is True
    assert invalid_tensor.has_valid_storage_id() is False


@pytest.mark.parametrize(
    "bad_data",
    [None, 42, "123456", (1, 2, 3, 4, 5, 6), {}, [], [1, 2, 3], [1, 2, 3, 4]],
    ids=["none", "int", "str", "tuple", "dict", "empty", "len3", "len4"],
)
def test_host_tensor_properties_raise_on_non_list_or_short_data(bad_data: Any) -> None:
    tensor = HostTensor(bad_data)
    assert tensor.is_valid() is False
    for prop in _TENSOR_PROPERTIES:
        with pytest.raises(HostTraceError):
            getattr(tensor, prop)
    with pytest.raises(HostTraceError):
        tensor.has_valid_storage_id()


@pytest.mark.parametrize("bad_value", [True, False, "1", 1.5, None])
@pytest.mark.parametrize(("index", "prop"), list(enumerate(_TENSOR_PROPERTIES)))
def test_host_tensor_properties_raise_on_non_int_or_bool_field(index: int, prop: str, bad_value: Any) -> None:
    data: list[Any] = [1, 2, 3, 4, 5, 6]
    data[index] = bad_value
    tensor = HostTensor(data)
    assert tensor.is_valid() is False
    with pytest.raises(HostTraceError, match=prop):
        getattr(tensor, prop)


@settings(max_examples=100, deadline=None)
@given(data=st.lists(st.integers(-10_000, 10_000), min_size=6, max_size=6))
def test_host_tensor_valid_property(data: list[int]) -> None:
    tensor = HostTensor(data)
    assert tensor.is_valid() is True
    assert tensor.tensor_id == data[0]
    assert tensor.storage_id == data[1]
    assert tensor.offset == data[2]
    assert tensor.num_elem == data[3]
    assert tensor.elem_bytes == data[4]
    assert tensor.has_valid_storage_id() is (data[1] > 0)


_NON_INT = st.one_of(st.booleans(), st.none(), st.text(max_size=8), st.floats(allow_nan=False))
_MALFORMED_TENSOR = st.one_of(
    st.none(),
    st.integers(),
    st.text(max_size=8),
    st.dictionaries(st.text(max_size=4), st.integers(), max_size=3),
    st.lists(st.integers(), max_size=4),
    st.tuples(st.integers(0, 4), _NON_INT).map(lambda pair: [pair[1] if i == pair[0] else i + 1 for i in range(6)]),
)


def _read_all_fields(tensor: HostTensor) -> tuple[int, ...]:
    return tuple(getattr(tensor, prop) for prop in _TENSOR_PROPERTIES)


@settings(max_examples=100, deadline=None)
@given(bad_data=_MALFORMED_TENSOR)
def test_host_tensor_malformed_property(bad_data: Any) -> None:
    tensor = HostTensor(bad_data)
    assert tensor.is_valid() is False
    with pytest.raises(HostTraceError):
        _read_all_fields(tensor)
