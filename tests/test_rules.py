# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import math

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Parameter
from qiskit.circuit.library import (
    CCXGate,
    CPhaseGate,
    CRXGate,
    CRYGate,
    CRZGate,
    CUGate,
    CXGate,
    CYGate,
    CZGate,
    HGate,
    MCPhaseGate,
    MCXGate,
    MCXVChain,
    RXGate,
    RZGate,
    RZZGate,
    SdgGate,
    SGate,
    SXdgGate,
    SXGate,
    TGate,
    XGate,
    YGate,
    ZGate,
)
from qiskit.quantum_info import Operator

from presynth.rules import AMPLITUDE_ATOL, Flip, Other, Phase, classify, collapse, commute

QUBITS = 4
type PlacedGate = tuple[Gate, tuple[int, ...]]


def test_flips_read_their_control_states() -> None:
    assert classify(CXGate(), (2, 0)) == Flip(0, frozenset({(2, 1)}))
    assert classify(CCXGate(ctrl_state=2), (0, 1, 3)) == Flip(3, frozenset({(0, 0), (1, 1)}))
    assert classify(MCXGate(4, ctrl_state="0101"), (0, 1, 2, 3, 4)) == Flip(
        4, frozenset({(0, 1), (1, 0), (2, 1), (3, 0)})
    )
    assert classify(XGate(), (1,)) == Flip(1, frozenset())


def test_phases_are_patterns_with_the_target_on_one() -> None:
    assert classify(ZGate(), (0,)) == Phase(frozenset({(0, 1)}), math.pi)
    assert classify(TGate(), (0,)) == Phase(frozenset({(0, 1)}), math.pi / 4)
    assert classify(CZGate(), (0, 1)) == Phase(frozenset({(0, 1), (1, 1)}), math.pi)
    assert classify(MCPhaseGate(0.3, 2, ctrl_state=1), (0, 1, 2)) == Phase(frozenset({(0, 1), (1, 0), (2, 1)}), 0.3)


def test_everything_else_is_kept_whole() -> None:
    assert classify(RZGate(0.2), (0,)) == Other(RZGate(0.2), (0,), diagonal=True)
    assert classify(CRZGate(0.2), (0, 1)).diagonal
    assert classify(RZZGate(0.2), (0, 1)).diagonal
    assert not classify(HGate(), (0,)).diagonal
    assert not classify(CRYGate(0.2), (0, 1)).diagonal
    assert isinstance(classify(RZGate(Parameter("t")), (0,)), Other)


def _gates() -> st.SearchStrategy[tuple[Gate, tuple[int, ...]]]:
    """Gates from every family on random qubits of a small register."""
    angle = st.sampled_from([math.pi, math.pi / 2, -math.pi / 2, 0.3, -0.3])

    def place(gate: Gate) -> st.SearchStrategy[tuple[Gate, tuple[int, ...]]]:
        args = st.permutations(range(QUBITS)).map(lambda p: tuple(p[: gate.num_qubits]))
        return args.map(lambda qargs: (gate, qargs))

    controls = st.integers(1, QUBITS - 1)
    gates = st.one_of(
        st.sampled_from([XGate(), HGate(), SGate(), SdgGate(), TGate(), ZGate(), SXGate(), SXdgGate()]),
        angle.map(RZGate),
        angle.map(RXGate),
        angle.map(CPhaseGate),
        angle.map(CRZGate),
        angle.map(RZZGate),
        st.tuples(controls, st.integers(0, 2 ** (QUBITS - 1) - 1)).map(
            lambda c: MCXGate(c[0], ctrl_state=c[1] % 2 ** c[0])
        ),
        st.tuples(angle, controls, st.integers(0, 2 ** (QUBITS - 1) - 1)).map(
            lambda c: MCPhaseGate(c[0], c[1], ctrl_state=c[2] % 2 ** c[1])
        ),
    )
    return gates.flatmap(place)


def _matrix(*placed: PlacedGate) -> npt.NDArray[np.complex128]:
    circuit = QuantumCircuit(QUBITS)
    for gate, qargs in placed:
        circuit.append(gate, qargs)
    return np.asarray(Operator(circuit).data, dtype=np.complex128)


@settings(max_examples=3000, deadline=None)
@given(_gates(), _gates())
def test_commute_is_never_wrong(a: PlacedGate, b: PlacedGate) -> None:
    if commute(classify(*a), classify(*b)):
        assert np.allclose(_matrix(a, b), _matrix(b, a), rtol=1e-12, atol=1e-12)


@settings(max_examples=3000, deadline=None)
@given(_gates(), _gates())
def test_collapse_is_never_wrong(a: PlacedGate, b: PlacedGate) -> None:
    product = collapse(classify(*a), classify(*b))
    if product is None:
        return
    expected = _matrix(a, b)
    if not product:
        assert np.allclose(expected, np.eye(2**QUBITS), rtol=1e-12, atol=AMPLITUDE_ATOL)
    else:
        (merged,) = product
        pattern = dict(merged.pattern)
        diagonal = [
            np.exp(1j * merged.angle) if all((x >> q) & 1 == bit for q, bit in pattern.items()) else 1
            for x in range(2**QUBITS)
        ]
        assert np.allclose(expected, np.diag(diagonal), rtol=1e-12, atol=1e-12)


def test_flips_commute_when_neither_writes_what_the_other_reads() -> None:
    same_target = classify(CCXGate(), (0, 1, 3)), classify(CCXGate(ctrl_state=0), (1, 2, 3))
    shared_control = classify(CXGate(), (0, 1)), classify(CXGate(), (0, 2))
    chained = classify(CXGate(), (0, 1)), classify(CXGate(), (1, 2))
    assert commute(*same_target)
    assert commute(*shared_control)
    assert not commute(*chained)


def test_a_phase_on_a_control_commutes_with_the_flip_a_phase_on_the_target_does_not() -> None:
    flip = classify(MCXGate(5), (0, 1, 2, 3, 4, 5))
    assert commute(flip, classify(TGate(), (2,)))
    assert commute(flip, classify(RZZGate(0.4), (0, 3)))
    assert not commute(flip, classify(TGate(), (5,)))


def test_phases_on_one_pattern_merge_and_cancel_at_two_pi() -> None:
    s, t = classify(SGate(), (0,)), classify(TGate(), (0,))
    assert collapse(s, t) == (Phase(frozenset({(0, 1)}), 3 * math.pi / 4),)
    z = classify(ZGate(), (0,))
    assert collapse(z, z) == ()
    cz, flipped = classify(CZGate(), (0, 1)), classify(CZGate(), (1, 0))
    assert collapse(cz, flipped) == ()


def test_other_gates_cancel_only_with_their_inverse_on_the_same_arguments() -> None:
    sx, sxdg = classify(SXGate(), (0,)), classify(SXdgGate(), (0,))
    assert collapse(sx, sxdg) == ()
    assert collapse(classify(CRYGate(0.2), (0, 1)), classify(CRYGate(-0.2), (0, 1))) == ()
    assert collapse(classify(CRYGate(0.2), (0, 1)), classify(CRYGate(-0.2), (1, 0))) is None
    assert collapse(classify(HGate(), (0,)), classify(HGate(), (1,))) is None


def test_a_multi_controlled_gate_with_ancilla_arguments_is_kept_whole() -> None:
    # Deprecated since Qiskit 2.1, to be removed in 3.0: its last argument is an ancilla, not the target.
    with pytest.deprecated_call():
        chain = MCXVChain(3)
    assert isinstance(classify(chain, tuple(range(chain.num_qubits))), Other)


def test_a_symbolic_diagonal_commutes_and_is_not_merged() -> None:
    theta = Parameter("t")
    for gate, qargs in (
        (RZGate(theta), (0,)),
        (RZZGate(theta), (0, 1)),
        (CPhaseGate(theta), (0, 1)),
        (CRZGate(theta), (0, 1)),
    ):
        kind = classify(gate, qargs)
        assert isinstance(kind, Other)
        assert kind.diagonal
        assert collapse(kind, kind) is None
    rx = classify(RXGate(theta), (0,))
    assert isinstance(rx, Other)
    assert not rx.diagonal


def test_a_gate_without_a_definition_has_no_partner() -> None:
    opaque = Gate("opaque", 1, [])
    assert collapse(classify(opaque, (0,)), classify(opaque, (0,))) is None


def test_extra_control_wrappers_collapse_with_canonical_inverse() -> None:
    qargs = (0, 1, 2)
    assert collapse(classify(CYGate().control(1), qargs), classify(CYGate().control(1), qargs)) == ()
    assert collapse(classify(CYGate().control(1), qargs), classify(YGate().control(2), qargs)) == ()
    assert collapse(classify(CRZGate(0.25).control(1), qargs), classify(CRZGate(-0.25).control(1), qargs)) == ()
    assert collapse(classify(CRXGate(0.2).control(1), qargs), classify(CRXGate(-0.2).control(1), qargs)) == ()
    assert collapse(classify(CRYGate(0.2).control(1), qargs), classify(CRYGate(-0.2).control(1), qargs)) == ()

    theta = Parameter("t")
    assert collapse(classify(CRZGate(theta).control(1), qargs), classify(CRZGate(-theta).control(1), qargs)) == ()

    # Different control state, non-inverse angle, or mismatched CU global phase must not cancel.
    assert (
        collapse(
            classify(CYGate(ctrl_state=0).control(1, ctrl_state=1), qargs),
            classify(CYGate(ctrl_state=1).control(1, ctrl_state=0), qargs),
        )
        is None
    )
    assert collapse(classify(CRZGate(0.25).control(1), qargs), classify(CRZGate(0.25).control(1), qargs)) is None
    assert (
        collapse(
            classify(CUGate(0.1, 0.2, 0.3, 0.4), (0, 1)),
            classify(CUGate(-0.1, -0.3, -0.2, 0.4), (0, 1)),
        )
        is None
    )
    assert (
        collapse(
            classify(CUGate(0.1, 0.2, 0.3, 0.4).control(1), qargs),
            classify(CUGate(-0.1, -0.3, -0.2, 0.4).control(1), qargs),
        )
        is None
    )
