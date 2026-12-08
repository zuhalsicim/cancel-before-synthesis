# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import math

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Parameter
from qiskit.circuit.library import (
    CRXGate,
    CRYGate,
    CRZGate,
    CUGate,
    CYGate,
    HGate,
    MCPhaseGate,
    MCXGate,
    RZGate,
    SXGate,
    TGate,
    YGate,
)
from qiskit.quantum_info import Operator, Statevector
from qiskit.transpiler import PassManager
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from presynth.cancel import CancelBeforeSynthesis
from presynth.rules import AMPLITUDE_ATOL

BASIS = ["cz", "rz", "sx", "x"]
QUBITS = 5


def run(circuit: QuantumCircuit) -> QuantumCircuit:
    out = PassManager([CancelBeforeSynthesis()]).run(circuit)
    assert Operator(out) == Operator(circuit)
    return out


def test_toffolis_cancel_across_a_phase_on_a_control() -> None:
    circuit = QuantumCircuit(3)
    circuit.ccx(0, 1, 2)
    circuit.t(0)
    circuit.ccx(0, 1, 2)
    assert dict(run(circuit).count_ops()) == {"t": 1}


def test_size_does_not_matter() -> None:
    circuit = QuantumCircuit(8)
    circuit.mcx(list(range(6)), 6)
    circuit.cx(0, 7)
    circuit.rz(0.3, 3)
    circuit.append(MCPhaseGate(0.5, 3), [1, 2, 4, 7])
    circuit.mcx(list(range(6)), 6)
    assert run(circuit).count_ops().get("mcx", 0) == 0


def test_a_gate_on_the_target_blocks() -> None:
    circuit = QuantumCircuit(3)
    circuit.ccx(0, 1, 2)
    circuit.h(2)
    circuit.ccx(0, 1, 2)
    assert run(circuit).size() == 3


def test_open_and_closed_controls_do_not_cancel() -> None:
    circuit = QuantumCircuit(5)
    circuit.append(MCXGate(4, ctrl_state=5), range(5))
    circuit.append(MCXGate(4, ctrl_state=10), range(5))
    assert run(circuit).size() == 2


def test_the_order_of_the_controls_does_not_matter() -> None:
    circuit = QuantumCircuit(5)
    circuit.append(MCXGate(4, ctrl_state=0b0011), [0, 1, 2, 3, 4])
    circuit.append(MCXGate(4, ctrl_state=0b1100), [2, 3, 0, 1, 4])
    assert run(circuit).size() == 0


def test_nested_compute_and_uncompute_vanish_in_one_pass() -> None:
    circuit = QuantumCircuit(4)
    circuit.ccx(0, 1, 2)
    circuit.ccx(2, 0, 3)
    circuit.s(3)
    circuit.sdg(3)
    circuit.ccx(2, 0, 3)
    circuit.ccx(0, 1, 2)
    assert run(circuit).size() == 0


def test_phases_on_one_pattern_merge() -> None:
    circuit = QuantumCircuit(3)
    circuit.cp(0.25, 0, 1)
    circuit.cx(0, 2)
    circuit.cp(0.5, 1, 0)
    assert dict(run(circuit).count_ops()) == {"cp": 1, "cx": 1}


def test_phases_that_add_to_two_pi_vanish() -> None:
    circuit = QuantumCircuit(5)
    circuit.append(MCPhaseGate(math.pi, 3, ctrl_state=2), range(4))
    circuit.ccx(0, 1, 4)
    circuit.append(MCPhaseGate(math.pi, 3, ctrl_state=2), range(4))
    assert dict(run(circuit).count_ops()) == {"ccx": 1}


def test_a_measurement_blocks() -> None:
    circuit = QuantumCircuit(2, 1)
    circuit.cx(0, 1)
    circuit.measure(1, 0)
    circuit.cx(0, 1)
    out = PassManager([CancelBeforeSynthesis()]).run(circuit)
    assert dict(out.count_ops()) == {"cx": 2, "measure": 1}


def _same_state(circuit: QuantumCircuit, out: QuantumCircuit, binding: dict[Parameter, float]) -> None:
    """Amplitudes, not ``Statevector.equiv``: equiv treats a global phase as equality."""
    initial = Statevector.from_label("+" * circuit.num_qubits)
    before = initial.evolve(circuit.assign_parameters(binding))
    after = initial.evolve(out.assign_parameters(binding))
    assert np.allclose(before.data, after.data, rtol=1e-12, atol=AMPLITUDE_ATOL)


def test_the_same_condition_cancels_across_a_symbolic_diagonal() -> None:
    theta = Parameter("theta")
    binding = {theta: 0.37}

    across_rz = QuantumCircuit(3)
    across_rz.ccx(0, 1, 2)
    across_rz.rz(theta, 0)
    across_rz.ccx(0, 1, 2)

    across_phase = QuantumCircuit(3)
    across_phase.ccx(0, 1, 2)
    across_phase.cp(theta, 0, 1)
    across_phase.ccx(0, 1, 2)

    across_rzz = QuantumCircuit(3)
    across_rzz.cx(0, 1)
    across_rzz.rzz(theta, 0, 2)
    across_rzz.cx(0, 1)

    for circuit in (across_rz, across_phase, across_rzz):
        out = PassManager([CancelBeforeSynthesis()]).run(circuit)
        assert out.size() == 1
        _same_state(circuit, out, binding)

    blocked = QuantumCircuit(3)
    blocked.ccx(0, 1, 2)
    blocked.rz(theta, 2)
    blocked.ccx(0, 1, 2)
    out = PassManager([CancelBeforeSynthesis()]).run(blocked)
    assert out.size() == 3
    _same_state(blocked, out, binding)


def test_unbound_parameters_cancel_only_as_exact_inverses() -> None:
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rz(theta, 0)
    circuit.rz(-theta, 0)
    circuit.p(theta, 0)
    circuit.p(theta, 0)
    out = PassManager([CancelBeforeSynthesis()]).run(circuit)
    assert dict(out.count_ops()) == {"p": 2}


def test_extra_control_on_cy_and_controlled_rotations_cancel_with_inverse() -> None:
    cancelling_pairs: list[tuple[Gate, Gate]] = [
        (CYGate().control(1), CYGate().control(1)),
        (CYGate(ctrl_state=0).control(1, ctrl_state=1), CYGate(ctrl_state=0).control(1, ctrl_state=1)),
        (CYGate(ctrl_state=0).control(1, ctrl_state=1), YGate().control(2, ctrl_state=1)),
        (CRZGate(0.25).control(1), CRZGate(-0.25).control(1)),
        (CRXGate(0.2).control(1), CRXGate(-0.2).control(1)),
        (CRYGate(0.2).control(1), CRYGate(-0.2).control(1)),
    ]
    identity = Operator(QuantumCircuit(3))
    for first, second in cancelling_pairs:
        circuit = QuantumCircuit(3)
        circuit.append(first, [0, 1, 2])
        circuit.append(second, [0, 1, 2])
        assert Operator(circuit) == identity
        assert run(circuit).size() == 0

    non_cancelling_pairs: list[tuple[Gate, Gate]] = [
        (CYGate(ctrl_state=0).control(1, ctrl_state=1), CYGate(ctrl_state=1).control(1, ctrl_state=0)),
        (CRZGate(0.25).control(1), CRZGate(0.25).control(1)),
        (CRXGate(0.2).control(1), CRXGate(0.2).control(1)),
        (CRYGate(0.2).control(1), CRYGate(-0.3).control(1)),
        (CUGate(0.1, 0.2, 0.3, 0.4).control(1), CUGate(-0.1, -0.3, -0.2, 0.4).control(1)),
    ]
    for first, second in non_cancelling_pairs:
        circuit = QuantumCircuit(3)
        circuit.append(first, [0, 1, 2])
        circuit.append(second, [0, 1, 2])
        assert Operator(circuit) != identity
        assert run(circuit).size() == 2


def test_it_runs_as_the_first_stage_of_the_stock_pipeline() -> None:
    circuit = QuantumCircuit(7)
    circuit.mcx(list(range(5)), 5)
    circuit.cx(5, 6)
    circuit.mcx(list(range(5)), 5)
    circuit.mcx(list(range(5)), 5)
    circuit.t(6)
    circuit.mcx(list(range(5)), 5)
    stock = generate_preset_pass_manager(optimization_level=3, basis_gates=BASIS, seed_transpiler=1)
    with_pass = generate_preset_pass_manager(optimization_level=3, basis_gates=BASIS, seed_transpiler=1)
    with_pass.pre_init.append(CancelBeforeSynthesis())
    assert with_pass.run(circuit).num_nonlocal_gates() < stock.run(circuit).num_nonlocal_gates()


@st.composite
def _gate(draw: st.DrawFn) -> Gate:
    angle = draw(st.sampled_from([math.pi, math.pi / 4, -math.pi / 4, 0.3, -0.3, 1.1]))
    controls = draw(st.integers(1, QUBITS - 1))
    state = draw(st.integers(0, 2**controls - 1))
    return draw(
        st.sampled_from(
            [
                MCXGate(controls, ctrl_state=state),
                MCPhaseGate(angle, controls, ctrl_state=state),
                RZGate(angle),
                CRYGate(angle),
                HGate(),
                SXGate(),
                TGate(),
            ]
        )
    )


@st.composite
def _circuits(draw: st.DrawFn) -> QuantumCircuit:
    """Random gates from every family, then the inverse of a random stretch of them in
    reverse with t gates mixed in, so there is something to cancel."""
    circuit = QuantumCircuit(QUBITS)
    for _ in range(draw(st.integers(1, 12))):
        gate = draw(_gate())
        circuit.append(gate, draw(st.permutations(range(QUBITS)))[: gate.num_qubits])
    start = draw(st.integers(0, circuit.size()))
    mirror = circuit.copy_empty_like()
    for instruction in reversed(circuit.data[start:]):
        mirror.append(instruction.operation.inverse(), instruction.qubits)
        if draw(st.booleans()):
            mirror.t(draw(st.integers(0, QUBITS - 1)))
    return circuit.compose(mirror)


@settings(max_examples=400, deadline=None)
@given(_circuits())
def test_the_output_equals_the_input_as_an_operator(circuit: QuantumCircuit) -> None:
    out = run(circuit)
    assert out.size() <= circuit.size()


@settings(max_examples=400, deadline=None)
@given(_circuits())
def test_one_sweep_is_enough(circuit: QuantumCircuit) -> None:
    once = run(circuit)
    assert run(once).size() == once.size()
