# cancel-before-synthesis

[![ci](https://github.com/zuhalsicim/cancel-before-synthesis/actions/workflows/ci.yml/badge.svg)](https://github.com/zuhalsicim/cancel-before-synthesis/actions/workflows/ci.yml)

**Project page & proof:** [zuhalsicimkaradavut.com/projects/cancel-before-synthesis](https://zuhalsicimkaradavut.com/projects/cancel-before-synthesis/) · **Author:** [Zuhal Karadavut (Zuhal Sicim · @zuhalsicim)](https://zuhalsicimkaradavut.com)

<!-- answer:begin -->
Does an exact cancellation pass save two-qubit gates if it runs before Qiskit splits
multi-controlled gates into one- and two-qubit gates? On standard benchmark circuits almost never.
Of 209 MQT Bench circuits with 3 to 10 qubits, it removed gates from
28, but after Qiskit's level 3 only 3 came out with fewer
two-qubit gates: 20 fewer in all, 0.07 % of 29,523. None came out with more. On compute-use-uncompute
code that tests one condition in 3 statements, the way a compiler lowers `if` one statement at a
time, it used 59.8 to 62.7 % fewer two-qubit gates than the best of 4 stock Qiskit
pipelines in 10 of 12 programs, with 59.5 to 63.0 % less depth than level 3.
In the other 2, no gate acts on more than 4 qubits, and Qiskit's own CommutativeInverseCancellation finds the same.
Those programs hold 6 copies of their oracle, 4 of them redundant by construction, so
the saving shows what the stock pipelines leave in; it is not a discovery of the pass. Where the
statements test different conditions (3 programs), it removed nothing. The output of the
pass equals its input on 2 random states, global phase included, for 224 of
224 circuits, and 1120 of 1120 compiled circuits give the same state as
their input from |0...0>.
<!-- answer:end -->

Every number above and in [Results](#results) is written by `scripts/make_tables.py` from
[`results/`](results/); [CI](https://github.com/zuhalsicim/cancel-before-synthesis/actions/workflows/ci.yml)
fails if the two disagree. To reproduce: `python -m presynth.run --config configs/full.json --results results`,
then `python scripts/make_tables.py` (CPU only, a few minutes on a laptop).

**Kurz auf Deutsch.** Qiskit zerlegt auf den Stufen 2 und 3 mehrfach gesteuerte Gatter in Ein- und
Zwei-Qubit-Gatter, bevor es nach Paaren sucht, die sich aufheben. Dieser Pass sucht vorher, mit exakten
Regeln für beliebig viele Steuer-Qubits. Gemessen wird an den MQT-Bench-Schaltungen und an Programmen,
die eine Bedingung mehrmals prüfen, so wie ein Compiler `if` Anweisung für Anweisung übersetzt. Ergebnis:
Bei MQT Bench bringt der Pass fast nichts; in den Programmen entfernt er die doppelten Berechnungen, die
Qiskit stehen lässt. Jede Ausgabe wird gegen ihre Eingabe geprüft. Alle Zahlen erzeugt
`scripts/make_tables.py` aus `results/`.

---

## The question

A multi-controlled X gate is easy to reason about and expensive to run: Qiskit turns one with six
controls into dozens of two-qubit gates. Two such gates that undo each other are easy to see before
that step and hard to see after it. In Qiskit 2.6.2 (each point is pinned by a test in
`tests/test_stock_qiskit.py`):

- Levels 2 and 3 first split every gate on three or more qubits (`HighLevelSynthesis`, in the init
  stage), and only then cancel inverse pairs (`InverseCancellation`, `CommutativeCancellation`).
- Level 1 without a coupling map cancels first, but only gates that stand next to each other, and only
  from a fixed list that ends at three controls (`C3XGate`). An open control, or a fourth control,
  takes a gate off the list. With a coupling map, level 1 splits first as well.
- `CommutativeCancellation`, which runs in levels 2 and 3, uses commutation, but after the split.
  `CommutativeInverseCancellation`, which cancels inverse pairs across commuting gates, is in no level,
  and it treats a gate on more than four qubits as commuting with nothing it shares a qubit with.

A compiler for a high-level language produces such gates wherever it computes a condition. Varga et al.
(2024), describing the Rhyme language, lower `if` on a quantum value like this: compute the condition
into an ancilla, run the body controlled by the ancilla, uncompute the ancilla. Two statements that test
the same condition then leave an uncompute and a compute of the same gates side by side.

So: how many two-qubit gates does a pass save if it cancels those gates before synthesis, with exact
rules for any number of controls, and where does it save nothing?

## How it works

**The pass** (`presynth/cancel.py`, `presynth/rules.py`) is a Qiskit `TransformationPass` added to the
end of the stock pipeline's `pre_init` stage, so it runs before anything else touches the gates. In
circuit order, each gate looks back along its qubits, past every gate it commutes with, for a partner,
and stops at the first gate it is not shown to commute with. The partner is either its inverse, and both
go, or a phase on the same basis pattern, and the two merge into one. One sweep is enough: when a
look-back stops at a blocking gate, the blocker stays as long as the gate that stopped there stays,
because a partner removing it would have to move back past that gate, and a gate and its partner commute
with the same gates (`tests/test_pass.py` checks that a second sweep changes nothing).

The rules know two families exactly, whatever the number of controls:

| family | gates | commutes with | collapses with |
|---|---|---|---|
| flip: X on the target in the basis states that match the controls | x, cx, ccx, mcx, any control states | a flip, if neither flips a qubit the other reads; a diagonal gate, if the target is not one of its qubits | the same flip: both go |
| phase: e^(i angle) on the basis states that match a bit pattern | z, s, t, p, cz, ccz, cp, mcphase, any control states | every diagonal gate; a flip whose target is not in the pattern | a phase on the same pattern: the angles add, and both go at a multiple of 2 pi |

`rz`, `crz` and `rzz` are diagonal too, so they commute like phases, but none of them is one phase on one
pattern, so they are never merged. Every
other gate commutes only with gates on other qubits, and collapses only with its exact inverse on the
same qubits in the same order. A gate the rules cannot place is not moved, so a missing rule can only
miss a saving, never change the result. A check reads the controls one by one, so its cost grows with
the number of controls, not with the gate's matrix, whose side doubles with each control.

Why the flip rule holds: a flip changes one bit, its target, and only reads its controls. If neither
changes a bit the other reads, each decides the same way in either order, and the two changes commute.
A diagonal gate multiplies each basis state by a phase that depends only on its own qubits; a flip whose
target is not among them moves a basis state to one with the same phase.

**Pipelines.** All five start from the same circuit and compile it to IBM Heron's basis
(cz, rz, sx, x), with all-to-all connectivity and transpiler seed 2026 (`presynth/run.py`):

| pipeline | what runs |
|---|---|
| level 1, level 2, level 3 | `generate_preset_pass_manager(optimization_level=...)` |
| CIC, level 3 | Qiskit's `CommutativeInverseCancellation`, default settings, added to `pre_init` of level 3 |
| pass, level 3 | this pass, added to `pre_init` of level 3 |

**Circuits** (`presynth/workloads.py`).

1. [MQT Bench](https://www.cda.cit.tum.de/mqtbench/) 2.4.0: every benchmark at the algorithm level,
   with 3 to 10 qubits, seed 10 (MQT Bench's own default). Final measurements and barriers are removed,
   and composite gates are expanded until each gate is a flip, a phase or a standard Qiskit gate, so
   multi-controlled gates stay whole. Benchmarks that measure, reset or branch before the end are left
   out, because the checks compare unitary circuits.
2. Compute-use-uncompute programs, written for this test. A register `u` of 4, 5 or 6 qubits starts in
   every value at once (`u = quint.all(size=n)`, as in RHYME's tutorials). Then three statements
   `if p(u): v[s] ^= 1`, each lowered on its own, as Varga et al. (2024), Section 3, describe `if`: the
   oracle for `p`, synthesised by Qiskit's `BitFlipOracleGate` from the truth table, writes `p(u)` into
   one ancilla; a `cx` flips `v[s]`; the oracle runs again. The predicates are `is_fib` from
   [RHYME's tutorial 9](https://docs.rhymeq.com/basic-tutorials/09_fibonacci_phase.md) and `is_cantor`
   from [tutorial 8](https://docs.rhymeq.com/basic-tutorials/08_cantor_set_part_2.md). Three shapes: one
   predicate three times (`repeated`); the same with a phase ramp on `u`, the qubits the oracles read,
   between the statements, so the gates to cancel are no longer neighbours (`phase-between`); and the
   two predicates in turn
   (`alternating`), where only terms that both oracles share could cancel. This is a model of the
   paper's description, not output of RhymeQ's compiler, which is not public.

**Checks.** The output of the pass is compared with its input on two random states (seed 2026), global
phase included: two different operators agree on a random state with probability zero, and the full
operator of a ten-qubit circuit can take minutes to build. The tests compare full operators on thousands of
random small circuits. Each compiled circuit is compared with its input from |0...0> only, up to global
phase, because Qiskit's synthesis borrows qubits that no gate has touched yet as clean ancillas
(`qubits_initially_zero`); |0...0> is the input it promises to be right for.

## Results

Produced by `python -m presynth.run --config configs/full.json --results results`, turned into this
section by `python scripts/make_tables.py`.

<!-- results:begin -->
### Compute-use-uncompute programs

Two-qubit (cz) gates after each pipeline. Best stock is the fewest of the four stock pipelines.

| program | qubits | level 1 | level 2 | level 3 | CIC, level 3 | pass, level 3 | fewer than best stock | depth, level 3 / pass | two-qubit depth, level 3 / pass |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `fibonacci-repeated` | 8 | 251 | 236 | 236 | 236 | 88 | 62.7 % | 903 / 340 | 220 / 84 |
| `fibonacci-phase-between` | 8 | 251 | 236 | 236 | 236 | 88 | 62.7 % | 906 / 344 | 220 / 84 |
| `cantor-repeated` | 8 | 151 | 130 | 130 | 52 | 52 | 0.0 % | 465 / 183 | 117 / 47 |
| `cantor-phase-between` | 8 | 151 | 130 | 130 | 52 | 52 | 0.0 % | 455 / 185 | 117 / 47 |
| `alternating` | 8 | 219 | 201 | 201 | 201 | 201 | 0.0 % | 759 / 759 | 186 / 186 |
| `fibonacci-repeated` | 9 | 479 | 464 | 458 | 458 | 172 | 62.4 % | 1915 / 711 | 437 / 163 |
| `fibonacci-phase-between` | 9 | 479 | 464 | 458 | 458 | 172 | 62.4 % | 1915 / 709 | 437 / 163 |
| `cantor-repeated` | 9 | 695 | 668 | 635 | 635 | 255 | 59.8 % | 2647 / 1073 | 611 / 245 |
| `cantor-phase-between` | 9 | 695 | 668 | 635 | 635 | 255 | 59.8 % | 2652 / 1075 | 611 / 245 |
| `alternating` | 9 | 543 | 523 | 505 | 505 | 505 | 0.0 % | 2099 / 2099 | 483 / 483 |
| `fibonacci-repeated` | 10 | 973 | 916 | 895 | 895 | 343 | 61.7 % | 3616 / 1408 | 835 / 325 |
| `fibonacci-phase-between` | 10 | 973 | 916 | 895 | 895 | 343 | 61.7 % | 3617 / 1413 | 835 / 325 |
| `cantor-repeated` | 10 | 911 | 878 | 845 | 845 | 333 | 60.6 % | 3441 / 1367 | 791 / 313 |
| `cantor-phase-between` | 10 | 911 | 878 | 845 | 845 | 333 | 60.6 % | 3438 / 1364 | 791 / 313 |
| `alternating` | 10 | 949 | 902 | 875 | 875 | 875 | 0.0 % | 3549 / 3549 | 819 / 819 |

### MQT Bench

209 circuits from 33 benchmarks. Left out: `dynamic_qft`, not unitary (if_else before the end); `ghz_dynamic`, not unitary (measure before the end); `iqpe`, not unitary (measure before the end); `mlqae`, not unitary (reset before the end); `quantum_metropolis`, not unitary (measure before the end); `seven_qubit_steane_code`, no instance with 3 to 10 qubits; `shor`, no instance with 3 to 10 qubits; `shors_nine_qubit_code`, no instance with 3 to 10 qubits; `teleportation`, not unitary (if_else before the end).

The pass removed gates before synthesis from 28 circuits: `bv` (8), `half_adder` (1), `hrs_cumulative_multiplier` (2), `modular_adder` (4), `randomcircuit` (6), `simon` (4), `vbe_ripple_carry_adder` (3).

Circuits where the pass changes the two-qubit count of level 3:

| benchmark | qubits | removed | level 1 | level 2 | level 3 | CIC, level 3 | pass, level 3 | depth, level 3 / pass |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `hrs_cumulative_multiplier` | 5 | 3 | 134 | 130 | 130 | 130 | 128 | 473 / 465 |
| `hrs_cumulative_multiplier` | 9 | 12 | 524 | 500 | 500 | 500 | 494 | 1834 / 1802 |
| `randomcircuit` | 4 | 2 | 54 | 53 | 53 | 53 | 41 | 196 / 154 |

All circuits together:

| | level 1 | level 2 | level 3 | CIC, level 3 | pass, level 3 |
|---|---:|---:|---:|---:|---:|
| two-qubit gates | 30,405 | 29,579 | 29,523 | 29,523 | 29,503 |
| depth | 90,031 | 71,495 | 71,352 | 71,335 | 71,270 |
| compile time, s | 0.6 | 1.0 | 1.1 | 2.0 | 1.3 |

### Checks

- Output of the pass equal to its input on 2 random states, global phase included: 224 of 224.
- Compiled circuit equal to its input from |0...0>, up to global phase: 1120 of 1120.

Run on 2026-11-30: Python 3.12.16, qiskit 2.6.2, mqt.bench 2.4.0, numpy 2.5.5, Windows-11-10.0.26200-SP0. Compile times are from that machine, one process.
<!-- results:end -->

## Limits

- The tables above use all-to-all connectivity. With a coupling map, level 1 splits first and routing
  inserts SWAP gates; the pass still runs before layout. Routed two-qubit counts for every 4-bit
  compute-use-uncompute program and a few small MQT Bench circuits, on the heavy-hex map Qiskit ships
  (`CouplingMap.from_heavy_hex(3)`), are in [`results/routed.json`](results/routed.json): level 3 with and
  without the pass. The file records the SWAP count after routing and the two-qubit count after
  translation into cz, rz, sx, x, which includes those SWAPs. The map has more qubits than the circuits,
  so synthesis may use idle qubits as clean ancillas. `tests/test_routed.py` reruns the tiny circuit and
  checks that row. `python -m scripts.measure_routed` writes the file.
- One basis, one transpiler seed, one Qiskit version (2.6.2). The stage order above is that version's; the
  tests in `tests/test_stock_qiskit.py` fail if a new version changes it.
- The compute-use-uncompute programs are a model. Whether RhymeQ's compiler emits this pattern is not
  known, and a compiler that joins statements on the same condition before lowering them would not
  need this pass for it.
- The pass only cancels and merges; it does not resynthesise. It saves nothing when a pair is separated by
  a gate the rules cannot move past (an `h` on the target, say), or when two oracles share no term.
  Alternating conditions are that second case: the pass removes no two-qubit gate
  (`tests/test_workloads.py`).
- Gate counts and depth, not fidelity: no noise model, no hardware run.
- Compile times come from one run on one laptop in one process; they show the order of magnitude.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate      # Python 3.12
pip install --require-hashes -r requirements.lock
pytest -q
python -m presynth.run --config configs/full.json --results results
python -m scripts.measure_routed                  # routed subset, writes results/routed.json
python scripts/make_tables.py                     # writes the answer and the results above
python scripts/make_tables.py --check             # what CI runs
```

How to work on the code: [CONTRIBUTING.md](CONTRIBUTING.md). Why each choice: [DECISIONS.md](DECISIONS.md).

## Sources

- T. Varga, Y. Aragonés-Soria, M. Oriol. Quantum types: going beyond qubits and quantum gates.
  Q-SE 2024, pp. 49-52. [arXiv:2401.15073](https://arxiv.org/abs/2401.15073).
- RHYME documentation and tutorials: <https://docs.rhymeq.com>.
- N. Quetschlich, L. Burgholzer, R. Wille. MQT Bench: Benchmarking Software and Design Automation Tools
  for Quantum Computing. Quantum 7, 1062 (2023).
- Qiskit 2.6.2, the preset stages: `qiskit/transpiler/preset_passmanagers/builtin_plugins.py`.

## Formal verification (Lean 4)

Semantics preservation and non-increasing gate count for the commutation-and-cancellation model (self-inverse gates, disjoint-wire commutation, and peephole cancellation) are machine-checked constructively in [`Finitum/Operators.lean`](https://github.com/Scientia-finita/proofs/blob/main/Finitum/Operators.lean) (0 `sorry`, 0 `Classical.choice`).

Apache-2.0 License. See [LICENSE](LICENSE).
