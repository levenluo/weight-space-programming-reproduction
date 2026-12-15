import torch
from torch import nn
from torch.nn import functional as F


# ================================================================
# Standalone generic neural architecture
# ================================================================

class Dense(nn.Module):
    def __init__(self, ni, no):
        super().__init__()
        self.weight = nn.Parameter(
            torch.zeros(no, ni, dtype=torch.float32),
            requires_grad=False,
        )
        self.bias = nn.Parameter(
            torch.zeros(no, dtype=torch.float32),
            requires_grad=False,
        )

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


def architecture_shapes(dims):
    I, D, P, M, H, G, T, K, W, V = map(int, dims)
    S = D + P
    X = S + H
    return [
        ("seed_s", I, S),
        ("seed_m", I, M),
        ("query", S, H),
        ("r1", 3, 3),
        ("r2", 3, 2),
        ("r3", 2, 1),
        ("rpool", M, 1),
        ("c1", X, 2 * G),
        ("c2", 2 * G, G),
        ("c3", X + G, T),
        ("c4", X + T, K),
        ("delta", K, D),
        ("control", T, P),
        ("emit_f", T, 1),
        ("emit_g", K, 1),
        ("writes", T + K, 3 * W),
        ("w1", 5, 5),
        ("w2", 5, 3),
        ("w3", 3, 2),
        ("w4", 2, 1),
        ("wpool", W, 1),
        ("head1", 1, 2 * V),
        ("head2", 2 * V, V),
    ]


class NumericMemoryRNN(nn.Module):
    """
    Generic recurrent network with shared affine/ReLU memory kernels.
    No chemistry code, constructor statements, or interpreter is retained.
    """

    def __init__(self, dims):
        super().__init__()
        self.dims = tuple(map(int, dims))
        _, self.D, _, self.M, self.H, _, _, _, self.W, _ = self.dims

        for name, ni, no in architecture_shapes(self.dims):
            setattr(self, name, Dense(ni, no))

        self.positions = nn.Parameter(
            torch.zeros(self.M, dtype=torch.float32),
            requires_grad=False,
        )

    def initialize(self, encoded):
        return (
            torch.relu(self.seed_s(encoded)),
            torch.relu(self.seed_m(encoded)),
        )

    def forward(self, state, memory):
        batch = state.shape[0]

        # Generic shared numerical memory read.
        query = torch.relu(self.query(state))
        read_input = torch.cat((
            memory[:, None, :, None].expand(batch, self.H, self.M, 1),
            self.positions[None, None, :, None].expand(
                batch, self.H, self.M, 1
            ),
            query[:, :, None, None].expand(batch, self.H, self.M, 1),
        ), dim=-1)

        read_cells = torch.relu(self.r1(read_input))
        read_cells = torch.relu(self.r2(read_cells))
        read_cells = torch.relu(self.r3(read_cells)).squeeze(-1)
        reads = self.rpool(read_cells).squeeze(-1)

        # Generic recurrent controller.
        x = torch.cat((state, reads), dim=-1)
        a = torch.relu(self.c1(x))
        b = torch.relu(self.c2(a))
        f = torch.relu(self.c3(torch.cat((x, b), dim=-1)))
        g = torch.relu(self.c4(torch.cat((x, f), dim=-1)))

        registers = torch.relu(state[:, :self.D] + self.delta(g))
        control = torch.relu(self.control(f))
        next_state = torch.cat((registers, control), dim=-1)

        code = torch.relu(self.emit_f(f) + self.emit_g(g))
        logits = self.head2(torch.relu(self.head1(code)))

        # Generic shared numerical memory update.
        write_parameters = torch.relu(
            self.writes(torch.cat((f, g), dim=-1))
        ).reshape(batch, self.W, 3)

        write_input = torch.cat((
            memory[:, None, :, None].expand(batch, self.W, self.M, 1),
            self.positions[None, None, :, None].expand(
                batch, self.W, self.M, 1
            ),
            write_parameters[:, :, 0:1].unsqueeze(2).expand(
                batch, self.W, self.M, 1
            ),
            write_parameters[:, :, 1:2].unsqueeze(2).expand(
                batch, self.W, self.M, 1
            ),
            write_parameters[:, :, 2:3].unsqueeze(2).expand(
                batch, self.W, self.M, 1
            ),
        ), dim=-1)

        changes = torch.relu(self.w1(write_input))
        changes = torch.relu(self.w2(changes))
        changes = torch.relu(self.w3(changes))
        changes = self.w4(changes).squeeze(-1).transpose(1, 2)
        memory_change = self.wpool(changes).squeeze(-1)
        next_memory = torch.relu(memory + memory_change)

        return next_state, next_memory, logits


# ================================================================
# Constructor-only symbolic machinery
# ================================================================

class E:
    def __init__(self, terms=None, bias=0):
        self.terms = {} if terms is None else dict(terms)
        self.bias = float(bias)

    def __add__(self, other):
        other = expr(other)
        terms = dict(self.terms)
        for key, coefficient in other.terms.items():
            terms[key] = terms.get(key, 0.0) + coefficient
        return E(terms, self.bias + other.bias)

    __radd__ = __add__

    def __neg__(self):
        return E({k: -v for k, v in self.terms.items()}, -self.bias)

    def __sub__(self, other):
        return self + (-expr(other))

    def __rsub__(self, other):
        return expr(other) + (-self)

    def __mul__(self, scalar):
        if isinstance(scalar, E):
            raise TypeError("Only scalar multiplication is supported")
        scalar = float(scalar)
        return E(
            {k: scalar * v for k, v in self.terms.items()},
            scalar * self.bias,
        )

    __rmul__ = __mul__


def expr(x):
    return x if isinstance(x, E) else E(bias=x)


def EQ(a, b):
    return ("eq", expr(a) - b)


def GE(a, b):
    return ("ge", expr(a) - b)


def NOT(c):
    return ("not", c)


def NE(a, b):
    return NOT(EQ(a, b))


def LT(a, b):
    return NOT(GE(a, b))


def GT(a, b):
    return GE(a, expr(b) + 1)


def AND(*conditions):
    return ("and", tuple(conditions))


def OR(*conditions):
    return ("or", tuple(conditions))


def BETWEEN(x, lo, hi):
    return AND(GE(x, lo), GE(hi, x))


def Set(**assignments):
    return ("set", assignments)


def Store(**assignments):
    return ("store", assignments)


def Text(s):
    return ("text", s)


def Byte(value):
    return ("byte", expr(value))


def If(condition, yes, no=()):
    return ("if", condition, list(yes), list(no))


def While(condition, body):
    return ("while", condition, list(body))


def Call(name):
    return ("call", name)


def Fail():
    return ("fail",)


def Return():
    return ("return",)


def Assert(condition):
    return If(condition, (), [Fail()])


def Pick(value, cases, default=None):
    result = [Fail()] if default is None else list(default)
    for constant, body in reversed(list(cases)):
        result = [If(EQ(value, constant), body, result)]
    return result


def numeric_scalar_count(value):
    if isinstance(value, torch.Tensor):
        return value.numel()
    if isinstance(value, (int, float, bool)):
        return 1
    if isinstance(value, dict):
        return sum(numeric_scalar_count(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(numeric_scalar_count(v) for v in value)
    return 0


def numeric_storage_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, (int, float, bool)):
        # Canonical accounting representation for diagnostic scalars.
        return 8
    if isinstance(value, dict):
        return sum(numeric_storage_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(numeric_storage_bytes(v) for v in value)
    return 0


# ================================================================
# Constructor-only compiler
# ================================================================

class Synthesis:
    def __init__(self):
        self.registers = {}
        self.arrays = {}
        self.D = 0
        self.M = 0
        self.read_names = []
        self.states = []
        self.edges = []
        self.guards = []
        self.guard_index = {}
        self.functions = {}
        self.function_info = {}

        self.fail_state = self.new_state()
        self.end_state = self.new_state()
        self.edge(self.fail_state, self.fail_state, emit=expr(256))
        self.edge(self.end_state, self.end_state, emit=expr(256))

    def v(self, name):
        if name not in self.registers:
            self.registers[name] = self.D
            self.D += 1
        return E({("r", self.registers[name]): 1})

    def array(self, name, size):
        self.arrays[name] = (self.M, int(size))
        self.M += int(size)

    def read(self, name):
        if name not in self.read_names:
            self.read_names.append(name)
        self.v("ip" if name == "raw" else "ix")
        return E({("a", name): 1})

    def new_state(self):
        result = len(self.states)
        self.states.append([])
        return result

    def guard(self, kind, difference):
        difference = expr(difference)
        cleaned = tuple(sorted(
            (k, float(v)) for k, v in difference.terms.items() if v != 0
        ))
        key = (kind, cleaned, difference.bias)
        if key not in self.guard_index:
            self.guard_index[key] = len(self.guards)
            self.guards.append((kind, difference))
        return self.guard_index[key]

    def edge(self, source, target, guard=None, truth=True,
             updates=(), writes=(), emit=None):
        index = len(self.edges)
        self.edges.append({
            "source": source,
            "target": target,
            "guard": guard,
            "truth": truth,
            "updates": list(updates),
            "writes": list(writes),
            "emit": emit,
        })
        self.states[source].append(index)

    def condition(self, condition, yes, no):
        kind = condition[0]
        if kind == "not":
            return self.condition(condition[1], no, yes)
        if kind == "and":
            entry = yes
            for c in reversed(condition[1]):
                entry = self.condition(c, entry, no)
            return entry
        if kind == "or":
            entry = no
            for c in reversed(condition[1]):
                entry = self.condition(c, yes, entry)
            return entry

        state = self.new_state()
        guard = self.guard(kind, condition[1])
        self.edge(state, yes, guard=guard, truth=True)
        self.edge(state, no, guard=guard, truth=False)
        return state

    def block(self, statements, continuation, return_state=None):
        entry = continuation
        for statement in reversed(list(statements)):
            operation = statement[0]

            if operation == "fail":
                entry = self.fail_state
                continue
            if operation == "return":
                if return_state is None:
                    raise ValueError("Return outside function")
                entry = return_state
                continue
            if operation == "if":
                yes = self.block(statement[2], entry, return_state)
                no = self.block(statement[3], entry, return_state)
                entry = self.condition(statement[1], yes, no)
                continue
            if operation == "while":
                loop = self.new_state()
                body = self.block(statement[2], loop, return_state)
                test = self.condition(statement[1], body, entry)
                self.edge(loop, test)
                entry = loop
                continue
            if operation == "text":
                for character in reversed(statement[1]):
                    state = self.new_state()
                    self.edge(state, entry, emit=expr(ord(character)))
                    entry = state
                continue

            state = self.new_state()

            if operation == "byte":
                self.edge(state, entry, emit=statement[1])

            elif operation == "set":
                updates = []
                for name, value in statement[1].items():
                    self.v(name)
                    updates.append((self.registers[name], expr(value)))
                self.edge(state, entry, updates=updates)

            elif operation == "store":
                writes = []
                for name, value in statement[1].items():
                    base, _ = self.arrays[name]
                    writes.append((self.v("ix") + base, expr(value)))
                self.edge(state, entry, writes=writes)

            elif operation == "call":
                info = self.function_info[statement[1]]
                token = len(info["returns"]) + 1
                info["returns"].append((token, entry))
                self.edge(
                    state, info["entry"],
                    updates=[(info["return_register"], expr(token))],
                )
            else:
                raise ValueError("Unknown constructor statement")

            entry = state
        return entry

    def compile(self, main):
        for name in self.functions:
            self.v("_return_" + name)
            self.function_info[name] = {
                "entry": self.new_state(),
                "exit": self.new_state(),
                "return_register": self.registers["_return_" + name],
                "returns": [],
            }

        for name, body in self.functions.items():
            info = self.function_info[name]
            body_entry = self.block(body, info["exit"], info["exit"])
            self.edge(info["entry"], body_entry)

        start = self.block(main, self.end_state)

        for info in self.function_info.values():
            ret = E({("r", info["return_register"]): 1})
            for token, target in info["returns"]:
                guard = self.guard("eq", ret - token)
                self.edge(info["exit"], target, guard=guard)

        return start

    def materialize(self, start, capacity, output_limit, tick_limit):
        read_index = {name: i for i, name in enumerate(self.read_names)}

        update_units = []
        write_units = []
        emit_units = []
        K = 0
        W = max(1, max(len(e["writes"]) for e in self.edges))

        for t, edge in enumerate(self.edges):
            for destination, value in edge["updates"]:
                update_units.append((t, destination, value, K, K + 1))
                K += 2
            for head, (address, value) in enumerate(edge["writes"]):
                write_units.append((t, head, address, value, K, K + 1))
                K += 2
            value = edge["emit"]
            if value is not None and value.terms:
                emit_units.append((t, value, K))
                K += 1

        D, P, M = self.D, len(self.states), self.M
        H, G, T, V = len(self.read_names), len(self.guards), len(self.edges), 258
        S = D + P
        X = S + H
        dims = (capacity + 1, D, P, M, H, G, T, K, W, V)
        shapes = architecture_shapes(dims)

        parameter_count = M + sum(no * (ni + 1) for _, ni, no in shapes)

        # Reserve room for all numerical metadata before allocation.
        if parameter_count + 10000 > 32_000_000:
            raise ValueError(
                "Parameter cap exceeded; no silent capacity reduction: "
                + str(parameter_count)
            )

        model = NumericMemoryRNN(dims)
        BOUND = 131072.0

        def add(layer, row, expression, read_offset=None, scale=1.0):
            expression = expr(expression)
            layer.bias[row] += scale * expression.bias
            for key, coefficient in expression.terms.items():
                coefficient *= scale
                if key[0] == "r":
                    layer.weight[row, key[1]] += coefficient
                else:
                    if read_offset is None:
                        raise ValueError("Read feature unavailable")
                    layer.weight[
                        row, read_offset + read_index[key[1]]
                    ] += coefficient

        # Initial state and input storage.
        raw_base, raw_size = self.arrays["raw"]
        assert raw_size == capacity
        for i in range(capacity):
            model.seed_m.weight[raw_base + i, i] = 1
        model.seed_s.weight[self.registers["length"], capacity] = 1
        model.seed_s.bias[D + start] = 1
        model.positions.copy_(torch.arange(M, dtype=torch.float32))

        # Read-head numerical addresses.
        for name, head in read_index.items():
            base, _ = self.arrays[name]
            address_register = self.registers[
                "ip" if name == "raw" else "ix"
            ]
            model.query.weight[head, address_register] = 1
            model.query.bias[head] = base

        # Shared read kernel: integer address equality and value selection.
        # Input fields: old_value, position, query.
        model.r1.weight[0, 2] = 1
        model.r1.weight[0, 1] = -1
        model.r1.weight[1, 1] = 1
        model.r1.weight[1, 2] = -1
        model.r1.weight[2, 0] = 1

        model.r2.bias[0] = 1
        model.r2.weight[0, 0] = -1
        model.r2.weight[0, 1] = -1
        model.r2.weight[1, 2] = 1

        model.r3.weight[0, 0] = BOUND
        model.r3.weight[0, 1] = 1
        model.r3.bias[0] = -BOUND
        model.rpool.weight.fill_(1)

        # Integer comparison features.
        for g, (kind, difference) in enumerate(self.guards):
            if kind == "eq":
                add(model.c1, 2 * g, difference, S)
                add(model.c1, 2 * g + 1, difference, S, -1)
                model.c2.bias[g] = 1
                model.c2.weight[g, 2 * g] = -1
                model.c2.weight[g, 2 * g + 1] = -1
            elif kind == "ge":
                add(model.c1, 2 * g, difference + 1, S)
                add(model.c1, 2 * g + 1, difference, S)
                model.c2.weight[g, 2 * g] = 1
                model.c2.weight[g, 2 * g + 1] = -1
            else:
                raise ValueError("Unknown comparison")

        # Neural control transitions.
        for t, edge in enumerate(self.edges):
            model.c3.weight[t, D + edge["source"]] = 1
            if edge["guard"] is not None:
                if edge["truth"]:
                    model.c3.weight[t, X + edge["guard"]] = 1
                    model.c3.bias[t] = -1
                else:
                    model.c3.weight[t, X + edge["guard"]] = -1

        # Scalar-register updates.
        for t, destination, value, positive, negative in update_units:
            old = E({("r", destination): 1})
            add(model.c4, positive, value - old, S)
            add(model.c4, negative, value - old, S, -1)
            for row in (positive, negative):
                model.c4.weight[row, X + t] += BOUND
                model.c4.bias[row] -= BOUND
            model.delta.weight[destination, positive] += 1
            model.delta.weight[destination, negative] -= 1

        # Numerical memory-write requests.
        for t, head, address, value, ar, vr in write_units:
            add(model.c4, ar, address, S)
            add(model.c4, vr, value, S)
            for row in (ar, vr):
                model.c4.weight[row, X + t] += BOUND
                model.c4.bias[row] -= BOUND

            model.writes.weight[3 * head, t] += 1
            model.writes.weight[3 * head + 1, T + ar] += 1
            model.writes.weight[3 * head + 2, T + vr] += 1

        # Neural byte emission.
        for t, value, row in emit_units:
            add(model.c4, row, 257 - value, S)
            model.c4.weight[row, X + t] += BOUND
            model.c4.bias[row] -= BOUND
            model.emit_g.weight[0, row] = -1

        model.emit_f.bias[0] = 257
        for t, edge in enumerate(self.edges):
            model.control.weight[edge["target"], t] = 1
            value = edge["emit"]
            if value is not None and not value.terms:
                model.emit_f.weight[0, t] = -(257 - value.bias)

        # Shared write kernel.
        # Input: old, position, enabled, address, proposed_value.
        model.w1.weight[0, 3] = 1
        model.w1.weight[0, 1] = -1
        model.w1.weight[1, 1] = 1
        model.w1.weight[1, 3] = -1
        model.w1.weight[2, 2] = 1
        model.w1.weight[3, 0] = 1
        model.w1.weight[4, 4] = 1

        model.w2.weight[0, 2] = 1
        model.w2.weight[0, 0] = -1
        model.w2.weight[0, 1] = -1
        model.w2.weight[1, 3] = 1
        model.w2.weight[2, 4] = 1

        model.w3.weight[0, 0] = BOUND
        model.w3.weight[0, 1] = -1
        model.w3.weight[0, 2] = 1
        model.w3.bias[0] = -BOUND

        model.w3.weight[1, 0] = BOUND
        model.w3.weight[1, 1] = 1
        model.w3.weight[1, 2] = -1
        model.w3.bias[1] = -BOUND

        model.w4.weight[0, 0] = 1
        model.w4.weight[0, 1] = -1
        model.wpool.weight.fill_(1)

        # Fixed byte/EOS/blank readout, represented by counted weights.
        for k in range(V):
            model.head1.weight[2 * k, 0] = 1
            model.head1.bias[2 * k] = -k
            model.head1.weight[2 * k + 1, 0] = -1
            model.head1.bias[2 * k + 1] = k
            model.head2.weight[k, 2 * k] = -1
            model.head2.weight[k, 2 * k + 1] = -1

        model.eval()
        actual = sum(q.numel() for q in model.parameters())
        assert actual == parameter_count

        # Structural dependency description; never interpreted at runtime.
        # Modules 0..22 follow architecture_shapes.
        # 23=state input, 24=memory input, 25=positions, 26=encoded input.
        # 27..31 are output/initialization terminals.
        graph_edges = torch.tensor([
            [26, 0], [26, 1], [23, 2],
            [24, 3], [25, 3], [2, 3],
            [3, 4], [4, 5], [5, 6],
            [23, 7], [6, 7], [7, 8],
            [23, 9], [6, 9], [8, 9],
            [23, 10], [6, 10], [9, 10],
            [10, 11], [9, 12], [9, 13], [10, 14],
            [9, 15], [10, 15],
            [24, 16], [25, 16], [15, 16],
            [16, 17], [17, 18], [18, 19], [19, 20],
            [13, 21], [14, 21], [21, 22],
            [11, 27], [12, 27], [23, 27],
            [20, 28], [24, 28], [22, 29],
            [0, 30], [1, 31],
        ], dtype=torch.int64)

        metadata = {
            "candidate": "chemxrg_neural_v3",
            "dimensions": torch.tensor(dims, dtype=torch.int64),
            "layer_shapes": torch.tensor(
                [(ni, no) for _, ni, no in shapes], dtype=torch.int64
            ),
            "graph_edges": graph_edges,
            "protocol": torch.tensor(
                [capacity, output_limit, tick_limit, 256, 257, 0],
                dtype=torch.int64,
            ),
            "effective_scalar_parameters": actual,
            "expanded_dense_scalar_parameters": actual,
            "dense_weight_entries": sum(
                m.weight.numel()
                for m in model.modules() if isinstance(m, Dense)
            ),
            "bias_entries": sum(
                m.bias.numel()
                for m in model.modules() if isinstance(m, Dense)
            ),
            "coordinate_parameter_entries": M,
            "nonzero_scalar_parameters": sum(
                int(torch.count_nonzero(q).item())
                for q in model.parameters()
            ),
            "float32_parameter_bytes": 4 * actual,
            "persistent_state_float32_bytes_per_sample": 4 * (S + M),
            "control_states": P,
            "transitions": T,
            "scalar_registers": D,
            "memory_cells": M,
            "read_heads": H,
            "write_heads": W,
            "tested": False,
        }
        return model, metadata


# ================================================================
# Constructor-only chemical strategy
# ================================================================

def build_model(*, capacity_bytes=512, atoms_per_side=32):
    if type(capacity_bytes) is not int or type(atoms_per_side) is not int:
        raise TypeError("capacity_bytes and atoms_per_side must be Python ints")
    if (capacity_bytes, atoms_per_side) not in (
        (128, 8), (256, 16), (512, 32), (1024, 64),
    ):
        raise ValueError("Unsupported prospective capacity/atom-count pair")

    CAPACITY = capacity_bytes
    N = atoms_per_side
    RINGS = 100
    OUTPUT_LIMIT = 32768
    TICK_LIMIT = 2000000
    MAX_MAP = 9999

    symbols = (
        "B", "Br", "C", "Cl", "F", "H", "I", "K", "N",
        "Na", "O", "P", "S", "Si", "U", "V", "W", "Y",
    )
    EI = {symbol: i for i, symbol in enumerate(symbols)}
    C_INDEX, H_INDEX = EI["C"], EI["H"]
    ELEMENTS = len(symbols)

    p = Synthesis()
    p.array("raw", CAPACITY)
    for name in (
        "elem", "map", "rank", "hydrogen", "charge", "component", "aromatic"
    ):
        p.array(name, 2 * N)
    p.array("edge", 2 * N * N)
    p.array("stack_atom", N)
    p.array("stack_count", N)
    for name in ("ring_atom", "ring_order", "ring_used"):
        p.array(name, RINGS)
    p.array("counts", ELEMENTS)
    p.array("mate", N)
    p.array("seen", N)
    for name in ("need", "match", "dfs_u", "dfs_last"):
        p.array(name, N)

    v, r = p.v, p.read
    v("length")
    v("ip")
    v("ix")
    ch = r("raw")
    f = p.functions

    # ---------- Numerical and symbol output ----------

    number_body = [
        Assert(BETWEEN(v("num_arg"), 0, MAX_MAP)),
        Set(num_lead=0),
    ]
    for divisor in (1000, 100, 10):
        number_body += [
            Set(num_digit=0),
            While(GE(v("num_arg"), divisor), [
                Set(num_arg=v("num_arg") - divisor,
                    num_digit=v("num_digit") + 1),
            ]),
            If(OR(GT(v("num_digit"), 0), EQ(v("num_lead"), 1)), [
                Byte(48 + v("num_digit")), Set(num_lead=1),
            ]),
        ]
    number_body += [Byte(48 + v("num_arg"))]
    f["number"] = number_body

    f["symbol"] = Pick(
        v("sym_arg"),
        [(i, [Text(s)]) for i, s in enumerate(symbols)],
    )
    f["id"] = [
        Set(ix=v("id_arg")),
        Set(sym_arg=r("elem"), id_map=r("map")),
        If(EQ(v("id_map"), 0), [
            Text("unmapped_"), Set(num_arg=v("id_arg") + 1), Call("number"),
        ], [
            Call("symbol"),
            Set(num_arg=v("id_map")), Call("number"),
        ]),
    ]
    f["signed_charge"] = [
        If(LT(v("charge_arg"), 4), [
            Text("-"), Set(num_arg=4 - v("charge_arg")),
        ], [
            Set(num_arg=v("charge_arg") - 4),
        ]),
        Call("number"),
    ]
    f["bond_type"] = Pick(v("bo"), [
        (1, [Text("single")]),
        (2, [Text("double")]),
        (3, [Text("triple")]),
    ])

    # ---------- Parsing ----------

    f["rings_closed"] = [
        Set(ring_check=0),
        While(LT(v("ring_check"), RINGS), [
            Set(ix=v("ring_check")),
            Assert(EQ(r("ring_used"), 0)),
            Set(ring_check=v("ring_check") + 1),
        ]),
    ]

    f["link"] = [
        Assert(NE(v("lu"), v("lv"))),
        Set(ix=N * v("side") + v("lu")),
        Set(link_au=r("aromatic")),
        Set(ix=N * v("side") + v("lv")),
        Set(link_av=r("aromatic")),
        If(EQ(v("lo"), 0), [
            If(AND(EQ(v("link_au"), 1), EQ(v("link_av"), 1)), [
                Set(lo=4),
            ], [
                Set(lo=1),
            ]),
        ]),
        If(EQ(v("lo"), 4), [
            Assert(AND(EQ(v("link_au"), 1), EQ(v("link_av"), 1))),
        ]),
        Set(ix=N * N * v("side") + N * v("lu") + v("lv")),
        Assert(EQ(r("edge"), 0)),
        Store(edge=v("lo")),
        Set(ix=N * N * v("side") + N * v("lv") + v("lu")),
        Assert(EQ(r("edge"), 0)),
        Store(edge=v("lo")),
    ]

    element_codes = [
        ord(s[0]) + (256 * ord(s[1]) if len(s) == 2 else 0)
        for s in symbols
    ]

    f["parse_atom"] = [
        Assert(LT(v("n"), N)),
        If(EQ(v("cur"), 0), [Assert(EQ(v("pending"), 0))]),
        Set(ip=v("ip") + 1, ah=0, aq=4, amap=0, md=0, aa=0),
        If(OR(*(EQ(ch, ord(c)) for c in "bcnops")), [
            Set(symbol_code=ch - 32, aa=1, ip=v("ip") + 1),
        ], [
            Assert(OR(*(EQ(ch, ord(c)) for c in "BCFHIKNOPSUVWY"))),
            Set(symbol_code=ch, ip=v("ip") + 1),
            If(OR(*(EQ(ch, ord(c)) for c in "ailr")), [
                Set(symbol_code=v("symbol_code") + 256 * ch,
                    ip=v("ip") + 1),
            ]),
        ]),
        *Pick(v("symbol_code"), [
            (code, [Set(ae=i)]) for i, code in enumerate(element_codes)
        ]),
        If(EQ(ch, ord("H")), [
            Set(ah=1, ip=v("ip") + 1),
            If(BETWEEN(ch, 48, 57), [
                Set(ah=ch - 48, ip=v("ip") + 1),
            ]),
        ]),
        If(OR(EQ(ch, ord("+")), EQ(ch, ord("-"))), [
            If(EQ(ch, ord("+")), [
                Set(aq=5, charge_positive=1, ip=v("ip") + 1),
            ], [
                Set(aq=3, charge_positive=0, ip=v("ip") + 1),
            ]),
            If(BETWEEN(ch, 49, 51), [
                If(EQ(v("charge_positive"), 1), [
                    Set(aq=4 + ch - 48, ip=v("ip") + 1),
                ], [
                    Set(aq=4 - (ch - 48), ip=v("ip") + 1),
                ]),
            ]),
        ]),
        If(EQ(ch, ord(":")), [
            Set(ip=v("ip") + 1),
            Assert(BETWEEN(ch, 49, 57)),
            Set(amap=ch - 48, md=1, ip=v("ip") + 1),
            While(BETWEEN(ch, 48, 57), [
                Assert(LT(v("md"), 4)),
                Set(amap=10 * v("amap") + ch - 48,
                    md=v("md") + 1, ip=v("ip") + 1),
            ]),
            Set(atom_rank=v("amap")),
        ], [
            Assert(EQ(v("side"), 0)),
            Set(atom_rank=MAX_MAP + v("n") + 1,
                unmapped_count=v("unmapped_count") + 1),
        ]),
        Assert(EQ(ch, ord("]"))),
        Set(ip=v("ip") + 1, ix=N * v("side") + v("n")),
        Store(
            elem=v("ae"), map=v("amap"), rank=v("atom_rank"), hydrogen=v("ah"),
            charge=v("aq"), component=v("comp"), aromatic=v("aa"),
        ),
        If(GT(v("cur"), 0), [
            Set(lu=v("cur") - 1, lv=v("n"), lo=v("pending")),
            Call("link"),
        ]),
        Set(cur=v("n") + 1, n=v("n") + 1, pending=0),
    ]

    f["parse_ring"] = [
        Assert(GT(v("cur"), 0)),
        If(EQ(ch, ord("%")), [
            Set(ip=v("ip") + 1),
            Assert(BETWEEN(ch, 49, 57)),
            Set(ring_id=10 * (ch - 48), ip=v("ip") + 1),
            Assert(BETWEEN(ch, 48, 57)),
            Set(ring_id=v("ring_id") + ch - 48, ip=v("ip") + 1),
        ], [
            Assert(BETWEEN(ch, 48, 57)),
            Set(ring_id=ch - 48, ip=v("ip") + 1),
        ]),
        Set(ix=v("ring_id")),
        If(EQ(r("ring_used"), 0), [
            Store(ring_atom=v("cur"), ring_order=v("pending"),
                  ring_used=1),
        ], [
            Set(lu=r("ring_atom") - 1, lv=v("cur") - 1,
                lo=r("ring_order")),
            If(GT(v("pending"), 0), [
                If(GT(v("lo"), 0), [
                    Assert(EQ(v("lo"), v("pending"))),
                ], [
                    Set(lo=v("pending")),
                ]),
            ]),
            Store(ring_atom=0, ring_order=0, ring_used=0),
            Call("link"),
        ]),
        Set(pending=0),
    ]

    f["validate_maps"] = [
        Assert(AND(GT(v("nP"), 0), EQ(v("nR") - v("unmapped_count"), v("nP")))),
        Set(vi=0),
        While(LT(v("vi"), v("nR")), [
            Set(ix=v("vi")), Set(vm=r("map"), ve=r("elem")),
            If(GT(v("vm"), 0), [
                Set(found=0, vj=0),
                While(LT(v("vj"), v("nP")), [
                    Set(ix=N + v("vj")),
                    If(EQ(r("map"), v("vm")), [
                        Assert(AND(EQ(r("elem"), v("ve")), EQ(v("found"), 0))),
                        Set(ix=v("vj")), Assert(EQ(r("seen"), 0)), Store(seen=1),
                        Set(found=1, matched=v("vj")),
                    ]),
                    Set(vj=v("vj") + 1),
                ]),
                Assert(EQ(v("found"), 1)),
                Set(ix=v("vi")), Store(mate=v("matched")),
            ]),
            Set(vi=v("vi") + 1),
        ]),
    ]

    # ---------- Aromatic Kekule construction ----------
    #
    # Aromatic edges are temporarily encoded by numerical value 4.
    # Targets by formal charge (-1 / 0 / +1), in bond-order units:
    # B: 4/3/2; C: 3/4/3; N: 2/3/4; O: 1/2/3;
    # P: (2,4,6)/(3,5)/4; S: (1,3,5)/(2,4,6)/(3,5).
    # Use the lowest compatible target; count aromatic edges as singles,
    # fixed bonds (including mapped H), and stated H; demand must be 0/1.
    #
    # Backtracking finds a matching covering all degree-one demands.
    # Both vertex and partner choice are ordered by map number.

    aromatic_targets = [
        (EI["B"], [Set(k_target=7 - v("k_q"))]),
        (EI["C"], [
            Set(k_target=4),
            If(NE(v("k_q"), 4), [Set(k_target=3)]),
        ]),
        (EI["N"], [Set(k_target=v("k_q") - 1)]),
        (EI["O"], [Set(k_target=v("k_q") - 2)]),
        (EI["P"], [Set(k_target=v("k_q") - 1, k_max=9 - v("k_q"))]),
        (EI["S"], [
            Set(k_target=v("k_q") - 2, k_max=5),
            If(EQ(v("k_q"), 4), [Set(k_max=6)]),
        ]),
    ]

    f["kekule"] = [
        If(EQ(v("ks"), 0), [Set(kn=v("nR"))], [Set(kn=v("nP"))]),
        Set(ki=0),
        While(LT(v("ki"), v("kn")), [
            Set(ix=N * v("ks") + v("ki")),
            Set(k_ar=r("aromatic"), k_h=r("hydrogen"),
                k_q=r("charge"), k_e=r("elem")),
            If(EQ(v("k_ar"), 1), [
                Assert(BETWEEN(v("k_q"), 3, 5)),
                *Pick(v("k_e"), aromatic_targets),
                Set(k_sum=v("k_h"), kj=0),
                While(LT(v("kj"), v("kn")), [
                    Set(ix=N * N * v("ks") + N * v("ki") + v("kj")),
                    If(EQ(r("edge"), 4), [
                        Set(k_sum=v("k_sum") + 1),
                    ], [
                        Set(k_sum=v("k_sum") + r("edge")),
                    ]),
                    Set(kj=v("kj") + 1),
                ]),
                If(OR(EQ(v("k_e"), EI["P"]), EQ(v("k_e"), EI["S"])), [
                    While(AND(GT(v("k_sum"), v("k_target")),
                              LT(v("k_target"), v("k_max"))), [
                        Set(k_target=v("k_target") + 2),
                    ]),
                ]),
                Assert(BETWEEN(v("k_target") - v("k_sum"), 0, 1)),
                Set(k_demand=v("k_target") - v("k_sum")),
            ], [
                Set(k_demand=0),
            ]),
            Set(ix=v("ki")),
            Store(need=v("k_demand"), match=0),
            Set(ki=v("ki") + 1),
        ]),

        Set(k_depth=0, k_mode=0, k_solved=0),
        While(EQ(v("k_solved"), 0), [
            If(EQ(v("k_mode"), 0), [
                Set(k_best_u=0, k_best_map=MAX_MAP + N + 1, ki=0),
                While(LT(v("ki"), v("kn")), [
                    Set(ix=v("ki")),
                    If(AND(EQ(r("need"), 1), EQ(r("match"), 0)), [
                        Set(ix=N * v("ks") + v("ki")),
                        If(LT(r("rank"), v("k_best_map")), [
                            Set(k_best_map=r("rank"), k_best_u=v("ki") + 1),
                        ]),
                    ]),
                    Set(ki=v("ki") + 1),
                ]),
                If(EQ(v("k_best_u"), 0), [
                    Set(k_solved=1),
                ], [
                    Assert(LT(v("k_depth"), N)),
                    Set(ku=v("k_best_u") - 1, ix=v("k_depth")),
                    Store(dfs_u=v("ku"), dfs_last=0),
                    Set(k_mode=1),
                ]),
            ], [
                Set(ix=v("k_depth")),
                Set(ku=r("dfs_u"), k_last=r("dfs_last")),
                Set(k_best_v=0, k_best_map=MAX_MAP + N + 1, kj=0),

                While(LT(v("kj"), v("kn")), [
                    Set(ix=v("kj")),
                    If(AND(EQ(r("need"), 1), EQ(r("match"), 0)), [
                        Set(ix=N * v("ks") + v("kj")),
                        Set(k_candidate_map=r("rank")),
                        If(AND(GT(v("k_candidate_map"), v("k_last")),
                               LT(v("k_candidate_map"), v("k_best_map"))), [
                            Set(ix=N * N * v("ks") + N * v("ku") + v("kj")),
                            If(EQ(r("edge"), 4), [
                                Set(k_best_v=v("kj") + 1,
                                    k_best_map=v("k_candidate_map")),
                            ]),
                        ]),
                    ]),
                    Set(kj=v("kj") + 1),
                ]),

                If(GT(v("k_best_v"), 0), [
                    Set(ix=v("k_depth")),
                    Store(dfs_last=v("k_best_map")),
                    Set(ix=v("ku")), Store(match=v("k_best_v")),
                    Set(ix=v("k_best_v") - 1), Store(match=v("ku") + 1),
                    Set(k_depth=v("k_depth") + 1, k_mode=0),
                ], [
                    Assert(GT(v("k_depth"), 0)),
                    Set(k_depth=v("k_depth") - 1),
                    Set(ix=v("k_depth")), Set(ku=r("dfs_u")),
                    Set(ix=v("ku")), Set(kv=r("match") - 1),
                    Store(match=0),
                    Set(ix=v("kv")), Store(match=0),
                    Set(k_mode=1),
                ]),
            ]),
        ]),

        Set(ki=0),
        While(LT(v("ki"), v("kn")), [
            Set(ix=v("ki")), Set(k_partner=r("match"), kj=0),
            While(LT(v("kj"), v("kn")), [
                Set(ix=N * N * v("ks") + N * v("ki") + v("kj")),
                If(EQ(r("edge"), 4), [
                    If(EQ(v("k_partner"), v("kj") + 1), [
                        Store(edge=2),
                    ], [
                        Store(edge=1),
                    ]),
                ]),
                Set(kj=v("kj") + 1),
            ]),
            Set(ki=v("ki") + 1),
        ]),
    ]

    # ---------- Formula calculation and formatting ----------

    f["calculate_formula"] = [
        Set(fk=0),
        While(LT(v("fk"), ELEMENTS), [
            Set(ix=v("fk")), Store(counts=0), Set(fk=v("fk") + 1),
        ]),
        If(EQ(v("fs"), 0), [Set(fn=v("nR"))], [Set(fn=v("nP"))]),
        Set(fi=0, fq_sum=0, f_atoms=0),
        While(LT(v("fi"), v("fn")), [
            Set(ix=N * v("fs") + v("fi")),
            If(EQ(r("component"), v("fc")), [
                Set(fe=r("elem"), fh=r("hydrogen"),
                    fq_sum=v("fq_sum") + r("charge"),
                    f_atoms=v("f_atoms") + 1),
                Set(ix=v("fe")), Store(counts=r("counts") + 1),
                Set(ix=H_INDEX), Store(counts=r("counts") + v("fh")),
            ]),
            Set(fi=v("fi") + 1),
        ]),
        Assert(GT(v("f_atoms"), 0)),
        If(GE(v("fq_sum"), 4 * v("f_atoms")), [
            Set(fq_mag=v("fq_sum") - 4 * v("f_atoms"), fq_neg=0),
        ], [
            Set(fq_mag=4 * v("f_atoms") - v("fq_sum"), fq_neg=1),
        ]),
    ]

    f["element_count"] = [
        Set(ix=v("ec_arg")), Set(ec_count=r("counts")),
        If(GT(v("ec_count"), 0), [
            Set(sym_arg=v("ec_arg")), Call("symbol"),
            If(GT(v("ec_count"), 1), [
                Set(num_arg=v("ec_count")), Call("number"),
            ]),
        ]),
    ]

    # General formatting rule: C, H, then all other symbols alphabetically.
    f["formula"] = [
        Set(ec_arg=C_INDEX), Call("element_count"),
        Set(ec_arg=H_INDEX), Call("element_count"),
        Set(pfk=0),
        While(LT(v("pfk"), ELEMENTS), [
            If(AND(NE(v("pfk"), C_INDEX), NE(v("pfk"), H_INDEX)), [
                Set(ec_arg=v("pfk")), Call("element_count"),
            ]),
            Set(pfk=v("pfk") + 1),
        ]),
    ]

    f["charged_formula"] = [
        Call("formula"),
        If(GT(v("fq_mag"), 0), [
            Text("^"),
            If(GT(v("fq_mag"), 1), [
                Set(num_arg=v("fq_mag")), Call("number"),
            ]),
            If(EQ(v("fq_neg"), 1), [Text("-")], [Text("+")]),
        ]),
    ]

    f["equation_side"] = [
        If(EQ(v("fs"), 0), [Set(eb=v("cR"))], [Set(eb=v("cP"))]),
        Set(ec=0),
        While(LT(v("ec"), v("eb")), [
            If(GT(v("ec"), 0), [Text(" + ")]),
            Set(fc=v("ec")),
            Call("calculate_formula"), Call("charged_formula"),
            Set(ec=v("ec") + 1),
        ]),
    ]

    f["terms"] = [
        Text("["),
        If(EQ(v("fs"), 0), [Set(tb=v("cR"))], [Set(tb=v("cP"))]),
        Set(tc=0),
        While(LT(v("tc"), v("tb")), [
            If(GT(v("tc"), 0), [Text(",")]),
            Set(fc=v("tc")), Call("calculate_formula"),
            If(EQ(v("fq_mag"), 0), [
                Text('"'), Call("formula"), Text('"'),
            ], [
                Text('{"formula":"'), Call("formula"),
                Text('","charge":'),
                If(EQ(v("fq_neg"), 1), [Text("-")]),
                Set(num_arg=v("fq_mag")), Call("number"), Text("}"),
            ]),
            Set(tc=v("tc") + 1),
        ]),
        Text("]"),
    ]

    # ---------- Initial world ----------

    f["atom_json"] = [
        Set(ix=v("id_arg")), Set(atom_q=r("charge")),
        Text('{"id":"'), Call("id"),
        Text('","symbol":"'),
        Set(ix=v("id_arg")), Set(sym_arg=r("elem")),
        Call("symbol"), Text('"'),
        If(NE(v("atom_q"), 4), [
            Text(',"formalCharge":'),
            Set(charge_arg=v("atom_q")), Call("signed_charge"),
        ]),
        Text("}"),
    ]

    f["bond_json"] = [
        Text('{"between":["'),
        Set(id_arg=v("bu")), Call("id"), Text('","'),
        Set(id_arg=v("bv")), Call("id"),
        Text('"],"order":'), Byte(48 + v("bo")),
        Text(',"type":"'), Call("bond_type"), Text('"}'),
    ]

    f["world"] = [
        Text("{"), Set(wc=0),
        While(LT(v("wc"), v("cR")), [
            If(GT(v("wc"), 0), [Text(",")]),
            Text('"reactant_'),
            Set(num_arg=v("wc") + 1), Call("number"),
            Text('":{"atoms":['),
            Set(wi=0, wfirst=1),
            While(LT(v("wi"), v("nR")), [
                Set(ix=v("wi")),
                If(EQ(r("component"), v("wc")), [
                    If(EQ(v("wfirst"), 0), [Text(",")]),
                    Set(wfirst=0, id_arg=v("wi")), Call("atom_json"),
                ]),
                Set(wi=v("wi") + 1),
            ]),
            Text('],"bonds":['),
            Set(wi=0, wfirst=1),
            While(LT(v("wi"), v("nR")), [
                Set(wj=v("wi") + 1),
                While(LT(v("wj"), v("nR")), [
                    Set(ix=v("wi")),
                    If(EQ(r("component"), v("wc")), [
                        Set(ix=N * v("wi") + v("wj")),
                        If(GT(r("edge"), 0), [
                            If(EQ(v("wfirst"), 0), [Text(",")]),
                            Set(wfirst=0, bu=v("wi"),
                                bv=v("wj"), bo=r("edge")),
                            Call("bond_json"),
                        ]),
                    ]),
                    Set(wj=v("wj") + 1),
                ]),
                Set(wi=v("wi") + 1),
            ]),
            Text('],"formula":"'),
            Set(fs=0, fc=v("wc")),
            Call("calculate_formula"), Call("charged_formula"),
            Text('"}'), Set(wc=v("wc") + 1),
        ]),
        Text("}"),
    ]

    # ---------- Net edits and final regrouping ----------

    f["comma"] = [
        If(EQ(v("action_first"), 0), [Text(",")]),
        Set(action_first=0),
    ]

    break_action = [
        Call("comma"), Text('{"break":"'),
        Set(id_arg=v("ei")), Call("id"), Text("-"),
        Set(id_arg=v("ej")), Call("id"), Text('"}'),
    ]
    order_action = [
        Call("comma"), Text('{"order":"'),
        Set(id_arg=v("ei")), Call("id"), Text("-"),
        Set(id_arg=v("ej")), Call("id"),
        Text('","to":'), Byte(48 + v("po")),
        Text(',"type":"'), Set(bo=v("po")),
        Call("bond_type"), Text('"}'),
    ]
    form_action = [
        Call("comma"), Text('{"form":'),
        Set(bu=v("ei"), bv=v("ej"), bo=v("po")),
        Call("bond_json"), Text("}"),
    ]

    f["edits"] = [
        Set(phase=0),
        While(LT(v("phase"), 3), [
            Set(ei=0),
            While(LT(v("ei"), v("nR")), [
                Set(ej=v("ei") + 1),
                While(LT(v("ej"), v("nR")), [
                    Set(ix=v("ei")), Set(pi=r("mate"), em_i=r("map")),
                    Set(ix=v("ej")), Set(pj=r("mate"), em_j=r("map")),
                    Set(ix=N * v("ei") + v("ej")), Set(ro=r("edge")),
                    If(AND(GT(v("em_i"), 0), GT(v("em_j"), 0)), [
                        Set(ix=N * N + N * v("pi") + v("pj")), Set(po=r("edge")),
                    ], [
                        If(AND(EQ(v("em_i"), 0), EQ(v("em_j"), 0)), [
                            Set(po=v("ro")),
                        ], [Set(po=0)]),
                    ]),
                    If(AND(EQ(v("phase"), 0),
                           GT(v("ro"), 0), EQ(v("po"), 0)),
                       break_action),
                    If(AND(EQ(v("phase"), 1),
                           GT(v("ro"), 0), GT(v("po"), 0),
                           NE(v("ro"), v("po"))),
                       order_action),
                    If(AND(EQ(v("phase"), 2),
                           EQ(v("ro"), 0), GT(v("po"), 0)),
                       form_action),
                    Set(ej=v("ej") + 1),
                ]),
                Set(ei=v("ei") + 1),
            ]),
            Set(phase=v("phase") + 1),
        ]),
        Set(ci=0),
        While(LT(v("ci"), v("nR")), [
            Set(ix=v("ci")),
            If(GT(r("map"), 0), [
                Set(old_q=r("charge"), cpi=r("mate")),
                Set(ix=N + v("cpi")), Set(new_q=r("charge")),
                If(NE(v("old_q"), v("new_q")), [
                    Call("comma"), Text('{"atom":"'),
                    Set(id_arg=v("ci")), Call("id"),
                    Text('","to":'),
                    Set(charge_arg=v("new_q")), Call("signed_charge"),
                    Text(',"type":"atom.set_formal_charge"}'),
                ]),
            ]),
            Set(ci=v("ci") + 1),
        ]),
    ]

    f["regroups"] = [
        Set(gc=0),
        While(LT(v("gc"), v("cP")), [
            Call("comma"), Text('{"as":"product_'),
            Set(num_arg=v("gc") + 1), Call("number"),
            Text('","formula":"'),
            Set(fs=1, fc=v("gc")),
            Call("calculate_formula"), Call("charged_formula"),
            Text('","regroup":['),
            Set(gi=0, gfirst=1),
            While(LT(v("gi"), v("nP")), [
                Set(ix=N + v("gi")),
                If(EQ(r("component"), v("gc")), [
                    If(EQ(v("gfirst"), 0), [Text(",")]),
                    Text('"'),
                    Set(gfirst=0, id_arg=N + v("gi")),
                    Call("id"), Text('"'),
                ]),
                Set(gi=v("gi") + 1),
            ]),
            Text("]}"), Set(gc=v("gc") + 1),
        ]),
    ]

    # ---------- Main neural control construction ----------

    arrow = [
        Assert(AND(EQ(v("side"), 0), EQ(v("depth"), 0),
                   EQ(v("pending"), 0), GT(v("cur"), 0))),
        Call("rings_closed"),
        Set(nR=v("n"), cR=v("comp") + 1, ip=v("ip") + 1),
        Assert(EQ(ch, ord(">"))),
        Set(ip=v("ip") + 1, side=1, n=0, cur=0,
            comp=0, depth=0, pending=0),
    ]
    dot = [
        Assert(AND(EQ(v("depth"), 0), EQ(v("pending"), 0),
                   GT(v("cur"), 0))),
        Call("rings_closed"),
        Set(cur=0, comp=v("comp") + 1, ip=v("ip") + 1),
    ]
    open_branch = [
        Assert(AND(GT(v("cur"), 0), EQ(v("pending"), 0),
                   LT(v("depth"), N))),
        Set(ix=v("depth")),
        Store(stack_atom=v("cur"), stack_count=v("n")),
        Set(depth=v("depth") + 1, ip=v("ip") + 1),
    ]
    close_branch = [
        Assert(AND(GT(v("depth"), 0), EQ(v("pending"), 0))),
        Set(depth=v("depth") - 1),
        Set(ix=v("depth")),
        Assert(GT(v("n"), r("stack_count"))),
        Set(cur=r("stack_atom"), ip=v("ip") + 1),
    ]

    dispatch = [
        (ord("["), [Call("parse_atom")]),
        (ord(">"), arrow),
        (ord("."), dot),
        (ord("("), open_branch),
        (ord(")"), close_branch),
        (ord("%"), [Call("parse_ring")]),
    ]
    for character, order in (("-", 1), ("=", 2), ("#", 3), (":", 4)):
        dispatch.append((ord(character), [
            Assert(AND(GT(v("cur"), 0), EQ(v("pending"), 0))),
            Set(pending=order, ip=v("ip") + 1),
        ]))

    main = [
        Assert(BETWEEN(v("length"), 1, CAPACITY)),
        Set(ip=0, side=0, n=0, cur=0, comp=0,
            depth=0, pending=0, parse_done=0, unmapped_count=0),
        While(EQ(v("parse_done"), 0), [
            If(EQ(v("ip"), v("length")), [
                Assert(AND(EQ(v("side"), 1), EQ(v("depth"), 0),
                           EQ(v("pending"), 0), GT(v("cur"), 0))),
                Call("rings_closed"),
                Set(nP=v("n"), cP=v("comp") + 1, parse_done=1),
            ], Pick(ch, dispatch, [
                If(BETWEEN(ch, 48, 57), [Call("parse_ring")], [Fail()]),
            ])),
        ]),
        Call("validate_maps"),
        Set(ks=0), Call("kekule"),
        Set(ks=1), Call("kekule"),

        Text('{"chemrxn":"'),
        Set(ip=0),
        While(LT(v("ip"), v("length")), [
            Byte(ch), Set(ip=v("ip") + 1),
        ]),
        Text(
            '","chemxrg":"2.1","compile":{"strict":true},'
            '"world":{"molecules":'
        ),
        Call("world"),
        Text('},"reaction":{"equation":"'),
        Set(fs=0), Call("equation_side"),
        Text(" -> "),
        Set(fs=1), Call("equation_side"),
        Text('","reactants":'),
        Set(fs=0), Call("terms"),
        Text(',"products":'),
        Set(fs=1), Call("terms"),
        Text(
            ',"timeline":[{"id":"net_change",'
            '"duration":"1800ms","actions":['
        ),
        Set(action_first=1),
        Call("edits"), Call("regroups"),
        Text("]}]}"),
        If(GT(v("unmapped_count"), 0), [
            Text(',"metadata":{"wsp_unmapped":{"profile":"observed-product-with-unmapped-context/1",'
                 '"residue_status":"unobserved","residue_policy":"retain_internal_bonds_and_charge_break_observed_connections",'
                 '"atom_ids":['),
            Set(meta_i=0, meta_first=1),
            While(LT(v("meta_i"), v("nR")), [
                Set(ix=v("meta_i")),
                If(EQ(r("map"), 0), [
                    If(EQ(v("meta_first"), 0), [Text(",")]),
                    Text('"'), Set(id_arg=v("meta_i"), meta_first=0), Call("id"), Text('"'),
                ]),
                Set(meta_i=v("meta_i") + 1),
            ]),
            Text("]}}"),
        ]),
        Text("}"),
    ]

    start = p.compile(main)
    model, metadata = p.materialize(
        start, CAPACITY, OUTPUT_LIMIT, TICK_LIMIT
    )

    metadata["candidate"] = "chemxrg_unmapped_context_v1"
    metadata["coverage"] = {
        "maximum_input_bytes": CAPACITY,
        "maximum_output_bytes": OUTPUT_LIMIT,
        "mapped_atoms_per_side": N,
        "maximum_map": MAX_MAP,
        "maximum_branch_depth": N,
        "ring_label_count": RINGS,
        "attached_hydrogen_annotation_maximum": 9,
        "atom_charge_minimum": -3,
        "atom_charge_maximum": 3,
        "neutral_aromatic_matching": True,
        "charged_aromatic_atoms": True,
        "aromatic_charge_minimum": -1,
        "aromatic_charge_maximum": 1,
        "silicon_atoms": True,
        "unmapped_reactant_context": True,
        "unobserved_residue_policy": "retain_internal_bonds_charge_break_observed_connections",
        "isotopes_and_stereochemistry": False,
        "automatic_hydrogen_inference": False,
    }

    # Placeholders count themselves as scalar metadata entries.
    metadata["numeric_metadata_scalars"] = 0
    metadata["canonical_numeric_metadata_bytes"] = 0
    metadata["total_counted_scalars"] = 0

    metadata["numeric_metadata_scalars"] = numeric_scalar_count(metadata)
    metadata["canonical_numeric_metadata_bytes"] = numeric_storage_bytes(metadata)
    metadata["total_counted_scalars"] = (
        metadata["expanded_dense_scalar_parameters"]
        + metadata["numeric_metadata_scalars"]
    )

    assert metadata["total_counted_scalars"] <= 32_000_000
    return model, metadata
