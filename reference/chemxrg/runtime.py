import torch
from torch import nn
from torch.nn import functional as F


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


def load_candidate(path="chemxrg_neural_v3.pt"):
    checkpoint = torch.load(
        path, map_location="cpu", weights_only=True
    )
    metadata = checkpoint["metadata"]
    model = NumericMemoryRNN(metadata["dimensions"].tolist())
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, metadata


@torch.inference_mode()
def generate(model, metadata, text):
    capacity, output_limit, tick_limit, eos, blank, padding = (
        int(x) for x in metadata["protocol"].tolist()
    )
    device = next(model.parameters()).device

    raw = text.encode("utf-8")
    values = list(raw[:capacity])
    values += [padding] * (capacity - len(values))

    encoded = torch.zeros(
        (1, capacity + 1), dtype=torch.float32, device=device
    )
    encoded[0, :capacity] = torch.tensor(
        values, dtype=torch.float32, device=device
    )
    encoded[0, capacity] = len(raw)

    state, memory = model.initialize(encoded)
    output = bytearray()

    for _ in range(tick_limit):
        state, memory, logits = model(state, memory)
        token = int(logits.argmax(dim=-1).item())

        if token == blank:
            continue

        if token == eos:
            if not output:
                raise ValueError(
                    "Neural rejection: unsupported input; count as failure."
                )
            return bytes(output).decode("utf-8", errors="strict")

        if len(output) >= output_limit:
            raise ValueError("Output limit exceeded; count as failure.")

        output.append(token)

    raise ValueError("Recurrent step limit exceeded; count as failure.")
