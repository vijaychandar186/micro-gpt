"""Core building blocks for a tiny dependency-free GPT implementation."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


class Value:
    """Scalar value in a computation graph with reverse-mode autodiff."""

    __slots__ = ("data", "grad", "_children", "_local_grads")

    def __init__(self, data: float, children=(), local_grads=()):
        self.data = data
        self.grad = 0.0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other):
        return Value(
            self.data**other,
            (self,),
            (other * self.data ** (other - 1),),
        )

    def log(self):
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def exp(self):
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def relu(self):
        return Value(max(0.0, self.data), (self,), (float(self.data > 0),))

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other**-1

    def __rtruediv__(self, other):
        return other * self**-1

    def backward(self):
        topo = []
        visited = set()

        def build_topo(node):
            if node not in visited:
                visited.add(node)
                for child in node._children:
                    build_topo(child)
                topo.append(node)

        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            for child, local_grad in zip(node._children, node._local_grads):
                child.grad += local_grad * node.grad


def build_vocab(docs: Sequence[str]) -> Tuple[List[str], int, int]:
    """Build sorted unique character set plus BOS token id and vocab size."""

    uchars = sorted(set("".join(docs)))
    bos = len(uchars)
    vocab_size = len(uchars) + 1
    return uchars, bos, vocab_size


def tokenize_document(doc: str, uchars: Sequence[str], bos: int) -> List[int]:
    """Encode a single document with BOS on both sides."""

    return [bos] + [uchars.index(ch) for ch in doc] + [bos]


def linear(x: Sequence[Value], w: Sequence[Sequence[Value]]) -> List[Value]:
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]


def softmax(logits: Sequence[Value]) -> List[Value]:
    max_val = max(v.data for v in logits)
    exps = [(v - max_val).exp() for v in logits]
    total = sum(exps)
    return [e / total for e in exps]


def rmsnorm(x: Sequence[Value]) -> List[Value]:
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def matrix(nout: int, nin: int, std: float = 0.08) -> List[List[Value]]:
    return [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]


@dataclass
class ModelConfig:
    n_layer: int = 1
    n_embd: int = 16
    block_size: int = 16
    n_head: int = 4

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


def init_state_dict(vocab_size: int, config: ModelConfig) -> Dict[str, List[List[Value]]]:
    state_dict: Dict[str, List[List[Value]]] = {
        "wte": matrix(vocab_size, config.n_embd),
        "wpe": matrix(config.block_size, config.n_embd),
        "lm_head": matrix(vocab_size, config.n_embd),
    }
    for i in range(config.n_layer):
        state_dict[f"layer{i}.attn_wq"] = matrix(config.n_embd, config.n_embd)
        state_dict[f"layer{i}.attn_wk"] = matrix(config.n_embd, config.n_embd)
        state_dict[f"layer{i}.attn_wv"] = matrix(config.n_embd, config.n_embd)
        state_dict[f"layer{i}.attn_wo"] = matrix(config.n_embd, config.n_embd)
        state_dict[f"layer{i}.mlp_fc1"] = matrix(4 * config.n_embd, config.n_embd)
        state_dict[f"layer{i}.mlp_fc2"] = matrix(config.n_embd, 4 * config.n_embd)
    return state_dict


def flatten_params(state_dict: Dict[str, List[List[Value]]]) -> List[Value]:
    return [p for mat in state_dict.values() for row in mat for p in row]
