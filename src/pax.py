# Pax -- JAX without the violence
# A simple, flax-like framework for working with JAX

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

import jax
import jax.numpy as jnp


class Layer(ABC):
    @abstractmethod
    def weights(self, key: jax.Array): ...

    @abstractmethod
    def state(self): ...

    @abstractmethod
    def func(self) -> Callable[[dict, dict, jax.Array], Tuple[jax.Array, dict]]:
        """returns (params, state, x, *, is_training, key) -> (y, new_state)"""
        ...


@dataclass(frozen=True)
class Dense(Layer):
    in_nodes: int
    out_nodes: int
    activation: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = None

    def __post_init__(self):
        # frozen dataclass hack: object.__setattr__
        if self.activation is None:
            object.__setattr__(self, "activation", lambda x: x)

    def weights(self, key) -> dict:
        k1, k2 = jax.random.split(key)
        w = jax.random.normal(k1, (self.in_nodes, self.out_nodes)) * jnp.sqrt(
            2.0 / self.in_nodes
        )  # kaiming init
        b = jnp.zeros((self.out_nodes,))
        return {"w": w, "b": b}

    def state(self) -> dict:
        return {}

    def func(self) -> Callable[[dict, dict, jax.Array], Tuple[jax.Array, dict]]:
        def apply(params, state, x, *, is_training, key):
            y = self.activation(x @ params["w"] + params["b"])
            return y, state

        return apply


@dataclass(frozen=True)
class Conv2D(Layer):
    size: int
    in_channels: int
    out_channels: int
    stride: int
    padding: str
    activation: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = None

    def __post_init__(self):
        # frozen dataclass hack: object.__setattr__
        if self.activation is None:
            object.__setattr__(self, "activation", lambda x: x)

    def weights(self, key) -> dict:
        k1, k2 = jax.random.split(key)
        std = jnp.sqrt(2 / (self.in_channels * self.size * self.size))
        w = std * jax.random.normal(k1, (self.out_channels, self.in_channels, self.size, self.size))
        b = jnp.zeros((self.out_channels,))  # one per out_channel
        return dict(w=w, b=b)

    def state(self) -> dict:
        return {}

    def func(self) -> Callable[[dict, dict, jax.Array], Tuple[jax.Array, dict]]:
        def apply(params, state, x, *, is_training, key):
            y = (
                jax.lax.conv(
                    x, params["w"], window_strides=(self.stride, self.stride), padding=self.padding
                )
                + params["b"][:, None, None]
            )
            y = self.activation(y)
            return y, state

        return apply


@dataclass(frozen=True)
class GlobalAvgPool(Layer):
    # feature_axes: tuple

    def weights(self, key):
        return {}

    def state(self):
        return {}

    def func(self) -> Callable[[dict, dict, jax.Array], Tuple[jax.Array, dict]]:
        def apply(params, state, x, *, is_training, key):
            return jnp.mean(x, axis=(2, 3), keepdims=True), state

        return apply


@dataclass(frozen=True)
class Flatten(Layer):
    def weights(self, key):
        return {}

    def state(self):
        return {}

    def func(self) -> Callable[[dict, dict, jax.Array], Tuple[jax.Array, dict]]:
        def apply(params, state, x, *, is_training, key):
            return x.reshape(x.shape[0], -1), {}

        return apply


@dataclass(frozen=True)
class BatchNorm(Layer):
    shape: tuple  # data tensor shape
    feature_axes: tuple  # feature axes for shape
    momentum: float = 0.1
    eps: float = 1e-5
    activation: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = None

    def __post_init__(self) -> dict:
        if self.activation is None:
            object.__setattr__(self, "activation", lambda x: x)

    def weights(self, key) -> dict:
        # k1, k2 = jax.random.key(key)
        gamma, beta = jnp.ones((1,) + self.shape), jnp.zeros((1,) + self.shape)
        return dict(gamma=gamma, beta=beta)

    def state(self) -> dict:
        rmean, rvar = (
            jnp.zeros((1,) + self.shape),
            jnp.ones((1,) + self.shape),
        )  # running mean and variance
        return dict(rmean=rmean, rvar=rvar)

    def func(self) -> Callable[[dict, dict, jax.Array], Tuple[jax.Array, dict]]:
        def apply(params, state, x, *, is_training, key):
            rmean, rvar = state["rmean"], state["rvar"]
            gamma, beta = params["gamma"], params["beta"]

            reduce_axes = (0,) + tuple(  # always include batch axis 0
                d + 1  # offset into full‑tensor indices
                for d in range(x.ndim - 1)  # iterate over data dims
                if d not in self.feature_axes  # exclude the feature dims
            )
            bnmean = jnp.mean(x, axis=reduce_axes, keepdims=True)
            bnvar = jnp.var(x, axis=reduce_axes, keepdims=True)
            if is_training:
                rmean = rmean * (1 - self.momentum) + bnmean * self.momentum
                rvar = rvar * (1 - self.momentum) + bnvar * self.momentum
            else:
                bnmean = rmean
                bnvar = rvar
            x = (x - bnmean) / jnp.sqrt(bnvar + self.eps)
            y = x * gamma + beta
            y = self.activation(y)
            return y, dict(rmean=rmean, rvar=rvar)

        return apply


@dataclass(frozen=True)
class LayerNorm(Layer):
    shape: tuple  # embedding shape
    eps: float = 1e-5

    def __post_init__(self):
        pass

    def weights(self, key) -> dict:
        gamma, beta = jnp.ones(self.shape), jnp.zeros(self.shape)
        return dict(gamma=gamma, beta=beta)

    def state(self) -> dict:
        return {}

    def func(self) -> Callable[[dict, dict, jax.Array], Tuple[jax.Array, dict]]:
        def apply(params, state, x, *, is_training, key):
            gamma, beta = params["gamma"], params["beta"]

            axes = tuple(range(x.ndim - len(self.shape), x.ndim))
            mean = jnp.mean(x, axis=axes, keepdims=True)
            var = jnp.var(x, axis=axes, keepdims=True)

            y = gamma * ((x - mean) / jnp.sqrt(var + self.eps)) + beta

            return y, {}

        return apply


# @dataclass(frozen=True)
# class Embed(Layer):
#     vocab_size: int
#     seq_len: int
#     d_model: int

#     def weights(self, key) -> dict:
#         WE, PE = j


@dataclass(frozen=True)
class FFN(Layer):
    d_model: int
    d_ff: int

    d1: Dense = field(init=False)
    d2: Dense = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "d1", Dense(self.d_model, self.d_ff, activation=jax.nn.gelu))
        object.__setattr__(self, "d2", Dense(self.d_ff, self.d_model))

    def weights(self, key) -> dict:
        keys = jax.random.split(key, 2)
        return dict(d1=self.d1.weights(keys[0]), d2=self.d2.weights(keys[1]))

    def state(self):
        return {}

    def func(self):
        def apply(params, state, x, *, is_training, key):
            key, sub = jax.random.split(key)
            x, _ = self.d1.func()(params["d1"], {}, x, is_training=is_training, key=sub)
            x, _ = self.d2.func()(params["d2"], {}, x, is_training=is_training, key=sub)
            return x, {}

        return apply


@dataclass(frozen=True)
class Attn(Layer):
    d_model: int
    n_heads: int
    max_seq_len: int
    base: float = 10000.0
    d_head: int = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "d_head", self.d_model // self.n_heads)

    def weights(self, key) -> dict:
        k1, k2, k3, k4 = jax.random.split(key, 4)
        return dict(
            Wq=jax.random.normal(k1, (self.d_model, self.n_heads * self.d_head))
            / jnp.sqrt(self.d_model),
            Wk=jax.random.normal(k2, (self.d_model, self.n_heads * self.d_head))
            / jnp.sqrt(self.d_model),
            Wv=jax.random.normal(k3, (self.d_model, self.n_heads * self.d_head))
            / jnp.sqrt(self.d_model),
            Wo=jax.random.normal(k4, (self.n_heads * self.d_head, self.d_model))
            / jnp.sqrt(self.d_model),
        )

    def state(self):
        # Precompute sin/cos for RoPE
        half = self.d_head // 2
        freqs = 1.0 / (self.base ** (jnp.arange(0, half) / half))
        positions = jnp.arange(self.max_seq_len)
        angles = positions[:, None] * freqs[None, :]  # (seq, half)
        return dict(
            sin=jnp.sin(angles)[None, None, :, :],  # (1,1,seq,half)
            cos=jnp.cos(angles)[None, None, :, :],
        )

    def func(self):
        def apply(params, state, x, *, is_training, key):
            B, L, _ = x.shape

            Q = x @ params["Wq"]
            K = x @ params["Wk"]
            V = x @ params["Wv"]

            # Reshape to (B, heads, seq, d_head)
            def split_heads(mat):
                return mat.reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

            Q, K, V = map(split_heads, (Q, K, V))

            # === Apply RoPE to Q/K ===
            sin, cos = state["sin"][..., :L, :], state["cos"][..., :L, :]

            def rope(x):
                x_even, x_odd = x[..., ::2], x[..., 1::2]
                return jnp.stack(
                    [x_even * cos - x_odd * sin, x_even * sin + x_odd * cos], axis=-1
                ).reshape(x.shape)

            Q, K = rope(Q), rope(K)

            # Scaled dot-product attention w/ causal mask
            scores = (Q @ jnp.swapaxes(K, -1, -2)) / jnp.sqrt(self.d_head)
            mask = jnp.tril(jnp.ones((L, L), dtype=bool))
            scores = jnp.where(mask, scores, -jnp.inf)
            attn = jax.nn.softmax(scores, axis=-1) @ V

            # Merge heads back
            attn = attn.transpose(0, 2, 1, 3).reshape(B, L, -1)
            out = attn @ params["Wo"]
            return out, state

        return apply


@dataclass(frozen=True)
class TransformerBlock(Layer):
    d_model: int
    n_heads: int
    d_ff: int
    max_seq_len: int

    ffn: FFN = field(init=False)
    attn: Attn = field(init=False)
    ln1: LayerNorm = field(init=False)
    ln2: LayerNorm = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "ffn", FFN(self.d_model, self.d_ff))
        object.__setattr__(self, "attn", Attn(self.d_model, self.n_heads, self.max_seq_len))
        object.__setattr__(self, "ln1", LayerNorm((self.d_model,)))
        object.__setattr__(self, "ln2", LayerNorm((self.d_model,)))

    def weights(self, key):
        keys = jax.random.split(key, 4)
        return dict(
            ffn=self.ffn.weights(keys[0]),
            attn=self.attn.weights(keys[1]),
            ln1=self.ln1.weights(keys[2]),
            ln2=self.ln2.weights(keys[3]),
        )

    def state(self):
        return dict(
            attn=self.attn.state(),
        )

    def func(self):
        def apply(params, state, x, *, is_training, key):

            key, sub = jax.random.split(key)
            y, state["ln1"] = self.ln1.func()(
                params["ln1"], {}, x, is_training=is_training, key=sub
            )

            key, sub = jax.random.split(key)
            y, state["attn"] = self.attn.func()(
                params["attn"], state["attn"], y, is_training=is_training, key=sub
            )
            x = x + y

            key, sub = jax.random.split(key)
            y, state["ln2"] = self.ln2.func()(
                params["ln2"], {}, x, is_training=is_training, key=sub
            )

            key, sub = jax.random.split(key)
            y, state["ffn"] = self.ffn.func()(
                params["ffn"], {}, y, is_training=is_training, key=sub
            )
            x = x + y

            return x, state

        return apply


@dataclass(frozen=True)
class B33(Layer):
    init_stride: int
    in_size: int
    out_size: int
    in_channels: int
    out_channels: int

    # pre-instantiate sublayers
    bn1: BatchNorm = field(init=False)
    bn2: BatchNorm = field(init=False)
    conv1: Conv2D = field(init=False)
    conv2: Conv2D = field(init=False)
    cskip: Conv2D = field(init=False)

    def __post_init__(self):
        object.__setattr__(
            self,
            "bn1",
            BatchNorm(
                (self.in_channels, self.in_size, self.in_size),
                feature_axes=(0,),
                activation=jax.nn.relu,
            ),
        )
        object.__setattr__(
            self,
            "bn2",
            BatchNorm(
                (self.out_channels, self.out_size, self.out_size),
                feature_axes=(0,),
                activation=jax.nn.relu,
            ),
        )
        object.__setattr__(
            self,
            "conv1",
            Conv2D(3, self.in_channels, self.out_channels, stride=self.init_stride, padding="SAME"),
        )
        object.__setattr__(
            self, "conv2", Conv2D(3, self.out_channels, self.out_channels, stride=1, padding="SAME")
        )
        object.__setattr__(
            self,
            "cskip",
            Conv2D(1, self.in_channels, self.out_channels, stride=self.init_stride, padding="SAME"),
        )

    def weights(self, key):
        keys = jax.random.split(key, 5)
        return {
            "bn1": self.bn1.weights(keys[0]),
            "conv1": self.conv1.weights(keys[1]),
            "bn2": self.bn2.weights(keys[2]),
            "conv2": self.conv2.weights(keys[3]),
            "cskip": self.cskip.weights(keys[4]),
        }

    def state(self):
        return {
            "bn1": self.bn1.state(),
            "bn2": self.bn2.state(),
        }

    def func(self):
        def apply(params, state, x, *, is_training, key):
            residual = x

            key, sub = jax.random.split(key)
            x, bn1_state = self.bn1.func()(
                params["bn1"], state["bn1"], x, is_training=is_training, key=sub
            )

            key, sub = jax.random.split(key)
            x, _ = self.conv1.func()(params["conv1"], {}, x, is_training=is_training, key=sub)

            key, sub = jax.random.split(key)
            x, bn2_state = self.bn2.func()(
                params["bn2"], state["bn2"], x, is_training=is_training, key=sub
            )

            key, sub = jax.random.split(key)
            x, _ = self.conv2.func()(params["conv2"], {}, x, is_training=is_training, key=sub)

            # skip branch
            skip, _ = self.cskip.func()(
                params["cskip"], {}, x=residual, is_training=is_training, key=key
            )

            return x + skip, {"bn1": bn1_state, "bn2": bn2_state}

        return apply
