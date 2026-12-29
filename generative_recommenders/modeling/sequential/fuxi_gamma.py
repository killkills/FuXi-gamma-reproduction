import abc
import math
from typing import Callable, Dict, List, Optional, Tuple, Union, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from generative_recommenders.modeling.ndp_module import NDPModule

import einops
import logging

from generative_recommenders.modeling.sequential.embedding_modules import (
    EmbeddingModule,
)
from generative_recommenders.modeling.sequential.input_features_preprocessors import (
    InputFeaturesPreprocessorModule,
)
from generative_recommenders.modeling.sequential.output_postprocessors import (
    OutputPostprocessorModule,
)
from generative_recommenders.modeling.sequential.utils import get_current_embeddings
from generative_recommenders.modeling.similarity_module import (
    GeneralizedInteractionModule,
)

TIMESTAMPS_KEY = "timestamps"


class RMSNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-8):
        super(RMSNorm, self).__init__()
        self.epsilon = eps
        self.gamma = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.epsilon)
        x = x / rms
        return self.gamma * x


class RelativeAttentionModule(torch.nn.Module):
    @abc.abstractmethod
    def forward(
        self,
        relative_temporal_intervals: torch.Tensor,
    ) -> torch.Tensor:
        pass


class GenerateTemporalAndPositionalAttentionWeights(RelativeAttentionModule) :
    def __init__(
        self,
        max_seq_len: int,
        range_alpha: float,
        left_beta: float,
        right_beta: float,
        gamma_is_learnable: bool,
        left_gamma: float,
        right_gamma: float,
    ) -> None:
        super().__init__()

        self._max_seq_len = max_seq_len
        
        self._gamma_is_learnable = gamma_is_learnable
        
        self._alpha = nn.Parameter(torch.empty(1, dtype=torch.float32).uniform_(-range_alpha, range_alpha))
        self._beta  = nn.Parameter(torch.empty(1, dtype=torch.float32).uniform_(left_beta, right_beta))
        if self._gamma_is_learnable:
            self._gamma  = nn.Parameter(torch.empty(1, dtype=torch.float32).uniform_(left_gamma, right_gamma))
        else:
            self._gamma  = nn.Parameter(torch.tensor(0.8, dtype=torch.float32), requires_grad=False)
        
        self._pos_w = torch.nn.Parameter(
            torch.empty(2 * max_seq_len - 1).normal_(mean=0, std=0.02),
        )
    
    def generate_temporal_attention_weights(self, T) :
        """
        Exponential-Power Temporal Encoder:
        A_{ts} = alpha * gamma ^ {T ^ beta}
        """
        return self._alpha * torch.pow(self._gamma, torch.pow(T, self._beta))
    
    def generate_positional_attention_weights(self) :
        N = self._max_seq_len
        t = F.pad(self._pos_w[: 2 * N - 1], [0, N]).repeat(N)
        t = t[..., :-N].reshape(1, N, 3 * N - 2)
        r = (2 * N - 1) // 2
        rel_pos_att_wgt = t[:, :, r:-r]
        return rel_pos_att_wgt

    def forward(
        self,
        relative_temporal_intervals: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            relative_temporal_intervals: (B, N, N).
        """
        
        rel_ts_att_wgt = self.generate_temporal_attention_weights(T=relative_temporal_intervals)
        rel_pos_att_wgt = self.generate_positional_attention_weights()

        return rel_ts_att_wgt, rel_pos_att_wgt


class SwiGLUFFN(torch.nn.Module) :
    def __init__(
        self, 
        input_size, 
        hidden_size, 
        output_size
    ) :
        super(SwiGLUFFN, self).__init__()
        self.w1 = torch.nn.Linear(input_size, hidden_size, bias=False)
        self.w2 = torch.nn.Linear(input_size, hidden_size, bias=False)
        self.w3 = torch.nn.Linear(hidden_size, output_size, bias=False)
    
    def forward(self, x) :
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class FuXiGammaBlockJagged(torch.nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        linear_hidden_dim: int,
        attention_dim: int,
        dropout_ratio: float,
        attn_dropout_ratio: float,
        num_heads: int,
        linear_activation: str,
        relative_attention_module: Optional[RelativeAttentionModule] = None,
        epsilon: float = 1e-6,
        ffn_multiply: int = 1,
        max_length: Optional[int] = None,
    ) -> None:
        super().__init__()
        self._embedding_dim: int = embedding_dim
        self._linear_dim: int = linear_hidden_dim
        self._attention_dim: int = attention_dim
        self._dropout_ratio: float = dropout_ratio
        self._attn_dropout_ratio: float = attn_dropout_ratio
        self._num_heads: int = num_heads
        self._rel_attn: Optional[RelativeAttentionModule] = (
            relative_attention_module
        )
        self._uv: torch.nn.Parameter = torch.nn.Parameter(
            torch.empty(
                (
                    embedding_dim,
                    embedding_dim * 3,
                )
            ).normal_(mean=0, std=0.02),
        )
        self._linear_activation: str = linear_activation

        self._o = torch.nn.Linear(in_features = embedding_dim * 2, 
                                  out_features = embedding_dim)
        torch.nn.init.xavier_uniform_(self._o.weight)

        self._swiglu_ffn = SwiGLUFFN(
            input_size = embedding_dim, 
            hidden_size = embedding_dim * ffn_multiply, 
            output_size = embedding_dim
        )

        self._norm_input = RMSNorm(normalized_shape=[embedding_dim], eps=epsilon)
        self._norm_attn_output = RMSNorm(normalized_shape=[embedding_dim * 2], eps=epsilon)
        self._norm_ffn = RMSNorm(normalized_shape=[embedding_dim], eps=epsilon)

        # self._eps = epsilon
    
    # def _norm_input(self, x: torch.Tensor) -> torch.Tensor:
    #     return F.rms_norm(x, normalized_shape=[self._embedding_dim], eps=self._eps)

    # def _norm_attn_output(self, x: torch.Tensor) -> torch.Tensor:
    #     return F.rms_norm(
    #         x, normalized_shape=[self._embedding_dim * 2], eps=self._eps
    #     )
    
    # def _norm_ffn(self, x: torch.Tensor) -> torch.Tensor:
    #     return F.rms_norm(x, normalized_shape=[self._embedding_dim], eps=self._eps)

    def forward(
        self,
        x: torch.Tensor,
        x_offsets: torch.Tensor,
        relative_temporal_intervals: Optional[torch.Tensor],
        invalid_attn_mask: torch.Tensor,
    ):
        n: int = invalid_attn_mask.size(-1)
            
        normed_x = self._norm_input(x)

        batched_mm_output = torch.mm(normed_x, self._uv)
        if self._linear_activation == "silu":
            batched_mm_output = F.silu(batched_mm_output)
        elif self._linear_activation == "none":
            batched_mm_output = batched_mm_output
        u, v = torch.split(
            batched_mm_output,
            [
                self._linear_dim * self._num_heads * 2,
                self._linear_dim * self._num_heads,
            ],
            dim=1,
        )

        B: int = x_offsets.size(0) - 1
        
        rel_ts_attn, rel_pos_attn = self._rel_attn(relative_temporal_intervals)
        rel_ts_attn = rel_ts_attn * invalid_attn_mask
        rel_pos_attn = rel_pos_attn * invalid_attn_mask
                
        padded_v = torch.ops.fbgemm.jagged_to_padded_dense(v, [x_offsets], [n])
                
        output_ts = torch.einsum(
            "bnm,bmd->bnd",
            rel_ts_attn,
            padded_v,
        )
        output_pos = torch.einsum(
            "bnm,bmd->bnd",
            rel_pos_attn,
            padded_v,
        )
                
        combined_output = torch.concat(
            [output_ts, output_pos],
            dim=-1
        )
                
        attn_output = torch.ops.fbgemm.dense_to_jagged(
            combined_output, [x_offsets],
        )[0]

        o_input = u * self._norm_attn_output(attn_output)

        o_output = self._o(
            F.dropout(
                o_input,
                p=self._dropout_ratio,
                training=self.training
            )
        ) + x

        ffn_input = self._norm_ffn(o_output)
        
        new_outputs = F.dropout(
            self._swiglu_ffn(ffn_input),
            p=self._dropout_ratio,
            training=self.training,
        ) + o_output

        return new_outputs


class FuXiGammaJagged(torch.nn.Module):

    def __init__(
        self,
        modules: List[FuXiGammaBlockJagged],
        autocast_dtype: Optional[torch.dtype],
    ) -> None:
        super().__init__()

        self._attention_layers: torch.nn.ModuleList = torch.nn.ModuleList(
            modules=modules
        )
        self._autocast_dtype: Optional[torch.dtype] = autocast_dtype

    def jagged_forward(
        self,
        x: torch.Tensor,
        x_offsets: torch.Tensor,
        all_timestamps: Optional[torch.Tensor],
        invalid_attn_mask: torch.Tensor,
    ) -> torch.Tensor :

        with torch.autocast(
            "cuda",
            enabled=self._autocast_dtype is not None,
            dtype=self._autocast_dtype or torch.float16,
        ):
            ext_timestamps = torch.cat([all_timestamps, all_timestamps[:, -1:]], dim=1)
            relative_temporal_intervals = ext_timestamps[:, 1:].unsqueeze(2) - ext_timestamps[:, :-1].unsqueeze(1)
            relative_temporal_intervals = relative_temporal_intervals.to(torch.float32).abs()

            for i, layer in enumerate(self._attention_layers):
                x = layer(
                    x=x,
                    x_offsets=x_offsets,
                    relative_temporal_intervals=relative_temporal_intervals,
                    invalid_attn_mask=invalid_attn_mask,
                )

        return x

    def forward(
        self,
        x: torch.Tensor,
        x_offsets: torch.Tensor,
        all_timestamps: Optional[torch.Tensor],
        invalid_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, N, D) x float.
            x_offsets: (B + 1) x int32.
            all_timestamps: (B, 1 + N) x int64
            invalid_attn_mask: (B, N, N) x float, each element in {0, 1}.
        Returns:
            x' = f(x), (B, N, D) x float
        """
        if len(x.size()) == 3:
            x = torch.ops.fbgemm.dense_to_jagged(x, [x_offsets])[0]

        jagged_x = self.jagged_forward(
            x=x,
            x_offsets=x_offsets,
            all_timestamps=all_timestamps,
            invalid_attn_mask=invalid_attn_mask,
        )
        y = torch.ops.fbgemm.jagged_to_padded_dense(
            values=jagged_x,
            offsets=[x_offsets],
            max_lengths=[invalid_attn_mask.size(1)],
            padding_value=0.0,
        )
        return y


class FuXiGamma(GeneralizedInteractionModule):
    """
    Implements FuXi-gamma Block
    """

    def __init__(
        self,
        max_sequence_len: int,
        max_output_len: int,
        embedding_dim: int,
        num_blocks: int,
        num_heads: int,
        linear_dim: int,
        attention_dim: int,
        linear_activation: str,
        linear_dropout_rate: float,
        attn_dropout_rate: float,
        ffn_multiply: int,
        range_alpha: float,
        left_beta: float,
        right_beta: float,
        gamma_is_learnable: bool,
        left_gamma: float,
        right_gamma: float,
        embedding_module: EmbeddingModule,
        similarity_module: NDPModule,
        input_features_preproc_module: InputFeaturesPreprocessorModule,
        output_postproc_module: OutputPostprocessorModule,
        enable_relative_attention: bool = True,
        verbose: bool = True
    ) -> None:
        super().__init__(ndp_module=similarity_module)

        self._embedding_dim: int = embedding_dim
        self._item_embedding_dim: int = embedding_module.item_embedding_dim
        self._max_sequence_length: int = max_sequence_len
        self._embedding_module: EmbeddingModule = embedding_module
        self._input_features_preproc: InputFeaturesPreprocessorModule = (
            input_features_preproc_module
        )
        self._output_postproc: OutputPostprocessorModule = output_postproc_module
        self._num_blocks: int = num_blocks
        self._num_heads: int = num_heads
        self._dqk: int = attention_dim
        self._dv: int = linear_dim
        self._linear_activation: str = linear_activation
        self._linear_dropout_rate: float = linear_dropout_rate
        self._attn_dropout_rate: float = attn_dropout_rate
        self._enable_relative_attention: bool = enable_relative_attention
        self._fuxi = FuXiGammaJagged(
            modules=[
                FuXiGammaBlockJagged(
                    embedding_dim=self._embedding_dim,
                    linear_hidden_dim=linear_dim,
                    attention_dim=attention_dim,
                    linear_activation=linear_activation,
                    num_heads=num_heads,
                    relative_attention_module=(
                        GenerateTemporalAndPositionalAttentionWeights(
                            max_seq_len=max_output_len + max_sequence_len,
                            range_alpha=range_alpha,
                            left_beta=left_beta,
                            right_beta=right_beta,
                            gamma_is_learnable=gamma_is_learnable,
                            left_gamma=left_gamma,
                            right_gamma=right_gamma
                        )
                    ),
                    dropout_ratio=linear_dropout_rate,
                    attn_dropout_ratio=attn_dropout_rate,
                    ffn_multiply=ffn_multiply,
                )
                for _ in range(num_blocks)
            ],
            autocast_dtype=None,
        )
        # causal forward, w/ +1 for padding.
        self.register_buffer(
            "_attn_mask",
            torch.triu(
                torch.ones(
                    (
                        self._max_sequence_length + max_output_len,
                        self._max_sequence_length + max_output_len,
                    ),
                    dtype=torch.bool,
                ),
                diagonal=1,
            ),
        )
        self._verbose: bool = verbose
        self.reset_params()

    def reset_params(self) -> None:
        for name, params in self.named_parameters():
            if ("_fuxi" in name) or ("_embedding_module" in name):
                if self._verbose:
                    print(f"Skipping init for {name}")
                continue
            try:
                torch.nn.init.xavier_normal_(params.data)
                if self._verbose:
                    print(
                        f"Initialize {name} as xavier normal: {params.data.size()} params"
                    )
            except:
                if self._verbose:
                    print(f"Failed to initialize {name}: {params.data.size()} params")

    def get_item_embeddings(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self._embedding_module.get_item_embeddings(item_ids)

    def debug_str(self) -> str:
        debug_str = (
            f"FuXi-gamma-b{self._num_blocks}-h{self._num_heads}-dqk{self._dqk}-dv{self._dv}"
            + f"-l{self._linear_activation}d{self._linear_dropout_rate}"
            + f"-ad{self._attn_dropout_rate}"
        )
        if not self._enable_relative_attention:
            debug_str += "-norab"
        return debug_str

    def generate_user_embeddings(
        self,
        past_lengths: torch.Tensor,
        past_ids: torch.Tensor,
        past_embeddings: torch.Tensor,
        past_payloads: Dict[str, torch.Tensor],
    ) -> torch.Tensor :
        """
        [B, N] -> [B, N, D].
        """
        device = past_lengths.device
        float_dtype = past_embeddings.dtype
        B, N, _ = past_embeddings.size()

        past_lengths, user_embeddings, _ = self._input_features_preproc(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=past_embeddings,
            past_payloads=past_payloads,
        )

        float_dtype = user_embeddings.dtype
        user_embeddings = self._fuxi(
            x=user_embeddings,
            x_offsets=torch.ops.fbgemm.asynchronous_complete_cumsum(past_lengths),
            all_timestamps=(
                past_payloads[TIMESTAMPS_KEY]
                if TIMESTAMPS_KEY in past_payloads
                else None
            ),
            invalid_attn_mask=1.0 - self._attn_mask.to(float_dtype),
        )
        return self._output_postproc(user_embeddings)

    def forward(
        self,
        past_lengths: torch.Tensor,
        past_ids: torch.Tensor,
        past_embeddings: torch.Tensor,
        past_payloads: Dict[str, torch.Tensor],
        batch_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Runs the main encoder.

        Args:
            past_lengths: (B,) x int64
            past_ids: (B, N,) x int64 where the latest engaged ids come first. In
                particular, past_ids[i, past_lengths[i] - 1] should correspond to
                the latest engaged values.
            past_embeddings: (B, N, D) x float or (\sum_b N_b, D) x float.
            past_payloads: implementation-specific keyed tensors of shape (B, N, ...).

        Returns:
            encoded_embeddings of [B, N, D].
        """
        encoded_embeddings = self.generate_user_embeddings(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=past_embeddings,
            past_payloads=past_payloads,
        )
        return encoded_embeddings

    def _encode(
        self,
        past_lengths: torch.Tensor,
        past_ids: torch.Tensor,
        past_embeddings: torch.Tensor,
        past_payloads: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Args:
            past_lengths: (B,) x int64.
            past_ids: (B, N,) x int64.
            past_embeddings: (B, N, D,) x float.
            past_payloads: implementation-specific keyed tensors of shape (B, N, ...).
            return_cache_states: bool.

        Returns:
            (B, D) x float, representing embeddings for the current state.
        """
        encoded_seq_embeddings = self.generate_user_embeddings(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=past_embeddings,
            past_payloads=past_payloads,
        )  # [B, N, D]
        current_embeddings = get_current_embeddings(
            lengths=past_lengths, encoded_embeddings=encoded_seq_embeddings
        )
        return current_embeddings

    def encode(
        self,
        past_lengths: torch.Tensor,
        past_ids: torch.Tensor,
        past_embeddings: torch.Tensor,
        past_payloads: Dict[str, torch.Tensor],
        delta_x_offsets: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Runs encoder to obtain the current hidden states.

        Args:
            past_lengths: (B,) x int.
            past_ids: (B, N,) x int.
            past_embeddings: (B, N, D) x float.
            past_payloads: implementation-specific keyed tensors of shape (B, N, ...).

        Returns:
            (B, D,) x float, representing encoded states at the most recent time step.
        """
        return self._encode(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=past_embeddings,
            past_payloads=past_payloads,
        )