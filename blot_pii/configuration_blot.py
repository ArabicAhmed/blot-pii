"""Configuration for Blot-PII bidirectional token-classification models."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from transformers import PretrainedConfig


STRICT_ENTITY_TYPES: Tuple[str, ...] = (
    "account_number",
    "private_address",
    "private_date",
    "private_email",
    "private_person",
    "private_phone",
    "private_url",
    "secret",
)

BROAD_ENTITY_TYPES: Tuple[str, ...] = (
    "organization",
    "location",
    "quasi_id",
    "role_title",
    "public_person",
    "public_date",
)


def build_bioes_label_maps(entity_types: List[str]) -> Tuple[Dict[int, str], Dict[str, int]]:
    """Build BIOES `id2label` and `label2id` mappings for a list of entity types."""
    id2label: Dict[int, str] = {0: "O"}
    idx = 1
    for ent in entity_types:
        for prefix in ("B", "I", "E", "S"):
            id2label[idx] = f"{prefix}-{ent}"
            idx += 1
    label2id = {label: i for i, label in id2label.items()}
    return id2label, label2id


class BlotPIIConfig(PretrainedConfig):
    """Hugging Face configuration for Blot-PII (`BlotPIIForTokenClassification`)."""

    model_type = "blot_pii"

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 1024,
        intermediate_size: int = 3072,
        num_hidden_layers: int = 28,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        max_position_embeddings: int = 32768,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1000000.0,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        pad_token_id: int = 151643,
        eos_token_id: int = 151643,
        tie_word_embeddings: bool = False,
        use_cache: bool = False,
        # Character morphology adapter
        use_char_morph: bool = True,
        char_morph_dim: int = 32,
        char_morph_hidden: int = 128,
        char_morph_kernel_size: int = 5,
        char_morph_kernels: Optional[List[int]] = None,
        char_morph_post_norm_skip: bool = True,
        char_morph_dropout: float = 0.1,
        char_morph_init_gate: float = 0.0,
        # Document-level attention pooling & FiLM conditioning
        num_reg_tokens: int = 4,
        use_doc_film: bool = True,
        doc_film_hidden: int = 128,
        doc_film_max_scale: float = 0.35,
        use_doc_presence_head: bool = True,
        # Head A: strict private PII + CRF + char-boundary trim head
        classifier_dropout: float = 0.1,
        use_crf: bool = True,
        crf_block_size: int = 64,
        crf_center_transitions: bool = True,
        use_char_trim_head: bool = True,
        max_char_trim_bins: int = 16,
        char_trim_use_morph_skip: bool = True,
        char_trim_use_logits_prob: bool = True,
        char_trim_use_conv_feat: bool = True,
        # Head B: broad GDPR / enterprise entities
        use_broad_head: bool = True,
        broad_head_hidden: int = 256,
        use_broad_boundary_head: bool = True,
        # Auxiliary token privacy head & second-stage span verifier
        use_token_privacy_head: bool = True,
        token_privacy_hidden: int = 128,
        token_privacy_use_doc_and_broad: bool = True,
        use_span_verifier: bool = True,
        span_verifier_layers: int = 2,
        span_verifier_dim: int = 512,
        span_verifier_heads: int = 8,
        span_verifier_max_k: int = 32,
        span_verifier_det_dim: int = 16,
        # Label taxonomies
        entity_types: Optional[List[str]] = None,
        broad_entity_types: Optional[List[str]] = None,
        default_policy: str = "strict_private",
        **kwargs,
    ) -> None:
        if default_policy not in ("strict_private", "broad_gdpr"):
            raise ValueError(
                f"default_policy must be 'strict_private' or 'broad_gdpr', got {default_policy!r}"
            )
        self.entity_types = list(entity_types) if entity_types is not None else list(STRICT_ENTITY_TYPES)
        self.broad_entity_types = (
            list(broad_entity_types) if broad_entity_types is not None else list(BROAD_ENTITY_TYPES)
        )
        self.default_policy = str(default_policy)

        default_id2label, default_label2id = build_bioes_label_maps(self.entity_types)
        raw_id2label = kwargs.pop("id2label", None)
        raw_label2id = kwargs.pop("label2id", None)
        if raw_id2label is not None:
            id2label = {int(k): str(v) for k, v in raw_id2label.items()}
            label2id = (
                {str(k): int(v) for k, v in raw_label2id.items()}
                if raw_label2id is not None
                else {v: k for k, v in id2label.items()}
            )
        else:
            id2label, label2id = default_id2label, default_label2id

        kwargs.pop("num_labels", None)
        super().__init__(
            id2label=id2label,
            label2id=label2id,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.attention_bias = bool(attention_bias)
        self.attention_dropout = float(attention_dropout)
        self.initializer_range = float(initializer_range)
        self.use_cache = bool(use_cache)

        self.use_char_morph = bool(use_char_morph)
        self.char_morph_dim = int(char_morph_dim)
        self.char_morph_hidden = int(char_morph_hidden)
        self.char_morph_kernel_size = int(char_morph_kernel_size)
        self.char_morph_kernels = (
            [int(k) for k in char_morph_kernels] if char_morph_kernels is not None else [3, 5, 9]
        )
        self.char_morph_post_norm_skip = bool(char_morph_post_norm_skip)
        self.char_morph_dropout = float(char_morph_dropout)
        self.char_morph_init_gate = float(char_morph_init_gate)

        self.num_reg_tokens = int(num_reg_tokens)
        self.use_doc_film = bool(use_doc_film)
        self.doc_film_hidden = int(doc_film_hidden)
        self.doc_film_max_scale = float(doc_film_max_scale)
        self.use_doc_presence_head = bool(use_doc_presence_head)

        self.classifier_dropout = float(classifier_dropout)
        self.use_crf = bool(use_crf)
        self.crf_block_size = int(crf_block_size)
        self.crf_center_transitions = bool(crf_center_transitions)
        self.use_char_trim_head = bool(use_char_trim_head)
        self.max_char_trim_bins = int(max_char_trim_bins)
        self.char_trim_use_morph_skip = bool(char_trim_use_morph_skip)
        self.char_trim_use_logits_prob = bool(char_trim_use_logits_prob)
        self.char_trim_use_conv_feat = bool(char_trim_use_conv_feat)

        self.use_broad_head = bool(use_broad_head)
        self.broad_head_hidden = int(broad_head_hidden)
        self.use_broad_boundary_head = bool(use_broad_boundary_head)

        self.use_token_privacy_head = bool(use_token_privacy_head)
        self.token_privacy_hidden = int(token_privacy_hidden)
        self.token_privacy_use_doc_and_broad = bool(token_privacy_use_doc_and_broad)

        self.use_span_verifier = bool(use_span_verifier)
        self.span_verifier_layers = int(span_verifier_layers)
        self.span_verifier_dim = int(span_verifier_dim)
        self.span_verifier_heads = int(span_verifier_heads)
        self.span_verifier_max_k = int(span_verifier_max_k)
        self.span_verifier_det_dim = int(span_verifier_det_dim)

    @property
    def broad_num_labels(self) -> int:
        return 1 + 4 * len(self.broad_entity_types)

    @property
    def broad_id2label(self) -> Dict[int, str]:
        return build_bioes_label_maps(self.broad_entity_types)[0]

    @property
    def broad_label2id(self) -> Dict[str, int]:
        return build_bioes_label_maps(self.broad_entity_types)[1]
