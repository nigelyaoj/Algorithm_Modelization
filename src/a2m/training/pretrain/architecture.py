from __future__ import annotations

from a2m.policy.history_mutation import (
    HistoryMutationConfig,
)


def xmask_no_crossover_config(*, model_dim: int, residual_operator: bool) -> HistoryMutationConfig:

    return HistoryMutationConfig(
        history_length=5,
        population_size=100,
        d_model=256,
        n_heads=4,
        encoder_blocks=4,
        decoder_blocks=3,
        ff_multiplier=4,
        dropout=0.0,
        history_alignment="current_individual",
        fitness_feature_style="pom_standardized",
        use_population_geometry_features=False,
        use_population_position_embedding=True,
        use_population_coordinate_features=True,
        coordinate_feature_dim=model_dim,
        coordinate_feature_gate_init=0.01,
        operator_attention_heads=4,
        operator_attention_head_dim=64,
        operator_qk_activation="tanh",
        mutation_mask_keep_probability=0.5,
        residual_operator=residual_operator,
        learned_crossover=False,
        fixed_crossover_probability=0.0,
    )


def coordinate_set_gate_learned_crossover_config() -> HistoryMutationConfig:

    return HistoryMutationConfig(
        history_length=5,
        population_size=100,
        d_model=256,
        n_heads=4,
        encoder_blocks=4,
        decoder_blocks=3,
        ff_multiplier=4,
        dropout=0.0,
        history_alignment="current_individual",
        fitness_feature_style="pom_standardized",
        use_population_geometry_features=False,
        use_population_position_embedding=True,
        use_population_coordinate_features=False,
        use_population_coordinate_set_features=True,
        coordinate_feature_dim=500,
        coordinate_feature_gate_init=0.01,
        coordinate_set_hidden_dim=32,
        coordinate_set_feature_clip=8.0,
        coordinate_set_use_fusion_gate=True,
        coordinate_set_gate_init=0.5,
        operator_attention_heads=4,
        operator_attention_head_dim=64,
        operator_qk_activation="tanh",
        mutation_mask_keep_probability=0.5,
        residual_operator=False,
        learned_crossover=True,
        fixed_crossover_probability=0.0,
        crossover_hidden_dim=4,
        gumbel_temperature=1.0,
    )


def coordinate_set_gate_learned_crossover_100m_config() -> HistoryMutationConfig:

    return HistoryMutationConfig(
        history_length=5,
        population_size=100,
        d_model=896,
        n_heads=14,
        encoder_blocks=4,
        decoder_blocks=3,
        ff_multiplier=4,
        dropout=0.0,
        history_alignment="current_individual",
        fitness_feature_style="pom_standardized",
        use_population_geometry_features=False,
        use_population_position_embedding=True,
        use_population_coordinate_features=False,
        use_population_coordinate_set_features=True,
        coordinate_feature_dim=500,
        coordinate_feature_gate_init=0.01,
        coordinate_set_hidden_dim=32,
        coordinate_set_feature_clip=8.0,
        coordinate_set_use_fusion_gate=True,
        coordinate_set_gate_init=0.5,
        operator_attention_heads=14,
        operator_attention_head_dim=64,
        operator_qk_activation="tanh",
        mutation_mask_keep_probability=0.5,
        residual_operator=False,
        learned_crossover=True,
        fixed_crossover_probability=0.0,
        crossover_hidden_dim=4,
        gumbel_temperature=1.0,
    )


def legacy_sota_no_crossover_config(*, residual_operator: bool) -> HistoryMutationConfig:

    return HistoryMutationConfig(
        history_length=5,
        population_size=100,
        d_model=256,
        n_heads=8,
        encoder_blocks=4,
        decoder_blocks=3,
        ff_multiplier=4,
        dropout=0.0,
        operator_attention_heads=8,
        operator_attention_head_dim=32,
        operator_qk_activation="layer_norm",
        mutation_mask_keep_probability=0.5,
        residual_operator=residual_operator,
        history_alignment="per_generation_rank",
        fitness_feature_style="normalized_rank_zscore",
        use_population_position_embedding=False,
        use_population_geometry_features=False,
        use_population_coordinate_features=False,
        fixed_crossover_probability=0.0,
        learned_crossover=False,
    )


def supervised_model_config(
    *, model_profile: str, model_dim: int, residual_operator: bool
) -> HistoryMutationConfig:
    if model_profile == "coordinate_set_gate_learned_crossover_v1":
        if residual_operator:
            raise ValueError("the best control uses the non-residual V=S@X operator")
        return coordinate_set_gate_learned_crossover_config()
    if model_profile == "coordinate_set_gate_learned_crossover_100m_v1":
        if residual_operator:
            raise ValueError("the 100M profile uses the non-residual V=S@X operator")
        return coordinate_set_gate_learned_crossover_100m_config()
    if model_profile == "xmask_no_crossover_v2":
        return xmask_no_crossover_config(
            model_dim=model_dim,
            residual_operator=residual_operator,
        )
    if model_profile == "legacy_sota_no_crossover":
        return legacy_sota_no_crossover_config(
            residual_operator=residual_operator,
        )
    raise ValueError(f"unknown model profile: {model_profile}")
