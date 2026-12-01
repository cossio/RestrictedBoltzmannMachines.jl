"""
    CD(; steps = 1)

Contrastive Divergence, for [`train!`](@ref): every update starts the chains of the
negative phase at its mini-batch, and runs `steps` Gibbs steps. It keeps nothing between
updates, so its sampler is `nothing`.
"""
Base.@kwdef struct CD <: AbstractTrainingMethod
    steps::Int = 1
end

init_sampler(::CD, rbm, nchains::Int) = nothing

negative_samples!(method::CD, ::Nothing, rbm, vd::AbstractArray) =
    sample_v_from_v(rbm, vd; method.steps)

"""
    PCD(; steps = 1)

Persistent Contrastive Divergence, for [`train!`](@ref): the chains of the negative phase
persist across updates, each of which runs `steps` Gibbs steps. Its sampler is the array of
chains, of size `(size(rbm.visible)..., nchains)`, initially sampled from the visible layer
with zero inputs.
"""
Base.@kwdef struct PCD <: AbstractTrainingMethod
    steps::Int = 1
end

init_sampler(::PCD, rbm, nchains::Int) = _default_fantasy_chains(rbm, nchains)

negative_samples!(method::PCD, chains::AbstractArray, rbm, vd::AbstractArray) =
    chains .= sample_v_from_v(rbm, chains; method.steps)
