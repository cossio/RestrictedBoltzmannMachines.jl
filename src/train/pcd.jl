"""
    PCD(; steps = 1)

Persistent Contrastive Divergence: the chains persist across updates, each of which runs
`steps` Gibbs steps. Its sampler is the array of chains.
"""
Base.@kwdef struct PCD <: AbstractTrainingMethod
    steps::Int = 1
end

init_sampler(::PCD, rbm, nchains::Int) = _default_fantasy_chains(rbm, nchains)

negative_samples!(method::PCD, chains::AbstractArray, rbm, vd::AbstractArray) =
    chains .= sample_v_from_v(rbm, chains; method.steps)
