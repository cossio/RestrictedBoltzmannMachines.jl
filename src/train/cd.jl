"""
    CD(; steps = 1)

Contrastive Divergence: every update starts the chains at its mini-batch and runs `steps`
Gibbs steps. It has no sampler.
"""
Base.@kwdef struct CD <: AbstractTrainingMethod
    steps::Int = 1
end

init_sampler(::CD, rbm, nchains::Int) = nothing

negative_samples!(method::CD, ::Nothing, rbm, vd::AbstractArray) =
    sample_v_from_v(rbm, vd; method.steps)
