"""
    CD(; steps = 1)

Contrastive Divergence, for [`train!`](@ref): every update starts the chains of the
negative phase at its mini-batch, and runs `steps` Gibbs steps. Nothing but the optimiser
is kept between updates, in a [`CDState`](@ref).
"""
Base.@kwdef struct CD <: AbstractTrainingMethod
    steps::Int = 1
end

"""
    CDState(method::CD, rbm; optim = default_optimiser(method), ps)

[`AbstractTrainingState`](@ref) of [`CD`](@ref).
"""
mutable struct CDState{O, P} <: AbstractTrainingState
    const method::CD
    optimiser::O
    ps::P
end

CDState(method::CD, rbm; optim::AbstractRule = default_optimiser(method), ps = _parameters(rbm)) =
    CDState(method, setup(optim, ps), ps)

init_training(method::CD, rbm, nchains::Int; kwargs...) = CDState(method, rbm; kwargs...)

negative_samples!(state::CDState, rbm, vd::AbstractArray) =
    sample_v_from_v(rbm, vd; state.method.steps)

"""
    PCD(; steps = 1)

Persistent Contrastive Divergence, for [`train!`](@ref): the chains of the negative phase
persist across updates, each of which runs `steps` Gibbs steps. The chains are kept in a
[`PCDState`](@ref).
"""
Base.@kwdef struct PCD <: AbstractTrainingMethod
    steps::Int = 1
end

"""
    PCDState(method::PCD, rbm, chains; optim = default_optimiser(method), ps)

[`AbstractTrainingState`](@ref) of [`PCD`](@ref), with the persistent `chains`, of size
`(size(rbm.visible)..., nchains)`, in `state.chains`. [`init_training`](@ref) samples them
from the visible layer with zero inputs.
"""
mutable struct PCDState{O, P, A <: AbstractArray} <: AbstractTrainingState
    const method::PCD
    optimiser::O
    ps::P
    const chains::A
end

function PCDState(
        method::PCD, rbm, chains::AbstractArray;
        optim::AbstractRule = default_optimiser(method), ps = _parameters(rbm)
    )
    return PCDState(method, setup(optim, ps), ps, chains)
end

init_training(method::PCD, rbm, nchains::Int; kwargs...) =
    PCDState(method, rbm, _default_fantasy_chains(rbm, nchains); kwargs...)

negative_samples!(state::PCDState, rbm, vd::AbstractArray) =
    state.chains .= sample_v_from_v(rbm, state.chains; state.method.steps)
