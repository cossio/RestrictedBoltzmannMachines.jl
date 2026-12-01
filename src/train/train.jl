#= Training by stochastic gradient ascent of the log-likelihood. The gradient is the
difference between a positive phase, an average over the data, and a negative phase, an
average over the model. Training methods differ only in how they sample the model for the
negative phase, so `train!` is a single loop, which asks the method for those samples.

Methods follow the design of the rules of Optimisers.jl. A method, like a rule, describes
what to do and holds no state; `init_sampler` builds what it remembers, as `Optimisers.init`
does for a rule; and `negative_samples!` advances it, as `Optimisers.apply!` does. =#

"""
    AbstractTrainingMethod

Supertype of the methods of [`train!`](@ref): [`CD`](@ref), [`PCD`](@ref) and
[`PTT`](@ref). A method describes how to sample the model for the negative phase of the
gradient, and holds no state: what it remembers between updates, such as persistent
chains, is its *sampler*.

A new method `M <: AbstractTrainingMethod` implements:

- [`init_sampler(::M, rbm, nchains)`](@ref init_sampler), its sampler,
- [`negative_samples!(::M, sampler, rbm, vd)`](@ref negative_samples!), the samples of the
  negative phase of one update,

and, to prefer another optimiser than `Adam()`,
[`default_optimiser(::M)`](@ref default_optimiser).
"""
abstract type AbstractTrainingMethod end

"""
    init_sampler(method, rbm, nchains)

The sampler of the training `method` for `rbm`, with `nchains` chains: what the method
remembers between the updates of [`train!`](@ref).
"""
function init_sampler end

"""
    negative_samples!(method, sampler, rbm, vd)

Advances the `sampler` of the training `method` by one update of [`train!`](@ref), and
returns samples of `rbm` for the negative phase of the gradient. `vd` is the mini-batch of
the update.
"""
function negative_samples! end

"""
    default_optimiser(method)

The optimiser rule of [`train!`](@ref) with the training `method`, unless given another:
`Adam()`.
"""
default_optimiser(::AbstractTrainingMethod) = Adam()

"""
    TrainingState(method, sampler, optimiser, ps)

What a run of [`train!`](@ref) returns, and what the next one continues from:

- `method`: the [`AbstractTrainingMethod`](@ref),
- `sampler`: its sampler (see [`init_sampler`](@ref)),
- `optimiser`: the state of the optimiser rule (see `Optimisers.setup`),
- `ps`: the parameters that the optimiser updates.
"""
mutable struct TrainingState{M <: AbstractTrainingMethod, S, O, P}
    const method::M
    const sampler::S
    optimiser::O
    ps::P
end

#= `train!` calls these three on the training state. A method only samples, unless it
specializes them for `TrainingState{<:ItsType}`, as PTT does to adapt the optimiser. =#
negative_samples!(state::TrainingState, rbm, vd::AbstractArray) =
    negative_samples!(state.method, state.sampler, rbm, vd)

# throws an `ArgumentError` if `rbm` cannot be trained from `state`, before anything changes
validate_training(::TrainingState, rbm) = nothing

# called after the last update of a run
finalize_training!(::TrainingState, rbm) = nothing

# the parameters that `train!` optimizes by default
_parameters(rbm) = (; visible = rbm.visible.par, hidden = rbm.hidden.par, w = rbm.w)

"""
    train!(rbm, data, method = PCD(); optim = default_optimiser(method), kwargs...)
    train!(rbm, data, state; kwargs...)

Train an `RBM` on `data`, of shape `(size(rbm.visible)..., nsamples)`.

`train!` repeatedly draws a mini-batch from `data` at random, independently of the others,
estimates the gradient of its log-likelihood, applies optional regularization and gauge
constraints, and updates the model parameters with an `Optimisers.jl` rule. The gradient
is the difference between an average over the mini-batch and an average over samples of
the model, which the training method draws.

Given a `method`, [`CD`](@ref), [`PCD`](@ref) or [`PTT`](@ref), `train!` starts a new run.
Given the [`TrainingState`](@ref) that a run returned, it continues that run, with the
method, the sampler and the optimiser of the state, which it updates:

```julia
state = train!(rbm, data, PCD(; steps = 10); iters = 1000, batchsize = 64)
train!(rbm, data, state; iters = 1000, batchsize = 64) # 1000 more updates
```

# Keyword arguments
- `batchsize::Int=1`: number of samples per update.
- `iters::Int=1`: number of parameter updates.
- `wts::AbstractVector{<:Real}`: finite, positive per-sample
  weights, lazy uniform weights by default. Zero or negative weights raise an
  `AssertionError` — drop observations meant to be excluded (and their weights)
  beforehand. Callbacks receive the minibatch weights as `wd`.
- `moments=moments_from_samples(rbm.visible, data; wts)`: data moments used
  by the positive phase.
- `regularization::AbstractRegularizer=CompositeRegularizer()`: penalty added to the
  training objective, such as `L2WeightsRegularizer(λ)`, or several combined by a
  `CompositeRegularizer` (see [`AbstractRegularizer`](@ref)). None by default.
- `zerosum::Bool=true`: enforce zero-sum gauge on Potts layers (the gradient is projected
  onto the gauge too).
- `rescale::Bool=true`: rescale weights (mainly useful for continuous hidden units).
- `callback=Returns(nothing)`: called after every update as
  `callback(; rbm, state, iter, vd, wd, ∂, vm)`, where `vd` is the mini-batch, `∂` the
  gradient, and `vm` the samples of the model. Slurp unused keywords with a trailing
  `_...`.

A new run also takes:

- `optim::AbstractRule=default_optimiser(method)`: optimizer rule from `Optimisers.jl`,
  `Adam()` unless the method prefers another.
- `ps`: the parameters to optimize. By default, those of both layers and the weights.
- `sampler=init_sampler(method, rbm, min(batchsize, nsamples))`: the sampler of the
  method, such as the persistent chains of [`PCD`](@ref).

Returns the [`TrainingState`](@ref).

A plain `RBM` is trained as the equivalent `StandardizedRBM` whose offsets and scales are
fixed to zero and one (see the [`train!`](@ref) method for `StandardizedRBM`), so it also
accepts the standardization keywords `damping`, `ϵv` and `ϵh`, which have no effect on it.
"""
function train!(
        rbm, data::AbstractArray, method::AbstractTrainingMethod = PCD();
        batchsize::Int = 1,
        optim::AbstractRule = default_optimiser(method),
        ps = _parameters(rbm),
        sampler = init_sampler(method, rbm, min(batchsize, _nsamples(data))),
        kwargs...
    )
    state = TrainingState(method, sampler, setup(optim, ps), ps)
    return train!(rbm, data, state; batchsize, kwargs...)
end

function train!(
        rbm::RBM, data::AbstractArray, state::TrainingState;
        callback = Returns(nothing), kwargs...
    )
    std_rbm = PlainStandardizedRBM(rbm) # shares the layers and weights of `rbm`
    # the callback receives `rbm` rather than `std_rbm` (the rightmost keyword wins)
    return train!(std_rbm, data, state; callback = (; kw...) -> callback(; kw..., rbm), kwargs...)
end

"""
    train!(rbm::StandardizedRBM, data, state; damping = 1 // 100, ϵv = 0, ϵh = 0, kwargs...)

[`train!`](@ref) for a `StandardizedRBM` (including a [`CenteredRBM`](@ref)), with the same
keywords as for a plain `RBM`. The offsets and scales of both layers are set from `data`
before training, and after every update the hidden ones move towards the minibatch
conditional statistics by a fraction `damping`; `ϵv`, `ϵh` are pseudocounts added to the
variances. The scales of a `CenteredRBM` stay fixed to one. If `rescale`, the scale gauge
of the hidden units is fixed by [`rescale_hidden_activations!`](@ref). Regularization
applies to the equivalent plain `RBM`, unless a regularizer is wrapped in a
[`StandardizedParametersRegularizer`](@ref).
"""
function train!(
        rbm::StandardizedRBM,
        data::AbstractArray,
        state::TrainingState;
        batchsize::Int = 1,
        iters::Int = 1,
        wts::AbstractVector{<:Real} = uniform_wts(rbm.visible, data),
        moments = moments_from_samples(rbm.visible, data; wts),
        damping::Real = 1 // 100, # of the hidden standardization updates
        ϵv::Real = 0, ϵh::Real = 0, # pseudocounts for the visible and hidden variances
        regularization::AbstractRegularizer = CompositeRegularizer(),
        zerosum::Bool = true,
        rescale::Bool = true,
        callback = Returns(nothing),
    )
    @assert 0 ≤ damping ≤ 1
    wts_mean, batchsize = _check_training_args(rbm, data, wts, batchsize)
    validate_training(state, rbm)

    standardize_visible_from_data!(rbm, data; wts, ϵ = ϵv)
    standardize_hidden_from_v!(rbm, data; wts, ϵ = ϵh)
    # zerosum! first because rescaling preserves the zero-sum gauge
    zerosum && zerosum!(rbm)
    rescale && rescale_hidden_activations!(rbm)

    for iter in 1:iters
        idx = sample(1:_nsamples(data), batchsize; replace = false)
        vd, wd = data[.., idx], wts[idx]

        # negative phase: the method samples the model
        vm = negative_samples!(state, rbm, vd)
        ∂m = ∂free_energy(rbm, vm)

        # positive phase
        ∂d = ∂free_energy(rbm, vd; wts = wd, moments)

        # weighted minibatch bias correction, in the gradient eltype
        batch_weight = convert(float(real(eltype(∂d.w))), mean(wd) / wts_mean)
        ∂ = (∂d - ∂m) * batch_weight

        # regularization, and projection of the gradient onto the zerosum gauge
        ∂regularize!(∂, rbm, regularization)
        zerosum && zerosum!(∂, rbm)

        # feed gradient to Optimiser rule
        gs = (; visible = ∂.visible, hidden = ∂.hidden, w = ∂.w)
        state.optimiser, state.ps = update!(state.optimiser, state.ps, gs)
        _validate_layer_parameters(rbm)

        # these leave the distribution unchanged
        standardize_hidden_from_v!(rbm, vd; wts = wd, damping, ϵ = ϵh)
        zerosum && zerosum!(rbm)
        rescale && rescale_hidden_activations!(rbm)

        callback(; rbm, state, iter, vd, wd, ∂, vm)
    end
    finalize_training!(state, rbm)
    return state
end

# Argument checks of `train!`. Returns the mean data weight and the effective batch size.
function _check_training_args(rbm, data::AbstractArray, wts::AbstractVector, batchsize::Int)
    @assert size(data) == (size(rbm.visible)..., _nsamples(data))
    _validate_layer_parameters(rbm)
    batchsize > 0 || throw(ArgumentError("batchsize must be positive"))
    _nsamples(data) > 0 || throw(ArgumentError("data must contain at least one sample"))
    length(wts) == _nsamples(data) ||
        throw(DimensionMismatch("length(wts) must equal the number of data samples"))
    validate_wts(wts)
    return mean(wts), min(batchsize, length(wts))
end

_nsamples(x::AbstractArray) = size(x, ndims(x))

# `n` samples of the visible layer of `rbm` with zero inputs
function _default_fantasy_chains(rbm, n::Int)
    return sample_from_inputs(rbm.visible, Falses(size(rbm.visible)..., n))
end
