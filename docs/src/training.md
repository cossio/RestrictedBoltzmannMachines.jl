```@meta
CurrentModule = RestrictedBoltzmannMachines
```

# [Training RBMs with `train!`](@id training)

[`train!`](@ref) trains every model of this package: a plain `RBM`, or a `StandardizedRBM`
(stdRBM), including a `CenteredRBM`. It takes the training method as an argument:

- [`CD`](@ref), Contrastive Divergence,
- [`PCD`](@ref), Persistent Contrastive Divergence (the default),
- [`PTT`](@ref), equilibrium training by Parallel Trajectory Tempering.

There is a single training loop. The methods differ only in how they sample the model for
the negative phase of the gradient, and a plain `RBM` is trained as the equivalent stdRBM
whose offsets and scales are fixed to zero and one, so the extra stdRBM steps below reduce
to nothing for it.

Unbiased Contrastive Divergence (`ucd!`) for binary-binary RBMs lives in a
separate package, [ucdRBMs.jl](https://github.com/cossio/ucdRBMs.jl).

See also the [MNIST example](@ref MNIST) for an end-to-end runnable script.

## Training workflow

The usual training workflow is:

1. Build an RBM (`BinaryRBM`, `GaussianRBM`, `HopfieldRBM`, or `RBM(visible, hidden, w)` for any pair of layers).
2. Prepare data with shape `(size(rbm.visible)..., nsamples)`.
3. Call [`initialize!`](@ref) once on the data. For a stdRBM this also sets the offsets and
   scales from the data (`standardize(...)` to choose them instead).
4. Train with [`train!`](@ref).
5. Monitor training with [`log_pseudolikelihood`](@ref), [`reconstruction_error`](@ref), or a callback.

```julia
train!(rbm, data; iters = 10_000, batchsize = 64)                    # PCD, one Gibbs step per update
train!(rbm, data, PCD(; steps = 10); iters = 10_000, batchsize = 64)
train!(rbm, data, CD(; steps = 10); iters = 10_000, batchsize = 64)
```

## How `train!` works

At each training iteration, [`train!`](@ref):

1. draws a mini-batch from data,
2. asks the training method for samples of the model,
3. computes positive and negative phase gradients (`∂d - ∂m`),
4. applies optional regularization,
5. updates parameters through an `Optimisers.jl` rule,
6. reapplies gauge constraints (`zerosum!`, `rescale_weights!` when enabled).

### Training methods

A method is a plain description of how to sample the model, such as `PCD(; steps = 10)`. It
holds no state:

- [`CD`](@ref)`(; steps = 1)` starts the chains at the mini-batch at every update, and
  runs `steps` Gibbs steps.
- [`PCD`](@ref)`(; steps = 1)` keeps persistent chains (fantasy particles) across updates,
  each of which runs `steps` Gibbs steps.
- [`PTT`](@ref) keeps the persistent chains at equilibrium: see
  [Equilibrium training with `PTT`](@ref ptt_training).

Methods follow the design of the rules of `Optimisers.jl`: what a method remembers between
updates is its *sampler*, built by [`init_sampler`](@ref) as `Optimisers.init` builds the
state of a rule, and advanced by [`negative_samples!`](@ref) as `Optimisers.apply!` does.
The sampler of `PCD` is the array of chains, that of `PTT` its
[`TrajectoryLadder`](@ref), and `CD` has none. These two functions are all that a new
method implements.

### The training state

`train!` returns a [`TrainingState`](@ref), with four parts: the `method`, its `sampler`,
the state of the `optimiser`, and the parameters `ps` that it updates. Given the state
instead of a method, `train!` continues that run:

```julia
state = train!(rbm, data, PCD(; steps = 10); iters = 1000, batchsize = 64)
train!(rbm, data, state; iters = 1000, batchsize = 64) # 1000 more updates, with the same chains and optimiser
```

Given a method, `train!` starts a new run, with as many chains as the mini-batch. The
keywords `optim`, `ps` and `sampler` choose otherwise:

```julia
train!(rbm, data, PCD(); optim = Adam(1e-4), ps = (; w = rbm.w))  # optimize the weights only
train!(rbm, data, PCD(); sampler = init_sampler(PCD(), rbm, 1000)) # 1000 chains
train!(rbm, data, PCD(); sampler = chains)                         # these chains
train!(rbm, data, state.method; state.sampler, optim = Adam(1e-4)) # the chains of a run, with a new optimiser
```

### Important arguments for `train!(rbm, data, method; ...)`

- Optimization:
  - `iters`: number of completed parameter updates (callbacks see `iter = 1:iters`),
  - `batchsize`: mini-batch size,
  - `optim`: optimizer rule of a new run (default `Adam()`; `Adam(1e-4)` for `PTT`),
  - `ps`: the parameters that a new run optimizes (by default, all of them).
- Sampling:
  - `sampler`: the sampler of a new run, such as the initial chains of `PCD`.
- Data handling:
  - `wts`: optional finite, positive sample weights,
  - `moments`: data sufficient statistics (defaults to layer moments from `data`).
- Regularization:
  - `regularization`: an [`AbstractRegularizer`](@ref), see [Regularization](@ref regularization) below.
- Gauge:
  - `zerosum` (Potts-family gauge),
  - `rescale` (weight normalization, mainly relevant for continuous hidden units).
- Monitoring:
  - `callback`: called at every update as `callback(; rbm, state, iter, vd, wd, ∂, vm)`,
    where `vd` and `wd` are the current mini-batch and its weights (lazy uniform weights
    if `wts` was not given), `∂` the gradient, and `vm` the samples of the model. Define
    callbacks with a trailing `_...` slurp (e.g. `callback(; rbm, iter, _...) = ...`) to
    stay robust if more keywords are added.

## Weighted data

[`train!`](@ref) accepts optional per-sample weights through `wts`, with every method and
model. Weights must be finite, positive reals: zero or negative weights fail validation
with an `AssertionError`. Drop observations meant to be excluded (with their weights)
before calling [`train!`](@ref).

## Training a `StandardizedRBM` (stdRBM)

For a `StandardizedRBM`, [`train!`](@ref) follows the same loop, with extra steps to keep
the standardized parameterization stable during learning. It also trains a `CenteredRBM`,
the special case whose scales stay fixed to one, so that only its offsets are fitted.

In addition to the standard updates, it:

1. sets the visible and hidden standardization from data before training
   (`standardize_visible_from_data!`, `standardize_hidden_from_v!`),
2. updates the hidden standardization from current mini-batches (`standardize_hidden_from_v!`),
3. optionally fixes the scale gauge of the hidden units (`rescale_hidden_activations!`:
   absorbing `scale_h` for a `StandardizedRBM`, normalizing the weights for a `CenteredRBM`),
4. can regularize either standardized or unstandardized parameters.

### stdRBM-specific arguments

- Standardization controls:
  - `damping`: smoothing factor for hidden standardization updates (`0 ≤ damping ≤ 1`),
  - `ϵv`, `ϵh`: pseudocount-like stabilizers for visible/hidden standardization.

Other arguments, including `rescale` and `callback`, are the same as for a plain `RBM`.
A plain `RBM` also accepts the stdRBM-specific arguments, which have no effect on it.

## [Regularization](@id regularization)

The `regularization` keyword of [`train!`](@ref) takes an
[`AbstractRegularizer`](@ref), a penalty added to the training objective:

- [`L2FieldsRegularizer`](@ref)`(λ)`: L2 penalty on the visible fields,
- [`L1WeightsRegularizer`](@ref)`(λ)` and [`L2WeightsRegularizer`](@ref)`(λ)`: L1 and L2
  penalties on the weights,
- [`L2L1WeightsRegularizer`](@ref)`(λ)`: the sparsity-promoting penalty of
  [Tubiana et al. (2019)](https://doi.org/10.7554/eLife.39397),
- [`CompositeRegularizer`](@ref)`(regularizers...)`: the sum of several; empty, the
  default, it applies none,
- [`StandardizedParametersRegularizer`](@ref)`(regularizer)`: on a stdRBM, applies
  `regularizer` to the standardized parameters themselves (see below).

```julia
train!(rbm, data; regularization = CompositeRegularizer(L2WeightsRegularizer(1e-3), L2FieldsRegularizer(1e-2)))
```

A regularizer defines the value of its penalty and the gradient of the penalty for a
plain `RBM`, through [`regularization_penalty`](@ref) and [`∂regularize!`](@ref). For
example, an L2 penalty on the fields of the hidden layer:

```julia
import RestrictedBoltzmannMachines as RBMs

struct L2HiddenFieldsRegularizer{T<:Real} <: RBMs.AbstractRegularizer
    λ::T
end

RBMs.regularization_penalty(rbm::RBMs.RBM, reg::L2HiddenFieldsRegularizer) = reg.λ / 2 * sum(abs2, rbm.hidden.θ)

function RBMs.∂regularize!(∂, rbm::RBMs.RBM, reg::L2HiddenFieldsRegularizer)
    selectdim(∂.hidden, 1, 1) .+= reg.λ .* rbm.hidden.θ # the fields are the first parameter row
    return ∂
end
```

The same two methods regularize a stdRBM. The penalty applies to the parameters of the
equivalent plain `RBM`, and its gradient is pulled back to the parameters of the stdRBM:
the plain fields absorb the offsets, so a penalty on the fields also acts on the weights.
To penalize the standardized parameters themselves instead, wrap the regularizer in a
`StandardizedParametersRegularizer`; a `CompositeRegularizer` can mix both.

## [Equilibrium training with `PTT`](@id ptt_training)

On multimodal or scarce data, the persistent chains of [`PCD`](@ref) can fall out of
equilibrium (for instance, getting trapped in some of the modes), which biases the
gradient. [`PTT`](@ref) implements Parallel Trajectory Tempering
([Béreux, Decelle, Furtlehner, Seoane, 2026](https://arxiv.org/abs/2607.27077)), which
keeps the chains at equilibrium by replica exchange with frozen checkpoints of the
training trajectory itself:

```julia
rbm = BinaryRBM(Float32, 784, 200)
initialize!(rbm, data)
method = PTT(; steps = 10)
ladder = init_sampler(method, rbm, 1000) # 1000 chains
train!(rbm, data, method; sampler = ladder, batchsize = 500, iters = 10_000)
log_likelihood(ladder, data) # with the partition function estimated by the ladder
ladder.samples # equilibrium samples of the trained model
```

The settings of the algorithm belong to the method, `PTT(; steps, sweeps, α, αmin, anneal,
check, final_check)`, and what it learns along training to its sampler, the
[`TrajectoryLadder`](@ref), which holds the checkpoints and the persistent chains:

1. It starts from the independent-site model obtained by setting the weights to zero,
   which is sampled exactly and has a known partition function, and builds checkpoints
   along the weights scaled down from those of `rbm`, ending with `rbm` itself.
2. Each training update proposes to exchange every chain with an equilibrium sample of
   the last checkpoint, drawn from a reservoir, and then runs `steps` Gibbs steps.
3. When the swap acceptance between the last checkpoint and the model falls below `α`
   (default `0.3`), the model is frozen as a new checkpoint. Its chains are
   thermalized by exchanges with the reservoir of the previous checkpoint, for a multiple
   of the autocorrelation time of the ladder level of the chains, as in the paper, and
   then collected into a new reservoir. To check that the reservoir is at equilibrium, a
   copy of all its samples runs `check` Gibbs steps (10 000 by default; `final_check`,
   ten times as many by default, at the freeze that ends a run), and `train!` warns if the
   mean of any visible or hidden unit, or the mean free energy, drifts significantly (a
   paired test over the samples, with a Bonferroni correction over the units;
   `ladder.drift` records the drift). The check sees only drift that develops within its
   horizon.
4. Log-partition functions of successive checkpoints are linked by the Bennett
   acceptance ratio, which gives [`log_partition(ladder)`](@ref log_partition(::TrajectoryLadder))
   and [`log_likelihood(ladder, v)`](@ref log_likelihood(::TrajectoryLadder, ::AbstractArray))
   at no extra cost.
5. An update is rejected if it makes the acceptance drop below `αmin` (default `0.1`), or
   below `α` right after a checkpoint, or if the chains of a new checkpoint do not reach
   an acceptance of `αmin` with the previous one once thermalized. The model is then
   restored to the last checkpoint, the learning rate of the optimiser is halved, and the
   optimiser forgets its past gradients (momenta, moment estimates), which would otherwise
   repeat the rejected step. As in the reference implementation, the halving is
   permanent: letting the learning rate grow back at later checkpoints gave several times
   more rejections, and checkpoints frozen at excursions of the model away from the data.
   Rejections can thus stall training, and `train!` warns after repeated halvings. On
   clustered data, an optimiser with momentum, such as `Nesterov` or `Adam`, can make
   the model oscillate across a phase transition, so that its updates keep being
   rejected, whatever its initial learning rate; plain gradient descent (`Descent`)
   can then train through.
6. For discrete visible units, if the distinct configurations of a minibatch have total
   probability above `exp(10)` under `log_partition(ladder)`, which proves that the ladder
   lost track of the mass of the model, `train!` restores the model to the last checkpoint
   and throws. Training can then continue with the same ladder and a smaller learning
   rate (`train!(rbm, data, method; sampler = ladder, optim)`), as the paper recommends
   when its acceptance checks fail.

`PTT` trains plain `RBM`s and stdRBMs from scratch, starting from
[`initialize!`](@ref), with the keywords of [`train!`](@ref), and handles the offsets and
scales of a stdRBM like the other methods. The optimiser must have a learning rate `eta`.
To continue training, pass the state of the previous run, or its ladder as `sampler`:
otherwise `train!` builds a new ladder. The paper uses [`CossimDescent`](@ref), a gradient descent
whose learning rate adapts to the alignment of successive gradients. The default optimiser
is `Adam(1e-4)`, a tenth of the learning rate of the `Adam()` of the other methods, whose
larger steps can be rejected from the first update and freeze a checkpoint every few
updates. On four protein and RNA families, it reached the
best or tied best validation log-likelihood after 100k updates, compared with
`Descent(1e-2)` and `CossimDescent`, at the cost of more checkpoints.

The size of the updates sets how often checkpoints are frozen, each of which costs some
tens of sweeps and the equilibrium check, so a smaller learning rate trades slower learning
for fewer checkpoints.

The checkpoints do not temper everything: training can move mass where neither the chains
nor the checkpoints go, such as a mode of the data abandoned at a phase transition, or
basins dug faster than Gibbs sampling reaches them. The exchanges keep the chains where
the reservoir goes (a chain is replaced by a reservoir sample every sweep or two), so they
never travel far enough to find such basins, and the gradient never suppresses them,
whereas the chains of [`PCD`](@ref), which move by Gibbs sampling alone, fall into them.
Three things help:

- *Free chains*: `init_sampler(method, rbm, nchains; nfree)` adds `nfree` chains that are
  never exchanged with the reservoir, but sampled by Gibbs sampling alone, like the chains
  of `PCD`, and join the chains of the ladder in the negative phase. They fall into the
  basins that training digs, so that the gradient suppresses them. They are not at
  equilibrium, so they bias the gradient as the chains of `PCD` do, in proportion to
  their share `nfree / (nchains + nfree)` of the negative phase; the ladder's samples and
  log-partition functions do not use them.
- More Gibbs steps per update (`steps`), or a smaller learning rate, help the chains keep
  up with the model.
- The equilibrium check of each new checkpoint, which warns when its samples drift.

The check certifies `ladder.samples` and `log_partition(ladder)` only up to its horizon:
drift that develops over more Gibbs steps than `final_check` escapes it (on protein
families, drifts of several nats developed over 10⁵–3·10⁵ steps), and so do basins that
Gibbs sampling does not reach at all. Certify a trained model with long Gibbs runs from
several initializations (random configurations, the data, and `ladder.samples`), whose
moments must agree with each other and with those of `ladder.samples`, and its
log-partition function against an independent estimate, such as annealed importance
sampling ([`aise`](@ref) and [`raise`](@ref)).
Repeated rejections at the same checkpoint can mean that the chains lag behind the model,
so that the acceptance overestimates its overlap with the checkpoint. A larger `steps`
helps if that many Gibbs steps move the chains between the modes of the model. Every
checkpoint is kept in `ladder.checkpoints`, with its log-partition function in
`ladder.logZ`. The log-partition functions accumulate the errors of the successive
estimates, from a few hundredths to about a tenth of a nat per checkpoint, so fewer
checkpoints give more accurate estimates. Like `log_partition(ladder)`, they normalize
`exp(-free_energy(ladder.rbm, v))`; for a stdRBM, the free energies of `unstandardize(rbm)`
differ by a constant, which must be added to the estimates to normalize them (see
[`log_partition(ladder)`](@ref log_partition(::TrajectoryLadder))).

Before returning, `train!` freezes the trained model as the last checkpoint, so that
`ladder.samples` are equilibrium samples of the model itself and `log_partition(ladder)` its
log-partition function, as far as the check of `final_check` Gibbs steps can tell; the paper
samples its trained models this way. The freeze follows the rules of an update: if it is
rejected, the model is restored to the last checkpoint and the learning rate is halved.
Every run thus ends with a checkpoint and the longer check, so continue training in a few
long runs rather than many short ones. To evaluate the model during a run, for instance for
model selection, `freeze!(state.method, state.sampler)` freezes it in the same way from
the callback.

## Practical tuning guidelines

- Start with `PCD()`, of one Gibbs step per update; increase `steps` only if fantasy chains mix too slowly.
- Use `batchsize` large enough for stable gradients but small enough for memory limits.
- Track a metric in `callback` every N iterations instead of every update if evaluation is expensive.
- When using stdRBM, tune `damping` conservatively (small values adapt statistics more smoothly).
