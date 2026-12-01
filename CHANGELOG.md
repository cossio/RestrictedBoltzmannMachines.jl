# Changelog

All notable changes to this project will be documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

- **Breaking**: a single function, `train!`, replaces `pcd!` and `ptt!`. The training
  method is an argument, `train!(rbm, data, method; ...)`: `PCD(; steps)` (the default),
  `PTT(; ...)`, or the new `CD(; steps)`, Contrastive Divergence. A method only describes
  what to do. What a run remembers is its state (`PCDState`, `CDState` or `PTTState`: the
  method, the optimiser state, the parameters, and the chains or the ladder), which
  `train!` returns in place of `(state, ps)`; `train!(rbm, data, state; ...)` continues
  that run. To migrate:
  - `pcd!(rbm, data; steps = 10, kwargs...)` becomes
    `train!(rbm, data, PCD(; steps = 10); kwargs...)`, and `pcd!(rbm, data; kwargs...)`
    becomes `train!(rbm, data; kwargs...)`.
  - The `vm`, `ps` and `state` keywords are gone. Build the state instead, with
    `init_training(method, rbm, nchains; optim, ps)`, or with
    `PCDState(method, rbm, chains; optim, ps)` to provide the chains, and pass it in place
    of the method. A run that continues keeps the optimiser of its state, so it takes no
    `optim`.
  - `ptt!(rbm, data; ladder, kwargs...)` becomes `train!(rbm, data, state; kwargs...)` with
    `state = init_training(PTT(; ...), rbm, nchains; nreservoir, nfree, optim)`, whose
    ladder is `state.ladder`. The settings `steps`, `sweeps`, `α`, `αmin`, `anneal`,
    `check` and `final_check` of `ptt!` and of the `TrajectoryLadder` constructor now
    belong to `PTT(; ...)`: the ladder no longer has the fields `sweeps`, `α` and `αmin`,
    and is built by `TrajectoryLadder(method, rbm; nchains, nreservoir, nfree)`.
    `freeze!(ladder; steps, check)` becomes `freeze!(state; check)` or
    `freeze!(method, ladder; check)`. The learning rate halvings are counted in
    `state.halvings`, across the runs that continue from the state.
  - Callbacks are called as `callback(; rbm, state, iter, vd, wd, ∂, vm)`: the optimiser
    state is `state.optimiser`, the parameters `state.ps`, and the ladder `state.ladder`,
    in place of the keywords `optim`, `state`, `ps` and `ladder`.

  A new training method is a subtype of `AbstractTrainingMethod`, with a state that is a
  subtype of `AbstractTrainingState`, implementing `init_training` and `negative_samples!`.

## 8.0.0

- Fix loss of accuracy in the conditional means and variances of `ReLU` and dReLU-family
  layers for negative inputs (up to `6e-4` relative error in `Float32`), and in the weights
  of the two sides of dReLU-family units with deep wells.
- Fix cancellation in stochastic `log_pseudolikelihood` and
  `log_pseudolikelihood_sites` for discrete visible layers with Gaussian hidden
  layers, preserving small conditional terms in Float32
  ([#278](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/278)).
- Fixed `mode_h_from_v` and `mode_v_from_h` for `Potts` and `PottsGumbel` layers
  returning invalid multi-hot configurations when categories tie. Modes now select
  the first maximizing category at each site and remain one-hot
  ([#280](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/280)).
- Fix inaccurate tail means, negative variances and incorrect parameter gradients
  for `ReLU` and dReLU-family layers, especially with `Float32` parameters. Hidden
  standardization now remains finite for these tail inputs
  ([#276](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/276)).
- Hidden standardization uses unit scales when the computed scales are zero, keeping
  `StandardizedRBM` energies finite for saturated or deterministic hidden units,
  including during the initial standardization in `pcd!`
  ([#275](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/275)).
- `HopfieldRBM(g, w)` now keeps its default hidden parameters on the input array
  backend, so device inputs support `rescale_weights!` and default `pcd!` training
  ([#283](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/283)).
- `initialize!`, `pcd!` and `ptt!` no longer run out of GPU memory when standardizing the
  hidden units of a `StandardizedRBM` on a large dataset
  ([#267](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/267)): the
  conditional statistics of `ReLU`, dReLU-family and `Binary` layers use far less memory
  and are faster. On CPUs, `moments_from_inputs` of `ReLU` and dReLU-family layers returns
  a reinterpreted array instead of an `Array`.
- Add equilibrium training by Parallel Trajectory Tempering
  ([Béreux et al., 2026](https://arxiv.org/abs/2607.27077)): `ptt!` trains an `RBM` or a
  `StandardizedRBM` (including a `CenteredRBM`) like `pcd!`, keeping the persistent chains at equilibrium by replica exchange with frozen
  checkpoints of the training trajectory, held by a `TrajectoryLadder`. The ladder also
  estimates the partition function along training, through `log_partition(ladder)` and
  `log_likelihood(ladder, v)`. `ptt!` ends each run by freezing the trained model as the
  last checkpoint, so that `ladder.samples` are equilibrium samples of it. Each new
  checkpoint checks its samples for equilibrium by Gibbs sampling (`check` and
  `final_check` steps), and `ptt!` warns if they drift; `nfree` free chains, never
  exchanged with the ladder, can join the negative phase to suppress basins that the
  ladder cannot reach. Adds the `CossimDescent` optimiser rule used in the paper, whose
  learning rate adapts to the alignment of successive gradients. LogStatFunctions is a new
  dependency.
- **Breaking**: `pcd!` draws each minibatch as an independent uniformly random subset of
  the data (without replacement within the minibatch) instead of cycling through a fresh
  permutation of the data per epoch. Its `shuffle` keyword and the `infinite_minibatches`
  iterator are removed. MLUtils is no longer a dependency; StatsBase is a new one.
- **Breaking**: `CenteredRBM` is now an alias for a `StandardizedRBM` whose scales are
  lazy ones (`FillArrays.Ones`, such as `Trues`), instead of a separate struct. Centered models are thus
  `StandardizedRBM`s (code dispatching on `StandardizedRBM` now receives them too) and
  use its methods, which keep their scales fixed: in-place standardization to other
  scales throws, and fitting statistics from data only updates their offsets. The HDF5
  format is unchanged.
- **Breaking**: the centered API is replaced by the `StandardizedRBM` one: `center` and
  `uncenter` by `standardize` and `unstandardize`, `center!` by `standardize!`, and
  `center_visible_from_data!`, `center_hidden_from_data!` and `center_from_data!` by
  `standardize_visible_from_data!` and `standardize_hidden_from_v!`. The new
  `standardize(rbm, offset_v, offset_h)` and `standardize!(rbm, offset_v, offset_h)` change
  the offsets and keep the scales (`standardize(rbm::RBM, offset_v, offset_h)` returns a
  `CenteredRBM`), and `standardize!(rbm)` resets the offsets to zero and the scales to one.
- **Breaking**: a single `pcd!` trains both `StandardizedRBM` and `CenteredRBM`. Its
  `rescale_hidden` keyword is renamed `rescale`, and the centered `hidden_offset_damping`
  becomes `damping`. Training now also sets the hidden standardization of a
  `StandardizedRBM` from the data before the first update, as it already did for the
  offsets of a `CenteredRBM`. `rescale_hidden_activations!` on a `CenteredRBM` normalizes
  the hidden weights (its scales cannot absorb the gauge), as the centered `pcd!` did.
- `pcd!` on a plain `RBM` trains it as the equivalent `StandardizedRBM` whose offsets and
  scales are fixed to zero and one, with identical results. It thus also accepts the
  standardization keywords (`damping`, `ϵv`, `ϵh`), which have no effect on a plain
  `RBM`.
- **Breaking**: `standardize_hidden_from_v!` defaults to `damping = 1`, so it sets the
  hidden standardization as documented; the previous default, `0`, changed nothing.
- `initialize!(rbm, [data])` now also accepts any `StandardizedRBM`, with and without
  `data`. It initializes the parameters as for the equivalent plain `RBM` and sets the
  offsets and scales from `data`, or to zero and one without `data`, discarding the
  previous offsets and scales (previously only the `CenteredRBM` method with `data`
  existed, and the result depended on the previous offsets).
- Fix `initialize!(rbm, data)` for `nsReLU` visible units by accepting the shared
  `ϵ` keyword, while preserving their fixed-scale initialization
  ([#282](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/282)).
- Requires Adapt 4.7 or later.
- `metropolis` and `metropolis!` now accept a single configuration without batch
  dimensions, like the other samplers, instead of throwing a `MethodError`. The
  accept/reject step is broadcast over the batch, so it also runs on device arrays. The
  random stream of the sampler changes, as the acceptance test now draws a uniform number
  per chain instead of an exponential one.
- `log_partition` (by exhaustive enumeration) and `log_likelihood` now also accept a
  `CenteredRBM`. They dispatch on the generic `free_energy` interface instead of
  carrying separate `RBM` and `StandardizedRBM` methods.
- `log_pseudolikelihood` (and `log_pseudolikelihood_exact`,
  `log_pseudolikelihood_sites`) now support `Gaussian` visible layers with
  `Gaussian` hidden layers, using the closed-form Gaussian conditionals. The
  returned values are log-densities of each site given the others; sites whose
  conditional precision is not positive give `-Inf`. Previously these calls
  raised a `MethodError`. `CenteredRBM` and `StandardizedRBM` with Gaussian
  layers are supported through their equivalent plain `RBM`.
- **Breaking**: regularization is given by regularizer objects. `pcd!` and `ptt!` take
  `regularization`, an `AbstractRegularizer`, instead of the keywords `l2_fields`,
  `l1_weights`, `l2_weights` and `l2l1_weights`, which are removed. The penalties are
  `L2FieldsRegularizer(λ)`, `L1WeightsRegularizer(λ)`, `L2WeightsRegularizer(λ)` and
  `L2L1WeightsRegularizer(λ)`, combined by a `CompositeRegularizer` (empty by default:
  no regularization). A new regularizer subtypes `AbstractRegularizer` and implements
  `∂regularize!(∂, rbm, regularizer)` and the newly public
  `regularization_penalty(rbm, regularizer)` for a plain `RBM`; these also regularize a
  `StandardizedRBM`, on the parameters of its equivalent plain `RBM`, pulling the
  gradient back to its own parameters (now also for penalties on the hidden layer). The
  `regularize_unstandardized` keyword of `pcd!`, `ptt!`, `∂regularize!` and
  `regularization_penalty` is removed: to penalize the standardized parameters
  themselves, wrap the regularizer in a `StandardizedParametersRegularizer` (a
  `CompositeRegularizer` can mix both). `∂regularize!` takes the regularizer as its third
  argument and loses the `zerosum` keyword: the trainers project the gradient onto the
  zerosum gauge themselves.
- `aise` and `raise` now interpolate the energy coefficients of quadratic layers,
  including absolute precisions and the two branches of the ReLU variants. Equivalent
  models with opposite precision signs no longer produce NaNs along the annealing path
  ([#279](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/279)).
- Fix overflow in `moments_from_samples` and `∂free_energy` for `Gaussian` and
  `ReLU` layers with narrow integer samples, including weighted batches
  ([#277](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/277)).

## 7.1.0

- Mark the training-extension surface as `public`: `∂free_energy`,
  `∂regularize!`, `sample_from_inputs`, `moments_from_samples`,
  `infinite_minibatches`, `uniform_wts` (renamed from the internal
  `uniform_weights`), `validate_wts` (renamed from the internal
  `_validate_weights`), `wmean`, `wsum`,
  `rescale_weights!`, `rescale_hidden_activations!`, `center_from_data!`,
  `center_visible_from_data!`, `center_hidden_from_data!`,
  `standardize_visible_from_data!`, and
  `standardize_hidden_from_v!`. The `wts` spelling avoids confusion with the
  RBM weights `w`.
- `validate_wts` now checks with `@assert` and returns `nothing`, so
  invalid training weights raise `AssertionError` (previously `ArgumentError`)
  from `pcd!` and `initialize!`. The `ArgumentError`s for non-positive
  `batchsize` and empty data are unchanged.

## 7.0.0

- The `vm`, `ps`, and `state` keywords of the `pcd!` trainers now compute their
  defaults directly in the signature instead of using `nothing` as a sentinel.
  Passing `nothing` explicitly for these keywords is no longer supported; omit
  the keyword to get the default.
- Training and statistics now use a single weighted code path: when no `wts`
  are given, lazy uniform weights are used instead of a separate unweighted
  path. Uniform weights reduce like plain means without allocating weight
  arrays or promoting eltypes (Float32 training stays Float32 end to end).
  Visible consequences:
  - **Breaking**: `wts` must be an `AbstractVector{<:Real}` and defaults to
    lazy uniform weights; `wts = nothing` is no longer accepted by `pcd!` and
    `initialize!`.
  - `pcd!` callbacks receive lazy uniform weight slices as `wd` for
    unweighted training (previously `nothing`); weighted training callbacks
    receive the minibatch weights as before.
  - Weights are validated once per training run: they must be finite,
    positive reals. Non-real weights are rejected by the signatures;
    non-finite, zero, or negative values raise an `ArgumentError` before any
    mutation; the data must contain at least one sample. `initialize!`
    applies the same validation. Zero-weight samples are thus rejected rather
    than silently dropped — removing observations meant to be excluded (and
    their weights) beforehand is the caller's responsibility. Valid weights
    are used exactly as given: they are never rescaled (the per-iteration
    Float64 normalization is removed without replacement), so extreme weights
    (near `floatmax`, or needing wider-than-`Float64` accumulation) can now
    overflow; ordinary weights are unaffected.
  - Unweighted training with `batchsize` larger than the number of samples now
    clamps the batchsize (as weighted training already did) instead of
    silently performing zero iterations.
- Minibatch iteration now uses `MLUtils.DataLoader`, making MLUtils a direct
  dependency. Training behavior is unchanged (fixed-size minibatches, fresh
  shuffle per epoch).

## 6.2.0

- Layer conditional statistics are now organized around moments arrays. The new
  `moments_from_inputs(layer, inputs)` returns per-configuration conditional
  moments in the same layout as `moments_from_samples`, `∂energy_from_moments`
  accepts trailing batch dimensions, and `∂cgfs` is derived generically as
  `-∂energy_from_moments ∘ moments_from_inputs` (the cgf/energy conjugacy),
  replacing the hand-written per-layer `∂cgfs` chain rules. `∂free_energy` now
  computes both layer gradients through `∂energy_from_moments` — at the data
  moments for one layer and at the conditional moments for the other. Computed
  gradients are unchanged.
- Removed `grad2ave` and `grad2var` (not marked `public`). Use
  `mean_from_moments(layer, moments)` and `var_from_moments(layer, moments)` on
  a moments array (e.g. from `moments_from_inputs`) instead. Unlike `grad2var`,
  `var_from_moments` also supports `nsReLU`, whose variance is recoverable from
  the second moments its dReLU-layout moments array carries.
- The centered `pcd!` trainer updates the hidden offsets with
  `center_hidden_from_data!` (which gained a `damping` keyword), estimating
  `<h>` from the minibatch like the standardized trainer does, instead of
  reading it off the free-energy gradient.
- Fixed `log_pseudolikelihood(rbm, v; exact = true)` with `Potts` visible
  layers erroring on GPU arrays ("illegal conversion to a `Ptr`"): the per-site
  blocks fed to matrix products are now indexed copies instead of views, since
  strided views of GPU arrays dispatch `*` to BLAS.

## 6.1.0

- Removed `logmeanexp`, `logvarexp`, and `logstdexp` (not marked `public`). They
  now live in
  [LogStatFunctions.jl](https://github.com/cossio/LogStatFunctions.jl) with the
  same behavior; replace `using RestrictedBoltzmannMachines: logmeanexp` with
  `using LogStatFunctions: logmeanexp`
  ([#186](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/186)).

## 6.0.0

- The minimum supported Julia version is now 1.11 (was 1.10). This
  enables `public` declarations that mark the supported API explicitly.
- The supported public API is now declared with `public` (the package still
  exports nothing). Only names marked `public` carry the compatibility
  guarantee; everything else remains accessible but may change without a
  breaking release, including internal helpers, the layer-implementation
  contract, the gradient (`∂`) interface, and some documented but not-yet-frozen
  functions (for example `reconstruction_error` and `rescale_weights!`).
- **Breaking**: dropped the `DiffRules` dependency (unused) and raised the lower
  bounds of several dependencies: `Optimisers` to 0.4, `CUDA` to 5, `HDF5` to
  0.17.

- **Breaking**: Unbiased Contrastive Divergence has moved to a separate package,
  [ucdRBMs.jl](https://github.com/cossio/ucdRBMs.jl). `ucd!`, `unbiased_sample`,
  `unbiased_estimator`, and `UnbiasedSample` are no longer part of this package;
  add `ucdRBMs` and replace `using RestrictedBoltzmannMachines: ucd!` with
  `using ucdRBMs: ucd!`. Behavior is unchanged.

- **Breaking**: the `pcd!` trainers (plain, centered, and standardized) now all
  invoke their `callback` with the same keywords,
  `(; rbm, optim, state, ps, iter, vd, wd, ∂, vm)`. Previously each trainer
  passed a different subset. Callbacks that spell out the exact keyword list
  must be updated; more robustly, slurp unused keywords with a trailing `_...`
  ([#170](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/170)).
- `pcd!(::CenteredRBM)` now accepts the `shuffle`, `ps`, and `state` keywords,
  like the other trainers. Defaults preserve the previous behavior (minibatches
  were already shuffled)
  ([#170](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/170)).
- All trainers now reset gauge constraints in the same order: `zerosum!` first,
  then rescaling. Since rescaling hidden units preserves the zero-sum gauge
  while `zerosum!` perturbs weight norms, both constraints now hold exactly
  after every update. For `StandardizedRBM` the two orders are mathematically
  equivalent, so its (most tested) trajectory is unchanged; for the plain-`RBM`
  trainers the weights are now exactly unit-norm after each update instead of
  approximately; `pcd!(::CenteredRBM)` already used this order
  ([#170](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/170)).
- **Breaking**: Removed internal helpers that had no callers left in the
  package (they were unused by `src/` and `ext/`, but importable, tested, and
  rendered in the API reference docs, so removing them is breaking):
  `block_matrix_logdet` and `block_matrix_invert` (the whole
  `src/util/linalg.jl` file), `moving_average`, `wsum`, `broadlike` and
  `first_argument`, `sizedims`, and the non-mutating `∂regularize` and
  `∂regularize_weights` (use `∂regularize!` instead)
  ([#173](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/173)).
- **Breaking**: Removed the `iterate_states(::Potts)` stub (which only threw
  `error("not implemented")`) and narrowed `collect_states` to
  `Union{Binary, Spin}`; Potts enumeration was never implemented and the old
  signature was misleading (calls with a Potts layer now throw `MethodError`
  instead of `ErrorException`)
  ([#173](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/173)).
- Removed the internal, non-exported substitution-matrix reference
  implementation of the pseudolikelihood from the package
  (`substitution_matrix_sites`, `substitution_matrix_exhaustive`, their
  `_2states` helpers, and the generic `log_pseudolikelihood_sites` /
  `log_pseudolikelihood_exact` methods). These functions were unreachable
  through normal dispatch — every supported visible layer has a specialized
  fast path that shadows them — and only served as test oracles. They now live
  in a test-only module, `test/pseudolikelihood_reference.jl`. Code that
  imported them by name must be updated
  ([#172](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/172)).
- Fixed `free_energy_h(::CenteredRBM, h)`, which previously fell through to the
  plain `RBM` method and omitted the visible-offset correction term, making it
  inconsistent with `free_energy` and with `free_energy(mirror(rbm), h)`. It now
  includes the correction, matching the `StandardizedRBM` behavior
  ([#170](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/170)).
- `∂free_energy_v`, `∂free_energy_h`, and `regularization_penalty` now also
  accept `CenteredRBM` (they previously raised a `MethodError`), and
  `∂regularize!` for `CenteredRBM` accepts the `regularize_unstandardized`
  keyword with the same meaning as for `StandardizedRBM`
  ([#170](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/170)).
- `sample_v_from_v` and `sample_h_from_h` for `CenteredRBM` now assert that the
  configuration size matches the layer size, like the other RBM types.

## 5.8.1

- Fixed `log_pseudolikelihood(...; exact=true)` for `StandardizedRBM` and
  `CenteredRBM`, whose forwarding methods previously dropped keyword arguments
  and raised a `MethodError` ([#145](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/145)).
- Accelerated exact `log_pseudolikelihood(...; exact=true)` for RBMs with
  Gaussian hidden units by evaluating the quadratic Gaussian cumulant
  analytically instead of recomputing it for every visible-site substitution.
  The new Binary, Spin, Potts, and PottsGumbel paths preserve multidimensional
  batches, dense Potts inputs, and GPU-compatible array semantics while
  substantially reducing runtime and allocations. Exact paths for other
  hidden layers now reuse their hidden-input buffers, roughly halving allocated
  memory.
- Raised the minimum supported ChainRulesCore version to 1.25.2, which fixes an ambiguous `ProjectTo{NoTangent}` call involving thunks during Zygote differentiation.
- Fixed `pcd!(::StandardizedRBM)` producing non-finite parameters and energies when visible data has zero-variance coordinates, such as constant Binary features or absent Potts categories. Such centered coordinates now use a neutral unit scale; nonconstant coordinates and explicit positive `ϵv` behavior are unchanged ([#139](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/139)).
- Fixed weighted training in plain, centered, and standardized `pcd!`, and in
  `ucd!`, so that zero-weight observations are ignored: they are removed before
  mini-batches are formed and therefore do not consume the requested `iters`,
  which continues to count parameter updates. Training weights must be finite,
  real, and nonnegative, with at least one positive weight; invalid or globally
  all-zero weights throw an `ArgumentError` before any parameter update. In
  addition, `wmean` (and
  everything built on it: `batchmean`, `moments_from_samples`, `∂free_energy`,
  the standardization statistics, ...) now ignores zero-weight samples exactly
  — even samples with non-finite entries — and accumulates weights internally
  in `Float64` (or a wider type when the weights are wider), normalized by the
  largest weight, so extreme finite weights cannot overflow the weighted sums. The default number of fantasy particles in
  `pcd!` and of
  coupled chains in `ucd!` equals the requested `batchsize`
  ([#143](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/143)).
- Fixed `pReLU` models silently evaluating or continuing PCD training after mutable `η` parameters became nonfinite or left the documented open interval `(-1, 1)`. Invalid values now fail at construction and evaluation, and plain, centered, and standardized `pcd!` validate immediately before training and after every optimizer update. The documentation recommends `xReLU` or `nsReLU` for unconstrained learned asymmetry ([#141](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/141)).
- Fixed `log_partition` for Gaussian-Gaussian RBMs, which could return a plausible finite value for a non-normalizable model when the indefinite joint precision had a positive determinant. It now validates the `abs(γ)` joint precision with a checked Cholesky factorization and returns `+Inf` for singular or indefinite models ([#142](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/142)).
- Fixed `rescale_weights!` for plain, centered, and standardized RBMs so hidden units with zero-norm incoming weights remain finite and unchanged while every nonzero incoming-weight column is normalized (the equivalent unstandardized column for `StandardizedRBM`). This prevents default `pcd!` from corrupting zero-initialized continuous-hidden models such as `HopfieldRBM` ([#140](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/140)).

## 5.8.0

- Added support for weighted data (`wts` keyword) in `pcd!` for `StandardizedRBM`, matching the plain-`RBM` trainer: weighted visible moments, weighted minibatch gradients with the weighted-minibatch bias correction, and weighted updates of the visible/hidden standardization statistics. The `callback` now also receives the minibatch weights `wd` (equal to `nothing` when `wts` is not given), consistent with the plain-`RBM` trainer; callbacks that spell out the full keyword list must accept the new keyword (or, more robustly, take a trailing `_...` slurp).

## 5.7.0

- Fixed `xReLU(layer::nsReLU)`, which built the fixed `γ = 1` array with `ones(size(layer.θ))`, always returning a host `Array{Float64}`. Since this conversion backs `energies`, `cgfs`, `∂cgfs`, `sample_from_inputs` and the other moment functions of `nsReLU`, it promoted the entire hidden-layer computation to `Float64` and, on GPU, forced a host allocation plus a host→device transfer on every call. It now uses `one.(layer.θ)`, preserving both eltype and device ([#119](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/119)).
- Fixed `rescale_weights!(::CenteredRBM)`, which changed the modeled distribution (not a gauge transformation) when the hidden units are continuous and the hidden offsets are nonzero: it delegated to the plain-`RBM` method, rescaling the hidden layer and the weights but not `offset_h`, even though the interaction involves `h - offset_h`. This corrupted `pcd!` training of centered RBMs with continuous hidden units (`rescale=true` is the default). Added `rescale_hidden!(::CenteredRBM, λ)` and `weight_norms(::CenteredRBM)`, mirroring the `StandardizedRBM` methods. `rescale_weights!(::CenteredRBM)` now returns a `Bool` (whether the rescaling was applied) instead of the RBM, consistent with the `RBM` and `StandardizedRBM` methods.
- Added a `grad2var` method for `PottsGumbel` (same formula as `Potts`: the units are one-hot, so the variance follows from the mean). No `grad2var` exists for `nsReLU`: without a scale parameter, the second moment cannot be recovered from the first-order cgf gradients.
- Added tests for more previously uncovered paths: free-energy invariance of in-place `zerosum!` on PottsGumbel RBMs, `nsReLU` through the generic layer-interface property tests, exact `mode_from_inputs` values for discrete layers, `colors`/`sitedims`/`sitesize`, the law of total variance for `total_meanvar_from_inputs` across all layer types, scalar layer kernels (`binary_var`, `spin_cfg`, `relu_rand`, `drelu_cgf`, ...), the ReLU-as-dReLU-limit identities, `shift_fields` for `PottsGumbel`/`nsReLU`, the no-op branches of `rescale_activations!`/`rescale_hidden!` for layers without scale parameters, the `zerosum` keyword of `∂regularize!`, a deterministic value check for `reconstruction_error`, and `Float32` HDF5 round-trips.

## 5.6.0

- Fixed the no-argument methods `standardize_visible(::StandardizedRBM)` and `standardize_hidden(::StandardizedRBM)`, which always threw a `MethodError` (they broadcast `ones` instead of `one` over the scale arrays).
- Removed `src/train/minibatches.jl` (`minibatches`, `minibatch_count`, `training_epochs`), which was dead code: it was not included in the module (superseded by `infinite_minibatches`).
- Added tests for many previously uncovered paths: the generic (substitution-matrix) pseudolikelihood reference implementations against the specialized fast paths, the stochastic pseudolikelihood estimator, PottsGumbel pseudolikelihood delegations, `CenteredRBM`/`StandardizedRBM` constructors and gauge helpers, `zerosum!` of a `CenteredRBM` with Potts hidden layer, weighted `batchcov`/`batchstd`, HDF5 error paths, and more.
- Added gradient projections `zerosum!(∂, ::StandardizedRBM)` and `zerosum!(∂, ::CenteredRBM)`, which project the gradient so that a gradient step doesn't modify the zerosum gauge of the equivalent unstandardized (uncentered) model, consistent with the gauge introduced in [#108](https://github.com/cossio/RestrictedBoltzmannMachines.jl/pull/108). `∂regularize!` for these models gains the same `zerosum` keyword as the plain-`RBM` method, and their `pcd!` trainers now pass `zerosum` through to it, projecting the gradient every iteration like the plain path does ([#110](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/110)).
- Fixed `zerosum!(∂, ::RBM)`, which was discarding the Potts field gradients entirely instead of projecting them: it applied the zerosum over dim 1 of the `par`-shaped gradient arrays `(1, Q, ...)`, which is the singleton parameter-type dimension rather than the color dimension, zeroing `∂.visible`/`∂.hidden`. This silently froze Potts fields during `pcd!` training whenever `zerosum=true` (the default). The projection now acts on the color dimension.

## 5.5.0

- Added HDF5 support for the ReLU-family layers (`ReLU`, `dReLU`, `pReLU`) and for `CenteredRBM` serialization [#103](https://github.com/cossio/RestrictedBoltzmannMachines.jl/pull/103).
- Fixed `zerosum!` for `StandardizedRBM` and `CenteredRBM` with nontrivial offsets/scales. Previously it applied the plain-`RBM` zerosum to the standardized (centered) parameters directly, which changed the modeled distribution (not a gauge transformation) — corrupting `pcd!` training of such models with Potts layers. The zerosum gauge is now imposed on the equivalent unstandardized (uncentered) model, preserving free energies up to an additive constant. Also added out-of-place `zerosum(::StandardizedRBM)` and `zerosum(::CenteredRBM)`.

## 5.4.0

- Added `ucd!` trainer (Unbiased Contrastive Divergence) and `unbiased_sample` sampler.
- Restored support for Julia LTS (v1.10).
- `log_pseudolikelihood` is now GPU friendly (no scalar indexing) [#101](https://github.com/cossio/RestrictedBoltzmannMachines.jl/pull/101).
- Layers, RBMs (including `CenteredRBM`, `StandardizedRBM`) and `∂RBM` now implement the [Adapt.jl](https://github.com/JuliaGPU/Adapt.jl) interface, so generic device transfers like `adapt(CuArray, rbm)` work with any GPU array backend. `gpu`/`cpu` are now generic methods built on Adapt, and `CenteredRBM` gains GPU transfer. Added GPU-semantics tests that run on CI without GPU hardware, using JLArrays with `allowscalar(false)` [#102](https://github.com/cossio/RestrictedBoltzmannMachines.jl/pull/102).

## 5.3.2

- Fixed weighted centered PCD initialization and empty `shuffleobs` inputs [a33d7b4](https://github.com/cossio/RestrictedBoltzmannMachines.jl/commit/a33d7b441507b743c55f7af57d681bcca2756418).

## 5.3.1

- Speed up `log_pseudolikelihood` by reusing hidden inputs and local free-energy updates [d01bacb](https://github.com/cossio/RestrictedBoltzmannMachines.jl/commit/d01bacbec488d32fece46d15655ea97933265b14).

## 5.3.0

- Added HDF5 support for `nsReLU` layer.

## 5.2.0

- Added AIS support for `nsReLU` layer.

## 5.1.1

- Internal formatting and import cleanup; no functional changes.

## 5.1.0

- Added `nsReLU` layer.

## 5.0.0

- BREAKING: removed `hidden_statistics_from_inputs`. This was a duplicate of `total_meanvar_from_inputs`.
- Added `rescale_weights!` for `StandardizedRBM`. This normalizes the unstandardized weights attached to each hidden unit.

## 4.2.1

- Fixed `regularization_penalty_fields` for `dReLU` layers, which now correctly sums `abs2(θp)` and `abs2(θn)` instead of only `abs2(θ)`.
- Added `regularization_penalty` method for `StandardizedRBM`, computing the penalty on the equivalent unstandardized parameters.

## 4.2.0

- Added `regularization_penalty`.

## 4.1.0

- Added methods: `total_mean_h_from_v`, `total_mean_v_from_h`, `total_var_h_from_v`, `total_var_v_from_h`.

## 4.0.0

- BREAKING: Changed the way regularization works for standardized and centered RBMs. Now regularization acts as if it was applied to the equivalent normal RBM parameters, whereas before it was applied directly to the weights of the standardized/centered parameterizations.

## 3.9.0

- Support Julia LTS (v1.10).
- Add `∂free_energy_h` method for standardized RBMs.

## 3.8.1

- Fixed CUDA `gpu`/`cpu` dispatch for `StandardizedRBM`, which previously referenced the wrong module prefix.

## 3.8.0

- Move functionality from `CenteredRBMs.jl` to this package.

## 3.7.1

- Added CUDA `gpu`/`cpu` support for `StandardizedRBM`.

## 3.7.0

- Move functionality from `StandardizedRestrictedBoltzmannMachines.jl` to this package.

## 3.6.0

- Move functionality from `RestrictedBoltzmannMachinesHDF5.jl` to this package, through the Extensions mechanism.

## 3.5.0

- Move functionality from `CudaRBMs.jl` to this package, through the Extensions mechanism.
- Move `PottsGumbel` to this package.

## 3.4.1

- Use `default_rng` in place of `GLOBAL_RNG`, which fixes an issue with CUDA [e84438a](https://github.com/cossio/RestrictedBoltzmannMachines.jl/commit/e84438a9d0ef04ad981cd552184c79a1d90dd45f).

## 3.4.0

- Added `SpinRBM` convenience constructor.

## 3.2.5

- Compat with Optimisers v0.3.

## 3.2.0

- Patch CUDA issue with Potts due to https://github.com/JuliaGPU/CUDA.jl/issues/1957.
- `callback` now receives `state` too.

## 3.1.0

- `visible_cgf`, `free_energy_h`, `free_energy_v`, and gradients.

## 3.0.0

- BREAKING: `rescale_hidden!` returns `true` or `false` depending on whether the hidden units were rescaled or not.

## 2.3.0

- Compat with FillArrays v1.

## 2.2.0

- Initialization from data for dReLU, pReLU, xReLU.

## 2.1.1

- Fix mirror.

## 2.1.0

- Allow division of ∂RBM by a scalar.

## 2.0.4

- Always convert to weights eltype in ∂interaction_energy (previously, converted only in some cases).

## 2.0.3

- Convert to weights eltype in ∂interaction_energy (fix #10).

## 2.0.2

- Fix batch weight correction (https://github.com/cossio/RestrictedBoltzmannMachines.jl/commit/355b5faae78d268f083787c7f92a0e995eee6116).

## 2.0.1

- Close CUDA issue [#20](https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/20).

## 2.0.0

- This CHANGELOG file.
- Rescale weights to norm 1, instead of hidden unit activities to unit variances. This is a simpler way to settle the scale degeneracy between weights and hidden unit activities for continuous hidden units. Commit [here](https://github.com/cossio/RestrictedBoltzmannMachines.jl/commit/4cae554013d7b6ab97a900910ff67d2a43d263b0).
    * Introduce `rescale_weights!(rbm)` to normalize weights attached to each hidden units.
    * Now `pcd!(...; rescale=true, ...)` uses `rescale_weights!`, instead of scaling hidden unit activities to unit variances.
    * BREAKING: Removed `ρh`, `ϵh` keyword arguments from `pcd!`, which used to control the tracking of hidden unit variances during training.
    * BREAKING: `grad2var` has been removed.
- Allow passing `ps`, `state` to `pcd!` to control which parameters are optimized. Now `pcd!` returns `state, ps`, which can be breaking. Commit [here](https://github.com/cossio/RestrictedBoltzmannMachines.jl/commit/05fade7e567f557dba457c287ca4ebf0faab14d4).

## 1.0.0

- Release v1.0.0.

## 0.39

- Now `pcd!(...; iters=n, ...)` performs `n` gradient updates. This replaces the `epochs` setting.
- `pcd` now uses the Optimisers framework instead of Flux. In particular, `optim` expects a `Optimisers.AbstractRule`.

## 0.38
