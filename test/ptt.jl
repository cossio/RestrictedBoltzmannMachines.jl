import Random
import RestrictedBoltzmannMachines as RBMs
using Test: @test, @testset, @test_logs, @test_throws
using Statistics: mean
using LogExpFunctions: logsumexp, softmax
using StatsBase: sample, Weights
using EllipsisNotation: (..)
using Optimisers: Adam, ClipGrad, Descent, Nesterov, setup, update!
using RestrictedBoltzmannMachines: RBM, BinaryRBM, Binary, Spin, Potts, Gaussian, xReLU,
    TrajectoryLadder, CossimDescent, PTT, TrainingState, train!, init_sampler, freeze!, initialize!, free_energy,
    log_partition, log_likelihood, collect_states, standardize, StandardizedRBM,
    unstandardize, delta_energy, rescale_hidden!, rescale_weights!, weight_norms,
    rescale_hidden_activations!, standardize_hidden!

Random.seed!(41)

enumerate_states(layer::Union{Binary, Spin}) = collect_states(layer)

function enumerate_states(layer::Potts)
    q, sites = size(layer)
    states = falses(q, sites, q^sites)
    for (n, colors) in enumerate(Iterators.product(ntuple(Returns(1:q), sites)...))
        for (site, color) in enumerate(colors)
            states[color, site, n] = true
        end
    end
    return states
end

total_variation(p::AbstractVector, q::AbstractVector) = sum(abs, p - q) / 2

function empirical_distribution(x::AbstractArray, states::AbstractArray)
    index = Dict(vec(states[.., n]) => n for n in 1:size(states)[end])
    counts = zeros(size(states)[end])
    for n in 1:size(x)[end]
        counts[index[vec(x[.., n])]] += 1
    end
    return counts / size(x)[end]
end

# upper bound on the plug-in total variation between `n` exact samples of `p` and `p`
tv_noise(p::AbstractVector, n::Int) = sum(sqrt.(p .* (1 .- p) ./ n)) / 2

exact_samples(states::AbstractArray, p::AbstractVector, n::Int) =
    states[.., sample(1:length(p), Weights(p), n)]

# a ladder with a single checkpoint, `base`, at equilibrium
function fixed_ladder(model, base, states; nchains::Int, nreservoir::Int)
    chains = exact_samples(states, softmax(-free_energy(model, states)), nchains)
    samples = exact_samples(states, softmax(-free_energy(base, states)), nreservoir)
    return TrajectoryLadder(;
        rbm = model, checkpoints = [base], logZ = [0.0], chains, chains_F = free_energy(model, chains),
        samples, samples_F = free_energy(base, samples)
    )
end

# `n` samples of two noisy modes, a random pattern and its complement, with weights 0.7 and 0.3
function two_modes(N::Int, n::Int)
    ξ = rand(Bool, N)
    data = falses(N, n)
    for s in 1:n
        data[:, s] .= (rand() < 0.7 ? ξ : .!ξ) .⊻ (rand(N) .< 0.1)
    end
    return data
end

random_layer(::Type{L}, sz::Dims) where {L <: Union{Binary, Potts}} = L(; θ = randn(sz...) / 2)
random_layer(::Type{xReLU}, sz::Dims) = xReLU(; θ = randn(sz...) / 2, γ = 0.5 .+ rand(sz...), Δ = randn(sz...) / 2, ξ = randn(sz...) / 2)

@testset "CossimDescent" begin
    st = setup(CossimDescent(0.1, 0.2, 0.5), [1.0, 2.0])
    x = [1.0, 2.0]
    st, x = update!(st, x, [1.0, 0.0]) # no previous gradient: η = 0.1
    @test x ≈ [0.9, 2.0]
    st, x = update!(st, x, [1.0, 1.0]) # aligned: η = 0.15
    @test x ≈ [0.75, 1.85]
    st, x = update!(st, x, [1.0, 0.0]) # aligned: η = min(0.225, 0.2)
    @test x ≈ [0.55, 1.85]
    st, x = update!(st, x, [-1.0, 0.0]) # anti-aligned: η = 0.1
    @test x ≈ [0.65, 1.85]
    @test_throws ArgumentError CossimDescent(0.1, 0.05)
    @test_throws ArgumentError CossimDescent(0.1, 0.2, 1.0)
end

# after a rejected update, the optimiser restarts with half the learning rate
@testset "PTT restarts the optimiser" begin
    ps = (; a = [1.0, -1.0], b = [2.0])
    gs = (; a = [1.0, 0.5], b = [-1.0])
    for (optim, halved) in (
            (CossimDescent(0.1, 0.2), CossimDescent(0.05, 0.2)), (Adam(0.1), Adam(0.05)),
            (Nesterov(0.1, 0.9), Nesterov(0.05, 0.9)), (Descent(0.1), Descent(0.05)),
        )
        state = setup(optim, ps)
        update!(state, deepcopy(ps), gs) # builds up momenta
        RBMs._restart_optimiser!(state, ps)
        @test update!(state, deepcopy(ps), gs)[2] == update!(setup(halved, ps), deepcopy(ps), gs)[2]
    end
    ps = (; a = [1.0], b = 1) # the non-trainable `b` has an empty state
    state = setup(Adam(0.1), ps)
    RBMs._restart_optimiser!(state, ps)
    @test state.a.rule.eta == 0.05
end

#= Replica exchange with the reservoir, followed by Gibbs sampling, must leave the joint
distribution of the chains and the reservoir invariant: starting both exactly at
equilibrium, they must stay at equilibrium within Monte-Carlo error, through updates of
two sweeps each. With xReLU hidden units, the exchange ratios compare the free energies of
two models with different continuous hidden units, which Gibbs sampling alone never does. =#
@testset "no drift: PTT update, $V visible, $H hidden, standardized = $standardized" for (V, vsz, H) in ((Binary, (6,), Binary), (Potts, (3, 3), Binary), (Binary, (6,), xReLU)), standardized in (false, true)
    model = RBM(random_layer(V, vsz), random_layer(H, (3,)), randn(vsz..., 3) * 0.6)
    base = RBM(model.visible, model.hidden, model.w .+ randn(vsz..., 3) * 0.3)
    if standardized
        model = standardize(model, rand(vsz...) / 3, rand(3) / 3, 0.5 .+ rand(vsz...), 0.5 .+ rand(3))
        base = standardize(base, rand(vsz...) / 3, rand(3) / 3, 0.5 .+ rand(vsz...), 0.5 .+ rand(3))
    end
    states = enumerate_states(model.visible)
    p = softmax(-free_energy(model, states))
    p₀ = softmax(-free_energy(base, states))
    method = PTT(; sweeps = 2, α = 0, αmin = 0) # never freezes nor rejects
    ladder = fixed_ladder(model, base, states; nchains = 20_000, nreservoir = 40_000)
    for _ in 1:4
        @test RBMs._ptt_update!(method, ladder, model) === :accepted
        @test total_variation(empirical_distribution(ladder.chains, states), p) < 4tv_noise(p, 20_000)
        @test total_variation(empirical_distribution(ladder.reservoir, states), p₀) < 4tv_noise(p₀, 40_000)
        @test ladder.reservoir_F ≈ free_energy(base, ladder.reservoir)
    end
    @test 0 < ladder.acceptance < 1
end

#= A bimodal Hopfield model, whose Gibbs chains never leave the mode they start in. PTT
equilibrates the relative weights of the two modes through the ladder. Chains moved out of
equilibrium, all into one mode, are exchanged into the reservoir, which is therefore large
enough that this leaves its mode weights unchanged within the tolerance. =#
@testset "PTT mixes between modes" begin
    N = 10
    rbm = RBM(Spin(; θ = fill(0.03, N)), Gaussian(; θ = zeros(1), γ = ones(1)), fill(0.8, N, 1))
    states = enumerate_states(rbm.visible)
    p = softmax(-free_energy(rbm, states))
    up = vec(sum(states; dims = 1) .> 0)
    p_up = sum(p[up]) # exact weight of the mode with positive magnetization
    @test 0.6 < p_up < 0.9

    method = PTT(; check = 0) # no check of this large reservoir
    ladder = TrajectoryLadder(method, rbm; nchains = 1000, nreservoir = 100_000)
    @test length(ladder.checkpoints) > 2 # needs intermediate models
    @test isequal(ladder.drift, (; F = NaN, z = NaN, steps = 0))
    @test abs(log_partition(ladder) - log_partition(rbm)) < 0.05
    @test abs(mean(sum(ladder.chains; dims = 1) .> 0) - p_up) < 4sqrt(p_up * (1 - p_up) / 1000)

    ladder.chains .= 1 # all chains in the positive mode
    gibbs = RBMs.sample_v_from_v(rbm, copy(ladder.chains); steps = 200)
    @test all(sum(gibbs; dims = 1) .> 0) # Gibbs sampling stays in that mode
    for _ in 1:100
        RBMs._ptt_update!(method, ladder, rbm)
    end
    f_up = mean(sum(ladder.chains; dims = 1) .> 0)
    @test abs(f_up - p_up) < 4sqrt(p_up * (1 - p_up) / 1000)
end

#= Issue #270: the exchanges with the samples of the last checkpoint, here all in the minority
mode of the bimodal model above, with weaker couplings, cannot fix samples out of
equilibrium in a direction that Gibbs sampling relaxes slowly, here in hundreds of steps. A
new checkpoint checks its samples by Gibbs sampling a copy of some of them, and warns if
their free energy drifts, but not for samples at equilibrium. =#
@testset "a new checkpoint warns about samples out of equilibrium" begin
    N = 10
    rbm = RBM(Spin(; θ = fill(0.1, N)), Gaussian(; θ = zeros(1), γ = ones(1)), fill(0.45, N, 1))
    states = enumerate_states(rbm.visible)
    p = softmax(-free_energy(rbm, states))
    down = vec(sum(states; dims = 1) .< 0)
    p_down = sum(p[down])
    @test p_down < 0.2
    ladder = TrajectoryLadder(PTT(; check = 0), rbm; nchains = 1000, nreservoir = 10_000)
    ladder.samples .= exact_samples(states[:, down], p[down] / p_down, 10_000)
    ladder.samples_F .= free_energy(rbm, ladder.samples)
    RBMs._reset_reservoir!(ladder)
    @test_logs (:warn, r"out of equilibrium") RBMs._push_checkpoint!(PTT(), ladder, deepcopy(rbm))
    @test mean(sum(ladder.samples; dims = 1) .< 0) > p_down + 0.5 # the samples are left as they are
    @test ladder.drift.F < -1 # towards the up mode, of lower free energy
    @test ladder.drift.z > 10
    @test ladder.drift.steps == RBMs.PTT_RELAXATION_CHECK
    samples = exact_samples(states, p, 1000)
    drift = @test_logs RBMs._check_relaxation(rbm, samples, 1000) # no warning
    @test abs(drift.F) < 0.5 && drift.z < 5 && drift.steps == 1000
    @test isequal(RBMs._check_relaxation(rbm, samples, 0), (; F = NaN, z = NaN, steps = 0)) # disabled
end

#= The mean free energy misses a drift between states of similar free energy, such as the
moments of the issue: here, from one mode of a symmetric bimodal model, which Gibbs
sampling spreads over both without changing the mean free energy. The means of the units
drift by many standard errors, which the check sees. =#
@testset "the equilibrium check sees a drift at constant free energy" begin
    N = 10
    rbm = RBM(Spin(; θ = zeros(N)), Gaussian(; θ = zeros(1), γ = ones(1)), fill(0.45, N, 1))
    states = enumerate_states(rbm.visible)
    p = softmax(-free_energy(rbm, states))
    down = vec(sum(states; dims = 1) .< 0)
    samples = exact_samples(states[:, down], p[down] / sum(p[down]), 10_000)
    drift = @test_logs (:warn, r"out of equilibrium") RBMs._check_relaxation(rbm, samples, 10_000)
    @test abs(drift.F) < 0.2 # ± 0.03
    @test drift.z > 20
    @test drift.steps == 10_000
    @test RBMs._max_zscore(samples, samples) == 0 # nothing moved
    @test RBMs._zscore(0.0, 0.0) == 0 && RBMs._zscore(1.0, 0.0) == Inf
end

#= Free chains start from equilibrium samples of the initial model and are never exchanged:
they move by Gibbs sampling alone, as many steps as the chains of the ladder, and join them
in the negative phase. Without free chains, the negative phase is the chains themselves. =#
@testset "free chains" begin
    rbm = BinaryRBM(randn(6) / 2, randn(3) / 2, randn(6, 3) / 2)
    method = PTT(; steps = 3, anneal = 20, check = 100)
    ladder = TrajectoryLadder(method, rbm; nchains = 50, nreservoir = 200, nfree = 20)
    @test size(ladder.free) == (6, 20) && ladder.free isa typeof(ladder.samples)
    @test all(n -> any(m -> ladder.free[:, n] == ladder.samples[:, m], 1:200), 1:20)
    free₀ = copy(ladder.free)
    Random.seed!(5)
    v = RBMs._negative_samples!(method, ladder, rbm)
    Random.seed!(5)
    @test ladder.free == RBMs.sample_v_from_v(rbm, free₀; steps = 3)
    @test ladder.free != free₀
    @test v == [ladder.chains ladder.free]
    ladder = TrajectoryLadder(method, rbm; nchains = 50, nreservoir = 200)
    @test size(ladder.free) == (6, 0)
    @test RBMs._negative_samples!(method, ladder, rbm) === ladder.chains
end

#= Issue #270: the exchanges keep the chains where the reservoir goes, so training never sees
the basins that it digs outside the reservoir's support, and the gradient never suppresses
them. Here the two modes of a bimodal model are connected by Gibbs sampling in about 10⁵
steps, the reservoir and the data hold samples of the majority mode only, and the ladder
never freezes nor rejects. Fitting the data would suppress the minority mode, which the
ladder's chains never see: its weight stays. Free chains that have reached it (here,
started from samples of the whole model) join the negative phase, so that the gradient
suppresses it, and they leave it as it goes. =#
@testset "free chains suppress mass that the ladder cannot reach" begin
    N = 10
    states = enumerate_states(Spin(; θ = zeros(N)))
    up = vec(sum(states; dims = 1) .> 0)
    p_down(model) = 1 - sum(softmax(-free_energy(model, states))[up])
    weights = map((0, 100)) do nfree
        rbm = RBM(Spin(; θ = fill(0.1, N)), Gaussian(; θ = zeros(1), γ = ones(1)), fill(0.6, N, 1))
        p = softmax(-free_energy(rbm, states))
        @test 0.1 < p_down(rbm) < 0.15
        p_up = p[up] / sum(p[up])
        data = exact_samples(states[:, up], p_up, 5000)
        chains = exact_samples(states[:, up], p_up, 100)
        samples = exact_samples(states[:, up], p_up, 10_000)
        base = deepcopy(rbm)
        ladder = TrajectoryLadder(;
            rbm, checkpoints = [base], logZ = [logsumexp(-free_energy(base, states))], chains,
            chains_F = free_energy(rbm, chains), samples, samples_F = free_energy(base, samples),
            free = exact_samples(states, p, nfree)
        )
        method = PTT(; steps = 2, α = 0, αmin = 0, check = 0, final_check = 0)
        train!(rbm, data, method; sampler = ladder, batchsize = 500, iters = 5000, optim = Descent(3.0e-3))
        @test iszero(ladder.rejections)
        nfree > 0 && @test iszero(mean(sum(ladder.free; dims = 1) .< 0))
        p_down(rbm)
    end
    @test weights[1] > 0.06 # without free chains, the minority mode keeps most of its weight
    @test weights[2] < 1.0e-3 # with them, it is gone
end

@testset "PTT update decisions" begin
    method = PTT() # α = 0.3, αmin = 0.1
    ladder = TrajectoryLadder(method, BinaryRBM(4, 2); nchains = 10)
    for (acceptance, since_checkpoint, status) in (
            (0.5, 0, :accepted), (0.2, 2, :frozen), # freeze when acceptance < α
            (0.2, 1, :rejected), # ... but not one update after the last checkpoint
            (0.05, 5, :rejected), # acceptance < αmin
        )
        ladder.acceptance, ladder.since_checkpoint = acceptance, since_checkpoint
        @test RBMs._ptt_status(method, ladder) === status
    end
    for (acceptance, since_checkpoint, status) in ((0.5, 0, :frozen), (0.2, 1, :rejected))
        ladder.acceptance, ladder.since_checkpoint = acceptance, since_checkpoint
        @test RBMs._ptt_status(method, ladder; freeze = true) === status
    end
end

@testset "TrajectoryLadder of $name" for (name, model) in (
        ("RBM", BinaryRBM(randn(8) / 2, randn(4) / 2, 1.5randn(8, 4))),
        ("CenteredRBM", standardize(BinaryRBM(randn(8) / 2, randn(4) / 2, 1.5randn(8, 4)), rand(8), rand(4))),
        ("StandardizedRBM", standardize(BinaryRBM(randn(8) / 2, randn(4) / 2, 1.5randn(8, 4)), rand(8), rand(4), 0.5 .+ rand(8), 0.5 .+ rand(4))),
        ("RBM with xReLU hidden", RBM(Binary(; θ = randn(8) / 2), random_layer(xReLU, (4,)), randn(8, 4))),
        ("StandardizedRBM with xReLU hidden", standardize(RBM(Binary(; θ = randn(8) / 2), random_layer(xReLU, (4,)), randn(8, 4)), rand(8), rand(4), 0.5 .+ rand(8), 0.5 .+ rand(4))),
    )
    ladder = TrajectoryLadder(PTT(; check = 1000), model; nchains = 1000)
    @test ladder.rbm === model
    @test iszero(first(ladder.checkpoints).w)
    @test last(ladder.checkpoints).w == model.w
    @test last(ladder.checkpoints).w !== model.w
    @test first(ladder.logZ) ≈ log_partition(first(ladder.checkpoints))
    @test all(isapprox.(ladder.logZ, log_partition.(ladder.checkpoints); atol = 0.05))
    @test log_partition(ladder) ≈ log_partition(model) atol = 0.05
    # the estimate refers to the parametrization of `model`
    @test log_partition(unstandardize(model)) ≈ log_partition(ladder) + delta_energy(model) atol = 0.05
    states = enumerate_states(model.visible)
    @test maximum(abs, log_likelihood(ladder, states) - RBMs.log_likelihood(model, states)) < 0.05
    p = softmax(-free_energy(model, states))
    @test total_variation(empirical_distribution(ladder.chains, states), p) < 4tv_noise(p, 1000)

    @test_throws ArgumentError TrajectoryLadder(PTT(), model; nchains = 0)
    @test_throws ArgumentError TrajectoryLadder(PTT(), model; nchains = 10, nreservoir = 5)
    @test_throws ArgumentError TrajectoryLadder(PTT(), model; nchains = 10, nfree = -1)
end

@testset "PTT settings" begin
    method = PTT(; check = 100)
    @test (method.steps, method.sweeps, method.α, method.αmin, method.anneal) == (1, 1, 0.3, 0.1, 100)
    @test method.final_check == 1000 # ten times as many steps, unless given
    @test PTT(; check = 100, final_check = 0).final_check == 0
    @test RBMs.default_optimiser(method) == Adam(1.0e-4)
    @test_throws ArgumentError PTT(; α = 0.1, αmin = 0.2)
    @test_throws ArgumentError PTT(; α = 1.5)
    @test_throws ArgumentError PTT(; sweeps = 0)
    @test_throws ArgumentError PTT(; anneal = 0)
end

# a single anneal step to the bimodal model above loses overlap
@testset "TrajectoryLadder with a coarse anneal" begin
    rbm = RBM(Spin(; θ = fill(0.03, 10)), Gaussian(; θ = zeros(1), γ = ones(1)), fill(0.8, 10, 1))
    @test_throws ErrorException TrajectoryLadder(PTT(; anneal = 1), rbm; nchains = 1000)
end

#= Bennett's acceptance ratio is exact for models whose energies differ by a constant, c,
whatever the importance weights, and accurate for unit Gaussians centered at 0 and μ, the
second with energy shifted by c. =#
@testset "Bennett acceptance ratio" begin
    @test RBMs._bennett(fill(0.7, 100), fill(-0.7, 30)) ≈ -0.7
    @test RBMs._bennett(fill(0.7, 100), fill(-0.7, 30); logw = randn(30)) ≈ -0.7
    μ, c = 1.0, 0.4
    x₀, x₁ = randn(100_000), μ .+ randn(100_000)
    W₀ = @. (x₀ - μ)^2 / 2 + c - x₀^2 / 2
    W₁ = @. x₁^2 / 2 - (x₁ - μ)^2 / 2 - c
    @test RBMs._bennett(W₀, W₁) ≈ -c atol = 0.02
end

@testset "PTT of $name" for (name, rbm) in (
        ("RBM", BinaryRBM(8, 4)),
        ("CenteredRBM", standardize(BinaryRBM(8, 4), zeros(8), zeros(4))),
        ("StandardizedRBM", StandardizedRBM(BinaryRBM(8, 4))),
    )
    data = two_modes(8, 1000)
    initialize!(rbm, data)
    method = PTT(; α = 0.8, check = 1000) # frequent checkpoints
    ladder = init_sampler(method, rbm, 500)
    @test ladder isa TrajectoryLadder && ladder.rbm === rbm && iszero(ladder.halvings)
    K₀ = length(ladder.checkpoints)
    ll₀ = mean(RBMs.log_likelihood(rbm, data))
    nfrozen = Ref(0)
    state = train!(
        rbm, data, method; sampler = ladder, batchsize = 100, iters = 1000, optim = CossimDescent(0.02, 0.1),
        callback = (; vm, state, iter, kw...) -> begin
            @assert kw[:rbm] === rbm && vm === ladder.chains && state.sampler === ladder
            iter == 500 && @test freeze!(state.method, state.sampler) # e.g. to evaluate the model during training
            nfrozen[] = length(ladder.checkpoints)
        end,
    )
    @test state isa TrainingState{PTT} && state.method === method && state.sampler === ladder
    @test nfrozen[] > K₀ + 1 # checkpoints frozen along training, besides the explicit one
    @test length(ladder.checkpoints) == nfrozen[] + 1 # and the trained model, frozen last
    @test last(ladder.checkpoints).w == rbm.w
    @test last(ladder.checkpoints).w !== rbm.w
    @test mean(RBMs.log_likelihood(rbm, data)) > ll₀ + 0.5
    @test log_partition(ladder) ≈ last(ladder.logZ)
    @test log_partition(ladder) ≈ log_partition(rbm) atol = 0.05
    @test all(isapprox.(ladder.logZ, log_partition.(ladder.checkpoints); atol = 0.05))
    # each estimate refers to the parametrization of its checkpoint, whose offsets and
    # scales moved along training
    @test log_partition(unstandardize(rbm)) ≈ log_partition(ladder) + delta_energy(rbm) atol = 0.05
    logZ_plain = log_partition.(unstandardize.(ladder.checkpoints))
    @test all(isapprox.(ladder.logZ + delta_energy.(ladder.checkpoints), logZ_plain; atol = 0.05))
    states = enumerate_states(rbm.visible)
    p = softmax(-free_energy(rbm, states))
    @test total_variation(empirical_distribution(ladder.chains, states), p) < 6tv_noise(p, 500)
    @test total_variation(empirical_distribution(ladder.samples, states), p) < 4tv_noise(p, size(ladder.samples)[end])
    @test ladder.samples_F ≈ free_energy(rbm, ladder.samples)
    @test ladder.reservoir == ladder.samples
    @test ladder.chains_F ≈ free_energy(rbm, ladder.chains)

    other = BinaryRBM(8, 4)
    @test_throws ArgumentError train!(other, data, state; batchsize = 100)
    @test_throws ArgumentError train!(rbm, data, method; sampler = ladder, batchsize = 100, optim = ClipGrad()) # no learning rate
    @test_throws ArgumentError train!(rbm, data, method; sampler = ladder.chains, batchsize = 100) # not a ladder
end

# given the method, `train!` builds the ladder, with as many chains as the minibatch
@testset "train! with PTT builds the ladder of $name" for (name, rbm) in (
        ("RBM", BinaryRBM(8, 4)), ("StandardizedRBM", StandardizedRBM(BinaryRBM(8, 4))),
    )
    data = two_modes(8, 1000)
    initialize!(rbm, data)
    state = train!(rbm, data, PTT(; check = 100); batchsize = 50, iters = 20)
    @test state isa TrainingState{PTT}
    @test state.optimiser.w.rule == Adam(1.0e-4)
    ladder = state.sampler
    @test ladder.rbm === rbm
    @test size(ladder.chains) == (8, 50) && size(ladder.samples) == (8, 500) && size(ladder.free) == (8, 0)
    @test last(ladder.checkpoints).w == rbm.w # frozen last
    @test ladder.drift.steps == 1000 # by the final check
    # the run continues with the same ladder
    K = length(ladder.checkpoints)
    @test train!(rbm, data, state; batchsize = 50, iters = 20) === state
    @test length(ladder.checkpoints) > K
    @test log_partition(ladder) ≈ log_partition(rbm) atol = 0.05
end

#= The paper trains binary hidden units. With continuous hidden units, `train!` also fixes
their scale gauge after every update: a plain `RBM` (trained as a `CenteredRBM`) normalizes
the weights of each hidden unit, and a `StandardizedRBM` absorbs `scale_h` into the layer.
Both shift the free energies of the model by a constant, which must cancel in the exchange
ratios, in the reweighting of the lagging chains and in the Bennett estimates: every
checkpoint, in its own parametrization, must still match exact enumeration. =#
@testset "PTT of $name with xReLU hidden units" for (name, rbm) in (
        ("RBM", RBM(Binary((8,)), xReLU((4,)), zeros(8, 4))),
        ("StandardizedRBM", StandardizedRBM(RBM(Binary((8,)), xReLU((4,)), zeros(8, 4)))),
    )
    data = two_modes(8, 1000)
    initialize!(rbm, data)
    method = PTT(; α = 0.8, check = 1000) # frequent checkpoints
    ladder = init_sampler(method, rbm, 500)
    K₀ = length(ladder.checkpoints)
    ll₀ = mean(RBMs.log_likelihood(rbm, data))
    train!(
        rbm, data, method; sampler = ladder, batchsize = 100, iters = 1000, optim = Adam(1.0e-3),
        callback = (; state, iter, _...) -> iter == 500 && @test(freeze!(state.method, state.sampler)),
    )
    @test length(ladder.checkpoints) > K₀ + 2
    @test last(ladder.checkpoints).hidden.par == rbm.hidden.par
    @test mean(RBMs.log_likelihood(rbm, data)) > ll₀ + 0.5
    @test log_partition(ladder) ≈ log_partition(rbm) atol = 0.05
    @test all(isapprox.(ladder.logZ, log_partition.(ladder.checkpoints); atol = 0.05))
    @test log_partition(unstandardize(rbm)) ≈ log_partition(ladder) + delta_energy(rbm) atol = 0.05
    states = enumerate_states(rbm.visible)
    @test maximum(abs, log_likelihood(ladder, states) - RBMs.log_likelihood(rbm, states)) < 0.05
    p = softmax(-free_energy(rbm, states))
    @test total_variation(empirical_distribution(ladder.samples, states), p) < 4tv_noise(p, size(ladder.samples)[end])
    @test ladder.samples_F ≈ free_energy(rbm, ladder.samples)
    @test ladder.chains_F ≈ free_energy(rbm, ladder.chains)
    if rbm isa RBM
        @test weight_norms(rbm) ≈ ones(4) # the scale gauge of a plain RBM
    else
        @test rbm.scale_h ≈ ones(4) # and of a StandardizedRBM
    end
end

#= Fixing the scale gauge of continuous hidden units shifts the free energies of the model
by a constant: the log-Jacobian of the rescaled activations, or the change of
`delta_energy` for new hidden offsets and scales. The ladder compares the model with the
last checkpoint through differences of free energies of the same model, which the constant
leaves invariant: the exchange ratios, the swap acceptance and the chains after an update,
and the log-likelihoods; `log_partition(ladder)` follows the constant. =#
@testset "the scale gauge of the hidden units leaves the ladder invariant" begin
    rbm = RBM(Binary(; θ = randn(8) / 2), random_layer(xReLU, (4,)), randn(8, 4))
    method = PTT(; check = 1000)
    ladder = TrajectoryLadder(method, rbm; nchains = 1000)
    rbm.w .+= randn(8, 4) / 10 # moved from the last checkpoint, as by a training update
    rbm.hidden.θ .+= 0.1
    states = enumerate_states(rbm.visible)
    ll = log_likelihood(ladder, states)
    logZ = log_partition(ladder)
    Random.seed!(7)
    Δ = RBMs._propose_exchange(ladder, rbm).Δ
    λ = 0.5 .+ rand(4)
    @test rescale_hidden!(rbm, λ)
    @test log_partition(ladder) ≈ logZ - sum(log, λ)
    @test log_likelihood(ladder, states) ≈ ll
    Random.seed!(7)
    @test RBMs._propose_exchange(ladder, rbm).Δ ≈ Δ atol = 1.0e-8
    ω = weight_norms(rbm)
    @test rescale_weights!(rbm)
    @test log_partition(ladder) ≈ logZ - sum(log, λ) + sum(log, ω)
    @test log_likelihood(ladder, states) ≈ ll
    # the same update, from the same random stream, of the model in another gauge
    other = deepcopy(ladder)
    @test rescale_hidden!(other.rbm, 2 .+ rand(4))
    Random.seed!(3)
    status = RBMs._ptt_update!(method, ladder, rbm)
    Random.seed!(3)
    @test RBMs._ptt_update!(method, other, other.rbm) === status
    @test 0 < ladder.acceptance < 1
    @test other.acceptance ≈ ladder.acceptance
    @test other.chains == ladder.chains

    std = standardize(RBM(Binary(; θ = randn(8) / 2), random_layer(xReLU, (4,)), randn(8, 4)), rand(8), rand(4), 0.5 .+ rand(8), 0.5 .+ rand(4))
    ladder = TrajectoryLadder(method, std; nchains = 1000)
    std.w .+= randn(8, 4) / 10
    ll = log_likelihood(ladder, states)
    logZ = log_partition(ladder) + delta_energy(std) # of the equivalent plain RBM
    standardize_hidden!(std, randn(4), 0.5 .+ rand(4))
    @test log_likelihood(ladder, states) ≈ ll
    @test log_partition(ladder) + delta_energy(std) ≈ logZ
    @test rescale_hidden_activations!(std)
    @test std.scale_h ≈ ones(4)
    @test log_likelihood(ladder, states) ≈ ll
end

#= The chains lag behind the model, moved from the independent-site model it was frozen at,
so that the online acceptance (≈ 0.61) overestimates the overlap of the two models at
equilibrium (≈ 0.054). =#
@testset "PTT rejects checkpoints that do not equilibrate" begin
    rbm = BinaryRBM(zeros(10), zeros(2), zeros(10, 2))
    method = PTT(; check = 1000)
    ladder = TrajectoryLadder(method, rbm; nchains = 1000)
    K = length(ladder.checkpoints)
    rbm.visible.θ .= 2
    ladder.chains_F .= free_energy(rbm, ladder.chains) # as if they sampled the moved model
    @test !freeze!(method, ladder)
    @test ladder.acceptance > 0.5
    @test length(ladder.checkpoints) == K
    @test iszero(rbm.visible.θ) # restored to the last checkpoint
    @test ladder.reservoir == ladder.samples
    @test ladder.rejections == 1
    # with enough overlap (≈ 0.13), but more sweeps needed than allowed
    model = BinaryRBM(fill(1.5, 10), zeros(2), zeros(10, 2))
    @test !RBMs._push_checkpoint!(method, ladder, model; maxsweeps = 20)
    @test length(ladder.checkpoints) == K
    @test RBMs._push_checkpoint!(method, ladder, model)
    @test length(ladder.checkpoints) == K + 1
    @test last(ladder.logZ) ≈ log_partition(model) atol = 0.05
end

#= Issue #269: the probabilities of distinct configurations of discrete units sum to at most 1,
so data whose log-likelihoods under the ladder add up to more prove that the ladder misses
some of the mass of the model, and `train!` restores the model to the last checkpoint and
throws. Repeated configurations count once. =#
@testset "PTT throws when the ladder misses mass" begin
    data = two_modes(8, 1000)
    rbm = BinaryRBM(8, 4)
    initialize!(rbm, data)
    method = PTT(; check = 1000)
    ladder = TrajectoryLadder(method, rbm; nchains = 500)
    states = enumerate_states(rbm.visible)
    ll = log_likelihood(ladder, states)
    @test logsumexp(ll) ≈ 0 atol = 0.05
    @test isnothing(RBMs._check_mass(ladder, states))
    likeliest = states[:, argmax(ll):argmax(ll)]
    copies = ceil(Int, exp(RBMs.PTT_MAX_LOG_MASS + 1 - maximum(ll)))
    @test isnothing(RBMs._check_mass(ladder, repeat(likeliest, 1, copies)))
    ladder.logZ[end] -= 2RBMs.PTT_MAX_LOG_MASS # as if the ladder missed most of the mass
    rbm.w .+= 0.1 # moved since the last checkpoint
    @test_throws ErrorException RBMs._check_mass(ladder, states)
    @test rbm.w == last(ladder.checkpoints).w
    @test ladder.chains_F ≈ free_energy(rbm, ladder.chains)
    @test_throws ErrorException train!(rbm, data, method; sampler = ladder, batchsize = 100)
    # continuous visible units have densities, which this bound does not apply to
    gaussian = RBM(Gaussian(; θ = zeros(3), γ = ones(3)), Binary(; θ = zeros(2)), randn(3, 2) / 4)
    ladder = TrajectoryLadder(PTT(), gaussian; nchains = 100)
    ladder.logZ[end] -= 2RBMs.PTT_MAX_LOG_MASS
    @test isnothing(RBMs._check_mass(ladder, zeros(3, 10)))
end

@testset "PTT halves the learning rate at rejections" begin
    data = two_modes(8, 1000)
    rbm = BinaryRBM(8, 4)
    initialize!(rbm, data)
    method = PTT(; check = 1000)
    η₀ = 2.0 # too large: rejected updates, in long runs without the optimiser reset
    ladder = init_sampler(method, rbm, 500)
    η, rejected = [η₀], [false]
    state = train!(
        rbm, data, method; sampler = ladder, batchsize = 100, iters = 300, optim = Nesterov(η₀, 0.9),
        callback = (; state, _...) -> begin
            push!(η, state.optimiser.w.rule.eta)
            push!(rejected, state.sampler.rejections > 0)
        end,
    )
    @test any(rejected)
    # each rejection halves the learning rate, for good
    @test all(t -> η[t] == (rejected[t] ? η[t - 1] / 2 : η[t - 1]), 2:length(η))
    @test count(rejected) ≤ ladder.halvings ≤ count(rejected) + 1 # the last freeze can be rejected too
    @test state.optimiser.w.rule.eta == η₀ / 2^ladder.halvings
    # with momentum, training can stall after many halvings (see PTT), but the checkpoints
    # stay consistent (with steps this large, the chains can lag behind)
    @test all(isapprox.(ladder.logZ, log_partition.(ladder.checkpoints); atol = 0.2))

    # a learning rate this large takes over 10 halvings, which may stall training
    rbm = BinaryRBM(8, 4)
    initialize!(rbm, data)
    @test_logs (:warn, r"rejected 10 updates") match_mode = :any train!(
        rbm, data, method; sampler = init_sampler(method, rbm, 500), batchsize = 100, iters = 100, optim = Descent(1.0e4)
    )
end

#= The ladder level of a chain whose exchanges are accepted independently with probability
p, at every sweep, is a two-state Markov chain with autocorrelation (1 - 2p)^t, so that
τint = (1 - p) / 2p and τexp = -1 / log(1 - 2p). With p = 1/2 the level is uncorrelated. =#
@testset "autocorrelation times of the ladder level, p = $p" for p in (0.05, 0.2)
    τint, τexp = RBMs._autocorrelation_times(rand(1000, 1000) .< p)
    @test τint ≈ (1 - p) / 2p rtol = 0.1
    @test τexp ≈ -1 / log(1 - 2p) rtol = 0.1
end

@testset "autocorrelation times of an uncorrelated ladder level" begin
    τint, τexp = RBMs._autocorrelation_times(rand(1000, 1000) .< 0.5)
    @test τint ≈ 0.5 atol = 0.01
    @test τexp == 0
end

# exchanging the roles of the two models changes the sign of Bennett's estimate
@testset "Bennett acceptance ratio is antisymmetric" begin
    W₀, W₁ = randn(100) .+ 1, randn(37) .- 0.5
    @test RBMs._bennett(W₁, W₀) ≈ -RBMs._bennett(W₀, W₁)
end

#= After a parameter update, the chains still sample the previous model, `prev`, so that
`log_partition(ladder)` must reweight them to the current one. Here the chains are exact
samples of `prev`, and the last checkpoint `base` has its exact log-partition function. =#
@testset "log_partition(ladder) reweights lagging chains" begin
    base = BinaryRBM(zeros(8), zeros(2), fill(0.3, 8, 2))
    prev = BinaryRBM(zeros(8), zeros(2), fill(0.6, 8, 2))
    model = BinaryRBM(fill(-1.0, 8), zeros(2), fill(0.6, 8, 2))
    states = enumerate_states(model.visible)
    chains = exact_samples(states, softmax(-free_energy(prev, states)), 10_000)
    samples = exact_samples(states, softmax(-free_energy(base, states)), 10_000)
    ladder = TrajectoryLadder(;
        rbm = model, checkpoints = [base], logZ = [log_partition(base)], chains, chains_F = free_energy(prev, chains),
        samples, samples_F = free_energy(base, samples)
    )
    @test log_partition(ladder) ≈ log_partition(model) atol = 0.05
    # without reweighting (as if the chains sampled `model`), the estimate is off by ≈ 0.35
    ladder.chains_F .= free_energy(model, chains)
    @test abs(log_partition(ladder) - log_partition(model)) > 0.2
end

#= A rejected update restores every parameter of a StandardizedRBM, including the offsets
and scales that training also moves, and all the parameters of its hidden units (four for
xReLU), into arrays of its own, and redraws the chains from the equilibrium samples of the
last checkpoint. =#
@testset "PTT rejection restores the last checkpoint, $H hidden" for H in (Binary, xReLU)
    model = standardize(RBM(Binary(; θ = randn(6) / 2), random_layer(H, (3,)), randn(6, 3)), rand(6), rand(3), 0.5 .+ rand(6), 0.5 .+ rand(3))
    ladder = TrajectoryLadder(PTT(; check = 1000), model; nchains = 100, nreservoir = 1000)
    checkpoint = deepcopy(last(ladder.checkpoints))
    model.w .= 2
    model.visible.θ .= 4
    model.hidden.par .= -1
    model.offset_v .= rand(6)
    model.offset_h .= rand(3)
    model.scale_v .= 2
    model.scale_h .= 3
    ladder.reservoir .= 0 # as if moved by exchanges
    ladder.since_checkpoint = 5
    @test RBMs._reject!(ladder, model) === :rejected
    @test model.visible.par == checkpoint.visible.par
    @test model.hidden.par == checkpoint.hidden.par
    @test all(f -> getfield(model, f) == getfield(checkpoint, f), (:w, :offset_v, :offset_h, :scale_v, :scale_h))
    @test model.w !== last(ladder.checkpoints).w # copied, not aliased
    @test ladder.reservoir == ladder.samples
    @test ladder.reservoir_F == ladder.samples_F
    @test ladder.chains_F ≈ free_energy(model, ladder.chains)
    @test ladder.since_checkpoint == 0
    @test ladder.rejections == 1
    RBMs._reject!(ladder, model)
    @test ladder.rejections == 2 # consecutive rejections accumulate
end

#= The free energies of a model whose hidden integrals diverge, here an xReLU layer with a
scale `γ` driven to zero, are not finite, nor is the acceptance computed from them, which
then fails every comparison with `α` and `αmin`: the update, or the freeze, is rejected,
which restores the model to the last checkpoint, and no checkpoint is frozen from it. =#
@testset "PTT rejects a model with non-finite free energies" begin
    rbm = RBM(Binary(; θ = randn(6) / 2), random_layer(xReLU, (2,)), randn(6, 2) / 2)
    method = PTT(; check = 1000)
    ladder = TrajectoryLadder(method, rbm; nchains = 100, nreservoir = 1000)
    K = length(ladder.checkpoints)
    γ = copy(rbm.hidden.γ)
    rbm.hidden.γ .= 0
    @test !all(isfinite, free_energy(rbm, ladder.chains))
    @test RBMs._ptt_update!(method, ladder, rbm) === :rejected
    @test !isfinite(ladder.acceptance)
    @test rbm.hidden.γ == γ
    @test ladder.rejections == 1
    rbm.hidden.γ .= 0
    @test !freeze!(method, ladder)
    @test rbm.hidden.γ == γ
    @test length(ladder.checkpoints) == K
end

# `n` samples of two noisy modes of `N` Potts sites with `q` colors, with weights 0.7 and 0.3
function potts_two_modes(q::Int, N::Int, n::Int)
    ξ = rand(1:q, N)
    data = falses(q, N, n)
    for s in 1:n
        colors = rand() < 0.7 ? ξ : mod1.(ξ .+ 1, q)
        colors = ifelse.(rand(N) .< 0.1, rand(1:q, N), colors)
        for (site, color) in enumerate(colors)
            data[color, site, s] = true
        end
    end
    return data
end

# with a Potts visible layer, the zero-sum gauge fixing moves the parameters after each update
@testset "PTT of a Potts RBM" begin
    data = potts_two_modes(3, 5, 1000)
    rbm = RBM(Potts(; θ = zeros(3, 5)), Binary(; θ = zeros(3)), zeros(3, 5, 3))
    initialize!(rbm, data)
    states = enumerate_states(rbm.visible)
    exact_log_partition(model) = logsumexp(-free_energy(model, states))
    ll₀ = mean(-free_energy(rbm, data)) - exact_log_partition(rbm)
    method = PTT(; α = 0.8, check = 1000) # frequent checkpoints
    ladder = init_sampler(method, rbm, 500)
    K₀ = length(ladder.checkpoints)
    train!(rbm, data, method; sampler = ladder, batchsize = 100, iters = 1000, optim = CossimDescent(0.02, 0.1))
    @test length(ladder.checkpoints) > K₀
    @test mean(log_likelihood(ladder, data)) > ll₀ + 0.5
    @test log_partition(ladder) ≈ exact_log_partition(rbm) atol = 0.05
    @test all(isapprox.(ladder.logZ, exact_log_partition.(ladder.checkpoints); atol = 0.05))
    p = softmax(-free_energy(rbm, states))
    @test total_variation(empirical_distribution(ladder.chains, states), p) < 6tv_noise(p, 500)
end
