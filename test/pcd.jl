using RestrictedBoltzmannMachines: L2WeightsRegularizer, StandardizedParametersRegularizer
import Random
using Test: @test, @testset, @test_throws
using Statistics: mean
using Random: bitrand
using Optimisers: Adam, Descent
using RestrictedBoltzmannMachines: BinaryRBM, HopfieldRBM, sample_v_from_v, initialize!, train!, CenteredRBM
using RestrictedBoltzmannMachines: RBM, Potts, Gaussian, StandardizedRBM, inputs_h_from_v, free_energy, free_energy_h
using RestrictedBoltzmannMachines: standardize_hidden_from_inputs!, sample_h_from_v
using RestrictedBoltzmannMachines: standardize_visible_from_data!, standardize_hidden_from_v!, unstandardize, standardize
using RestrictedBoltzmannMachines: PlainStandardizedRBM
using RestrictedBoltzmannMachines: CD, PCD, TrainingState, init_sampler
using FillArrays: Falses, Trues

Random.seed!(23)

@testset "$(nameof(typeof(method))) ($name)" for method in (PCD(; steps = 10), CD(; steps = 10)), (name, wrap) in (("plain", identity), ("centered", CenteredRBM))
    data = falses(2, 1000)
    data[1, 1:2:end] .= true
    data[2, 1:2:end] .= true

    rbm = wrap(BinaryRBM(2, 5))
    initialize!(rbm, data)
    train!(rbm, data, method; iters = 10000, batchsize = 64, optim = Adam(5.0e-4))

    v_sample = sample_v_from_v(rbm, bitrand(2, 10000); steps = 50)

    @test 0.4 < mean(v_sample[1, :]) < 0.6
    @test 0.4 < mean(v_sample[2, :]) < 0.6
    @test 0.4 < mean(v_sample[1, :] .* v_sample[2, :]) < 0.6
end

@testset "default train! with zero-initialized continuous hidden units" begin
    data = Float64[-1 1 -1 1; -1 -1 1 1]
    rbm = HopfieldRBM(2, 1)

    train!(rbm, data)

    @test all(isfinite, rbm.visible.par)
    @test all(isfinite, rbm.hidden.par)
    @test all(isfinite, rbm.w)
end

@testset "train! state and callback keywords ($name)" for (name, wrap) in (("plain", identity), ("centered", CenteredRBM))
    data = bitrand(2, 32)
    rbm = wrap(BinaryRBM(2, 3))
    seen = Ref{Any}(nothing)
    state = train!(
        rbm, data;
        iters = 2, batchsize = 8,
        callback = (; kwargs...) -> (seen[] = kwargs),
    )
    @test keys(seen[]) == (:rbm, :state, :iter, :vd, :wd, :∂, :vm)
    @test seen[][:rbm] === rbm
    @test seen[][:state] === state
    @test seen[][:vm] === state.sampler

    # PCD by default, with as many chains as the minibatch
    @test state isa TrainingState{PCD} && state.method === PCD()
    @test size(state.sampler) == (2, 8)
    @test state.ps == (; visible = rbm.visible.par, hidden = rbm.hidden.par, w = rbm.w)
    @test state.optimiser.w.rule == Adam()

    # training continues from the returned state, which is updated
    moments = deepcopy(state.optimiser.w.state)
    @test train!(rbm, data, state; iters = 2, batchsize = 8) === state
    @test state.optimiser.w.state != moments
    @test all(isfinite, rbm.visible.par)
    @test all(isfinite, rbm.hidden.par)
    @test all(isfinite, rbm.w)

    # a run that continues has its optimiser, parameters and sampler already
    @test_throws MethodError train!(rbm, data, state; optim = Descent())
    @test_throws MethodError train!(rbm, data, state; sampler = state.sampler)
end

@testset "choices of a new run" begin
    rbm = BinaryRBM(randn(4), randn(3), randn(4, 3))
    data = bitrand(4, 32)

    # the optimiser rule and the parameters to optimize
    θ = copy(rbm.visible.θ)
    w = copy(rbm.w)
    state = train!(rbm, data, PCD(; steps = 3); iters = 3, batchsize = 8, optim = Descent(0.1), ps = (; w = rbm.w))
    @test state.method === PCD(; steps = 3)
    @test state.optimiser.w.rule == Descent(0.1)
    @test rbm.visible.θ == θ && rbm.w != w # only the weights are trained

    # the sampler: here, more chains than the minibatch, or given chains
    chains = init_sampler(PCD(), rbm, 20)
    @test size(chains) == (4, 20)
    @test train!(rbm, data; iters = 3, batchsize = 8, sampler = chains).sampler === chains
    chains = bitrand(4, 7)
    before = copy(chains)
    state = train!(rbm, data; iters = 3, batchsize = 8, sampler = chains)
    @test state.sampler === chains && chains != before # sampled in place

    # the chains of a run continue under a new optimiser
    state = train!(rbm, data, state.method; iters = 3, batchsize = 8, state.sampler, optim = Descent(0.1))
    @test state.sampler === chains && state.optimiser.w.rule == Descent(0.1)

    # CD keeps no chains: those of the negative phase start at the minibatch
    seen = Ref{Any}(nothing)
    state = train!(rbm, data, CD(; steps = 2); iters = 2, batchsize = 8, callback = (; vd, vm, _...) -> (seen[] = (vd, vm)))
    @test state isa TrainingState{CD} && state.method === CD(; steps = 2)
    @test isnothing(state.sampler) && isnothing(init_sampler(CD(), rbm, 8))
    vd, vm = seen[]
    @test size(vm) == size(vd) == (4, 8)
    @test vm !== vd
end

@testset "plain RBM trains as a StandardizedRBM with fixed offsets and scales" begin
    rbm = RBM(Potts((3, 2)), Gaussian((2,)), randn(Float32, 3, 2, 2))
    std_rbm = PlainStandardizedRBM(rbm)
    @test std_rbm isa StandardizedRBM && std_rbm isa CenteredRBM
    @test std_rbm.visible === rbm.visible && std_rbm.hidden === rbm.hidden && std_rbm.w === rbm.w
    @test std_rbm.offset_v isa Falses && std_rbm.offset_h isa Falses
    @test std_rbm.scale_v isa Trues && std_rbm.scale_h isa Trues
    @test unstandardize(std_rbm) isa RBM
    @test standardize(StandardizedRBM(rbm)) isa PlainStandardizedRBM # lazy Zeros and Ones

    # Bool (one-hot) data: no promotion, and the same values as the plain RBM
    data = falses(3, 2, 8)
    for n in 1:8, i in 1:2
        data[rand(1:3), i, n] = true
    end
    @test inputs_h_from_v(std_rbm, data) == inputs_h_from_v(rbm, data)
    @test eltype(inputs_h_from_v(std_rbm, data)) === eltype(inputs_h_from_v(rbm, data)) === Float32
    @test free_energy(std_rbm, data) == free_energy(rbm, data)
    h = sample_h_from_v(rbm, data)
    @test free_energy_h(std_rbm, h) == free_energy_h(rbm, h)

    # fitting statistics from data changes nothing
    pars = (copy(rbm.visible.par), copy(rbm.hidden.par), copy(rbm.w))
    standardize_visible_from_data!(std_rbm, data)
    standardize_hidden_from_v!(std_rbm, data)
    standardize_hidden_from_inputs!(std_rbm, inputs_h_from_v(rbm, data))
    @test (rbm.visible.par, rbm.hidden.par, rbm.w) == pars

    # the standardization keywords and regularizers are accepted (and irrelevant) for a
    # plain RBM; the callback receives the plain RBM
    seen = Ref{Any}(nothing)
    train!(
        rbm, data; iters = 2, batchsize = 4, damping = 0.5, ϵv = 0.1, ϵh = 0.1,
        regularization = StandardizedParametersRegularizer(L2WeightsRegularizer(0.1)),
        callback = (; rbm, _...) -> (seen[] = rbm)
    )
    @test seen[] === rbm
    @test all(isfinite, rbm.visible.par)
    @test all(isfinite, rbm.hidden.par)
    @test all(isfinite, rbm.w)
end
