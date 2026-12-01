# Tests GPU compatibility without a physical GPU, using JLArrays (the reference
# GPUArrays.jl backend). With allowscalar(false), any code path falling back to
# scalar indexing errors out, just like CuArray on CI. The setting is session-global,
# which is intentional: all JLArrays tests live in this file, and any future test
# using JLArrays should run under allowscalar(false) too.
import Random
using Test: @test, @testset, @test_broken, @test_throws
using Statistics: mean
using Random: bitrand
using Adapt: adapt
using JLArrays: JLArray, JLArrays
import KernelAbstractions
import SpecialFunctions
using FillArrays: Trues
import RestrictedBoltzmannMachines as RBMs
using RestrictedBoltzmannMachines: RBM, CenteredRBM, StandardizedRBM, BinaryRBM,
    Binary, Spin, Potts, Gaussian, ReLU, dReLU, pReLU, xReLU, nsReLU, PottsGumbel,
    energy, energies, free_energy, cgfs, ∂cgfs,
    sample_from_inputs, mean_from_inputs, var_from_inputs, std_from_inputs,
    mode_from_inputs, meanvar_from_inputs,
    inputs_h_from_v, inputs_v_from_h, mean_h_from_v, mean_v_from_h,
    sample_h_from_v, sample_v_from_h, sample_v_from_v, reconstruction_error, metropolis,
    log_pseudolikelihood, log_pseudolikelihood_stoch, log_pseudolikelihood_sites,
    initialize!, train!, PCD, ∂free_energy, zerosum!, rescale_weights!, weight_norms, aise, raise,
    ∂regularize!, CompositeRegularizer, StandardizedParametersRegularizer, L2FieldsRegularizer,
    L1WeightsRegularizer, L2WeightsRegularizer, L2L1WeightsRegularizer

JLArrays.allowscalar(false)

# CUDA.jl provides the RNG-less `Random.rand!(::AnyCuArray)`, but JLArrays does not, and
# the Random stdlib's `rand!(A)` skips the two-arg method that GPUArrays implements
# GPU-friendly, falling into a scalar-indexing loop. Emulate the CUDA.jl overload here.
Random.rand!(A::JLArray) = Random.rand!(Random.default_rng(), A)

# JLArrays ≥ 0.5 compiles its kernels for a device (POCL), like CUDA.jl, instead of calling
# them as host code. CUDA.jl compiles `SpecialFunctions.erfcx` to a device intrinsic, which
# the ReLU layers need (also through `logerfc` and `logerfcx`). POCL provides `erfc` but not
# `erfcx`, and rejects the C library call of the host method. Emulate the CUDA.jl override.
# Reported upstream at https://github.com/JuliaGPU/GPUArrays.jl/issues/877; this emulation
# can be removed once that is fixed.
@static if pkgversion(JLArrays) ≥ v"0.5"
    # erfcx(x) = exp(x^2) erfc(x), continued for large x, where `erfc` underflows, by Laplace's
    # fraction √π erfcx(x) = 1 / (x + (1/2) / (x + (2/2) / (x + (3/2) / (x + ...)))). Within
    # 1e-14 (relative) of the host `erfcx`.
    function device_erfcx(x::Float64)
        y = abs(x)
        if y < 3
            r = exp(y^2) * SpecialFunctions.erfc(y)
        else
            t = y
            for k in 30:-1:1
                t = y + k / 2t
            end
            r = inv(sqrt(π) * t)
        end
        return x < 0 ? 2exp(y^2) - r : r # reflection: erfcx(-x) = 2exp(x^2) - erfcx(x)
    end
    Base.Experimental.@overlay KernelAbstractions.POCL.method_table SpecialFunctions.erfcx(x::Float64) = device_erfcx(x)
    Base.Experimental.@overlay KernelAbstractions.POCL.method_table SpecialFunctions.erfcx(x::Float32) = Float32(device_erfcx(Float64(x)))
end

const N = (3, 2) # visible site grid
const Q = 4 # Potts classes
const B = 16 # batch size

@testset "Float32 ReLU tail moments stay on device" begin
    a = Float32[8 77; 1000 1.0e8]
    μ, ν = RBMs.tnmeanvar(JLArray(a))
    μ_cpu, ν_cpu = RBMs.tnmeanvar(a)
    @test μ isa JLArray{Float32}
    @test ν isa JLArray{Float32}
    @test Array(μ) ≈ μ_cpu
    @test Array(ν) ≈ ν_cpu

    layer = ReLU(; θ = [-77.0f0], γ = [1.0f0])
    rbm = adapt(JLArray, RBM(Binary(Float32, (1,)), layer, zeros(Float32, 1, 1)))
    v = JLArray(zeros(Float32, 1, 3))
    μ, ν = meanvar_from_inputs(rbm.hidden, v)
    @test μ isa JLArray{Float32}
    @test ν isa JLArray{Float32}
    @test all(isapprox.(Array(μ), 0.012982635832510166f0; rtol = 1.0f-6))
    @test all(isapprox.(Array(ν), 0.00016849206355774916f0; rtol = 1.0f-6))
    ∂ = ∂free_energy(rbm, v)
    @test Array(∂.hidden)[2, 1] ≈ 0.00016852044835866304f0 rtol = 1.0f-6
    std_rbm = StandardizedRBM(rbm)
    @test RBMs.standardize_hidden_from_v!(std_rbm, v) === std_rbm
    @test all(isfinite, Array(std_rbm.scale_h))
    @test all(>(0), Array(std_rbm.scale_h))
end

random_layers() = (
    Binary(; θ = randn(N...)),
    Spin(; θ = randn(N...)),
    Potts(; θ = randn(Q, N...)),
    Gaussian(; θ = randn(N...), γ = 1 .+ rand(N...)),
    ReLU(; θ = randn(N...), γ = 1 .+ rand(N...)),
    dReLU(; θp = randn(N...), θn = randn(N...), γp = 1 .+ rand(N...), γn = 1 .+ rand(N...)),
    pReLU(; θ = randn(N...), γ = 1 .+ rand(N...), Δ = randn(N...), η = rand(N...) .- 0.5),
    xReLU(; θ = randn(N...), γ = 1 .+ rand(N...), Δ = randn(N...), ξ = randn(N...)),
    nsReLU(; θ = randn(N...), Δ = randn(N...), ξ = randn(N...)),
    PottsGumbel(; θ = randn(Q, N...)),
)

@testset "adapt round-trip" begin
    for layer in random_layers()
        jl_layer = adapt(JLArray, layer)
        @test jl_layer isa typeof(layer).name.wrapper
        @test jl_layer.par isa JLArray
        @test size(jl_layer) == size(layer)
        @test adapt(Array, jl_layer).par == layer.par
    end

    rbm = BinaryRBM(randn(N...), randn(3), randn(N..., 3))
    jl_rbm = adapt(JLArray, rbm)
    @test jl_rbm.visible.par isa JLArray
    @test jl_rbm.hidden.par isa JLArray
    @test jl_rbm.w isa JLArray
    @test adapt(Array, jl_rbm).w == rbm.w

    centered = CenteredRBM(rbm.visible, rbm.hidden, rbm.w, randn(N...), randn(3))
    jl_centered = adapt(JLArray, centered)
    @test jl_centered.offset_v isa JLArray
    @test jl_centered.offset_h isa JLArray
    # the lazy unit scales stay lazy, so the model stays centered in both directions
    @test jl_centered isa CenteredRBM
    @test adapt(Array, jl_centered) isa CenteredRBM

    standardized = StandardizedRBM(
        rbm.visible, rbm.hidden, rbm.w,
        randn(N...), randn(3), 1 .+ rand(N...), 1 .+ rand(3)
    )
    jl_standardized = adapt(JLArray, standardized)
    @test jl_standardized.scale_v isa JLArray
    @test jl_standardized.scale_h isa JLArray

    ∂ = ∂free_energy(rbm, falses(N..., B))
    jl_∂ = adapt(JLArray, ∂)
    @test jl_∂.w isa JLArray
    @test adapt(Array, jl_∂.w) == ∂.w
end

@testset "HopfieldRBM array constructor stays on device" begin
    for (visible_size, hidden_size) in (((3,), (2,)), ((3, 2), (2, 2)))
        g = zeros(Float32, visible_size)
        w = fill(0.1f0, visible_size..., hidden_size...)
        rbm = RBMs.HopfieldRBM(g, copy(w))
        jl_rbm = RBMs.HopfieldRBM(JLArray(g), JLArray(w))

        @test jl_rbm.visible.par isa JLArray
        @test jl_rbm.hidden.par isa JLArray
        @test jl_rbm.w isa JLArray
        @test eltype(jl_rbm.hidden.par) == Float32
        @test size(jl_rbm.visible) == visible_size
        @test size(jl_rbm.hidden) == hidden_size
        @test adapt(Array, jl_rbm.hidden.θ) == zeros(Float32, hidden_size)
        @test adapt(Array, jl_rbm.hidden.γ) == ones(Float32, hidden_size)

        @test rescale_weights!(jl_rbm)
        @test rescale_weights!(rbm)
        @test adapt(Array, jl_rbm.w) ≈ rbm.w
        @test adapt(Array, jl_rbm.hidden.par) ≈ rbm.hidden.par

        # Default training also rescales the directly constructed model.
        jl_train = RBMs.HopfieldRBM(JLArray(g), JLArray(w))
        data = JLArray(rand((-1.0f0, 1.0f0), visible_size..., 8))
        train!(jl_train, data; iters = 1, batchsize = 4)
        @test all(isfinite, adapt(Array, jl_train.visible.par))
        @test all(isfinite, adapt(Array, jl_train.hidden.par))
        @test all(isfinite, adapt(Array, jl_train.w))
    end
end

@testset "pReLU η validation is device generic" begin
    layer = pReLU(;
        θ = zeros(Float32, N...), γ = ones(Float32, N...),
        Δ = zeros(Float32, N...), η = zeros(Float32, N...),
    )
    jl_layer = adapt(JLArray, layer)
    jl_layer.η .= 1
    @test_throws ArgumentError cgfs(jl_layer)
end

@testset "nsReLU -> xReLU conversion stays on device" begin
    # regression test: xReLU(::nsReLU) used ones(size(θ)), which allocated a host
    # Array{Float64} and promoted the whole layer computation
    # (https://github.com/cossio/RestrictedBoltzmannMachines.jl/issues/119)
    layer = nsReLU(; θ = randn(Float32, N...), Δ = randn(Float32, N...), ξ = randn(Float32, N...))
    jl_layer = adapt(JLArray, layer)
    jl_xrelu = xReLU(jl_layer)
    @test jl_xrelu.par isa JLArray
    @test eltype(jl_xrelu.par) == Float32
    @test adapt(Array, jl_xrelu.par) ≈ xReLU(layer).par
    jl_drelu = dReLU(jl_layer)
    @test jl_drelu.par isa JLArray
    @test eltype(jl_drelu.par) == Float32
end

@testset "quadratic annealing stays on device" begin
    β = 0.5
    x = randn(N..., B)
    for (init, final) in zip(random_layers(), random_layers())
        init isa Union{Gaussian, ReLU, dReLU, pReLU, xReLU, nsReLU} || continue
        for field in (:γ, :γp, :γn)
            hasproperty(final, field) && (getproperty(final, field) .*= -1)
        end
        samples = init isa ReLU ? abs.(x) : x
        layer = RBMs.anneal(adapt(JLArray, init), adapt(JLArray, final); β)
        @test layer.par isa JLArray
        @test size(layer) == N
        @test adapt(Array, energy(layer, JLArray(samples))) ≈ (1 - β) * energy(init, samples) + β * energy(final, samples)
    end
end

@testset "layer functions: $(typeof(layer).name.wrapper)" for layer in random_layers()
    jl_layer = adapt(JLArray, layer)
    inputs = randn(size(layer)..., B)
    jl_inputs = JLArray(inputs)

    @test adapt(Array, cgfs(jl_layer, jl_inputs)) ≈ cgfs(layer, inputs)
    @test adapt(Array, mean_from_inputs(jl_layer, jl_inputs)) ≈ mean_from_inputs(layer, inputs)
    @test adapt(Array, var_from_inputs(jl_layer, jl_inputs)) ≈ var_from_inputs(layer, inputs)
    @test adapt(Array, std_from_inputs(jl_layer, jl_inputs)) ≈ std_from_inputs(layer, inputs)
    @test adapt(Array, mode_from_inputs(jl_layer, jl_inputs)) == mode_from_inputs(layer, inputs)
    μ, ν = meanvar_from_inputs(jl_layer, jl_inputs)
    μ_cpu, ν_cpu = meanvar_from_inputs(layer, inputs)
    @test adapt(Array, μ) ≈ μ_cpu
    @test adapt(Array, ν) ≈ ν_cpu
    @test adapt(Array, RBMs.mean_abs_from_inputs(jl_layer, jl_inputs)) ≈ RBMs.mean_abs_from_inputs(layer, inputs)
    @test adapt(Array, RBMs.moments_from_inputs(jl_layer, jl_inputs)) ≈ RBMs.moments_from_inputs(layer, inputs)
    μ_tot, ν_tot = RBMs.total_meanvar_from_inputs(jl_layer, jl_inputs)
    μ_tot_cpu, ν_tot_cpu = RBMs.total_meanvar_from_inputs(layer, inputs)
    @test adapt(Array, μ_tot) ≈ μ_tot_cpu
    @test adapt(Array, ν_tot) ≈ ν_tot_cpu
    @test adapt(Array, ∂cgfs(jl_layer, jl_inputs)) ≈ ∂cgfs(layer, inputs)

    x = sample_from_inputs(layer, inputs)
    jl_x = JLArray(float(x))
    @test adapt(Array, energies(jl_layer, jl_x)) ≈ energies(layer, float(x))
    @test adapt(Array, energy(jl_layer, jl_x)) ≈ energy(layer, float(x))

    if layer isa Potts
        # Potts sampling is documented as not GPU-friendly (uses scalar indexing);
        # PottsGumbel is the GPU alternative.
        @test_broken sample_from_inputs(jl_layer, jl_inputs) isa JLArray
    else
        s = sample_from_inputs(jl_layer, jl_inputs)
        @test s isa JLArray
        @test size(s) == (size(layer)..., B)
        @test all(isfinite, adapt(Array, s))
    end
end

@testset "Potts conditional modes with ties stay on device" begin
    for Layer in (Potts, PottsGumbel), θ in (zeros(Float32, 3, 2), Float32[0 3; 2 0; 2 3])
        layer = Layer(; θ = repeat(θ, 1, 1, 2))
        w = reshape(repeat(Float32[2 -3; 0 3; 0 0], 1, 1, 2), 1, 3, 2, 2)
        rbm = RBM(Binary((1,)), layer, w)
        for x in (Float32[0], Float32[1], reshape(Float32[0, 1, 2, 1, 2, 0], 1, 2, 3))
            logits = layer.θ .+ inputs_h_from_v(rbm, x)
            for (model, conditional_mode) in ((rbm, RBMs.mode_h_from_v), (RBMs.mirror(rbm), RBMs.mode_v_from_h))
                mode = conditional_mode(adapt(JLArray, model), JLArray(x))
                @test mode isa JLArray{Bool}
                @test size(mode) == size(logits)
                @test adapt(Array, mode) == conditional_mode(model, x)
                @test all(sum(mode; dims = 1) .== 1)
                @test sum(adapt(Array, mode) .* logits; dims = 1) == maximum(logits; dims = 1)
            end
        end
    end
end

@testset "RBM functions" begin
    rbm = BinaryRBM(randn(N...), randn(3), randn(N..., 3) / √prod(N))
    jl_rbm = adapt(JLArray, rbm)
    v = float(bitrand(N..., B))
    h = float(bitrand(3, B))
    jl_v = JLArray(v)
    jl_h = JLArray(h)

    @test adapt(Array, inputs_h_from_v(jl_rbm, jl_v)) ≈ inputs_h_from_v(rbm, v)
    @test adapt(Array, inputs_v_from_h(jl_rbm, jl_h)) ≈ inputs_v_from_h(rbm, h)
    @test adapt(Array, energy(jl_rbm, jl_v, jl_h)) ≈ energy(rbm, v, h)
    @test adapt(Array, free_energy(jl_rbm, jl_v)) ≈ free_energy(rbm, v)
    @test adapt(Array, mean_h_from_v(jl_rbm, jl_v)) ≈ mean_h_from_v(rbm, v)
    @test adapt(Array, mean_v_from_h(jl_rbm, jl_h)) ≈ mean_v_from_h(rbm, h)

    @test sample_h_from_v(jl_rbm, jl_v) isa JLArray
    @test sample_v_from_h(jl_rbm, jl_h) isa JLArray
    jl_v_sampled = sample_v_from_v(jl_rbm, jl_v; steps = 3)
    @test jl_v_sampled isa JLArray
    @test size(jl_v_sampled) == size(jl_v)
    @test all(adapt(Array, reconstruction_error(jl_rbm, jl_v)) .≥ 0)

    for β in (0.5, 2.0), x in (jl_v, jl_v[:, :, 1]) # batched and single configuration
        jl_v_met = metropolis(jl_rbm, x; β, steps = 3)
        @test jl_v_met isa JLArray
        @test size(jl_v_met) == size(x)
    end

    ∂ = ∂free_energy(jl_rbm, jl_v)
    @test ∂.w isa JLArray
    @test adapt(Array, ∂.w) ≈ ∂free_energy(rbm, v).w
end

@testset "pseudolikelihood" begin
    # Binary and Potts visible layers (Potts is the typical use case)
    rbm_binary = BinaryRBM(randn(N...), randn(3), randn(N..., 3) / √prod(N))
    v_binary = float(bitrand(N..., B))

    potts_visible = Potts(; θ = randn(Q, N...))
    w = randn(Q, N..., 3) / √(Q * prod(N))
    rbm_potts = RBM(potts_visible, Binary(; θ = randn(3)), w)
    v_potts = float(sample_from_inputs(potts_visible, zeros(Q, N..., B)))

    # Gaussian visible units with Gaussian hidden units (closed-form conditionals).
    # Keep the conditionals normalizable: |γv| must exceed Σ_μ w_iμ² / |γh_μ|.
    hidden_gaussian = Gaussian(; θ = randn(3), γ = 1 .+ rand(3))
    w_gaussian = randn(N..., 3)
    w_gaussian ./= 2 * √maximum(sum(reshape(w_gaussian, prod(N), :) .^ 2 ./ abs.(hidden_gaussian.γ)'; dims = 2))
    rbm_gaussian = RBM(Gaussian(; θ = randn(N...), γ = 1 .+ rand(N...)), hidden_gaussian, w_gaussian)
    v_gaussian = randn(N..., B)

    for (rbm, v) in ((rbm_binary, v_binary), (rbm_potts, v_potts), (rbm_gaussian, v_gaussian))
        jl_rbm = adapt(JLArray, rbm)
        jl_v = JLArray(v)
        # exact pseudolikelihood is deterministic: must match CPU
        @test adapt(Array, log_pseudolikelihood(jl_rbm, jl_v; exact = true)) ≈
            log_pseudolikelihood(rbm, v; exact = true)
        # stochastic version: smoke test (random site selection)
        lpl = log_pseudolikelihood_stoch(jl_rbm, jl_v)
        @test all(isfinite, adapt(Array, lpl))
        @test length(lpl) == B
    end
end

@testset "Gaussian-hidden pseudolikelihood" begin
    T = Float32
    batch = (2, 3)
    sites = rand(CartesianIndices(N), batch)
    hidden_size = (2, 2)
    hidden = Gaussian(
        ; θ = randn(T, hidden_size...),
        γ = reshape(T[-2, -0.7, 1.1, 2.3], hidden_size),
    )
    potts_visible = Potts(; θ = randn(T, Q, N...))
    v_potts = sample_from_inputs(
        potts_visible, zeros(T, Q, N..., batch...)
    )
    cases = (
        (Binary(; θ = randn(T, N...)), bitrand(N..., batch...)),
        (Spin(; θ = randn(T, N...)), rand((Int8(-1), Int8(1)), N..., batch...)),
        (potts_visible, v_potts),
        (PottsGumbel(potts_visible.par), v_potts),
    )

    for (visible, v) in cases
        w = randn(T, size(visible)..., hidden_size...) / sqrt(T(length(visible)))
        rbm = RBM(visible, hidden, w)
        expected = log_pseudolikelihood(rbm, v; exact = true)
        jl_rbm = adapt(JLArray, rbm)
        jl_v = JLArray(v)
        result = log_pseudolikelihood(jl_rbm, jl_v; exact = true)
        @test result isa JLArray
        @test eltype(result) == T
        @test size(result) == batch
        @test adapt(Array, result) ≈ expected rtol = 5.0e-4 atol = 5.0e-5

        expected = log_pseudolikelihood_sites(rbm, v, sites)
        result = log_pseudolikelihood_sites(jl_rbm, jl_v, sites)
        @test result isa JLArray
        @test eltype(result) == T
        @test size(result) == batch
        @test adapt(Array, result) ≈ expected rtol = 5.0e-4 atol = 5.0e-5
    end

    cancellation_rbm = RBM(
        Binary(; θ = T[-4096]), Gaussian(; θ = T[4096], γ = T[1]), ones(T, 1, 1)
    )
    cancellation_v = reshape(Bool[0, 1], 1, 2)
    cancellation_result = log_pseudolikelihood(
        adapt(JLArray, cancellation_rbm), JLArray(cancellation_v)
    )
    @test cancellation_result isa JLArray
    @test eltype(cancellation_result) == T
    @test adapt(Array, cancellation_result) ≈ -log1p.(exp.([0.5, -0.5])) rtol = 1.0e-6

    θ_offset = T[0, 1, -1, 0.5]
    offset_rbm = RBM(
        Potts(; θ = reshape(θ_offset, Q, 1)),
        Gaussian(; θ = T[1.0e8], γ = T[-1]),
        ones(T, Q, 1, 1),
    )
    offset_v = reshape(Bool[1, 0, 0, 0], Q, 1)
    offset_result = log_pseudolikelihood(
        adapt(JLArray, offset_rbm), JLArray(offset_v); exact = true
    )
    @test offset_result isa JLArray
    @test only(adapt(Array, offset_result)) ≈
        θ_offset[1] - log(sum(exp, θ_offset))

    mixed_rbm = RBM(
        Potts(; θ = reshape(Float64[1.0e8, 1.0e8 + 1, 1.0e8 - 1, 1.0e8 + 0.5], Q, 1)),
        Gaussian(; θ = Float32[0], γ = Float32[1]),
        zeros(Float32, Q, 1, 1),
    )
    mixed_v = reshape(Bool[1, 0, 0, 0], Q, 1)
    mixed_result = log_pseudolikelihood(
        adapt(JLArray, mixed_rbm), JLArray(mixed_v); exact = true
    )
    @test mixed_result isa JLArray
    @test eltype(mixed_result) == Float64
    @test adapt(Array, mixed_result) ≈
        log_pseudolikelihood(mixed_rbm, mixed_v; exact = true) rtol = 0 atol = 1.0e-8
end

@testset "gauge transformations" begin
    rbm = RBM(
        Potts(; θ = randn(Q, N...)),
        ReLU(; θ = randn(3), γ = 1 .+ rand(3)),
        randn(Q, N..., 3) / √(Q * prod(N)),
    )
    jl_rbm = adapt(JLArray, rbm)

    zerosum!(jl_rbm)
    zerosum!(rbm)
    @test adapt(Array, jl_rbm.w) ≈ rbm.w
    @test adapt(Array, jl_rbm.visible.par) ≈ rbm.visible.par

    rescale_weights!(jl_rbm)
    rescale_weights!(rbm)
    @test adapt(Array, jl_rbm.w) ≈ rbm.w
    @test adapt(Array, jl_rbm.hidden.par) ≈ rbm.hidden.par

    # Mixed zero/nonzero columns across all model forms. Running these broadcasts with
    # allowscalar(false) ensures that preserving zero-norm units does not index devices.
    w = [0.0 3.0; 0.0 4.0]
    models = (
        RBM(
            Binary(; θ = randn(2)),
            ReLU(; θ = randn(2), γ = 1 .+ rand(2)),
            copy(w),
        ),
        # a plain RBM as train! trains it: lazy zero offsets, which cannot be written
        RBMs.PlainStandardizedRBM(
            RBM(
                Binary(; θ = randn(2)),
                ReLU(; θ = randn(2), γ = 1 .+ rand(2)),
                copy(w),
            )
        ),
        CenteredRBM(
            Binary(; θ = randn(2)),
            ReLU(; θ = randn(2), γ = 1 .+ rand(2)),
            copy(w),
            randn(2),
            randn(2),
        ),
        StandardizedRBM(
            Binary(; θ = randn(2)),
            ReLU(; θ = randn(2), γ = 1 .+ rand(2)),
            copy(w),
            randn(2),
            randn(2),
            0.5 .+ rand(2),
            0.5 .+ rand(2),
        ),
    )
    for model0 in models
        model = deepcopy(model0)
        jl_model = adapt(JLArray, model0)

        @test rescale_weights!(model)
        @test rescale_weights!(jl_model)

        actual = adapt(Array, jl_model)
        @test actual.w ≈ model.w
        @test actual.hidden.par ≈ model.hidden.par
        @test weight_norms(actual) ≈ [0, 1]
        @test actual.w[:, 1] == model0.w[:, 1]
        @test actual.hidden.par[:, 1] == model0.hidden.par[:, 1]
        @test all(isfinite, actual.w)
        @test all(isfinite, actual.hidden.par)

        if actual isa CenteredRBM
            @test actual.offset_h ≈ model.offset_h
            @test actual.offset_h[1] == model0.offset_h[1]
            @test all(isfinite, actual.offset_h)
        elseif actual isa StandardizedRBM
            @test actual.offset_h ≈ model.offset_h
            @test actual.scale_h ≈ model.scale_h
            @test actual.offset_h[1] == model0.offset_h[1]
            @test actual.scale_h[1] == model0.scale_h[1]
            @test all(isfinite, actual.offset_h)
            @test all(isfinite, actual.scale_h)
        end
    end

    # zerosum! on StandardizedRBM with nontrivial offsets/scales
    std_rbm = StandardizedRBM(
        Potts(; θ = randn(Q, N...)),
        ReLU(; θ = randn(3), γ = 1 .+ rand(3)),
        randn(Q, N..., 3) / √(Q * prod(N)),
        randn(Q, N...) / 3, randn(3) / 3,
        1 .+ rand(Q, N...), 1 .+ rand(3),
    )
    jl_std_rbm = adapt(JLArray, std_rbm)
    zerosum!(jl_std_rbm)
    zerosum!(std_rbm)
    @test adapt(Array, jl_std_rbm.w) ≈ std_rbm.w
    @test adapt(Array, jl_std_rbm.visible.par) ≈ std_rbm.visible.par
    @test adapt(Array, jl_std_rbm.hidden.par) ≈ std_rbm.hidden.par

    # both-Potts StandardizedRBM: exercises the hidden-Potts in-place branch (with its
    # scale_h / offset_h color-sum reshapes) under allowscalar(false).
    std_rbm2 = StandardizedRBM(
        Potts(; θ = randn(Q, N...)),
        Potts(; θ = randn(Q, 3)),
        randn(Q, N..., Q, 3) / √(Q * prod(N)),
        randn(Q, N...) / 3, randn(Q, 3) / 3,
        1 .+ rand(Q, N...), 1 .+ rand(Q, 3),
    )
    jl_std_rbm2 = adapt(JLArray, std_rbm2)
    zerosum!(jl_std_rbm2)
    zerosum!(std_rbm2)
    @test adapt(Array, jl_std_rbm2.w) ≈ std_rbm2.w
    @test adapt(Array, jl_std_rbm2.visible.par) ≈ std_rbm2.visible.par
    @test adapt(Array, jl_std_rbm2.hidden.par) ≈ std_rbm2.hidden.par

    # gradient projection zerosum!(∂, rbm) on both-Potts StandardizedRBM
    v = sample_from_inputs(std_rbm2.visible, zeros(Q, N..., 16))
    ∂ = ∂free_energy(std_rbm2, v)
    jl_∂ = adapt(JLArray, ∂)
    zerosum!(jl_∂, jl_std_rbm2)
    zerosum!(∂, std_rbm2)
    @test adapt(Array, jl_∂.visible) ≈ ∂.visible
    @test adapt(Array, jl_∂.hidden) ≈ ∂.hidden
    @test adapt(Array, jl_∂.w) ≈ ∂.w
end

@testset "hidden standardization with zero variance stays on device" begin
    for hidden in (Spin(; θ = Float32[20]), Potts(; θ = zeros(Float32, 1, 2)))
        rbm = StandardizedRBM(RBM(Binary(; θ = Float32[0]), hidden, ones(Float32, 1, size(hidden)...)))
        v = Float32[0 1]
        F = free_energy(rbm, v)
        jl_rbm = adapt(JLArray, rbm)
        jl_v = JLArray(v)
        RBMs.standardize_hidden_from_v!(jl_rbm, JLArray(zeros(Float32, 1, 3)))
        @test jl_rbm.scale_h isa JLArray{Float32}
        @test all(isone, Array(jl_rbm.scale_h))
        @test all(isfinite, Array(free_energy(jl_rbm, jl_v)))
        @test Array(free_energy(jl_rbm, jl_v)) .- RBMs.delta_energy(jl_rbm) ≈ F
    end
end

@testset "initialize! and train!" begin
    data = float(bitrand(N..., 512))
    jl_data = JLArray(data)

    rbm = BinaryRBM(zeros(N...), zeros(2), zeros(N..., 2))
    jl_rbm = adapt(JLArray, rbm)
    initialize!(jl_rbm, jl_data)
    initialize!(rbm, data)
    @test adapt(Array, jl_rbm.visible.par) ≈ rbm.visible.par

    train!(jl_rbm, jl_data, PCD(; steps = 2); iters = 10, batchsize = 32)
    @test all(isfinite, adapt(Array, jl_rbm.w))
    @test all(isfinite, adapt(Array, jl_rbm.visible.par))
    @test all(isfinite, adapt(Array, jl_rbm.hidden.par))

    standardized_data = Float32.(bitrand(N..., 32))
    standardized_data[1, 1, :] .= 0
    standardized_rbm = StandardizedRBM(
        BinaryRBM(
            zeros(Float32, N...), zeros(Float32, 2), fill(0.1f0, N..., 2)
        )
    )
    jl_standardized_data = JLArray(standardized_data)
    jl_standardized_rbm = adapt(JLArray, standardized_rbm)
    train!(
        jl_standardized_rbm, jl_standardized_data, PCD(; steps = 1);
        iters = 1, batchsize = 16,
    )
    scale_v = adapt(Array, jl_standardized_rbm.scale_v)
    @test jl_standardized_rbm.scale_v isa JLArray
    @test scale_v[1, 1] == 1.0f0
    @test all(scale_v .> 0)
    @test all(isfinite, adapt(Array, jl_standardized_rbm.visible.par))
    @test all(isfinite, adapt(Array, jl_standardized_rbm.hidden.par))
    @test all(isfinite, adapt(Array, jl_standardized_rbm.w))
    @test all(isfinite, adapt(Array, free_energy(jl_standardized_rbm, jl_standardized_data)))

    # centered train! updates the offsets in place, keeping the lazy unit scales
    jl_centered_rbm = adapt(JLArray, CenteredRBM(BinaryRBM(zeros(Float32, N...), zeros(Float32, 2), fill(0.1f0, N..., 2))))
    train!(jl_centered_rbm, jl_standardized_data; iters = 2, batchsize = 16)
    @test jl_centered_rbm isa CenteredRBM
    @test adapt(Array, jl_centered_rbm.offset_v) ≈ dropdims(mean(standardized_data; dims = 3); dims = 3)
    @test all(isfinite, adapt(Array, jl_centered_rbm.w))

    wts = JLArray(vcat(fill(1.0, 256), fill(2.0, 256)))
    train!(
        jl_rbm, jl_data, PCD(; steps = 0);
        wts, iters = 2, batchsize = 32,
    )
    @test all(isfinite, adapt(Array, jl_rbm.w))
    @test all(isfinite, adapt(Array, jl_rbm.visible.par))
    @test all(isfinite, adapt(Array, jl_rbm.hidden.par))
end

@testset "∂regularize! stays on device ($label)" for (label, rbm) in (
        (
            "StandardizedRBM", StandardizedRBM(
                dReLU(; θp = randn(N...), θn = randn(N...), γp = 1 .+ rand(N...), γn = 1 .+ rand(N...)),
                Binary(; θ = randn(2)), randn(N..., 2), randn(N...), randn(2), 1 .+ rand(N...), 1 .+ rand(2)
            ),
        ),
        (
            "CenteredRBM", CenteredRBM(
                dReLU(; θp = randn(N...), θn = randn(N...), γp = 1 .+ rand(N...), γn = 1 .+ rand(N...)),
                Binary(; θ = randn(2)), randn(N..., 2), randn(N...), randn(2)
            ),
        ),
    )
    reg = CompositeRegularizer(
        L2FieldsRegularizer(0.1), L1WeightsRegularizer(0.2), L2WeightsRegularizer(0.3), L2L1WeightsRegularizer(0.4)
    )
    v = sample_from_inputs(rbm.visible, zeros(N..., B))
    jl_rbm = adapt(JLArray, rbm)
    for regularizer in (reg, StandardizedParametersRegularizer(reg))
        ∂ = ∂regularize!(∂free_energy(rbm, v), rbm, regularizer)
        jl_∂ = ∂regularize!(∂free_energy(jl_rbm, JLArray(v)), jl_rbm, regularizer)
        @test jl_∂.visible isa JLArray
        @test jl_∂.hidden isa JLArray
        @test jl_∂.w isa JLArray
        @test adapt(Array, jl_∂.visible) ≈ ∂.visible
        @test adapt(Array, jl_∂.hidden) ≈ ∂.hidden
        @test adapt(Array, jl_∂.w) ≈ ∂.w
    end
end

@testset "AIS" begin
    rbm = BinaryRBM(randn(N...), randn(2), randn(N..., 2) / √prod(N))
    jl_rbm = adapt(JLArray, rbm)
    R = aise(jl_rbm; nbetas = 20, nsamples = 4)
    @test all(isfinite, adapt(Array, R))
    jl_v = JLArray(float(bitrand(N..., 4)))
    R = raise(jl_rbm; nbetas = 20, v = jl_v)
    @test all(isfinite, adapt(Array, R))
end

@testset "PTT with $(nameof(typeof(visible))) visible and $(nameof(typeof(hidden))) hidden layers, standardized = $standardized" for visible in (Binary(; θ = randn(N...)), PottsGumbel(; θ = randn(Q, N...))), hidden in (Binary(; θ = randn(2)), xReLU(; θ = randn(2), γ = 1 .+ rand(2), Δ = randn(2), ξ = randn(2))), standardized in (false, true)
    rbm = RBM(visible, hidden, randn(size(visible)..., 2) / 3)
    data = sample_from_inputs(rbm.visible, zeros(size(rbm.visible)..., 64))
    standardized && (rbm = StandardizedRBM(rbm))
    jl_rbm = adapt(JLArray, rbm)
    jl_data = adapt(JLArray, data)
    method = RBMs.PTT(; anneal = 5, check = 100)
    ladder = RBMs.init_sampler(method, jl_rbm, 16; nreservoir = 64, nfree = 8)
    @test ladder.chains isa JLArray
    @test ladder.samples isa JLArray
    @test ladder.free isa JLArray
    @test isfinite(ladder.drift.z) && ladder.drift.steps == 100 # the equilibrium check ran on device arrays
    free₀ = copy(ladder.free)
    state = train!(jl_rbm, jl_data, method; sampler = ladder, iters = 10, batchsize = 16, optim = RBMs.CossimDescent(0.1, 1.0))
    @test state.sampler === ladder
    @test all(isfinite, adapt(Array, jl_rbm.w))
    @test adapt(Array, ladder.free) != adapt(Array, free₀) # the free chains were sampled
    @test ladder.drift.steps == 1000 # the final check
    @test isfinite(RBMs.log_partition(ladder))
    @test all(isfinite, adapt(Array, RBMs.log_likelihood(ladder, jl_data)))
    # the trained model is the last checkpoint, frozen or restored to it
    @test adapt(Array, last(ladder.checkpoints).w) == adapt(Array, jl_rbm.w)
    @test ladder.samples_F ≈ adapt(Array, free_energy(jl_rbm, ladder.samples))
end

@testset "wmean full reduction stays on device" begin
    A = JLArray(rand(Float32, 2, 3))
    # default lazy uniform weights over all dimensions: the reduction must be a
    # plain device `sum`, not a mixed CPU/device matmul (scalar indexing)
    @test RBMs.wmean(A) ≈ mean(adapt(Array, A))
    @test RBMs.wmean(A; wts = Trues(size(A))) ≈ mean(adapt(Array, A))
end
