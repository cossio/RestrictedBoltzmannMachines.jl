module RestrictedBoltzmannMachines

import ChainRulesCore
import LinearAlgebra
using Adapt: Adapt
using EllipsisNotation: (..)
using FillArrays: Falses, Zeros, Ones, Trues
using LinearAlgebra: Diagonal, dot, logdet
using LogExpFunctions: log1pexp, logaddexp, logistic, logit, logsumexp, softmax
using LogStatFunctions: logmeanexp
using Optimisers: Optimisers, AbstractRule, Adam, setup, update!
using Random: AbstractRNG, default_rng, rand!, randexp, randn!
using SpecialFunctions: erf, erfcinv, erfcx, logerfc, logerfcx
using Statistics: mean, std
using StatsBase: sample

include("util/util.jl")
include("util/onehot.jl")
include("util/truncated_normal.jl")

include("layers/abstractlayer.jl")
include("layers/binary.jl")
include("layers/spin.jl")
include("layers/pottsgumbel.jl") # declared before potts.jl, which defines the shared statistics
include("layers/potts.jl")
include("layers/gaussian.jl")
include("layers/relu.jl")
include("layers/drelu.jl")
include("layers/prelu.jl")
include("layers/xrelu.jl")
include("layers/nsReLU.jl")
include("layers/common.jl")

include("rbm.jl")

include("rbms/hopfield.jl")
include("rbms/binary.jl")
include("rbms/spin.jl")
include("rbms/gaussian.jl")

include("pseudolikelihood.jl")
include("partition.jl")
include("ais.jl")

include("train/initialization.jl")
include("train/gradient.jl")

include("gauge/zerosum.jl")
include("gauge/rescale_hidden.jl")
include("gauge/shift_fields.jl")

include("regularize.jl")

include("metropolis.jl")

include("standardized.jl")
include("centered.jl")

include("train/train.jl")
include("train/cd.jl")
include("train/cossim.jl")
include("train/ptt.jl")

include("adapt.jl")

"""
    cpu(x)

Moves `x` (an array, layer, or RBM) to the CPU. Requires CUDA to be loaded.
"""
function cpu end

"""
    gpu(x)

Moves `x` (an array, layer, or RBM) to the GPU. Requires CUDA to be loaded.
"""
function gpu end

"""
    save_rbm(path, rbm; overwrite = false)

Saves `rbm` to an HDF5 file at `path`. Errors if the file exists, unless `overwrite` is
`true`. Requires HDF5 to be loaded.
"""
function save_rbm end

"""
    load_rbm(path)

Loads an RBM saved by [`save_rbm`](@ref) from the HDF5 file at `path`. Requires HDF5 to
be loaded.
"""
function load_rbm end

public RBM, CenteredRBM, StandardizedRBM
public Binary, Spin, Potts, Gaussian, ReLU, dReLU, pReLU, xReLU, nsReLU, PottsGumbel
public BinaryRBM, SpinRBM, GaussianRBM, HopfieldRBM,
    CenteredBinaryRBM, BinaryStandardizedRBM, SpinStandardizedRBM
public train!, initialize!
public AbstractTrainingMethod, CD, PCD
public AbstractTrainingState, CDState, PCDState
public init_training, negative_samples!, default_optimiser, validate_training, finalize_training!
public log_pseudolikelihood, log_partition, log_likelihood, aise, raise
public energy, free_energy, interaction_energy
public sample_v_from_h, sample_h_from_v, sample_v_from_v, sample_h_from_h
public mean_h_from_v, mean_v_from_h, var_h_from_v, var_v_from_h, mode_h_from_v, mode_v_from_h
public inputs_h_from_v, inputs_v_from_h
public metropolis, metropolis!, cold_metropolis
public standardize, standardize!, unstandardize
public mirror, zerosum, zerosum!
public cpu, gpu, save_rbm, load_rbm
public ∂free_energy, ∂regularize!, sample_from_inputs, moments_from_samples
public AbstractRegularizer, CompositeRegularizer, StandardizedParametersRegularizer, L2FieldsRegularizer,
    L1WeightsRegularizer, L2WeightsRegularizer, L2L1WeightsRegularizer, regularization_penalty
public uniform_wts, validate_wts, wmean, wsum
public rescale_weights!, rescale_hidden_activations!
public standardize_visible_from_data!, standardize_hidden_from_v!

end # module
