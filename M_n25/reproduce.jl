using BellPolytopes
using Ket
using Logging
using LinearAlgebra
using Serialization

include("../polyhedra/HQV+17.jl")
include("../polyhedra/make_q_UUstar.jl")
include("radius.jl")

i = 4
n = 25
shr = cospi(1/(2n))^2
v = HQV(n)
R = Rz(pi/n)
q = get_q_UUstar(R, v; marg=true, sym=false)
deflate, inflate = BellPolytopes.build_deflate_inflate_q(Float64, q)
with_logger(ConsoleLogger(stderr, Logging.Error)) do # avoid printing the warning
    global Aax = povm_dichotomic.(bloch_operator.(eachrow(v ./ shr)))
end

θ = π/48 * i
ρ = ketbra([cos(θ), 0, 0, sin(θ)])
o = move_marg(tensor_correlation(kron(partial_trace(ρ, 2), I(2)/2), Aax, 2))
radius = mafalda_radius(θ, n)
@assert o ≈ inflate(deflate(copy(o)))
p = move_marg(tensor_correlation(ρ, Aax, 2))
@assert p ≈ inflate(deflate(copy(p)))

v0 = [0, 0, 8929, 8632, 8235, 7947, 7679, 7411, 7183, 7004, 6905][i]
active_set = deserialize("M$(i)_n$(n)_v$(v0).dat")
println("The loaded active set has $(length(active_set.weights)) atoms.")
res = bell_frank_wolfe(p; marg=true, o, shr2=1.0, radius, v0=v0/10000, verbose=3, nb=10, max_iteration=1, sym=true, deflate, inflate, active_set)
