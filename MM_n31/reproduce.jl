using BellPolytopes
using Ket
using Logging
using LinearAlgebra
using Serialization

include("../polyhedra/HQV+17.jl")
include("../polyhedra/make_q_UUstar.jl")

i = 11
n = 31
modified = true
shr = cospi(1/(2n))^2
v = HQV(n)
R = Rz(pi/n)
q = get_q_UUstar(R, v; marg=true, sym=true)
deflate, inflate = BellPolytopes.build_deflate_inflate_q(Float64, q)
with_logger(ConsoleLogger(stderr, Logging.Error)) do # avoid printing the warning
    global Aax = povm_dichotomic.(bloch_operator.(eachrow(v ./ shr)))
end

θ = π/48 * i
ρ = ketbra([cos(θ), 0, 0, sin(θ)])
o = move_marg(tensor_correlation(I(4)/4, Aax, 2))
radius = 1.0
@assert o ≈ inflate(deflate(copy(o)))
p = move_marg(tensor_correlation(ρ, Aax, 2))
@assert p ≈ inflate(deflate(copy(p)))

v0 = [0, 0, 0, 0, 8486, 8118, 7780, 7472, 7213, 7024, 6914][i]
active_set = deserialize("MM$(i)_n$(n)_v$(v0).dat")
println("The loaded active set has $(length(active_set.weights)) atoms.")
res = bell_frank_wolfe(p; marg=true, o, shr2=1.0, radius, v0=v0/10000, verbose=3, nb=10, max_iteration=1, sym=true, deflate, inflate, active_set)
