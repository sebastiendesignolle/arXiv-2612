using BellPolytopes
using DoubleFloats
using MultiFloats
using Serialization

v = deserialize("Jc3_v.dat")
q = deserialize("Jc3_q.dat")
result = deserialize("Jc3_final.dat")
@time cert = dyadic_certificate(result; measurements=v, q, v0=6586//10000) # takes about an hour
println(cert.visibility_lower) # lower bound on 1/Kᴳ(4)
