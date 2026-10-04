using BellPolytopes
using DoubleFloats
using MultiFloats
using Serialization

v = deserialize("Ic3g2g2_v.dat")
q = deserialize("Ic3g2g2_q.dat")
result = deserialize("Ic3g2g2_final.dat")
@time cert = dyadic_certificate(result; measurements=v, q, v0=6919//10000) # takes about ten minutes
println(cert.visibility_lower) # lower bound on 1/Kᴳ(3)
