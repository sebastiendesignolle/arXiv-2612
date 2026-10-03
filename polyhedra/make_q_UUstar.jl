using LinearAlgebra
using Serialization

"""
    get_perm(R, v; atol=1e-10)

Permutation induced by the Bloch-space rotation `R` on the rows of `v`.
The convention is `R * v[i] = v[p[i]]`.
"""
function get_perm(R, v; atol=1e-10)
    Rv = (R * v')'
    m = size(v, 1)
    p = zeros(Int, m)

    for i in 1:m
        distances = [norm(Rv[i, :] - v[j, :]) for j in 1:m]
        j = argmin(distances)
        distances[j] <= atol || error("The measurement set is not invariant: image of row $i is at distance $(distances[j]).")
        p[i] = j
    end

    sort(p) == collect(1:m) || error("The induced map is not a permutation.")
    return p
end

"""
    conjugate_bloch_rotation(R)

If `R` is the SO(3) action of a qubit unitary `U`, return the SO(3) action
of `conj(U)`.  Complex conjugation flips the y component of a Bloch vector.
"""
function conjugate_bloch_rotation(R)
    T = eltype(R)
    S = Diagonal(T[one(T), -one(T), one(T)])
    return S * R * S
end

# A z rotation.  For this subgroup, conjugate_bloch_rotation(Rz(phi)) = Rz(-phi).
function Rz(phi)
    c, s = cos(phi), sin(phi)
    z, o = zero(c), one(c)
    return [c -s z; s c z; z z o]
end

@inline _act_index(p, i, m) = i <= m ? p[i] : i

"""
    paired_orbit(seed, pA, pB, m; sym=false)

Orbit of a pair of correlation-tensor indices under

    (i,j) -> (pA[i], pB[j]).

Indices larger than `m` are fixed; in particular, when the correlation matrix
has a final identity/marginal index `m+1`, that index is left invariant.

If `sym=true`, also close under `(i,j) -> (j,i)`.  For the z-rotation
`U ⊗ U*` action, where `pB = invperm(pA)`, this is compatible with the group
action because swapping conjugates the generator to its inverse.
"""
function paired_orbit(seed::Tuple{Int,Int}, pA, pB, m; sym=false)
    orbit = Tuple{Int,Int}[]
    seen = Set{Tuple{Int,Int}}()
    queue = Tuple{Int,Int}[seed]
    head = 1

    while head <= length(queue)
        x = queue[head]
        head += 1
        x in seen && continue
        push!(seen, x)
        push!(orbit, x)

        i, j = x
        y = (_act_index(pA, i, m), _act_index(pB, j, m))
        y in seen || push!(queue, y)

        if sym
            yswap = (j, i)
            yswap in seen || push!(queue, yswap)
        end
    end

    return orbit
end

"""
    get_q_UUstar(pA, pB; marg=false, sym=false)

Construct the q-matrix labelling entries related by the two-party symmetry
specified by the paired permutations `(pA,pB)`.

For a state invariant under `U ⊗ U*`, use the permutation induced by `U` on
Alice's measurement labels for `pA`, and the permutation induced by `U*` for
`pB`.

If `marg=true`, an extra final index `m+1` is added and fixed.  Thus entries
`q[i,m+1]` and `q[m+1,j]` represent the two marginals, and
`q[m+1,m+1]` is the identity/normalisation entry.
"""
function get_q_UUstar(pA::AbstractVector{<:Integer}, pB::AbstractVector{<:Integer};
                      marg=false, sym=false)
    m = length(pA)
    length(pB) == m || throw(ArgumentError("pA and pB must have the same length."))
    sort(collect(pA)) == collect(1:m) || throw(ArgumentError("pA is not a permutation."))
    sort(collect(pB)) == collect(1:m) || throw(ArgumentError("pB is not a permutation."))

    d = m + Int(marg)
    q = zeros(Int, d, d)
    k = 0

    for j in 1:d, i in 1:d
        q[i, j] != 0 && continue
        k += 1
        for (ii, jj) in paired_orbit((i, j), pA, pB, m; sym=sym)
            q[ii, jj] = k
        end
    end

    println("q has $(maximum(q)) symmetry classes among $(length(q)) entries.")
    return q
end

"""
    get_q_UUstar(R, v; marg=false, sym=false, atol=1e-10)

Convenience wrapper starting from the Bloch-space action `R` of `U`.
"""
function get_q_UUstar(R::AbstractMatrix, v::AbstractMatrix; marg=false, sym=false, atol=1e-10)
    pA = get_perm(R, v; atol=atol)
    pB = get_perm(conjugate_bloch_rotation(R), v; atol=atol)
    return get_q_UUstar(pA, pB; marg=marg, sym=sym)
end

# -----------------------------------------------------------------------------
# Example corresponding to the original file.
# -----------------------------------------------------------------------------
# n = 10
# v = deserialize("HQV$(n)_v.dat")
# R = Rz(pi / n)
# p = get_perm(R, v)
# pstar = get_perm(conjugate_bloch_rotation(R), v)
#
# # For z rotations this should hold exactly at the permutation level:
# @assert pstar == invperm(p)
#
# # Correlation matrix with the identity/marginal as the final index:
# q = get_q_UUstar(p, pstar; marg=true, sym=true)
#
# # Equivalently:
# q = get_q_UUstar(R, v; marg=true, sym=true)
