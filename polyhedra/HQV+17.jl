"""
    HQV([T=Float64,] n::Integer)

Return the HQV Bloch vectors as a matrix with three columns, evaluated in the
floating-point type `T` (including BigFloat at the current precision).

Keep the full regular `2n`-gon on the equator and only the open upper hemisphere.
The number of rows is `n^2 + 1` for even `n`, and `n*(n+1)` for odd `n`.
The order matches `HQV10_v.dat`, `HQV20_v.dat`, and `HQV25_v.dat`:
latitude parameter `j = 0:n` is the outer loop, azimuth `i = 0:n-1` the inner
loop, with vector `(cos(iπ/n)cos(jπ/n), sin(iπ/n)cos(jπ/n), sin(jπ/n))`.
For even `n`, omit the repeated pole at `j = n/2` and append it once at the end.
The second equatorial half therefore occurs near the end, not at the beginning.

Mirror the trigonometric values explicitly so opposite half-rings have exactly
the same heights and opposite horizontal coordinates. Coordinate-axis zeros
are exact. No Float64 intermediate is used when `T` is BigFloat.
"""
function HQV(::Type{T}, n::Integer) where {T <: AbstractFloat}
    n > 0 || throw(ArgumentError("n must be positive"))
    # sincospi avoids approximate multiples of π; reflection preserves symmetry.
    sc = [sincospi(T(i) / T(n)) for i in 0:n÷2]
    sine(i) = sc[min(i, n - i) + 1][1]
    cosine(i) = (2i > n ? -one(T) : one(T)) * sc[min(i, n - i) + 1][2]
    vertices = Matrix{T}(undef, iseven(n) ? n^2 + 1 : n*(n + 1), 3)
    row = 0
    for j in 0:n
        2j == n && continue
        sj, cj = sine(j), cosine(j)
        for i in 0:n-1
            row += 1
            vertices[row, 1] = cosine(i) * cj
            vertices[row, 2] = sine(i) * cj
            vertices[row, 3] = sj
        end
    end
    if iseven(n)
        vertices[end, :] .= (zero(T), zero(T), one(T))
    end
    return vertices
end
HQV(n::Integer) = HQV(Float64, n)
