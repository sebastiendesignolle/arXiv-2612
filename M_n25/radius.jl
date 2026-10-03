"""
    mafalda_radius(theta; eta = 1, zmax = 1)
    mafalda_radius(theta, n; eta = cospi(1/(2n))^2)

Local radius for the `#M` noise in `HQV_mafalda.jl`:
`rho_A ⊗ I/2`, where `|psi⟩ = cos(theta)|00⟩ + sin(theta)|11⟩`.
The norm is the one in `BellPolytopes.analyticity_factor(...; marg=true)`:
`norm(ΔAB) + norm(ΔA) + norm(ΔB)`, in full, unreduced coordinates.

`eta` is ALICE'S measurement shrinking factor, not its square. The finite
measurements are inverse-shrunk, `A_x = (a_x ⋅ sigma)/eta`; `zmax` is
`maximum(abs, vertices[:,3])` BEFORE inverse shrinking. Bob's shrinking factor
does not enter because his noise marginals and all noise correlators vanish.
For unscaled measurements, pass `eta=1`. The `n` overload uses the HQV grid,
whose `zmax` is 1 for even n and cos(π/(2n)) for odd n.

The exact radius in this norm is

    r = 1 - abs(cos(2theta)) * zmax / eta.

Proof: write `t = maximum(abs, A_noise)` and the noise as `(1-t)*white + t*l`,
where `l` is the product local behaviour with Alice marginals `A_noise/t` and
unbiased Bob. The white-noise unit ball in the block norm is local, so convexity
gives a radius `1-t` about the noise. Conversely, changing a largest Alice
marginal outward by more than `1-t` violates `abs(A_x) ≤ 1`; hence it is exact.
For t=0 the centre is white noise. The unit block ball follows by convexly
mixing the unit Euclidean balls supported on each nonempty correlation block;
each of those balls is local, with all other blocks zero.

At t=1 return zero: the noise is on the boundary and cannot be used with the
positive-radius correction. For t>1 throw DomainError: inverse shrinking has
put the noise outside even the single-party physical range.
Floating-point evaluation is not an interval certificate.

Usage for inverse-shrunk measurements on both parties:

    radius = mafalda_radius(theta, n)
    # Build BOTH p and o using inverse-shrunk observables (scale correlators
    # by 1/(eta_A*eta_B), Alice marginals by 1/eta_A, Bob's by 1/eta_B).
    # Keep the all-identity coordinate equal to 1.
    v0 = 0.7
    res = bell_frank_wolfe(p; o, v0, marg=true, radius, shr2=1, verbose=1)
    nu = analyticity_factor(res[1], p, v0; o, radius, marg=true)

Shrinking these
inverse-shrunk tensors recovers the original state AND noise at the same
visibility, so there is no additional eta_A*eta_B factor: use `shr2=1` for
reports. This differs from the white-noise `shrinking_target` convention.
`nonlocality_threshold` forwards radius to reports but retains its uncorrected
finite-scenario return convention for nonwhite noise.
"""
function mafalda_radius(theta::Real; eta::Real = one(float(theta)), zmax::Real = one(float(theta)))
    theta, eta, zmax = promote(float(theta), float(eta), float(zmax))
    isfinite(theta) || throw(ArgumentError("theta must be finite"))
    isfinite(eta) && zero(eta) < eta <= one(eta) ||
        throw(ArgumentError("eta must be finite and in (0, 1]"))
    isfinite(zmax) && zero(zmax) <= zmax <= one(zmax) ||
        throw(ArgumentError("zmax must be finite and in [0, 1]"))
    t = abs(cos(2theta)) * zmax / eta
    t <= one(t) || throw(DomainError(t, "inverse-shrunk noise is outside the local polytope: an Alice marginal exceeds 1"))
    return one(t) - t
end

function mafalda_radius(theta::Real, n::Integer; eta::Real = cospi(one(float(theta)) / (2n))^2)
    n >= 2 || throw(ArgumentError("the HQV shrinking construction requires n ≥ 2"))
    T = promote_type(typeof(float(theta)), typeof(float(eta)))
    zmax = iseven(n) ? one(T) : cospi(one(T) / (2n))
    return mafalda_radius(theta; eta, zmax)
end
