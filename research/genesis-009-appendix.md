# Genesis-009 mathematical appendix

Let a convention g act on a finite stimulus set X. A representation map
matches coordinates, semantic identification recovers the intended action
on X, and interoperability requires only correct task outputs. For example,
a sign reversal preserves inner products and changes a sign classifier,
while squared norm remains correct. An unused latent dimension can vary
without changing any stimulus response.

For distinct known probes B the remaining hypotheses after observing gB
(pointwise, ordered) form gG_B, where G_B fixes each element. Indeed hB=gB
iff g⁻¹h fixes B. Thus |orbit(B)|=|G|/|G_B| and the minimal identifying
set is a base. To identify only task f we need f(gu x)=f(g x) for every
u in G_B and x in X. With relational evidence alone, take G to be the
automorphism group preserving all given relations. Renaming by any such
element leaves the entire unlabeled observation unchanged.

* On n unrelated objects, k distinct probes leave (n−k)! permutations,
  hence n−1 suffice and are necessary. On the undirected six-cycle there
  are six choices of origin and two directions. One vertex leaves reflection,
  as does adding its opposite. Two adjacent vertices determine everything.
* For permutations of d binary attributes, stack k stimuli as rows.
  Equal columns form exchangeable blocks of sizes m_j. The stabilizer has
  size ∏ m_j!. Distinct column codes require and attain ceil(log₂ d)
  freely chosen probes by writing coordinate indices in binary. This assumes
  visible attributes and noiseless replies, unlike the neural experiment.
* For O(d) a rank-r span leaves O(d−r) on its complement. For GL(d)
  the stabilizer in adapted coordinates has upper blocks I and arbitrary
  shear, lower blocks zero and any invertible complement map. Thus both
  require d independent vectors for exact linear recovery. Orthogonal
  maps preserve Gram matrices, general invertible maps preserve linear
  dependence. Neither property specifies coordinate meaning. Unknown
  translations additionally require an affine frame.
* For a uniform finite hidden convention among M distinguishable actions,
  a fixed schedule of b transcript bits has ≤2^b leaves, success ≤2^b/M.
  The same holds conditioning on independent coins. For error p, encode
  the error indicator then, on error, one of M−1 alternatives. Conditional
  entropy is ≤h₂(p)+p log₂(M−1), giving b ≥ log₂ M minus that quantity.
  Count observable timing and side information or condition on them.
  Without correlated grounding, identical transcript laws leave success
  1/M. Continuous groups need precision assumptions for bit bounds.

## Selection under an explicit surrogate

Let X contain observed feature rows and A = λI + XᵀX. The ridge
solution is A⁻¹XᵀY. The determinant lemma gives det(A+xxᵀ)/det(A)
= 1 + xᵀA⁻¹x. This yields greedy D-optimal design. Under a unit-noise
Gaussian linear response with independent output weights of prior
precision I, posterior covariance is A⁻¹ with λ=1. Subtract the noise
entropy from predictive entropy to obtain ½ log(1+xᵀA⁻¹x) per output.
The implementation uses only the induced ranking. D uses λ=0.02 and
differs in regularization. Neither optimizes information about the true
discrete permutation directly. Before full row rank is exhausted, adding
a candidate multiplies parallelotope volume by its orthogonal residual
length. After saturation we use maximum absolute pseudoinverse coefficient
as an extrapolation heuristic. No global maximum guarantee follows.

## A surviving symmetry

For signs a,c,d define R(a,c,d) = (a⊙c)⊙(P c⊙d) where P cyclically
shifts the ten attributes. R(−a,−c,−d) = R(a,c,d) by cancellation of
four signs. Global inversion has no fixed signed entity. A system that
predicts each sign backwards can therefore reach 100% on R and 0% on
exact entities. The empirical intervention changes correspondence during
setup and restores normal observations for operation.

## Error and traffic along paths

For compatible maps W_i and errors E_i, telescope the ordered product
by replacing one factor at a time. Its deviation in operator norm is at
most Σ_i (∏_{j<i} ‖W_j+E_j‖) ‖E_i‖ (∏_{j>i} ‖W_j‖).
This bound also holds for rectangular factors. A round trip can be exact
even if every hop uses a consistent wrong convention and its inverse.
In the simulated protocol each transmitted vector costs 32 times the
destination width in bits, summed over traversed links. For widths p,q
and h validation checkpoints, k training probes, total handshake bytes
are 7 + 2h + (k+16h)(2+4p+4q). This counts the event handle, both
responses, capabilities, votes and terminal status. Independent noiseless
ordered links and public environmental events are assumptions.
