# Genesis-008 mathematical appendix

## C. Fixed schedule

Alice knows x, Bob knows y and outputs f(x,y). Relay nodes have no input.
A deterministic one-way protocol sends one fixed b-bit string. Randomized
protocols may use independent private tapes and a shared tape independent
of inputs. Approximation allows worst-case probability ε of incorrect
discrete output, below 1/2. Uniform empirical error is a separate metric.
No timing or route side channel. Interactive variants permit feedback
and count both directions. The row argument below requires one way.

Distinct rows of the function table must receive different messages
since a distinguishing column forces different outputs. Sending a row
number attains ceil(log2 distinct rows). Real matrix rank is at most
the row count. The same proof applies to each separating cut carrying
only forward messages. On a shortest path of d hops the experiment pays
d rounds and d times the byte-rounded payload in link bits.

* XOR of two local parities has two rows, hence one bit.
* Equality of n-bit strings and indexing x at Bob's coordinate both
  have 2^n rows. Public random linear fingerprints of k bits collide
  with probability 2^-k for unequal strings by independence and balance
  of each dot product. For uniform independent X bits and shared coins R,
  Bob's optimal estimate of each bit given M,R has error at most ε.
  Conditional entropy subadditivity and binary Fano give
  b ≥ I(X;M|R) ≥ n(1−h₂(ε)). Feedback permits sending the index first.
* Bob outputs q(p(0)). Identity q distinguishes m possible images,
  so ceil(log2 m) bits suffice and are necessary. Returning the whole
  composition would distinguish m! permutations.
* In the layered DAG Alice supplies s→i edges and Bob i→t edges.
  Reachability is nonempty intersection. Singleton Bob sets recover
  indexing, giving the same exact and randomized lower bounds.

## A. Basis action

For T indexed by left entity, right entity and feature, applying
invertible maps A,B,C on the three legs sends the first unfolding to
A T₁ (B⊗C)ᵀ up to column ordering. Cyclically all three exact ranks
survive. Orthogonal factors preserve singular values too. Scaling one
coordinate of an identity matrix changes its normalized squared spectrum
and can push it below a numerical threshold. Permuting entities is
orthogonal even when it changes the intended answer. No function solely
of those spectra can distinguish both conventions. This argument makes
no assumption about encoder linearity.
