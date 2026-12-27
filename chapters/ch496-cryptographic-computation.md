# Chapter 496 - Cryptographic Computation

- [Secure multiparty computation](#secure-multiparty-computation)
- [Secure relatedness and set intersection](#secure-relatedness-and-set-intersection)
- [Homomorphic encryption](#homomorphic-encryption)
- [Trusted execution environments](#trusted-execution-environments)
- [Choosing among them](#choosing-among-them)

Differential privacy (Ch. 495) controls what an output reveals. Cryptographic computation controls what the *computing party* sees: the analysis runs on data nobody involved can read in the clear. The two are orthogonal and complementary — a secure protocol that releases exact GWAS statistics is still vulnerable to the attacks of Ch. 494, because those attacks consume only the output.

## Secure multiparty computation

In MPC, $k$ parties hold secret shares of the data such that any proper subset learns nothing, and they jointly evaluate a function by exchanging messages. Addition of shares is local and free; multiplication requires a round of communication, usually consuming preprocessed Beaver triples. Genomic analyses are dominated by matrix multiplication — covariance for PCA, normal equations for regression — so cost is governed by the number of multiplications and, more sharply, by network round trips.

```python
import numpy as np

MOD = (1 << 61) - 1  # Mersenne prime; arithmetic is in Z_p

def share(secret, n_parties=3, rng=None):
    """Additive secret sharing over Z_p. Any n-1 shares are uniform."""
    rng = rng or np.random.default_rng()
    s = np.asarray(secret, dtype=object)
    parts = [rng.integers(0, MOD, size=s.shape, dtype=np.int64).astype(object)
             for _ in range(n_parties - 1)]
    parts.append((s - sum(parts)) % MOD)
    return parts

def reconstruct(parts):
    return sum(parts) % MOD

def fixed_point(x, scale=2**20):
    """Genomic statistics need rationals; MPC works over integers. Fixed-point
    encoding is standard, and the truncation after each multiplication is where
    the protocol's numerical error originates."""
    return (np.rint(np.asarray(x) * scale).astype(object)) % MOD

def local_gram(x_share):
    """X^T X on a share: the local part costs nothing. The cross terms between
    parties are what require communication, and they dominate the protocol."""
    return (x_share.T @ x_share) % MOD
```

The reference deployment is secure GWAS by Cho, Wu and Berger (*Nat. Biotechnol.* 2018, 36:547–551), which performs quality control, population-stratification correction and association testing with genotypes and phenotypes held as secret shares, demonstrated on cohorts of 9K, 13K and 23K individuals. Its successor SF-GWAS (*Nat. Genet.* 2025, DOI 10.1038/s41588-025-02109-1) combines MPC with multiparty homomorphic encryption and restructures the computation so that each site does most of the work locally on its own data, communicating only the aggregates the protocol requires. The resulting performance envelope is the most useful published reference point:

| dataset | individuals | variants | parties | runtime |
|---|---|---|---|---|
| lung cancer | 9,178 | 612,794 | 2 | — |
| AMD | 22,683 | 508,740 | 2 | 4.6 h (64.3 h prior) |
| eMERGE | ~31,293 | ~38 M | 7 | 17.5 h |
| UK Biobank, PCA | 275,812 | ~92 M | 6 | 5.3 d |
| UK Biobank, LMM | ~409,548 | 581,927 | 6 | ~6 d |
| cross-biobank AMD | 111,807 | 22,191,946 | 3 | 3 d |

Against the earlier protocol this is roughly a 10× speedup, 14× on AMD, with communication 3–4× lower (173.7 GB against 666.6 GB for AMD); the eMERGE and UK Biobank analyses were estimated at months and years respectively under the earlier protocol, so they were not merely slow but infeasible. The practical reading: biobank-scale secure GWAS costs days rather than minutes, which is acceptable for a one-off analysis and prohibitive for interactive exploration. Approaches that trade cryptographic strength for speed — randomized encoding rather than MPC or HE, as in PP-GWAS (arXiv:2410.08122) — report roughly 2× over SF-GWAS with exact agreement against plaintext REGENIE ($r^2 = 1.00$) on bladder cancer ($n = 13{,}060$) and AMD ($n = 22{,}683$), at the cost of a weaker and less standard security argument.

## Secure relatedness and set intersection

Relatedness estimation between parties is the natural MPC application, since it is the computation two biobanks most want to run and least want to run in the clear: each wants to know whether its participants overlap with the other's, and neither will send genotypes. The computation reduces to inner products over genotype vectors or to private set intersection over variant identifiers, both of which have efficient protocols. Private set intersection with cardinality-only output is the right primitive when the question is "how many of our participants are in your cohort" — it returns the count without the identities, which is what deduplication for a meta-analysis requires.

The output is still a disclosure. A relatedness coefficient between a named individual and another cohort is informative about membership, so secure relatedness protocols need an output-privacy layer (Ch. 495) if the result is per-individual rather than aggregate.

## Homomorphic encryption

HE allows computation directly on ciphertexts under one party's key. CKKS is the scheme used for genomic statistics because it operates on approximate fixed-point reals and packs thousands of values into one ciphertext, so a SIMD-style vectorized computation over variants costs roughly what a single value would. BFV/BGV handle exact integers, which suits counting queries and beacon responses.

The measured envelope is narrow. Blatt, Gusev, Polyakov, Rohloff and Vaikuntanathan (2020) report a full HE GWAS over 1,000 individuals, 131,071 SNPs and 3 covariates in about 10 minutes, at about 116 GB peak RAM on a 28-core server. Ten minutes is good; 116 GB for 1,000 individuals is the real constraint, and it is structural — ciphertext expansion is a factor of $10^2$ to $10^4$ over plaintext depending on the parameters needed for the multiplicative depth.

That depth is the binding limit. Each multiplication consumes noise budget; exceeding the budget requires bootstrapping, which costs orders of magnitude more than the multiplication it enables. Practical HE pipelines are therefore rewritten to be shallow: polynomial approximations replace sigmoids and comparisons, iterative algorithms are unrolled to a fixed small number of iterations, and anything data-dependent in control flow is eliminated. Logistic regression under HE is approximate logistic regression; a rank-revealing decomposition becomes a fixed-iteration power method. The iDASH secure genome analysis competitions (2014 onward) are the benchmark record for what each generation of this engineering achieves, and their task definitions — secure variant lookup, secure logistic regression training, secure GWAS — map the useful operating points.

Two deployment patterns matter. **Outsourced computation**: a data owner encrypts, an untrusted cloud computes, the owner decrypts. This has a clean trust model and is where HE is most practical. **Multi-key or threshold HE**: several owners encrypt under a shared public key and decryption requires a threshold of them, which is how SF-GWAS combines HE with federation. Single-key HE across multiple owners is not a solution, because whoever holds the secret key can decrypt everyone's inputs.

## Trusted execution environments

TEEs invert the trust model: the hardware vendor attests that code is running unmodified inside an isolated enclave with memory encrypted against the host operating system and hypervisor. Throughput is near-native, which makes TEEs the only one of these technologies that supports interactive analysis at scale, and this is why TEE-backed secure processing environments are the dominant deployment in practice for biobank workloads.

The cost is the trust assumption. The security of a TEE rests on the vendor's microarchitecture and attestation service, and the academic record on Intel SGX in particular is a long sequence of side-channel and transient-execution attacks — Foreshadow, Plundervolt, SGAxe, ÆPIC Leak and controlled-channel attacks — each requiring microcode or hardware revision. Later VM-level TEEs (Intel TDX, AMD SEV-SNP) have a larger trusted computing base but a simpler programming model, and confidential-computing GPU modes extend the pattern to accelerated workloads. None of them removes the need for the enclave code itself to be side-channel-hardened: data-dependent memory access patterns in a genomic algorithm leak through cache timing even when memory is encrypted, which for sequence alignment and variant lookup is a real, not theoretical, concern.

For a regulator or data access committee the TEE question is not whether the hardware is secure in the abstract but who is in the trust boundary: the chip vendor, the cloud operator's attestation chain, and the party who approved the enclave's code. That list is longer than for MPC and shorter than for plain controlled access.

## Choosing among them

The decision follows from who must be prevented from seeing what, and from the interactivity requirement.

Multiple institutions, none trusting the others, running a fixed statistical analysis: MPC or multiparty HE, at days of runtime for biobank scale, and the protocol must be fixed in advance because changing the analysis means re-running it.

One data owner, untrusted compute, a shallow fixed computation: single-key HE, with the memory envelope as the binding constraint.

Many analysts, varied and interactive workloads, a willingness to trust hardware and an attestation chain: a TEE-backed secure processing environment, which is what most national biobank platforms actually run.

In all three cases the released output still leaks, and the output-privacy question is separate and unavoidable. The common deployment error is to treat a cryptographic guarantee as an end-to-end privacy guarantee: a securely computed GWAS whose exact summary statistics are published is vulnerable to precisely the attacks of Ch. 494, and the cryptography has protected the inputs from the analysts while protecting nothing from the readers.
