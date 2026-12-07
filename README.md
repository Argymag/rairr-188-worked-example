# When a Small Residual Does Not Identify the Ground State

**Karim Arginbayev · Independent Researcher, Kazakhstan · CINAI**  
**Technical note · Validation completed 7 December 2026 · Release 1.0.0**  
© 2026 Karim Arginbayev. This report is licensed under [CC BY 4.0 International](https://creativecommons.org/licenses/by/4.0/). The companion package contains the file-level license map.

## A worked example for RAIRR #188

A numerical test can pass an incorrect state label when two eigenvalues are close. This worked example illustrates the risk described in [Responsible AI Risk Register issue #188](https://github.com/jshng-glasgow/Responsible-AI-Risk-Register/issues/188). The review decision is whether the evidence supports the **individual ground state** or **membership of a two-state spectral subspace**.

## Setup and result

We replayed a one-dimensional double well with potential $V(x)=8(x^2-1.5^2)^2$ on $[-5,5]$, with Dirichlet endpoints and 1,599 interior points. Centered finite differences define the discrete operator and the inner product is $h u^T v$ with $h=0.00625$. The two inputs, both labeled ground state, were the computed ground mode $\psi_0$ and the deliberately constructed equal mixture $u=(\psi_0+\psi_1)/\sqrt{2}$. The baseline uses fixed tolerances for normalization ($10^{-8}$), boundaries ($10^{-10}$), residual and absolute energy error ($10^{-3}$ each). Energies were also compared against a separate 128-mode sine-basis Ritz calculation.

- **Ground mode:** Residual $1.28647\times10^{-11}$ and Ritz energy difference $1.61223\times10^{-4}$. The fixed check and the gap-aware single-state check both accepted the ground-state control. The cluster check also accepted it.
- **Equal mixture:** Residual $2.27972\times10^{-4}$ and Ritz energy difference $6.67485\times10^{-5}$. It passed the fixed checks, including normalization and boundary conditions. The gap-aware check abstained on the ground-state claim and accepted numerical membership in the doublet. The measured discrete projection distance to the ground-state line was $0.707107$. The gap-aware distance estimate for the doublet was $1.48349\times10^{-5}$.

The grid splitting was $\Delta=\lambda_1-\lambda_0=4.55944\times10^{-4}$. The gap from the second to the third level was $15.36717$. For exact, orthonormal modes the mixture's Rayleigh quotient is $E=(\lambda_0+\lambda_1)/2$, so its residual norm is $\Delta/2$, even though half of its squared norm is in the excited state. The numerical residual differed from half the computed splitting by $6.60\times10^{-16}$. More generally, projection outside the claimed spectral set is bounded by $\|(I-P)u\|\le r/\delta$, where $r=\|(H-E)u\|$ and $\delta>0$ is a proven lower bound on the distance from $E$ to the omitted spectrum. The replay uses floating-point estimates of those separations and an empirical margin. It checks agreement with the Ritz calculation within 5% and applies a distance tolerance of 0.05.

## Guidance for reviewers

1. Record the exact scientific claim and how the ground truth or expected behavior is established.
2. Include a known correct control and a near-degenerate mixture carrying the incorrect label. Verify whether the original acceptance test distinguishes them.
3. Compare the residual with the spectral separation needed for the claim. Report `accept`, `reject` or `abstain` for the individual level and separately for the cluster. Record the origin and uncertainty of the separation estimate.
4. Keep the accepted claim at the level supported by the evidence. A cluster decision applies to the candidate's proximity to the subspace. Identifying a single level or certifying the continuous operator requires further evidence.

## Reproduction and measured effort

The original source was executed unchanged. Nine tests passed. Four check decisions, their recorded reasons where present and both control labels matched across 126 archived cases. The replay used Windows 11, an Intel Core i5-1135G7, Python 3.13.15, NumPy 2.5.4 and SciPy 1.18.1, with math-library thread settings set to one. The companion package contains the instructions in `REPRODUCE.md`, the inputs, the recorded outputs and the raw timing blocks.

On this host, the median elapsed computation for the 64- and 128-mode Ritz reference together was 6.096 ms, and the grid plus the first four modes took 1.987 ms. With both references prepared, the median two-input evaluation took 0.07081 ms for the fixed-only check and 0.13722 ms for the full archived routine. The median paired increment was 0.06613 ms across 21 alternating blocks. The full routine returns diagnostic fields in addition to decisions. This measures program overhead on already prepared inputs. Active human time, manual scientific analysis and labor savings were **NOT MEASURED**.

## Scope and provenance

The mixture is a synthetic control with a known construction. It provides no observation of a defect made by an AI model and no estimate of model error rates. The two wavefunctions and the residual use the same discrete operator. The independent Ritz calculation cross-checks energies, with floating-point quadrature and without validated eigenvalue enclosures. All decisions concern the tested grid. The demonstration applies established residual and spectral separation reasoning. OpenAI Codex assisted with the reproduction code, archive review, timing instrumentation and editing this note. The numbers reported here come from saved program outputs and timing logs. The publication preparation reused the completed validation without another scientific run.

## Related work

The relation between residuals and spectral separation is established numerical analysis. See [Liu and Vejchodský, Fully computable a posteriori error bounds for eigenfunctions](https://arxiv.org/abs/1904.07903).
