# Quantitative Littlewood counting and linear Hausdorff bounds

Peiwei Wu and Qian Peng · Preprint v1.0.0 · December 28, 2026

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Verification program](verify.py) · [GitHub repository](https://github.com/zxcipo753/quantitative-littlewood-counting-linear-hausdorff-bounds)

## Main result

For real $\alpha,\beta$, write $\|x\|$ for the distance to the nearest integer. With natural logarithms, set

$$
C_\varepsilon(N,\alpha,\beta)
=\#\{q\in\mathbb Z:1\le q\le N,\ q\|q\alpha\|\,\|q\beta\|<\varepsilon\},
\qquad
R_\varepsilon=\frac{C_\varepsilon}{2\varepsilon(\log N)^2}.
$$

Theorem 1 gives a common nonincreasing rational sequence $\psi(N)\to0$ and the range $I(N)=[\psi(N),1/\psi(N)]$. In each of the following statements the exceptional set has zero Hausdorff $d$-measure in the indicated space.

- For first coordinates $\alpha$ and $0<d\le1$,

$$
\liminf_{N\to\infty}\inf_{\beta\in\mathbb R,\,\varepsilon\in I(N)}
R_\varepsilon(N,\alpha,\beta)\ge \frac{139d}{260}.
$$

- For pairs $(\alpha,\beta)$ and $0<d\le2$,

$$
\liminf_{N\to\infty}\inf_{\varepsilon\in I(N)}
R_\varepsilon(N,\alpha,\beta)\ge \frac d2.
$$

In the first statement the partner can change at each $N$. The fractions measure the lower count relative to $2\varepsilon(\log N)^2$, the leading term of the mean at fixed threshold. The weak sublevel sets at $\lambda\ge0$ have Hausdorff dimensions at most $\min(1,260\lambda/139)$ on the line and $\min(2,2\lambda)$ in the plane. These bounds allow individual exceptions and leave the universal Littlewood conjecture open.

Theorem 2 gives a separate lower count of $(4.9-o(1))\varepsilon\log N$ for almost every first coordinate, uniformly in the partner, along every sequence with $\varepsilon\to0$ and $\varepsilon\log N/\log\log\log N\to\infty$. This estimate has one fewer logarithmic factor.

## Reproducing the finite checks

From this directory, run the following command with Python 3.9 or later. It uses only the standard library and requires no data files or network access.

```sh
python3 -I -B verify.py
```

The program checks finite instances of the lattice estimates, coding bounds, entropy integrals, dyadic covers and interval arithmetic. For equation (25) it gives two rational calculations with 96 multipliers. The 8,192-cell bound and the 265,660-candidate calculation give 4.903479097841 and 4.909965552852, respectively, rounded down. Both exceed 4.9. This numerical refinement is used only in Theorem 2.

The tests cover the initial constant range of $\psi$, individual comparisons and simulated passing heights. They do not verify the infinite arguments or run a nontrivial certificate search. Sections 8 and 9 prove computability with unbounded storage. No practical decay rate follows. For nontrivial inputs, `psi` and `log2_modulus` are reference pseudocode. A necessary word table has at least $2^{16384}$ entries, beyond the CPython sequence-length limit. Even a possible change from $\psi(N)=1$ requires $\lfloor\log_2 N\rfloor\ge2^{272}$.

## Build and integrity

The bibliography is embedded in the source. With Tectonic 0.17.0 and its LaTeX resources cached locally, the following commands build a separate copy and check the original release files.

```sh
mkdir -p ../build
SOURCE_DATE_EPOCH=1798444800 tectonic --only-cached --outdir ../build main.tex
shasum -a 256 -c SHA256SUMS.txt
```

The manifest covers `CITATION.cff`, `README.md`, `main.pdf`, `main.tex` and `verify.py`. The citation record is in [CITATION.cff](CITATION.cff) and the preprint deposit metadata are in [.zenodo.json](.zenodo.json).

## Author contributions and use of AI

Peiwei Wu and Qian Peng conceived the research program, shaped the mathematical framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
