# CPPN Maker: initialization, Fourier features and optimization research

Read-only study of `src/cppn_maker/net/cppn.py`, `net/coords.py`, `render/layer.py` (`build_inputs`),
`document/model.py` (`NetworkSpec`, `TrainSpec`) and `train/trainer.py`. One CPU-only probe was run
(default spec, 128x128 grid, CUDA_VISIBLE_DEVICES=-1); no training, nothing in the repo changed.

## Top 5 recommendations

| # | What | Where | Why | Effort |
|---|------|-------|-----|--------|
| 1 | **Add an `init` block to `NetworkSpec`**: `scheme` (classic / normal / uniform / xavier / he / lecun / orthogonal / cauchy / laplace / student-t / sparse / bimodal), `gain` (sigma_w), `bias_std` (sigma_b), `depth_gain` (per-layer multiplier). Default `classic` = today's exact draws, so old seeds look the same. Put the new fields in `shape_signature`. | `cppn.py:130-160`, `model.py:86` | Today the hidden weights are N(0, 1) with no fan-in scaling (`cppn.py:158`). In the probe, 92% of first-hidden units sit at \|tanh\|>0.99 (pre-activation std 31). That saturation *is* the classic CPPN look, but it is fixed. A single "gain" slider over a fan-in-scaled init sweeps from smooth gradients (gain ~1) through the edge of chaos (~1.5-2.5) to fractal, posterized images (>4) ([Poole et al. 2016](https://arxiv.org/abs/1606.05340)). That is the most useful artistic control the app lacks. | M |
| 2 | **"Prepare for training" re-init**, or train-time rescaling: when training starts from a seed (trained_steps == 0), offer a variance-preserving init (Xavier for tanh, gain ~1; readout std ~ 1/sqrt(fan_in)). Or, cheaper, a toggle that starts training from a gain-scaled copy. | `cppn.py:157-160` | Saturated tanh units pass almost no gradient (1 - tanh^2 ~ 0). Adam hides part of this, but saturated networks still fit slowly and keep hard "posterized" edges. Fitting from a variance-preserving start is the standard fix ([Glorot & Bengio 2010](https://proceedings.mlr.press/v9/glorot10a.html)). | S-M |
| 3 | **Make the Fourier frequencies faithful to Tancik et al. and controllable**: one fixed B (sin and cos of the same projection, no separate `freq`, phase 0), sampled with sigma = `fourier_scale` in cycles per canvas height, with a sampling option (gaussian / uniform / log-spaced "positional"). Learnable only as an option, on a separate low-LR group. Keep the current path as `fourier_mode: "classic"`. | `cppn.py:81-87, 104-113, 146-152` | The current mapping multiplies two random normals (proj weight times freq), so frequencies are product-normal: median 3 rad/unit, 99th percentile 30 rad/unit at scale 3, and the spread grows as scale^2. cos and sin use *different* frequencies and random amplitudes, so the encoding is not the stationary kernel Tancik analyse. Everything is trained at the full LR. Details in section 2. | M |
| 4 | **LR schedule: linear warmup (50-200 steps) plus cosine decay to max_steps**, or "plateau" decay when max_steps = 0. Also per-group LRs: Fourier/first layer x0.1, readout x1. | `trainer.py:126-146` | Today there is a constant LR with optional step decay. Warmup prevents the first Adam steps (its estimates are biased toward full-size steps) from scrambling a carefully chosen random-art network. Cosine decay noticeably sharpens final fits in INR work (SIREN, Instant-NGP and BACON all decay). | S |
| 5 | **Coarse-to-fine frequency annealing (BARF-style window on Fourier bands)** plus **real gradient-norm clipping** (`clip_grad_norm_`, max ~1) in place of or beside the per-tensor `grad_norm`. | `cppn.py:104-113`, `trainer.py:641-644` | Annealing gives the network the layout first and the detail later, which avoids noisy local minima at high Fourier scale ([BARF](https://arxiv.org/abs/2104.06405), [Nerfies](https://arxiv.org/abs/2011.12948)). Clipping guards the "loss stopped being a number" stop at high LR or high omega0. The current `grad_norm` rescales *every* tensor to unit norm every step, which is not clipping and erases relative gradient sizes. | S-M |

Compatibility rule for all of these: seeds already in saved projects must render identically. Every
new scheme is a new enum value or field whose default reproduces the current draw order exactly. The
generator is consumed in a fixed order (`cppn.py:12-13`), so new draws go after the old ones or
behind a mode switch.

---

## 0. What the code does now (facts the rest relies on)

**Inputs.** `build_inputs` (`render/layer.py:38`) feeds `coord_scale * lxy` with coord_scale = 2. So
y lies in [-2, 2], x in [-2a, 2a], and r reaches about 2.8 at the corners (more off-canvas). That is
twice the [-1, 1] range SIREN's omega0 = 30 was tuned for, and four times Tancik's [0, 1).

**tanh path init** (`cppn.py:146-160`):

| Tensor | Init | Comment |
|---|---|---|
| `inp.weight` (no Fourier) | U(-1, 1) | no fan-in scaling; mirrors the notebooks' Linear(1, w0) per coordinate |
| `zin.weight` | U(+-1/sqrt(z_dim)) | |
| `hidden[i].weight` | **N(0, 1)** | no 1/sqrt(fan_in); the main source of saturation |
| `hidden[i].bias` | U(+-1/sqrt(fan_in)) | small next to a pre-activation std of 4-31 |
| `readout.weight` | N(0, 1), no bias | sigmoid(0) = 0.5 centred |
| Fourier `proj.weight`, `proj.bias` | N(0, s^2) | s = fourier_scale = 3 |
| Fourier `amp`, `freq` | N(0, s^2) each, shape (2, p) | separate rows for cos and sin |
| Fourier `phase` | N(0, 1) | |
| Fourier `inp.weight` | U(+-1/sqrt(2p)) | |

Probe (default widths [512, 128, 64, 32, 16, 16, 3]): pre-activation std per hidden layer is
31 / 11 / 7.3 / 5.5 / 3.6 / 4.0, with 92 / 82 / 73 / 64 / 47 / 51% of units saturated. The Fourier
variant looks the same. This is the high-gain "chaotic" regime of Poole et al. and why default CPPNs
look like hard-edged marbling.

**sine path** (`cppn.py:133-144`) matches SIREN: first layer U(+-1/n), hidden U(+-sqrt(6/n)/omega0),
and omega0 multiplies W x + b. Differences from the SIREN reference code:
(a) biases use the weight bound, while SIREN code keeps PyTorch's default bias init, which is harmless;
(b) the readout uses the PyTorch default, while SIREN uses the hidden-layer init and a *linear* output.
The sigmoid output here is fine for [0, 1] colour;
(c) coordinates span +-2, so the effective first-layer omega0 is about 60, not 30. A seed "looks
busier" than SIREN's paper figures. The first-omega0 slider default could be 15 to match, or the
docs could say so.

**Optimizer** (`trainer.py:126-146`): Adam (default betas 0.9/0.999, eps 1e-8) or SGD, one param
group, lr = `lr * lr_decay ** (step // decay_every)`. No warmup, no cosine, no weight decay, no
per-layer LR, no clipping. `grad_norm` (`trainer.py:641-644`) divides each tensor's gradient by its
own norm. The trainer resumes optimizer state across runs, which is good.

---

## 1. Initialization schemes worth offering

Notation: n = fan_in, m = fan_out, g = user gain. "Std-scaled" means std = g / sqrt(n). Every row
needs a seed, and the UI needs only `scheme`, `gain`, `bias`, and (folded away) `depth_gain` plus a
scheme-specific shape parameter.

### 1a. Standard schemes

| Scheme | Draw | User parameters (range) | Random-art look (tanh/sin mix) | Training |
|---|---|---|---|---|
| **Classic** (current) | N(0, 1) hidden, U(-1, 1) input | none (gain multiplier 0.1-5 could be added) | saturated, hard-edged blobs and marbling | poor start: saturated units |
| **Normal** | N(0, (g/sqrt(n))^2) | g 0.1-8 | g < 1: soft, nearly linear gradients. g ~ 1-2: smooth organic shapes. g > 3: busy, fractal, posterized | good at g ~ 1 |
| **Uniform** | U(+-g*sqrt(3/n)) (same variance as Normal) | g 0.1-8 | like Normal, slightly less extreme detail (no tails) | good |
| **Truncated normal** | N clipped at +-2 std, rescaled | g, cut 1-3 std | Normal minus rare spikes: fewer isolated "sparkles" | good, and the TF/JAX default ([Keras docs](https://keras.io/api/layers/initializers/)) |
| **Xavier/Glorot** | var = g^2 * 2/(n+m), normal or uniform | g 0.5-3 (tanh gain 5/3 is PyTorch's suggestion) | smooth, low-frequency; with g = 5/3 at the edge of order | best default for tanh/sigmoid ([Glorot & Bengio 2010](https://proceedings.mlr.press/v9/glorot10a.html)) |
| **He/Kaiming** | var = 2/n (fan_in) | g | designed for ReLU, slightly hot for tanh: fine detail, partial saturation | fine; for ReLU/abs layers ([He et al. 2015](https://arxiv.org/abs/1502.01852)) |
| **LeCun** | var = 1/n | g | the "g = 1" Normal; smooth | good; SELU's partner ([LeCun et al. 1998](http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf)) |
| **Orthogonal** | QR of a Gaussian, times g | g 0.5-4 | preserves all directions: more structure survives depth, less "washout" in deep narrow stacks; rich at g ~ 1.2-2 | very good for deep tanh ([Saxe et al. 2013](https://arxiv.org/abs/1312.6120)); dynamical isometry ([Pennington et al. 2017](https://arxiv.org/abs/1711.04735)) |
| **SIREN** | first U(+-1/n), hidden U(+-sqrt(6/n)/omega0) | omega0_first 1-60, omega0_hidden 1-60 | low omega0: smooth waves. 30: SIREN detail. 60+: noise | made for fitting ([Sitzmann et al. 2020](https://arxiv.org/abs/2006.09661)) |
| **Zero / constant bias** | b = c | c -2..2 | zero bias: images symmetric under (x,y) -> (-x,-y) when inputs are odd functions, which can look mirrored or kaleidoscopic | zero bias is the standard; harmless |

### 1b. Esoteric and artistic schemes

| Scheme | Draw | Parameters | Look | Training |
|---|---|---|---|---|
| **Cauchy** | std-scaled Cauchy(0, g/sqrt(n)), optionally clipped at +-k | g, clip k 5-50 | a few huge weights dominate: strong single features (one dominant stripe, ring or swirl), high contrast, very seed-dependent. Infinite-variance limits give non-Gaussian "stable" networks ([Favaro et al. 2020](https://arxiv.org/abs/2003.00394)) | bad without clipping; clipped is fine |
| **Laplace** | Laplace(0, g/sqrt(2n)) | g | between Normal and Cauchy: sparser features, crisper | fine |
| **Student-t** | t_nu, scaled | nu 1 (Cauchy) to 30 (~Normal), g | one slider from "dominant motifs" to "even texture"; the most useful heavy-tail knob | fine for nu >= 3 |
| **Sparse** | each unit keeps k random incoming weights N(0, g^2/k), rest 0 ([Martens 2010](https://www.cs.toronto.edu/~jmartens/docs/Deep_HessianFree.pdf)) | k 1-32 or density 1-50% | each unit sees few inputs: cleaner, more geometric, more "designed" images (pure x-stripes, rings). k = 1 gives very graphic results | OK; Martens used it for deep nets |
| **Bimodal / +-c** | w = +-g/sqrt(n) with random sign (Rademacher), optionally plus small noise | g, noise 0-0.3 | crisp, symmetric, "binary-ish" patterns; many units identical in magnitude, so interference patterns look moire-like | OK |
| **Lognormal scales** | w = sign * exp(N(mu, s^2)) / sqrt(n) | s 0-2 (spread of magnitudes) | s = 0 matches bimodal; large s approaches heavy-tailed. Like Student-t, but multiplicative | OK if s <= 1 |
| **Per-layer gain schedule** | layer i gain = g * r^i, or a list of gains | g, r 0.5-2 (or one gain per layer) | r > 1: smooth layout, detailed finish (later layers fold harder). r < 1: busy first layer, smoothed out later, which gives soft noise. Very expressive for art | good if final gains ~1 |
| **Spectral-normalized** | draw any scheme, divide W by sigma_max(W), times g | g 0.5-3 | g bounds the Lipschitz constant, so the image's maximum "sharpness" is bounded: smooth, controlled; above 1 it folds | stable; useful as a *constraint* during training to cap sharpness ([Miyato et al. 2018](https://arxiv.org/abs/1802.05957)) |
| **Bias spread (FINER-style)** | b ~ U(+-k) with k > 1 | k 0-20 | in sin/cos layers, large bias spreads phases and fills the image more evenly; in tanh, shifts units off-centre into asymmetric shapes | FINER shows wider bias init raises supported frequencies for variable-periodic activations ([Liu et al. 2024](https://arxiv.org/abs/2312.02434)) |

Bias inits to offer: **zero**, **uniform +-k/sqrt(n)** (current hidden), **normal sigma_b**,
and **wide uniform** (FINER). For random art, sigma_b controls how far from the origin features sit.
With sigma_b = 0 everything radiates from the centre (Poole et al.'s (sigma_w, sigma_b) phase
diagram is a ready "map" for a 2-D pad control).

**UI suggestion.** A 2-D pad with x = weight gain (sigma_w) and y = bias spread (sigma_b), as in Poole's
order/chaos diagram, plus a "tails" slider (Student-t nu, from Normal to Cauchy) and a "sparsity"
slider. Fold everything else away. Right-click resets to "classic".

### 1c. Fourier-feature B-matrix options

| Option | Draw | Look | Fit |
|---|---|---|---|
| **Gaussian** (Tancik) | B ~ N(0, sigma^2) | isotropic, all orientations; sigma sets the detail scale | best general choice; sigma tuned per image (Tancik: 1 too blurry, 10 good, 100 noise on [0,1] coords) |
| **Uniform-radius / uniform** | B ~ U(-sigma, sigma) per entry | square-ish, axis-biased spectrum (corners are reached): slightly "woven" | similar ([Tancik et al.](https://arxiv.org/abs/2006.10739) found the *scale* matters, not the shape) |
| **Log-spaced positional** (NeRF) | 2^k * pi along each axis, k = 0..L-1 | axis-aligned harmonics: plaids, tartans, grid-like | good for axis-aligned content; aliasing artefacts on diagonals ([Mildenhall et al. 2020](https://arxiv.org/abs/2003.08934)) |
| **Log-radius, random direction** | radius 2^U(0, L), direction uniform on the circle | multi-scale, isotropic: "1/f"-like natural textures | good; a natural fit with annealing |
| **Power-law / 1/f amplitude** | amplitude a_j ∝ \|b_j\|^-alpha | alpha controls the roughness of random-art images directly | helpful prior for natural images |
| **Product-normal** (current) | W ~ N(0, s^2) times f ~ N(0, s^2) | heavy-tailed: mostly low frequencies plus a few very high ones. Arguably a nice artistic prior | fine; keep it as "classic" |

---

## 2. Fourier-features audit

Reference: Tancik et al. 2020 ([arXiv 2006.10739](https://arxiv.org/abs/2006.10739)):
gamma(v) = [a_j cos(2 pi b_j^T v), a_j sin(2 pi b_j^T v)] for j = 1..m, with B ~ N(0, sigma^2) **fixed,
not trained**, a_j = 1, v in [0, 1)^d, and sin and cos sharing the same b_j. That pairing makes the
NTK stationary (shift-invariant), which is the paper's key result.

Ours (`cppn.py:104-112`): p = W v + c; feats = [amp0 * cos(p * f0 + phi0), amp1 * sin(p * f1 + phi1)].

| Aspect | Tancik | Ours | Effect | Change |
|---|---|---|---|---|
| Frequency | 2 pi b, b ~ N(0, sigma^2) | W_ij * f_j, both ~ N(0, s^2), so product-normal with spread s^2 | `fourier_scale` acts quadratically: 3 to 6 is 4x the frequency, a jumpy slider. Heavy tail: 1% of features above 30 rad/unit (probe) | sample B directly with std = 2 pi * scale / (coordinate span), so the slider reads "cycles across the canvas" |
| sin and cos pairing | same b_j | **different** frequencies f0, f1 | not a shift-invariant embedding: effectively 2p independent random cosines with random phases. That is still a valid random Fourier feature (Rahimi-Recht's cos(w v + b) form, [NeurIPS 2007](https://papers.nips.cc/paper/2007/hash/013a006f03dbc5392effb8f05f1f0d2e-Abstract.html)), so it is *not wrong*, just a different kernel with twice the variety | offer a `paired` mode; keep the current one as classic |
| Phase / bias | none | proj bias N(0, s^2) times f, plus phase N(0, 1) | phases are effectively uniform: fine (Rahimi-Recht style) | none needed |
| Amplitude | a_j = 1 | amp ~ N(0, s^2), so features have magnitude ~3 with random sign | larger inputs to `inp`; with U(+-1/sqrt(2p)) the first-layer pre-activation std is ~ s/sqrt(3) ~ 1.7: OK. But amplitude grows with the scale slider, coupling detail and contrast | amplitude 1, or a power-law option; decouple it from the scale |
| Learnable | B fixed | proj, amp, freq and phase are all trained at the full LR | trained frequencies drift. With Adam at 1e-3 the step is small relative to s, so drift is slow, but its *relative* effect on high frequencies is large (a phase change of dp * \|v\| at \|v\| = 2). Learnable FF can help ([Li et al. 2021](https://arxiv.org/abs/2106.02795)) but generally wants a lower LR | option `fourier_trainable: off / slow (x0.1) / full`; default slow |
| Coordinate range | [0, 1) | [-2, 2] (`coord_scale` = 2), plus derived inputs (r, a, expressions) | fine, since the scale absorbs it; but the expression inputs (r, angle) make the "frequency" non-planar, which is a good artistic feature | document it; for the cycles-per-canvas scale, divide by the input's span |
| Number of features | m = 256 typical | `fourier_dim` = 128 (so 256 features) | matches | none |
| Encoding includes v itself | NeRF concatenates v | no | low frequencies come only from small b; with Gaussian B that is fine | optional "include raw inputs" switch |

**What to change (concretely):**
1. `cppn.py:83-87`: add `fourier_mode` ∈ {classic, gaussian, uniform, positional, logradius}. For the
   non-classic modes, use a single `B` buffer of shape (p, n_in), or a Parameter when trainable, plus
   `feats = cat(cos(2 pi B v), sin(2 pi B v))`, with no amp/freq/phase.
2. `cppn.py:146-152`: for the new modes, sigma = `fourier_scale` / span (cycles per canvas); positional
   uses 2^k for k < L, with L = `fourier_dim` / n_in.
3. `trainer.py:135`: put Fourier parameters in their own param group with `lr * fourier_lr_mult`.
4. Annealing (section 3): multiply feature j by the window w_j(alpha) from BARF, ordered by \|b_j\|.

**Related work, and what each suggests for this app:**

| Work | Idea | Relevance |
|---|---|---|
| SIREN ([2006.09661](https://arxiv.org/abs/2006.09661)) | sin activations, omega0-scaled init | already implemented; fix the coordinate-range note |
| NeRF PE ([2003.08934](https://arxiv.org/abs/2003.08934)) | log-spaced axis frequencies | "positional" B option: plaids and grids |
| BACON ([2112.04645](https://arxiv.org/abs/2112.04645)) | band-limited multiplicative network; outputs at several scales | nice for art: a "detail level" output from one network; a bigger architectural change |
| MFN ([ICLR 2021](https://openreview.net/forum?id=OmtmcPkkhT)) | h_{i+1} = (W h_i + b) ⊙ sin(Omega_i x + phi_i); no deep composition | a cheap new `activation: "mfn"` mode; very fast fitting and smooth interference-pattern art |
| Gaussian activation, "Beyond Periodicity" ([2111.15135](https://arxiv.org/abs/2111.15135)) | exp(-x^2 / 2 s^2) activations need no special init | add `gauss` to `_ACTS` (one line): soft, blobby, bokeh-like art; trains well without FF |
| WIRE ([2301.05187](https://arxiv.org/abs/2301.05187)) | Gabor wavelet activation exp(i omega x - \|s x\|^2) | `gabor` activation (real part): localized ripples, good fits, robust to noise |
| FINER ([2312.02434](https://arxiv.org/abs/2312.02434)) | sin((\|x\|+1) x) with wide bias init | `finer` activation plus the bias-spread knob |
| Fourier reparameterized training ([2401.07402](https://arxiv.org/abs/2401.07402)) | weights = coefficients x fixed Fourier bases | reduces spectral bias at training time only; low priority |
| Instant-NGP hash grid ([2201.05989](https://arxiv.org/abs/2201.05989)) | multires hash tables | fits fast, but the look is grid-locked, not CPPN-like, and it breaks "any resolution" smoothness. Not recommended |
| Spectral bias ([Rahaman et al. 2019](https://arxiv.org/abs/1806.08734)) | MLPs learn low frequencies first | the motivation for FF and annealing |
| SAPE ([2104.09125](https://arxiv.org/abs/2104.09125)) | spatially adaptive progressive encoding | per-region annealing; nice with patches, but later |

---

## 3. Optimization tricks

| Trick | Present? | Payoff | Effort | Notes |
|---|---|---|---|---|
| **Warmup** (linear, 50-200 steps) | no | high | XS | protects a chosen random look from the first big Adam steps ([Goyal et al. 2017](https://arxiv.org/abs/1706.02677)). Skip it when resuming optimizer state |
| **Cosine decay to max_steps** (or ReduceLROnPlateau when max_steps = 0) | step decay only | high | S | `lr_t = lr_min + 0.5 (lr - lr_min)(1 + cos(pi t/T))` ([SGDR](https://arxiv.org/abs/1608.03983)). Exponential decay to 0.1x is what SIREN/FF practice uses |
| **Per-group LR** (Fourier/proj x0.1, first layer x0.5-1, readout x1) | no | med-high | S | just more `param_groups` in `trainer.py:135`; keeps FF stable |
| **Coarse-to-fine annealing** (BARF window over Fourier bands, or ramping omega0 / coord detail) | no (`detail` blurs the *target*, which is related) | high with Fourier on | M | w_k(alpha) = (1 - cos(pi clamp(alpha - k, 0, 1)))/2, alpha ramped over N steps ([BARF](https://arxiv.org/abs/2104.06405)). Pairs well with the existing `detail` (target coarsening) |
| **Gradient-norm clipping** (`clip_grad_norm_`, 1.0) | no (per-tensor normalization instead) | medium | XS | prevents NaN stops; keep `grad_norm` but rename it in the UI ("equalize layers") or replace it |
| **Adam betas/eps** | defaults | low-med | XS | for INRs, beta2 = 0.99 with eps 1e-15 (Instant-NGP) reacts faster; eps matters for tiny gradients from saturated tanh. Expose them folded away |
| **AdamW / weight decay** | no | low | XS | small decay (1e-5) keeps weights from blowing up in long runs ([Loshchilov & Hutter](https://arxiv.org/abs/1711.05101)); not for FF/omega params |
| **Weight normalization** w = g v/\|v\| | no | medium | M | decouples scale from direction. Also an *artistic* knob: the per-unit g sets sharpness ([Salimans & Kingma 2016](https://arxiv.org/abs/1602.07868)). Needs a param rename, so mind saved states |
| **Re-init for training** (see Top-5 #2) | no | high from "classic" seeds | S | or a "soften" preprocess: scale hidden weights by 1/sqrt(n) |
| **Random patch / point sampling** | yes (grid / area / scatter / patches) | already good | none | scatter with emphasis = importance sampling. Patches give multi-scale views. Reasonable as is |
| **Resample coords each step** (jitter) | yes (`coord_noise`) | good anti-aliasing | none | |
| **EMA of weights** for preview/export | no | medium | S | Polyak averaging smooths the final picture and removes "shimmer" between previews. Cheap: one copy of a small net |
| **Loss choices** | MSE, luma, SSIM, style (VGG Gram), spectral, anchor | already rich | | worth adding: **L1 / Charbonnier** (sharper edges than MSE; S), **multi-scale MSE/SSIM** (S), and a **LPIPS** option (M, needs weights). Sliced-Wasserstein style instead of Gram gives better colour/texture stats ([Heitz et al. 2021](https://arxiv.org/abs/2006.07229)) (M) |
| **Output in logit space** | sigmoid output | | | with a saturated readout, the gradient vanishes at extreme colours; optionally, MSE on logits clipped to [-6, 6] or a small readout init (Top-5 #2) |
| **Batch over z** for latent networks | text only (`z_batch`) | | | n/a for image fitting |
| **L-BFGS finishing phase** | no | low-med | S | small networks fit well with a few L-BFGS steps after Adam; awkward with stochastic patches |

**Ranking by payoff / effort:**
1. Warmup + cosine schedule (XS-S, high)
2. Gradient clipping (XS, medium)
3. Per-group LR for Fourier/first layer (S, med-high)
4. Train-friendly init / "soften" (S, high for classic seeds)
5. Coarse-to-fine Fourier annealing (M, high when FF is on)
6. EMA weights for preview (S, medium)
7. L1/Charbonnier and multi-scale losses (S, medium)
8. Adam beta2/eps exposed (XS, low-med)
9. Weight norm (M, medium; also artistic)
10. LPIPS / SW-style losses (M, medium)

## Test notes for whoever implements this

- A golden test should fix `build_network(NetworkSpec(seed=k))` state_dict hashes for classic init
  and classic Fourier, so new schemes never change old seeds.
- Variance tests: for xavier, lecun and orthogonal at gain 1, the pre-activation std per layer should
  stay within [0.5, 2] across depth (probe-style, on the CPU).
- Schedule tests: lr at step 0 equals lr/warmup, peaks at the end of warmup, and reaches lr_min at
  max_steps.
