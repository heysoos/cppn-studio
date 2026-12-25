# Credits

CPPN Studio stands on other people's work. This page says whose, and where the app uses it. The full
licences of what the app includes are in [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt).

Missing, or credited wrongly? Please [open an issue](https://github.com/heysoos/cppn-studio/issues).

## The idea

- **CPPNs**: Kenneth O. Stanley, [Compositional pattern producing networks: A novel abstraction of
  development](https://doi.org/10.1007/s10710-007-9028-8), 2007.

## Colour

- **Evenlab**: [@XorDev](https://x.com/XorDev), [meetevenlab.vercel.app](https://meetevenlab.vercel.app), made with
  Claude. The Evenlab output, palette mix, and Lightness, Saturation and Hue sliders. MIT License.
- **OKLab**: Björn Ottosson, [A perceptual color space for image processing](https://bottosson.github.io/posts/oklab/).
  The OKLab output and palette mix.
- **Cosine palettes**: Inigo Quilez, [Palettes](https://iquilezles.org/articles/palettes/). The formula behind the looping
  palettes, and the values of seven of them: Rainbow, Spectral, Peach, Lime, Tropic, Acid and Coral.
- **Viridis, Magma, Inferno, Plasma**: Nathaniel J. Smith, Stéfan van der Walt and, for Viridis, Eric Firing,
  [colour maps for matplotlib](https://bids.github.io/colormap/).
- **Cividis**: Jamie R. Nuñez, Christopher R. Anderton and Ryan S. Renslow, [Optimizing colormaps with consideration for
  color vision deficiency](https://doi.org/10.1371/journal.pone.0199239), 2018.
- **Turbo**: Anton Mikhailov, Google, [Turbo, an improved rainbow
  colormap](https://research.google/blog/turbo-an-improved-rainbow-colormap-for-visualization/). Apache License 2.0.
- **Blend modes**: the formulas of the W3C's [Compositing and Blending](https://www.w3.org/TR/compositing-1/).

## Networks

- **Sine (SIREN)**: Vincent Sitzmann, Julien N. P. Martel, Alexander W. Bergman, David B. Lindell and Gordon Wetzstein,
  [Implicit Neural Representations with Periodic Activation Functions](https://arxiv.org/abs/2006.09661), 2020.
- **Filters**: Rizal Fathony, Anit Kumar Sahu, Devin Willmott and J. Zico Kolter, [Multiplicative Filter
  Networks](https://openreview.net/forum?id=OmtmcPkkhT), 2021.
- **Fourier features** (Gauss, Even): Matthew Tancik and others, [Fourier Features Let Networks Learn High Frequency
  Functions in Low Dimensional Domains](https://arxiv.org/abs/2006.10739), 2020.
- **Fourier features** (Grid): Ben Mildenhall and others, [NeRF](https://arxiv.org/abs/2003.08934), 2020.
- **Gabor activation**: Vishwanath Saragadam and others, [WIRE: Wavelet Implicit Neural
  Representations](https://arxiv.org/abs/2301.05187), 2023.
- **FINER activation**: Zhen Liu and others, [FINER: Flexible spectral-bias tuning in Implicit NEural
  Representation](https://arxiv.org/abs/2312.02434), 2023.
- **Xavier weights**: Xavier Glorot and Yoshua Bengio, [Understanding the difficulty of training deep feedforward neural
  networks](https://proceedings.mlr.press/v9/glorot10a.html), 2010.
- **Kaiming weights**: Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun, [Delving Deep into
  Rectifiers](https://arxiv.org/abs/1502.01852), 2015.

## Training

- **Adam**: Diederik P. Kingma and Jimmy Ba, [Adam: A Method for Stochastic
  Optimization](https://arxiv.org/abs/1412.6980), 2014.
- **Muon**: Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse and Jeremy Bernstein,
  [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/), 2024.
- **Madam**: Jeremy Bernstein, Jiawei Zhao, Markus Meister, Ming-Yu Liu, Anima Anandkumar and Yisong Yue, [Learning
  compositional functions via multiplicative weight updates](https://arxiv.org/abs/2006.14560), 2020.
- **Langevin**: after Max Welling and Yee Whye Teh, [Bayesian Learning via Stochastic Gradient Langevin
  Dynamics](https://icml.cc/2011/papers/398_icmlpaper.pdf), 2011.
- **Style**: Leon A. Gatys, Alexander S. Ecker and Matthias Bethge, [A Neural Algorithm of Artistic
  Style](https://arxiv.org/abs/1508.06576), 2015.
- **VGG19**, the network Style looks through: Karen Simonyan and Andrew Zisserman, [Very Deep Convolutional
  Networks](https://arxiv.org/abs/1409.1556), 2014. The app downloads PyTorch's copy the first time Style runs.
- **Structure**: adapted from Zhou Wang, Alan C. Bovik, Hamid R. Sheikh and Eero P. Simoncelli, [Image quality assessment:
  from error visibility to structural similarity](https://doi.org/10.1109/TIP.2003.819861), 2004.
- **Absolute error**: Pierre Charbonnier and others, [Two deterministic half-quadratic regularization algorithms for
  computed imaging](https://doi.org/10.1109/ICIP.1994.413553), 1994.
- **Bringing in Fourier detail gradually**: Chen-Hsuan Lin, Wei-Chiu Ma, Antonio Torralba and Simon Lucey, [BARF:
  Bundle-Adjusting Neural Radiance Fields](https://arxiv.org/abs/2104.06405), 2021.

## Effects and brushes

- **Painterly**: M. Kuwahara, K. Hachimura, S. Eiho and M. Kinoshita, [Processing of RI-Angiocardiographic
  Images](https://doi.org/10.1007/978-1-4684-0769-3_13), 1976.
- **Dither**: Bryce Bayer's ordered pattern, 1973.
- **Edges**: the filter named after Irwin Sobel.
- **The randomness in Grain and the brush tips**: Chris Wellons' [lowbias32](https://github.com/skeeto/hash-prospector), and
  primes from Yann Collet's [xxHash](https://github.com/Cyan4973/xxHash).

## Built with

- **Interface**: [React](https://react.dev), [Zustand](https://github.com/pmndrs/zustand),
  [Vite](https://vite.dev), [TypeScript](https://www.typescriptlang.org) and the font
  [Archivo](https://github.com/Omnibus-Type/Archivo) by Omnibus-Type.
- **Engine**: [PyTorch](https://pytorch.org), [NumPy](https://numpy.org), [Pillow](https://python-pillow.org),
  [fontTools](https://github.com/fonttools/fonttools), [tifffile](https://github.com/cgohlke/tifffile),
  [imagecodecs](https://github.com/cgohlke/imagecodecs), [safetensors](https://github.com/huggingface/safetensors),
  [FastAPI](https://fastapi.tiangolo.com), [Uvicorn](https://github.com/encode/uvicorn) and
  [pywebview](https://pywebview.flowrl.com).
- Written with [Claude](https://claude.com/claude-code).
