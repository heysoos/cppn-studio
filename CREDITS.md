# Credits

CPPN Studio is a result of putting together a bunch of the different ways I've played with, experimented, and had fun with CPPNs over the years, following the tutorials and works of so many others. Below are just a few of the material that got me curious about these systems. The full licences of what the app includes are in [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt).

Someone missing? Please [open an issue](https://github.com/heysoos/cppn-studio/issues).

## Inspiration

Two main sources that were huge for first understanding and then freely prototyping what these networks can do are:

- **David Ha (hardmaru)**: [Generating Abstract Patterns with
  TensorFlow](https://blog.otoro.net/2016/03/25/generating-abstract-patterns-with-tensorflow/), 2016, and its
  [code](https://github.com/hardmaru/cppn-tensorflow). Random networks as pictures of any size.
- **Xavier Snelgrove and Matthew Tesfaldet**: [Interactive CPPNs in GLSL](https://github.com/wxs/cppn-to-glsl), 2018.
  Trained CPPNs running live as shaders.

And of course a lot of the technical surrounding and preceding work around them:

- **Kenneth O. Stanley**, who introduced CPPNs: [Compositional pattern producing networks: A novel abstraction of
  development](https://doi.org/10.1007/s10710-007-9028-8), 2007.
- **Picbreeder**: Jimmy Secretan, Nicholas Beato, David B. D'Ambrosio, Adelein Rodriguez, Adam Campbell and Kenneth O.
  Stanley, [Picbreeder: Collaborative Interactive Evolution of
  Images](https://doi.org/10.1162/leon.2008.41.1.98), 2008. People breeding CPPN pictures
  together online.
- **Karl Sims**: [Artificial Evolution for Computer Graphics](https://www.karlsims.com/papers/SimsSiggraph91.pdf), 1991.
  Pictures evolved from formulas, long before CPPNs.
- **Alexander Mordvintsev, Nicola Pezzotti, Ludwig Schubert and Chris Olah**: [Differentiable Image
  Parameterizations](https://distill.pub/2018/differentiable-parameterizations/), 2018. Training a CPPN toward a goal to
  make art.
- **Akarsh Kumar, Jeff Clune, Joel Lehman and Kenneth O. Stanley**: [The Fractured Entangled Representation
  Hypothesis](https://arxiv.org/abs/2505.11581), 2025. How bred and trained CPPNs differ inside.

## Colour

- **Evenlab** by [@XorDev](https://x.com/XorDev): [meetevenlab.vercel.app](https://meetevenlab.vercel.app). The Evenlab
  output, palette mix and colour sliders. MIT License.
- **OKLab** by Björn Ottosson: [A perceptual color space for image
  processing](https://bottosson.github.io/posts/oklab/).
- **Cosine palettes** by Inigo Quilez: [Palettes](https://iquilezles.org/articles/palettes/). The formula behind the
  looping palettes, and the values of Rainbow, Spectral, Peach, Lime, Tropic, Acid and Coral.

## Networks and training

- **Sine (SIREN)**: Vincent Sitzmann and others, [Implicit Neural Representations with Periodic Activation
  Functions](https://arxiv.org/abs/2006.09661), 2020.
- **Filters (MFN)**: Rizal Fathony and others, [Multiplicative Filter
  Networks](https://openreview.net/forum?id=OmtmcPkkhT), 2021.
- **Fourier features**: Matthew Tancik and others, [Fourier Features Let Networks Learn High Frequency Functions in Low
  Dimensional Domains](https://arxiv.org/abs/2006.10739), 2020.
- **Muon**: Keller Jordan and others, [Muon: An optimizer for hidden layers in neural
  networks](https://kellerjordan.github.io/posts/muon/), 2024.
- **Madam**: Jeremy Bernstein and others, [Learning compositional functions via multiplicative weight
  updates](https://arxiv.org/abs/2006.14560), 2020.
- **Style**: Leon A. Gatys, Alexander S. Ecker and Matthias Bethge, [A Neural Algorithm of Artistic
  Style](https://arxiv.org/abs/1508.06576), 2015.

## Built with

- **Interface**: [React](https://react.dev), [Zustand](https://github.com/pmndrs/zustand),
  [Vite](https://vite.dev), [TypeScript](https://www.typescriptlang.org) and the font
  [Archivo](https://github.com/Omnibus-Type/Archivo) by Omnibus-Type.
- **Engine**: [PyTorch](https://pytorch.org), [NumPy](https://numpy.org), [Pillow](https://python-pillow.org),
  [fontTools](https://github.com/fonttools/fonttools), [tifffile](https://github.com/cgohlke/tifffile),
  [imagecodecs](https://github.com/cgohlke/imagecodecs), [safetensors](https://github.com/huggingface/safetensors),
  [FastAPI](https://fastapi.tiangolo.com), [Uvicorn](https://github.com/encode/uvicorn) and
  [pywebview](https://pywebview.flowrl.com).
