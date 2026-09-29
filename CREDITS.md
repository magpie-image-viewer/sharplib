# Credits and third-party licenses

sharp is licensed under GPL-3.0-or-later (see [LICENSE](LICENSE)). This page lists the upstream work it
builds on: code it is derived from, libraries it links or uses, and the published methods it implements.
Each entry states how the work is used and why its license is compatible with GPL-3.0-or-later.

## Summary

| Work | How it is used | License | Compatible with GPL-3.0-or-later |
|---|---|---|---|
| MAXFLOW 3.0x, Vladimir Kolmogorov and Yuri Boykov | `src/maxflow.h` is a translation of its algorithm code (derived work) | GNU GPL (no version stated) | Yes |
| libjpeg `jidctint.c`, Independent JPEG Group | `idct_put` in `src/jpeg_luma.cpp` is adapted from it (derived work) | IJG License | Yes |
| pocketfft (C++ header-only), Max-Planck-Society | `src/third_party/pocketfft/pocketfft_hdronly.h` from upstream mreineck/pocketfft (cpp branch), used by the RAW features | BSD-3-Clause | Yes |
| libjpeg-turbo 3 | Linked at build time (optional); not included in this repository | IJG License, BSD-3-Clause, zlib | Yes |
| GrabCut; Boykov-Kolmogorov max-flow; structure tensor and coherence; Loeffler-Ligtenberg-Moschytz IDCT | Published methods, implemented from the papers | Not applicable (algorithms) | Not applicable |
| Canon CR3 format documentation (lclevy/canon_cr3) | Documentation of the file layout only; no code used | Not applicable | Not applicable |
| numpy, pandas, Pillow, opencv-python | Used by the Python research tools in `tools/`; not needed by the library | BSD-3-Clause, BSD-3-Clause, MIT-CMU, Apache-2.0 and MIT | Yes |
| Magpie (`field` package and scripts) | Imported by some research tools from a separate checkout | GPL-3.0-or-later (same author) | Yes |

## Derived code

### MAXFLOW, Kolmogorov and Boykov (`src/maxflow.h`)

The max-flow / min-cut solver used by the subject finder follows the reference implementation of the
Boykov-Kolmogorov algorithm, MAXFLOW version 3.0x (`graph.h`, `maxflow.cpp`), Copyright 2001-2006
Vladimir Kolmogorov and Yuri Boykov. The terminal-weight handling,
the main growth loop, the augmentation step and the orphan adoption in `src/maxflow.h` are a close
translation of that code to index-based storage, without its search-tree reuse. It is therefore a
derived work.

Upstream states that the software is "distributed under the GNU General Public License" without naming a
version. Section 14 of GPL version 3 (and section 9 of version 2) lets the recipient choose any version
when none is specified, so the code can be distributed under GPL-3.0-or-later.

Upstream also asks that research which uses the software cite:

> Yuri Boykov and Vladimir Kolmogorov. An Experimental Comparison of Min-Cut/Max-Flow Algorithms for
> Energy Minimization in Vision. IEEE Transactions on Pattern Analysis and Machine Intelligence,
> 26(9):1124-1137, September 2004.

### libjpeg `jidctint.c`, Independent JPEG Group (`src/jpeg_luma.cpp`)

The integer inverse DCT `idct_put` in the crop decoder is adapted from `jidctint.c` of the Independent
JPEG Group's libjpeg, Copyright (C) 1991-1998, Thomas G. Lane. Its variable names, fixed-point constants
and two-pass structure follow that file; the changes are the coefficient input format, a partial-block
output window and float output.

The IJG License permits use, modification and distribution in source and binary form, provided that
modified source files carry a notice of the changes and that binary distributions include this
acknowledgement in their documentation:

> This software is based in part on the work of the Independent JPEG Group.

The IJG License is permissive and compatible with the GPL. Anyone who distributes binaries of sharp
must include the sentence above in the accompanying documentation.

## Included library

### pocketfft

`src/third_party/pocketfft/pocketfft_hdronly.h` is the header-only C++ version of pocketfft
(Copyright (C) 2010-2018 Max-Planck-Society, authors Martin Reinecke and Peter Bell). It is taken from upstream mreineck/pocketfft (cpp branch) and
compiled into the library; the RAW luminance features (`src/rawfeat_impl.inl`) use its real-to-complex
transforms, each ISA unit in its own namespace. Its license is the Modified (3-clause) BSD License, in
[`src/third_party/pocketfft/LICENSE.md`](src/third_party/pocketfft/LICENSE.md). The license is permissive
and compatible with the GPL. A binary distribution of sharp must reproduce the copyright notice, the
conditions and the disclaimer of that file in its documentation.

## Linked library

### libjpeg-turbo

When `SHARP_WITH_TURBOJPEG` is on (the default), the library links the system's libjpeg-turbo 3
(`turbojpeg`) as a fallback decoder, and the tests compare the crop decoder against it. libjpeg-turbo is
not included in this repository. It is covered by the IJG License, the Modified (3-clause) BSD License
and the zlib License (see its `LICENSE.md`); all three are permissive and compatible with the GPL. A
binary distribution of sharp that includes libjpeg-turbo must also include libjpeg-turbo's license
notices and the IJG acknowledgement above.

## Published methods

These are implemented from the published descriptions; no code from the authors is used.

- **GrabCut**: C. Rother, V. Kolmogorov and A. Blake, "GrabCut": Interactive Foreground Extraction using
  Iterated Graph Cuts. ACM Transactions on Graphics (SIGGRAPH), 23(3):309-314, 2004. The subject finder
  (`src/subject.cpp`) is a GrabCut-style colour segmentation seeded from the AF box.
- **Boykov-Kolmogorov max-flow**: the paper cited above (IEEE TPAMI 26(9), 2004).
- **Dynamic graph cuts**: P. Kohli and P. H. S. Torr, Dynamic Graph Cuts for Efficient Inference in
  Markov Random Fields. IEEE TPAMI 29(12):2079-2088, 2007. The subject finder builds its graph once per
  call and, between GrabCut rounds, changes only the terminal capacities and reruns the max-flow from the
  previous residual graph.
- **Structure tensor and coherence**: J. Bigün and G. H. Granlund (1987); W. Förstner (1986);
  M. Kass and A. Witkin (1987). The edge-steepness features select gradients whose direction agrees
  with the local structure tensor.
- **Fast integer IDCT**: C. Loeffler, A. Ligtenberg and G. S. Moschytz, Practical Fast 1-D DCT Algorithms
  with 11 Multiplications. Proc. ICASSP 1989, pp. 988-991 (the algorithm behind `jidctint.c`).

## File format documentation

The CR3 reader (`src/sharp.cpp`) walks the ISO base media file format boxes of Canon CR3 files to
locate the embedded full-size JPEG. The box layout follows the public description of the format by
Laurent Clévy in the [canon_cr3](https://github.com/lclevy/canon_cr3) project. No code from that project
is used.

## Python research tools

The scripts in `tools/` are development tools, not part of the library. They use these packages, which
are installed separately and not included in this repository:

| Package | License |
|---|---|
| numpy | BSD-3-Clause |
| pandas | BSD-3-Clause |
| Pillow | MIT-CMU (a Historical Permission Notice and Disclaimer variant) |
| opencv-python | Apache-2.0 for OpenCV 4.5 and later; MIT for the packaging scripts. The binary wheels bundle further libraries under their own licenses. |

All four are compatible with GPL-3.0-or-later. Some tools also import modules from the Magpie repository,
which is by the same author and licensed under GPL-3.0-or-later.
