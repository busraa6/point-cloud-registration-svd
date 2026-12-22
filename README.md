# Point Cloud Registration with a From-Scratch SVD

Rebuilds a complete 3D object from ten partial laser scans, without being told which points belong together. The
rigid alignment (Kabsch-Umeyama), the singular value decomposition behind it, the feature matching, RANSAC and ICP
are all written in NumPy. SciPy is used only for nearest-neighbour search.

- Course project of BLG 202E Numerical Methods in Computer Engineering, Istanbul Technical University (spring 2024);
  this version dates from December 2026.
- **Data:** ten range scans of the Stanford Bunny, 362,272 points in total, from the
  [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/). The scans are not included here;
  they are downloaded on first use.

![Ten scans move from their raw positions to the estimated ones and form the bunny](docs/bunny.gif)

**Result:** all ten scans are placed within 0.42° and 0.52 mm of Stanford's reference poses, in about one minute on
a laptop. The reference poses are used only to measure the error.

![Raw scans, aligned scans coloured by scan, and the merged surface](docs/alignment.png)

## Techniques

| Technique | How it is used |
|---|---|
| Lanczos tridiagonalisation | Reduces MᵀM to a tridiagonal matrix, with full reorthogonalisation and restarts |
| Implicit QR with Wilkinson shifts | Eigenvalues and eigenvectors of the tridiagonal matrix |
| One-sided Jacobi SVD | Works on M directly, so small singular values stay accurate |
| Kabsch-Umeyama | Least-squares rotation and translation for matched points, weighted, never a reflection |
| FPFH descriptors | 33 numbers that describe the surface around a point and do not change under rigid motion |
| RANSAC | Finds the pose supported by most matches; triples with different side lengths are dropped early |
| ICP | Point-to-point and point-to-plane refinement |
| Multi-view registration | Spanning tree over the most reliable pairs, then joint refinement of all scans |
| Point renderer | Projection, depth buffer and shading in NumPy; it draws every 3D image on this page |
| Tests | 44 pytest tests on synthetic shapes; GitHub Actions on Python 3.11 and 3.13 |

## Method

For matched points `p` and `q`, the best rotation comes from the SVD of the 3×3 covariance matrix:

```text
H = sum (p - mean p)(q - mean q)^T = U S V^T
R = V diag(1, 1, det(V U^T)) U^T
t = mean q - R mean p
```

The scans come without matches, so these steps run first:

1. **Prepare.** Thin each scan to one point per 3 mm cube; estimate normals and FPFH descriptors.
2. **Match.** Keep pairs of points that are each other's nearest descriptor. In the pairs that were aligned
   correctly, only 3 to 45% of these matches agree with the final pose.
3. **RANSAC.** Test up to 20,000 random triples of matches and refit the best pose on its inliers with Kabsch.
4. **ICP.** Refine on the denser cloud (1.5 mm) with point-to-plane distances.
5. **Combine.** Register all 45 pairs, connect the scans through the pairs with most inliers, and refine every scan
   against all the others.

![The aligned model from four sides, coloured by scan](docs/four_sides.png)

## Accuracy of the SVD

![Relative error of the smallest singular value against the condition number](docs/svd_accuracy.png)

The error of the smallest singular value is measured against a 50-digit reference, on 60 random 3×3 matrices per
condition number.

- The square root of an eigenvalue of MᵀM loses all correct digits at a condition number of about 10⁹, because
  forming MᵀM squares the condition number.
- Computing the singular value as |Mv| from the same Lanczos vectors keeps it as accurate as LAPACK up to 10⁸.
- One-sided Jacobi never forms MᵀM and matches LAPACK over the whole range, so Kabsch uses it by default.

## Registration experiments

![Effect of wrong matches, of the first guess, and of the overlap between scans](docs/experiments.png)

- **Wrong matches.** With 10% wrong matches, plain Kabsch is already off by 1.4°. With RANSAC the median error is
  0.21° even at 90%. (200 matches, 0.5 mm noise, 100 trials per point.)
- **First guess.** ICP alone succeeds in all 40 trials when the start is at most 40° off, and fails more often than
  not from 90°. Point-to-plane needs 13 to 20 iterations where point-to-point needs 71 to 93 (starts up to 75°).
- **Overlap.** All 25 pairs that share more than 25% of their surface are aligned within 0.5°. The 20 pairs with
  less overlap (at most 21%) fail, which is why the model is built from the most reliable pairs only.

Noise in the points averages out as 1/√N: with 1 mm noise the median rotation error is 0.60° for 10 matched points,
0.18° for 100 and 0.06° for 1,000.

| Poses of the ten scans | Mean rotation error | Mean distance error | Median gap between overlapping scans |
|---|---|---|---|
| Spanning tree of pairs | 0.16° | 0.28 mm | 0.144 mm |
| After joint refinement | 0.23° | 0.32 mm | 0.130 mm |
| Stanford reference | – | – | 0.136 mm |

Joint refinement brings the surfaces closer together, although it moves the poses slightly away from the reference.
The reference poses were also estimated by aligning the scans, so differences of this size do not show which poses
are closer to the truth.

## Quick start

```bash
pip install -r requirements.txt
```

Align two point clouds (`.ply` in ASCII format, or text files with x y z columns):

```bash
python -m registration.data                                                       # downloads the scans
python -m registration.align data/bunny/data/bun045.ply data/bunny/data/bun000.ply
python -m registration.align source.txt target.txt --matches pairs.txt            # known matches: Kabsch only
```

The command writes `rotation.txt`, `translation.txt` and `merged.txt`, and warns when too few matches agree. In
Python:

```python
from registration.pipeline import prepare, register
from registration.rigid import kabsch

R, t = kabsch(p, q)                                          # matched points, N x 3
result, inliers, matches = register(prepare(a), prepare(b))  # unmatched scans, in millimetres
R, t = result.pose
```

Repeat the experiments, figures and tests:

```bash
pip install -r requirements-dev.txt
python -m registration.experiments      # writes results/*.csv, a few minutes
python -m registration.figures          # writes docs/*.png and docs/bunny.gif
pytest -q
```

## Repository layout

```text
registration/
  svd.py            Lanczos + implicit QR, one-sided Jacobi
  rigid.py          Kabsch-Umeyama, poses and pose errors
  features.py       voxel grid, normals, FPFH, matching
  ransac.py         robust alignment from noisy matches
  icp.py            point-to-point and point-to-plane ICP
  pipeline.py       pairwise registration and reconstruction from many scans
  align.py          command-line tool
  data.py           download and reading of the scans
  experiments.py    all experiments
  render.py, figures.py
results/            numbers behind the figures, and the estimated poses
tests/
```

## Limits

- Two scans need roughly a quarter of their surface in common.
- The motion is rigid: scale and deformation are not estimated.
- The default distances suit an object of about 15 cm scanned in millimetres; `--voxel` changes them.

## References

- S. Umeyama, "Least-squares estimation of transformation parameters between two point patterns", IEEE TPAMI, 1991.
- J. Lawrence, J. Bernal, C. Witzgall, "A purely algebraic justification of the Kabsch-Umeyama algorithm", 2019.
- R. Rusu, N. Blodow, M. Beetz, "Fast Point Feature Histograms (FPFH) for 3D registration", ICRA, 2009.
- P. Besl, N. McKay, "A method for registration of 3-D shapes", IEEE TPAMI, 1992.
- G. Turk, M. Levoy, "Zippered polygon meshes from range images", SIGGRAPH, 1994 (the bunny scans).

## Author

Büşra Şahin ([@busraa6](https://github.com/busraa6))

## License

The code is under the [MIT License](LICENSE). The scans belong to the Stanford Computer Graphics Laboratory and have
their own [terms of use](https://graphics.stanford.edu/data/3Dscanrep/): free for research, not for commercial use.
The images in `docs/` were rendered from them.
