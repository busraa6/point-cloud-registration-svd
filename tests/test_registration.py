import numpy as np
import pytest

from registration.align import main
from registration.features import fpfh, normals, voxel_downsample
from registration.icp import icp
from registration.pipeline import prepare, reconstruct, register
from registration.ransac import ransac
from registration.rigid import apply, compose, inverse, kabsch, pose_error, random_rotation, rotation_angle
from registration.svd import svd_jacobi, svd_lanczos


@pytest.fixture
def pose():
    return random_rotation(np.random.default_rng(5)), np.array([30.0, -12.0, 55.0])


@pytest.mark.parametrize("svd", [svd_lanczos, svd_jacobi])
@pytest.mark.parametrize("flat", [False, True], ids=["3D", "planar"])
def test_kabsch_is_exact_without_noise(blob, pose, svd, flat):
    p = blob[:40] * ([1, 1, 0] if flat else [1, 1, 1])
    R, t = kabsch(p, apply(*pose, p), svd=svd)
    assert np.linalg.det(R) == pytest.approx(1) and np.abs(R - pose[0]).max() < 1e-10
    np.testing.assert_allclose(t, pose[1], atol=1e-9)


def test_kabsch_never_returns_a_reflection(blob):
    R, _ = kabsch(blob[:50], blob[:50] * [-1, 1, 1])
    assert np.linalg.det(R) == pytest.approx(1)


def test_kabsch_is_the_least_squares_solution(blob, pose):
    rng = np.random.default_rng(0)
    p, q = blob[:100], apply(*pose, blob[:100]) + rng.normal(0, 3, (100, 3))
    R, t = kabsch(p, q)
    best = ((apply(R, t, p) - q) ** 2).sum()
    for _ in range(50):
        d = random_rotation(rng, 0.2), rng.normal(0, 0.05, 3)
        assert ((apply(*compose(d, (R, t)), p) - q) ** 2).sum() > best


def test_weights_switch_points_off(blob, pose):
    q = apply(*pose, blob[:60])
    q[:20] += 500
    R, t = kabsch(blob[:60], q, weights=np.r_[np.zeros(20), np.ones(40)])
    assert pose_error((R, t), pose, blob)[0] < 1e-6


def test_wrong_input():
    with pytest.raises(ValueError):
        kabsch(np.zeros((2, 3)), np.zeros((2, 3)))


def test_rotation_helpers(pose):
    for angle in (1e-7, 0.5, 90, 179.9):
        assert rotation_angle(random_rotation(np.random.default_rng(1), angle)) == pytest.approx(angle, rel=1e-6)
    R, t = compose(inverse(*pose), pose)
    np.testing.assert_allclose(R, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(t, 0, atol=1e-12)


def test_ransac_ignores_wrong_matches(blob, pose):
    rng = np.random.default_rng(0)
    p = blob[:200]
    q = apply(*pose, p) + rng.normal(0, 0.1, p.shape)
    q[:140] = apply(*pose, blob[rng.choice(len(blob), 140)])
    found, inliers = ransac(p, q, 1.0, min_spread=10)
    assert pose_error(found, pose, blob)[0] < 0.3
    assert inliers[140:].all() and inliers[:140].sum() < 5


@pytest.mark.parametrize("plane", [False, True], ids=["point-to-point", "point-to-plane"])
def test_icp_refines_a_rough_pose(blob, plane):
    p, q = blob[::2], blob[1::2]                                  # different samples of the same surface
    start = random_rotation(np.random.default_rng(2), 8), np.array([1.0, 2, -1])
    result = icp(p, q, 10, start, normals(q) if plane else None, iterations=100)
    angle, distance = pose_error(result.pose, (np.eye(3), np.zeros(3)), p)
    limit = 0.1 if plane else 1.0                                 # point-to-point slides slowly along the surface
    assert angle < limit and distance < limit and result.fitness > 0.99


def test_descriptors_do_not_change_under_rigid_motion(blob, pose):
    p = blob[:3000]
    n = normals(p)
    np.testing.assert_allclose(fpfh(p, n, 12), fpfh(apply(*pose, p), n @ pose[0].T, 12), atol=0.02)


def test_voxel_downsample():
    p = np.array([[0, 0, 0], [0.2, 0.2, 0.2], [5, 5, 5.0]])
    np.testing.assert_allclose(voxel_downsample(p, 1), [[0.1, 0.1, 0.1], [5, 5, 5]])


def views(blob):
    """Three partial views in their own frames, with the true poses back into the common frame."""
    rng, out = np.random.default_rng(7), {}
    for k, side in enumerate(([1, 0.2, 0], [0.4, 1, 0.3], [0.2, 0.1, 1])):
        part = blob[blob @ (np.array(side) / np.linalg.norm(side)) > -12]
        back = random_rotation(rng), rng.uniform(-80, 80, 3)
        out[f"view{k}"] = apply(*inverse(*back), part + rng.normal(0, 0.05, part.shape)), back
    return out


def clouds_of(parts, blob):
    # outward normals: the scanner direction is unknown here, so point away from the true centre
    out = {}
    for name, (p, back) in parts.items():
        c = prepare(p, 3.0, 2.0, None)
        for pts, nrm in ((c.points, c.normal), (c.coarse, c.coarse_normal)):
            outward = pts - inverse(*back)[1]
            nrm *= np.sign((nrm * outward).sum(axis=1, keepdims=True))
        c.feature = fpfh(c.coarse, c.coarse_normal, 15)
        out[name] = c
    return out


def test_partial_views_are_aligned_without_matches(blob):
    parts = views(blob)
    clouds = clouds_of(parts, blob)
    result, inliers, _ = register(clouds["view0"], clouds["view1"])
    truth = compose(inverse(*parts["view1"][1]), parts["view0"][1])
    assert inliers > 30 and pose_error(result.pose, truth, clouds["view0"].points)[0] < 1

    poses, _, tree = reconstruct(clouds, "view0")
    assert len(tree) == 2
    for name in parts:
        truth = compose(inverse(*parts["view0"][1]), parts[name][1])
        assert pose_error(poses[name], truth, clouds[name].points)[0] < 1


def test_command_line_with_matches(blob, pose, tmp_path):
    p, q = blob[:300], apply(*pose, blob[100:500])
    np.savetxt(tmp_path / "p.txt", p)
    np.savetxt(tmp_path / "q.txt", q)
    np.savetxt(tmp_path / "m.txt", np.column_stack([np.arange(100, 300), np.arange(200)]))
    main([str(tmp_path / "p.txt"), str(tmp_path / "q.txt"), "--matches", str(tmp_path / "m.txt"),
          "--voxel", "0.1", "--out", str(tmp_path / "out")])
    np.testing.assert_allclose(np.loadtxt(tmp_path / "out" / "rotation.txt"), pose[0], atol=1e-9)
    assert len(np.loadtxt(tmp_path / "out" / "merged.txt")) == 500       # 200 shared points appear once
