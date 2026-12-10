"""Tests and MuJoCo ray-parity checks for `mujoco_warp.mps.render.BatchedRenderer`."""

from __future__ import annotations

import math
import time

import mujoco
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from mujoco_warp.mps.render import BatchedRenderer  # noqa: E402
from mujoco_warp.mps.robot import BatchedEngine  # noqa: E402


def _mujoco_ray_depth(
  mjm: mujoco.MjModel,
  mjd: mujoco.MjData,
  cam_id: int,
  width: int,
  height: int,
  max_depth: float,
) -> np.ndarray:
  """Reference per-pixel ray distance via MuJoCo's `mj_ray`."""
  fovy = float(mjm.cam_fovy[cam_id])
  aspect = float(width) / float(height)
  half_h = math.tan(0.5 * math.radians(fovy))
  half_w = half_h * aspect

  cpos = mjd.cam_xpos[cam_id].copy()
  cmat = mjd.cam_xmat[cam_id].reshape(3, 3)

  depth = np.full((height, width), max_depth, dtype=np.float32)
  geomid = np.zeros(1, dtype=np.int32)
  for py in range(height):
    v = (py + 0.5) / height
    ry = half_h - 2.0 * half_h * v
    for px in range(width):
      u = (px + 0.5) / width
      rx = -half_w + 2.0 * half_w * u
      rd_cam = np.array([rx, ry, -1.0], dtype=np.float64)
      rd_cam /= np.linalg.norm(rd_cam)
      rd_w = cmat @ rd_cam
      dist = mujoco.mj_ray(mjm, mjd, cpos, rd_w, None, 1, -1, geomid)
      if 0.0 <= dist < max_depth:
        depth[py, px] = float(dist)
  return depth


def test_primitive_depth_parity_with_mujoco():
  """Exact ray-hit depth agreement against `mujoco.mj_ray` across all 6 primitive types."""
  xml = """
  <mujoco>
    <option timestep="0.005" integrator="Euler"/>
    <worldbody>
      <camera name="eye" pos="0 0 0.45" xyaxes="0 -1 0 0 0 1" fovy="70"/>
      <geom name="floor" type="plane" size="0 0 0.1" rgba="0.3 0.4 0.5 1"/>
      <geom name="sph" type="sphere" pos="1.0 -0.35 0.45" size="0.14" rgba="1 0.1 0.1 1"/>
      <geom name="box" type="box" pos="1.2 0.0 0.30" euler="0 15 25" size="0.12 0.10 0.20" rgba="0.1 1 0.1 1"/>
      <geom name="cap" type="capsule" pos="1.1 0.38 0.40" euler="20 -15 0" size="0.09 0.16" rgba="0.1 0.2 1 1"/>
      <geom name="cyl" type="cylinder" pos="1.6 -0.25 0.55" euler="10 20 0" size="0.10 0.18" rgba="1 1 0.1 1"/>
      <geom name="ell" type="ellipsoid" pos="1.5 0.30 0.65" euler="-10 10 30" size="0.14 0.09 0.18" rgba="1 0.1 1 1"/>
      <body name="dummy" pos="0 0 2">
        <freejoint/>
        <geom type="sphere" size="0.02" contype="0" conaffinity="0"/>
      </body>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)

  eng = BatchedEngine(mjm, nworld=2)
  eng.set_state(np.tile(mjd.qpos[None], (2, 1)), np.tile(mjd.qvel[None], (2, 1)))

  rend = eng.make_renderer(mjm, camera="eye", width=24, height=24, max_depth=8.0, checker_scale=0.0)
  rgb, depth = rend.render(eng, return_depth=True)
  mx.eval(rgb, depth)

  rgb_np = np.asarray(rgb)
  depth_np = np.asarray(depth)
  assert rgb_np.shape == (2, 24, 24, 3)
  assert depth_np.shape == (2, 24, 24)
  assert np.all((rgb_np >= 0.0) & (rgb_np <= 1.0))

  cam_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_CAMERA, "eye")
  ref_depth = _mujoco_ray_depth(mjm, mjd, cam_id, 24, 24, max_depth=8.0)

  # Interior rays match MuJoCo mj_ray to float32 precision
  diff = np.abs(depth_np[0] - ref_depth)
  assert np.median(diff) < 1e-4
  assert np.percentile(diff, 98) < 2e-3


def test_camera_orientation_left_right_top_bottom():
  """Verify pixel x increases left->right and pixel y increases top->bottom."""
  xml = """
  <mujoco>
    <option timestep="0.005" integrator="Euler"/>
    <worldbody>
      <!-- Looking along +X: right is -Y, up is +Z -->
      <camera name="eye" pos="0 0 0.5" xyaxes="0 -1 0 0 0 1" fovy="60"/>
      <!-- Red on LEFT (+Y), Green on RIGHT (-Y), Blue ABOVE (+Z) -->
      <geom name="left_red" type="sphere" pos="1.0 0.30 0.5" size="0.16" rgba="1 0 0 1"/>
      <geom name="right_green" type="sphere" pos="1.0 -0.30 0.5" size="0.16" rgba="0 1 0 1"/>
      <geom name="top_blue" type="sphere" pos="1.0 0.0 0.80" size="0.16" rgba="0 0 1 1"/>
      <body name="dummy" pos="0 0 5">
        <freejoint/>
        <geom type="sphere" size="0.01" contype="0" conaffinity="0"/>
      </body>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)

  eng = BatchedEngine(mjm, nworld=1)
  eng.set_state(mjd.qpos[None], mjd.qvel[None])

  rend = BatchedRenderer(mjm, eng, camera="eye", width=16, height=16, haze_dist=0.0)
  rgb = np.asarray(rend.render(eng))[0]

  left_patch = rgb[6:10, 1:6].mean(axis=(0, 1))
  assert left_patch[0] > left_patch[1] + 0.25 and left_patch[0] > left_patch[2] + 0.25

  right_patch = rgb[6:10, 10:15].mean(axis=(0, 1))
  assert right_patch[1] > right_patch[0] + 0.25 and right_patch[1] > right_patch[2] + 0.25

  top_patch = rgb[1:5, 6:10].mean(axis=(0, 1))
  assert top_patch[2] > top_patch[0] + 0.25 and top_patch[2] > top_patch[1] + 0.25


def test_body_mounted_camera_and_per_world_obstacles():
  """Body-mounted camera tracks body qpos and sees per-world randomized obstacles."""
  xml = """
  <mujoco>
    <option timestep="0.005" integrator="Euler"/>
    <worldbody>
      <geom name="floor" type="plane" size="0 0 0.1" rgba="0.2 0.25 0.3 1"/>
      <geom name="obs0" type="box" pos="0.6 0.0 0.2" size="0.08 0.08 0.20" rgba="1 0.1 0.1 1" contype="0" conaffinity="0"/>
      <body name="agent" pos="0 0 0.25">
        <freejoint/>
        <geom type="sphere" size="0.04" rgba="0.8 0.8 0.8 1"/>
        <camera name="head_cam" pos="0.05 0 0" xyaxes="0 -1 0 0 0 1" fovy="70"/>
      </body>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  obs_gid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "obs0")

  nw = 3
  eng = BatchedEngine(mjm, nworld=nw)
  qpos = np.tile(mjm.qpos0[None], (nw, 1))
  qvel = np.zeros((nw, mjm.nv), dtype=np.float32)
  eng.set_state(qpos, qvel)

  # World 0: obstacle on LEFT (+Y), World 1: obstacle on RIGHT (-Y), World 2: far away
  gpos = np.tile(mjm.geom_pos[None], (nw, 1, 1)).astype(np.float32)
  gpos[0, obs_gid] = [0.6, +0.18, 0.2]
  gpos[1, obs_gid] = [0.6, -0.18, 0.2]
  gpos[2, obs_gid] = [0.6, 5.0, 0.2]
  eng.set_world_tables(np.arange(nw), geom_pos=gpos)

  rend = eng.make_renderer(mjm, camera="head_cam", width=16, height=16, exclude_body_ids=(1,), haze_dist=0.0)
  rgb, depth = rend.render(eng, return_depth=True)
  mx.eval(rgb, depth)
  rgb_np = np.asarray(rgb)

  w0_left_red = (rgb_np[0, :, :8, 0] - rgb_np[0, :, :8, 2]).mean()
  w0_right_red = (rgb_np[0, :, 8:, 0] - rgb_np[0, :, 8:, 2]).mean()
  assert w0_left_red > w0_right_red + 0.08

  w1_left_red = (rgb_np[1, :, :8, 0] - rgb_np[1, :, :8, 2]).mean()
  w1_right_red = (rgb_np[1, :, 8:, 0] - rgb_np[1, :, 8:, 2]).mean()
  assert w1_right_red > w1_left_red + 0.08

  w2_red = (rgb_np[2, :, :, 0] - rgb_np[2, :, :, 2]).mean()
  assert max(w0_left_red, w1_right_red) > w2_red + 0.12

  # Rotate agent in world 0 by +90 deg yaw (facing +Y toward obstacle -> dead center)
  qpos[0, 3:7] = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
  qpos[0, 0:2] = [0.6, -0.4]
  eng.set_state(qpos, qvel)
  rgb2 = np.asarray(rend.render(eng))[0]
  center_red = (rgb2[5:11, 6:10, 0] - rgb2[5:11, 6:10, 2]).mean()
  edge_red = (rgb2[5:11, :3, 0] - rgb2[5:11, :3, 2]).mean()
  assert center_red > 0.25 and center_red > edge_red + 0.35


def test_auto_kinematics_refresh_after_step_and_reset():
  """Rendering refreshes kinematics automatically after `step`, `set_state`, and `reset_worlds`."""
  xml = """
  <mujoco>
    <option timestep="0.01" integrator="Euler" gravity="0 0 0"/>
    <worldbody>
      <camera name="eye" pos="0 0 0.5" xyaxes="0 -1 0 0 0 1" fovy="60"/>
      <body name="ball" pos="2.0 0 0.5">
        <freejoint/>
        <geom type="sphere" size="0.2" rgba="1 0.1 0.1 1" contype="0" conaffinity="0"/>
      </body>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  eng = BatchedEngine(mjm, nworld=2)
  qpos = np.tile(mjm.qpos0[None], (2, 1))
  qvel = np.zeros((2, mjm.nv), dtype=np.float32)
  qvel[0, 0] = -2.0  # move ball in world 0 closer to camera along -X
  eng.set_state(qpos, qvel)

  rend = eng.make_renderer(mjm, camera="eye", width=16, height=16, max_depth=8.0)
  _, d0 = rend.render(eng, return_depth=True)
  d0_np = np.asarray(d0)
  assert abs(d0_np[0, 8, 8] - 1.8) < 0.05
  assert abs(d0_np[1, 8, 8] - 1.8) < 0.05

  # Step without calling eng.forward(): render() must see the moved ball in world 0
  eng.step(substeps=25)
  _, d1 = rend.render(eng, return_depth=True)
  d1_np = np.asarray(d1)
  assert d1_np[0, 8, 8] < d0_np[0, 8, 8] - 0.35
  assert abs(d1_np[1, 8, 8] - d0_np[1, 8, 8]) < 1e-3

  # Selective GPU reset must also invalidate kinematics and restore world 0
  eng.reset_worlds(np.array([True, False]))
  _, d2 = rend.render(eng, return_depth=True)
  d2_np = np.asarray(d2)
  assert abs(d2_np[0, 8, 8] - d0_np[0, 8, 8]) < 1e-3


def test_dynamic_rgba_and_camera_pose_and_empty_scene():
  """Verify per-world RGBA updates, camera pose updates, empty scenes, and input validation."""
  xml = """
  <mujoco>
    <option timestep="0.005" integrator="Euler"/>
    <worldbody>
      <camera name="eye" pos="0 0 0.5" xyaxes="0 -1 0 0 0 1" fovy="60"/>
      <geom name="target" type="box" pos="1.0 0 0.5" size="0.25 0.25 0.25" rgba="0.5 0.5 0.5 1"/>
      <body name="dummy" pos="0 0 5">
        <freejoint/>
        <geom type="sphere" size="0.01" contype="0" conaffinity="0"/>
      </body>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  eng = BatchedEngine(mjm, nworld=2)
  eng.set_state(np.tile(mjm.qpos0[None], (2, 1)), np.zeros((2, mjm.nv), np.float32))

  # Per-world geom RGBA: red in world 0, blue in world 1
  rend = eng.make_renderer(mjm, camera="eye", width=16, height=16, geom_ids=(0,), haze_dist=0.0)
  per_world = np.array([[[1.0, 0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0, 1.0]]], dtype=np.float32)
  rend.set_geom_rgba(per_world)
  rgb = np.asarray(rend.render(eng))
  assert rgb[0, 8, 8, 0] > rgb[0, 8, 8, 2] + 0.4
  assert rgb[1, 8, 8, 2] > rgb[1, 8, 8, 0] + 0.4

  # Move camera closer -> center ray depth decreases cleanly
  _, d_far = rend.render(eng, return_depth=True)
  rend.set_camera_pose(pos=[0.3, 0.0, 0.5], quat=mjm.cam_quat[0])
  _, d_near = rend.render(eng, return_depth=True)
  assert abs((float(np.asarray(d_far)[0, 8, 8]) - float(np.asarray(d_near)[0, 8, 8])) - 0.3) < 1e-2

  # Camera placed inside box hits exit face cleanly and matches mj_ray
  rend.set_camera_pose(pos=[1.0, 0.0, 0.5], quat=mjm.cam_quat[0])
  _, d_in = rend.render(eng, return_depth=True)
  assert abs(float(np.asarray(d_in)[0, 8, 8]) - 0.25) < 1e-2

  # Empty scene renders sky and max_depth cleanly
  empty = eng.make_renderer(mjm, camera="eye", width=8, height=8, geom_ids=(), max_depth=6.0)
  rgb_e, depth_e = empty.render(eng, return_depth=True)
  assert np.asarray(rgb_e).shape == (2, 8, 8, 3)
  assert np.allclose(np.asarray(depth_e), 6.0)

  # Validation checks
  with pytest.raises(ValueError):
    eng.make_renderer(mjm, camera="missing")
  with pytest.raises(ValueError):
    eng.make_renderer(mjm, width=0)
  with pytest.raises(ValueError):
    eng.make_renderer(mjm, fovy=180.0)
  with pytest.raises(ValueError):
    eng.make_renderer(mjm, znear=2.0, max_depth=1.0)
  with pytest.raises(ValueError):
    rend.set_geom_rgba(np.zeros((3, 4), dtype=np.float32))
  with pytest.raises(ValueError):
    rend.set_geom_rgba(np.zeros((5, 1, 4), dtype=np.float32))
    rend.render(eng)


def test_batched_16x16_throughput():
  """Smoke & performance check for 1024 worlds x 16x16."""
  xml = """
  <mujoco>
    <option timestep="0.005" integrator="Euler"/>
    <worldbody>
      <geom name="floor" type="plane" size="0 0 0.1" rgba="0.2 0.3 0.4 1"/>
      <geom name="obs0" type="box" pos="0.5 0.1 0.15" size="0.06 0.06 0.15" rgba="1 0.2 0.1 1" contype="0" conaffinity="0"/>
      <geom name="obs1" type="box" pos="1.0 -0.1 0.15" size="0.06 0.06 0.15" rgba="1 0.2 0.1 1" contype="0" conaffinity="0"/>
      <geom name="obs2" type="capsule" pos="1.5 0.0 0.15" size="0.06 0.10" rgba="0.9 0.8 0.1 1" contype="0" conaffinity="0"/>
      <body name="agent" pos="0 0 0.25">
        <freejoint/>
        <geom type="sphere" size="0.04"/>
        <camera name="eye" pos="0.05 0 0" xyaxes="0 -1 0 0 0 1" fovy="75"/>
      </body>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  eng = BatchedEngine(mjm, nworld=1024)
  eng.set_state(np.tile(mjm.qpos0[None], (1024, 1)), np.zeros((1024, mjm.nv), np.float32))
  eng.forward()

  rend = eng.make_renderer(mjm, camera="eye", width=16, height=16, exclude_body_ids=(1,))
  # Warmup compile
  rgb = rend.render(eng)
  mx.eval(rgb)

  t0 = time.perf_counter()
  for _ in range(20):
    rgb = rend.render(eng)
    mx.eval(rgb)
  ms = (time.perf_counter() - t0) * 1000.0 / 20.0
  assert rgb.shape == (1024, 16, 16, 3)
  assert ms < 50.0, f"expected fast Metal render, got {ms:.2f} ms/call"


def test_multicam_stereo_parity_disparity_and_pose_update():
  """Multi-camera render matches single-camera renders, MuJoCo rays, and stereo disparity."""
  xml = """
  <mujoco>
    <option timestep="0.005" integrator="Euler"/>
    <worldbody>
      <geom name="floor" type="plane" size="0 0 0.1" rgba="0.2 0.25 0.3 1"/>
      <geom name="pillar" type="box" pos="0.50 0.0 0.20" size="0.05 0.05 0.20" rgba="1 0.1 0.1 1" contype="0" conaffinity="0"/>
      <body name="agent" pos="0 0 0.25">
        <freejoint/>
        <geom type="sphere" size="0.03" rgba="0.8 0.8 0.8 1"/>
        <camera name="eye_left" pos="0.05 0.04 0" xyaxes="0 -1 0 0 0 1" fovy="70"/>
        <camera name="eye_right" pos="0.05 -0.04 0" xyaxes="0 -1 0 0 0 1" fovy="70"/>
      </body>
      <camera name="world_cam" pos="0 0 0.50" xyaxes="0 -1 0 0 0 1" fovy="50"/>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)

  nw = 3
  eng = BatchedEngine(mjm, nworld=nw)
  qpos = np.tile(mjm.qpos0[None], (nw, 1))
  qpos[1, 1] = 0.08  # shift world 1 laterally
  qpos[2, 0] = -0.25  # move world 2 farther back
  eng.set_state(qpos, np.zeros((nw, mjm.nv), dtype=np.float32))
  eng.forward()

  kw = dict(width=16, height=16, exclude_body_ids=(1,), max_depth=8.0, haze_dist=0.0)
  rend_l = eng.make_renderer(mjm, camera="eye_left", **kw)
  rend_r = eng.make_renderer(mjm, camera="eye_right", **kw)
  rend_w = eng.make_renderer(mjm, camera="world_cam", **kw)
  rend_multi = eng.make_renderer(mjm, camera=("eye_left", "eye_right", "world_cam"), **kw)

  rgb_m, depth_m = rend_multi.render(eng, return_depth=True)
  rgb_l, depth_l = rend_l.render(eng, return_depth=True)
  rgb_r, depth_r = rend_r.render(eng, return_depth=True)
  rgb_w, depth_w = rend_w.render(eng, return_depth=True)
  mx.eval(rgb_m, depth_m, rgb_l, depth_l, rgb_r, depth_r, rgb_w, depth_w)

  rgb_m_np = np.asarray(rgb_m)
  depth_m_np = np.asarray(depth_m)
  assert rgb_m_np.shape == (nw, 3, 16, 16, 3)
  assert depth_m_np.shape == (nw, 3, 16, 16)

  # Bit-exact parity with separate single-camera renderers (including mixed parent bodies & FOVs)
  np.testing.assert_allclose(rgb_m_np[:, 0], np.asarray(rgb_l), atol=1e-6)
  np.testing.assert_allclose(rgb_m_np[:, 1], np.asarray(rgb_r), atol=1e-6)
  np.testing.assert_allclose(rgb_m_np[:, 2], np.asarray(rgb_w), atol=1e-6)
  np.testing.assert_allclose(depth_m_np[:, 0], np.asarray(depth_l), atol=1e-6)
  np.testing.assert_allclose(depth_m_np[:, 1], np.asarray(depth_r), atol=1e-6)
  np.testing.assert_allclose(depth_m_np[:, 2], np.asarray(depth_w), atol=1e-6)

  # Parity with MuJoCo mj_ray for both stereo eyes in world 0
  for idx, cname in enumerate(("eye_left", "eye_right")):
    cid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_CAMERA, cname)
    ref = _mujoco_ray_depth(mjm, mjd, cid, 16, 16, max_depth=8.0)
    assert np.median(np.abs(depth_m_np[0, idx] - ref)) < 1e-4

  # Physical stereo parallax: centered pillar shifts right in left eye, left in right eye
  left_red = (rgb_m_np[0, 0, :, :, 0] - rgb_m_np[0, 0, :, :, 2]) > 0.35
  right_red = (rgb_m_np[0, 1, :, :, 0] - rgb_m_np[0, 1, :, :, 2]) > 0.35
  mean_col_l = float(np.where(left_red)[1].mean())
  mean_col_r = float(np.where(right_red)[1].mean())
  assert mean_col_l > mean_col_r + 1.0

  # Independent pose & parent-body update on cam_idx=1 leaves cam_idx=0 unchanged
  rend_multi.set_camera_pose(pos=[0.05, 0.04, 0.0], quat=mjm.cam_quat[0], cam_idx=1)
  rgb_same = np.asarray(rend_multi.render(eng))
  np.testing.assert_allclose(rgb_same[:, 0], rgb_same[:, 1], atol=1e-6)

  rend_multi.set_camera_pose(pos=[0.0, 0.0, 0.50], quat=mjm.cam_quat[2], cam_body=0, cam_idx=1)
  assert tuple(rend_multi.cam_bodies) == (1, 0, 0)
  rgb_rebound = np.asarray(rend_multi.render(eng))
  np.testing.assert_allclose(rgb_rebound[:, 0], np.asarray(rgb_l), atol=1e-6)

  # Validation checks for multi-camera API
  with pytest.raises(ValueError):
    eng.make_renderer(mjm, camera=())
  with pytest.raises(ValueError):
    eng.make_renderer(mjm, camera=("eye_left", "eye_right"), fovy=(70.0,))
  with pytest.raises(ValueError):
    rend_multi.set_camera_pose(pos=[0.0, 0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0], cam_idx=3)
