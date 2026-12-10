"""World-batched Metal/MLX ray-traced camera renderer for `mujoco_warp.mps`.

Renders primitive geoms (plane, sphere, capsule, ellipsoid, cylinder, box) from
any MuJoCo `<camera>` attached to a body (or world) directly from `BatchedEngine`
GPU buffers (`xpos`, `xmat`, `geom_xpos`, `geom_xmat`, per-world `mbf`), with
zero CPU round-trip inside the render pass.

Example:
  from mujoco_warp.mps.robot import BatchedEngine

  eng = BatchedEngine(mjm, nworld=1024)
  renderer = eng.make_renderer(mjm, camera="head_camera", width=16, height=16)
  rgb, depth = renderer.render(eng, return_depth=True)  # (1024, 16, 16, 3), (1024, 16, 16)

  # Stereoscopic / multi-camera batch in a single Metal kernel launch:
  stereo = eng.make_renderer(mjm, camera=("left_eye", "right_eye"), width=16, height=16)
  rgb_lr = stereo.render(eng)  # (1024, 2, 16, 16, 3)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache

import mlx.core as mx
import mujoco
import numpy as np

from .robot import mx_f32_arr
from .robot import mx_int_arr

__all__ = ["BatchedRenderer", "SUPPORTED_GEOM_TYPES"]

# MuJoCo mjtGeom integer codes for supported analytic primitives.
_GEOM_PLANE = int(mujoco.mjtGeom.mjGEOM_PLANE)
_GEOM_SPHERE = int(mujoco.mjtGeom.mjGEOM_SPHERE)
_GEOM_CAPSULE = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
_GEOM_ELLIPSOID = int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)
_GEOM_CYLINDER = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
_GEOM_BOX = int(mujoco.mjtGeom.mjGEOM_BOX)

SUPPORTED_GEOM_TYPES = frozenset(
  {
    _GEOM_PLANE,
    _GEOM_SPHERE,
    _GEOM_CAPSULE,
    _GEOM_ELLIPSOID,
    _GEOM_CYLINDER,
    _GEOM_BOX,
  }
)

_KERNEL_INPUTS = [
  "xpos",
  "xmat",
  "geom_xpos",
  "geom_xmat",
  "mbf",
  "geom_ids",
  "geom_types",
  "geom_rgba",
  "rays",
  "cam_bodies",
  "cam_cfg",
  "shade_cfg",
  "cfg_i",
]

# Helper functions take `const thread float*` (never `device float*`) because MLX
# binds small kernel buffers (e.g. `nworld == 1`) in the Metal `constant` address space.
_MSL_HEADER = """
#include <metal_stdlib>
using namespace metal;

constant float R_MINVAL = 1e-12f;

inline float3 r_mat_vec(const thread float* m, float3 v) {
  return float3(
    m[0] * v.x + m[1] * v.y + m[2] * v.z,
    m[3] * v.x + m[4] * v.y + m[5] * v.z,
    m[6] * v.x + m[7] * v.y + m[8] * v.z
  );
}

inline float3 r_matT_vec(const thread float* m, float3 v) {
  return float3(
    m[0] * v.x + m[3] * v.y + m[6] * v.z,
    m[1] * v.x + m[4] * v.y + m[7] * v.z,
    m[2] * v.x + m[5] * v.y + m[8] * v.z
  );
}

// Early bounding-sphere reject for unit ray direction `rd` and `dif = ro - center`.
inline bool r_miss_bound(float3 dif, float3 rd, float r2) {
  float c = dot(dif, dif) - r2;
  if (c <= 0.0f) return false;
  float b = dot(rd, dif);
  return b > 0.0f || b * b < c;
}

inline float r_quad(float a, float b, float c, thread float2& roots) {
  float det = b * b - a * c;
  if (det < 0.0f || fabs(a) < R_MINVAL) {
    roots = float2(-1.0f, -1.0f);
    return -1.0f;
  }
  float s = sqrt(det);
  float inv_a = 1.0f / a;
  float x0 = (-b - s) * inv_a;
  float x1 = (-b + s) * inv_a;
  roots = float2(x0, x1);
  if (x0 >= 0.0f) return x0;
  return x1 >= 0.0f ? x1 : -1.0f;
}

inline float r_plane(
  float3 gpos, const thread float* gmat, float3 gsize,
  float3 ro, float3 rd, thread float3& nrm, thread float2& local_xy
) {
  float3 lp = r_matT_vec(gmat, ro - gpos);
  float3 lv = r_matT_vec(gmat, rd);
  if (lv.z > -R_MINVAL) return -1.0f;
  float t = -lp.z / lv.z;
  if (t < 0.0f) return -1.0f;
  float px = lp.x + t * lv.x;
  float py = lp.y + t * lv.y;
  if ((gsize.x > 0.0f && fabs(px) > gsize.x) || (gsize.y > 0.0f && fabs(py) > gsize.y)) {
    return -1.0f;
  }
  nrm = float3(gmat[2], gmat[5], gmat[8]);
  local_xy = float2(px, py);
  return t;
}

inline float r_sphere(
  float3 gpos, float radius, float3 ro, float3 rd, thread float3& nrm
) {
  float3 dif = ro - gpos;
  float2 roots;
  float t = r_quad(dot(rd, rd), dot(rd, dif), dot(dif, dif) - radius * radius, roots);
  if (t >= 0.0f) {
    nrm = normalize(dif + t * rd);
  }
  return t;
}

inline float r_capsule(
  float3 gpos, const thread float* gmat, float3 gsize,
  float3 ro, float3 rd, thread float3& nrm
) {
  float rad = gsize.x;
  float half_len = gsize.y;
  float bound = rad + half_len;
  float3 dif = ro - gpos;
  if (r_miss_bound(dif, rd, bound * bound)) return -1.0f;

  float3 lp = r_matT_vec(gmat, dif);
  float3 lv = r_matT_vec(gmat, rd);
  float r2 = rad * rad;

  float best = -1.0f;
  int part = 0;

  // Cylinder body
  float a = lv.x * lv.x + lv.y * lv.y;
  float b = lv.x * lp.x + lv.y * lp.y;
  float c = lp.x * lp.x + lp.y * lp.y - r2;
  float2 roots;
  float sol = r_quad(a, b, c, roots);
  if (sol >= 0.0f && fabs(lp.z + sol * lv.z) <= half_len) {
    best = sol;
    part = 0;
  }

  // End hemispheres (side = -1 bottom, +1 top)
  float a_full = a + lv.z * lv.z;
  for (int side = -1; side <= 1; side += 2) {
    float s = float(side);
    float3 ld = float3(lp.x, lp.y, lp.z - s * half_len);
    r_quad(a_full, dot(lv, ld), dot(ld, ld) - r2, roots);
    float cand[2] = {roots.x, roots.y};
    for (int k = 0; k < 2; ++k) {
      float t = cand[k];
      if (t >= 0.0f && s * (lp.z + t * lv.z) >= half_len && (best < 0.0f || t < best)) {
        best = t;
        part = side;
      }
    }
  }

  if (best >= 0.0f) {
    float lz = part == 0 ? 0.0f : (lp.z + lv.z * best - half_len * float(part));
    nrm = r_mat_vec(gmat, normalize(float3(lp.x + lv.x * best, lp.y + lv.y * best, lz)));
  }
  return best;
}

inline float r_ellipsoid(
  float3 gpos, const thread float* gmat, float3 gsize,
  float3 ro, float3 rd, thread float3& nrm
) {
  float3 dif = ro - gpos;
  float rmax = max(gsize.x, max(gsize.y, gsize.z));
  if (r_miss_bound(dif, rd, rmax * rmax)) return -1.0f;

  float3 lp = r_matT_vec(gmat, dif);
  float3 lv = r_matT_vec(gmat, rd);
  float3 inv_s2 = 1.0f / max(gsize * gsize, float3(R_MINVAL));
  float3 slv = inv_s2 * lv;
  float2 roots;
  float t = r_quad(dot(slv, lv), dot(slv, lp), dot(inv_s2 * lp, lp) - 1.0f, roots);
  if (t >= 0.0f) {
    nrm = r_mat_vec(gmat, normalize(inv_s2 * (lp + t * lv)));
  }
  return t;
}

inline float r_cylinder(
  float3 gpos, const thread float* gmat, float3 gsize,
  float3 ro, float3 rd, thread float3& nrm
) {
  float rad = gsize.x;
  float half_h = gsize.y;
  float3 dif = ro - gpos;
  if (r_miss_bound(dif, rd, rad * rad + half_h * half_h)) return -1.0f;

  float3 lp = r_matT_vec(gmat, dif);
  float3 lv = r_matT_vec(gmat, rd);
  float r2 = rad * rad;

  float best = -1.0f;
  int part = 0;

  if (fabs(lv.z) > R_MINVAL) {
    for (int side = -1; side <= 1; side += 2) {
      float sol = (float(side) * half_h - lp.z) / lv.z;
      if (sol >= 0.0f) {
        float px = lp.x + sol * lv.x;
        float py = lp.y + sol * lv.y;
        if (px * px + py * py <= r2 && (best < 0.0f || sol < best)) {
          best = sol;
          part = side;
        }
      }
    }
  }

  float a = lv.x * lv.x + lv.y * lv.y;
  float b = lv.x * lp.x + lv.y * lp.y;
  float c = lp.x * lp.x + lp.y * lp.y - r2;
  float2 roots;
  float sol = r_quad(a, b, c, roots);
  if (sol >= 0.0f && fabs(lp.z + sol * lv.z) <= half_h && (best < 0.0f || sol < best)) {
    best = sol;
    part = 0;
  }

  if (best >= 0.0f) {
    float3 ln = (part == 0)
      ? normalize(float3(lp.x + lv.x * best, lp.y + lv.y * best, 0.0f))
      : float3(0.0f, 0.0f, float(part));
    nrm = r_mat_vec(gmat, ln);
  }
  return best;
}

inline float r_box(
  float3 gpos, const thread float* gmat, float3 gsize,
  float3 ro, float3 rd, thread float3& nrm
) {
  float3 dif = ro - gpos;
  if (r_miss_bound(dif, rd, dot(gsize, gsize))) return -1.0f;

  float3 lp = r_matT_vec(gmat, dif);
  float3 lv = r_matT_vec(gmat, rd);

  float t_min = -1e30f;
  float t_max = 1e30f;
  int enter_axis = -1;
  int exit_axis = -1;

  for (int axis = 0; axis < 3; ++axis) {
    float d = lv[axis];
    float o = lp[axis];
    float s = gsize[axis];
    if (fabs(d) < R_MINVAL) {
      if (fabs(o) > s) return -1.0f;
    } else {
      float inv_d = 1.0f / d;
      float t0 = (-s - o) * inv_d;
      float t1 = (s - o) * inv_d;
      if (t0 > t1) {
        float tmp = t0;
        t0 = t1;
        t1 = tmp;
      }
      if (t0 > t_min) {
        t_min = t0;
        enter_axis = axis;
      }
      if (t1 < t_max) {
        t_max = t1;
        exit_axis = axis;
      }
      if (t_min > t_max) return -1.0f;
    }
  }

  if (t_max < 0.0f) return -1.0f;
  bool outside = t_min >= 0.0f;
  float t = outside ? t_min : t_max;
  int axis = outside ? enter_axis : exit_axis;
  if (axis < 0) return -1.0f;
  float side = (lv[axis] > 0.0f) ? (outside ? -1.0f : 1.0f) : (outside ? 1.0f : -1.0f);
  float3 ln = float3(0.0f);
  ln[axis] = side;
  nrm = r_mat_vec(gmat, ln);
  return t;
}
"""


def _render_kernel_source() -> str:
  # All problem dimensions travel in `cfg_i` so one compiled Metal binary serves
  # arbitrary `(nworld, n_cams, nbody, ngeom, k_geoms, n_pixels)` without cache collisions.
  return f"""
  uint tid = thread_position_in_grid.x;
  int nworld = cfg_i[0];
  int mbf_stride = cfg_i[1];
  int gsize_off = cfg_i[2];
  int n_cams = cfg_i[3];
  int per_world_rgba = cfg_i[4];
  int nbody = cfg_i[5];
  int ngeom = cfg_i[6];
  int k_geoms = cfg_i[7];
  int n_pixels = cfg_i[8];

  int total = nworld * n_cams * n_pixels;
  if ((int)tid >= total) return;

  int wp = (int)tid / n_pixels;
  int p = (int)tid - wp * n_pixels;
  int w = wp / n_cams;
  int v = wp - w * n_cams;

  int cam_body = cam_bodies[v];
  int cfg_off = v * 12;

  // Camera pose in world frame: parent body pose composed with local camera offset
  int bpos_off = (w * nbody + cam_body) * 3;
  int bmat_off = (w * nbody + cam_body) * 9;
  thread float bmat[9];
  for (int k = 0; k < 9; ++k) bmat[k] = xmat[bmat_off + k];

  float3 cam_local_pos = float3(cam_cfg[cfg_off + 0], cam_cfg[cfg_off + 1], cam_cfg[cfg_off + 2]);
  float3 ro = float3(xpos[bpos_off + 0], xpos[bpos_off + 1], xpos[bpos_off + 2]) + r_mat_vec(bmat, cam_local_pos);

  // cam_world_mat = bmat @ cam_local_mat (row-major 3x3)
  thread float cmat[9];
  for (int r = 0; r < 3; ++r) {{
    for (int c = 0; c < 3; ++c) {{
      cmat[r * 3 + c] =
        bmat[r * 3 + 0] * cam_cfg[cfg_off + 3 + 0 * 3 + c] +
        bmat[r * 3 + 1] * cam_cfg[cfg_off + 3 + 1 * 3 + c] +
        bmat[r * 3 + 2] * cam_cfg[cfg_off + 3 + 2 * 3 + c];
    }}
  }}

  int ray_off = (v * n_pixels + p) * 3;
  float3 rd_cam = float3(rays[ray_off + 0], rays[ray_off + 1], rays[ray_off + 2]);
  float3 rd = normalize(r_mat_vec(cmat, rd_cam));

  float znear = shade_cfg[0];
  float max_depth = shade_cfg[1];
  float checker_scale = shade_cfg[2];
  float ambient = shade_cfg[3];
  float diffuse_w = shade_cfg[4];
  float headlight_w = shade_cfg[5];
  float3 light_dir = float3(shade_cfg[6], shade_cfg[7], shade_cfg[8]);
  float3 sky_horizon = float3(shade_cfg[9], shade_cfg[10], shade_cfg[11]);
  float3 sky_zenith = float3(shade_cfg[12], shade_cfg[13], shade_cfg[14]);
  float3 checker_col2 = float3(shade_cfg[15], shade_cfg[16], shade_cfg[17]);
  float haze_dist = shade_cfg[18];

  float best_t = max_depth;
  int best_i = -1;
  int best_type = -1;
  float3 best_n = float3(0.0f, 0.0f, 1.0f);
  float2 best_plane_xy = float2(0.0f, 0.0f);

  int mbf_base = w * mbf_stride + gsize_off;

  for (int i = 0; i < k_geoms; ++i) {{
    int g = geom_ids[i];
    int gtype = geom_types[i];
    int gp_off = (w * ngeom + g) * 3;
    int gm_off = (w * ngeom + g) * 9;
    float3 gpos = float3(geom_xpos[gp_off + 0], geom_xpos[gp_off + 1], geom_xpos[gp_off + 2]);
    thread float gm[9];
    for (int k = 0; k < 9; ++k) gm[k] = geom_xmat[gm_off + k];
    int gs_off = mbf_base + g * 3;
    float3 gsize = float3(mbf[gs_off + 0], mbf[gs_off + 1], mbf[gs_off + 2]);

    float3 nrm = float3(0.0f, 0.0f, 1.0f);
    float2 pxy = float2(0.0f, 0.0f);
    float t = -1.0f;

    switch (gtype) {{
      case {_GEOM_PLANE}:
        t = r_plane(gpos, gm, gsize, ro, rd, nrm, pxy);
        break;
      case {_GEOM_SPHERE}:
        t = r_sphere(gpos, gsize.x, ro, rd, nrm);
        break;
      case {_GEOM_CAPSULE}:
        t = r_capsule(gpos, gm, gsize, ro, rd, nrm);
        break;
      case {_GEOM_ELLIPSOID}:
        t = r_ellipsoid(gpos, gm, gsize, ro, rd, nrm);
        break;
      case {_GEOM_CYLINDER}:
        t = r_cylinder(gpos, gm, gsize, ro, rd, nrm);
        break;
      case {_GEOM_BOX}:
        t = r_box(gpos, gm, gsize, ro, rd, nrm);
        break;
    }}

    if (t >= znear && t < best_t) {{
      best_t = t;
      best_i = i;
      best_type = gtype;
      best_n = nrm;
      best_plane_xy = pxy;
    }}
  }}

  float3 col;
  if (best_i >= 0) {{
    int rgba_idx = (per_world_rgba ? (w * k_geoms + best_i) : best_i) * 4;
    float3 albedo = float3(geom_rgba[rgba_idx + 0], geom_rgba[rgba_idx + 1], geom_rgba[rgba_idx + 2]);
    if (best_type == {_GEOM_PLANE} && checker_scale > 0.0f) {{
      int cx = (int)floor(best_plane_xy.x * checker_scale);
      int cy = (int)floor(best_plane_xy.y * checker_scale);
      if (((cx + cy) & 1) != 0) {{
        albedo = checker_col2;
      }}
    }}
    float ndotl = max(dot(best_n, light_dir), 0.0f);
    float head = max(dot(best_n, -rd), 0.0f);
    col = albedo * (ambient + diffuse_w * ndotl + headlight_w * head);
    if (haze_dist > 0.0f) {{
      float haze = clamp(1.0f - exp(-best_t / haze_dist), 0.0f, 0.75f);
      col = mix(col, sky_horizon, haze);
    }}
    col = clamp(col, 0.0f, 1.0f);
  }} else {{
    float t_sky = clamp(rd.z * 1.5f + 0.1f, 0.0f, 1.0f);
    col = mix(sky_horizon, sky_zenith, t_sky);
  }}

  int out_p = wp * n_pixels + p;
  rgb_out[out_p * 3 + 0] = col.x;
  rgb_out[out_p * 3 + 1] = col.y;
  rgb_out[out_p * 3 + 2] = col.z;
  depth_out[out_p] = best_t;
"""


@lru_cache(maxsize=1)
def _get_render_kernel():
  return mx.fast.metal_kernel(
    name="mps_batched_render",
    input_names=_KERNEL_INPUTS,
    output_names=["rgb_out", "depth_out"],
    source=_render_kernel_source(),
    header=_MSL_HEADER,
  )


def _quat_to_mat_np(q: np.ndarray) -> np.ndarray:
  w, x, y, z = np.asarray(q, dtype=np.float64)
  n = math.sqrt(w * w + x * x + y * y + z * z)
  if n > 0.0:
    w, x, y, z = w / n, x / n, y / n, z / n
  return np.array(
    [
      [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
      [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
      [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ],
    dtype=np.float32,
  )


def _geom_color(mjm: mujoco.MjModel, g: int) -> np.ndarray:
  matid = int(mjm.geom_matid[g])
  rgba = mjm.mat_rgba[matid] if matid >= 0 else mjm.geom_rgba[g]
  return np.asarray(rgba, dtype=np.float32).copy()


def _build_pinhole_rays(width: int, height: int, fovy_deg: float) -> np.ndarray:
  """Builds `(H * W, 3)` unit rays in MuJoCo camera space (-Z forward, +X right, +Y up)."""
  aspect = float(width) / float(height)
  half_h = math.tan(0.5 * math.radians(fovy_deg))
  half_w = half_h * aspect

  u = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
  v = (np.arange(height, dtype=np.float32) + 0.5) / float(height)
  gx, gy = np.meshgrid(-half_w + 2.0 * half_w * u, half_h - 2.0 * half_h * v)
  rays = np.stack([gx, gy, -np.ones_like(gx)], axis=-1).reshape(-1, 3)
  rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
  return np.ascontiguousarray(rays, dtype=np.float32)


def _resolve_camera(
  mjm: mujoco.MjModel,
  camera: int | str | None,
  cam_body: int | None,
  cam_pos: Sequence[float] | None,
  cam_quat: Sequence[float] | None,
  fovy: float | None,
) -> tuple[int, np.ndarray, np.ndarray, float]:
  if camera is not None and mjm.ncam > 0:
    if isinstance(camera, str):
      cam_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_CAMERA, camera)
      if cam_id < 0:
        raise ValueError(f"Unknown camera name {camera!r}")
    else:
      cam_id = int(camera)
      if not (0 <= cam_id < mjm.ncam):
        raise ValueError(f"Camera id {cam_id} out of range [0, {mjm.ncam})")
    body = int(mjm.cam_bodyid[cam_id]) if cam_body is None else int(cam_body)
    pos = np.asarray(mjm.cam_pos[cam_id] if cam_pos is None else cam_pos, dtype=np.float32)
    quat = np.asarray(mjm.cam_quat[cam_id] if cam_quat is None else cam_quat, dtype=np.float32)
    fov = float(mjm.cam_fovy[cam_id] if fovy is None else fovy)
    return body, pos, quat, fov

  if isinstance(camera, str):
    raise ValueError(f"Unknown camera name {camera!r} (model defines no cameras)")

  body = 0 if cam_body is None else int(cam_body)
  pos = np.asarray([0.0, 0.0, 0.25] if cam_pos is None else cam_pos, dtype=np.float32)
  quat = np.asarray([1.0, 0.0, 0.0, 0.0] if cam_quat is None else cam_quat, dtype=np.float32)
  fov = float(60.0 if fovy is None else fovy)
  return body, pos, quat, fov


def _select_geoms(
  mjm: mujoco.MjModel,
  geom_ids: Sequence[int] | None,
  geom_groups: Sequence[int],
  exclude_body_ids: Sequence[int],
) -> list[int]:
  ngeom = int(mjm.ngeom)
  if geom_ids is not None:
    selected = [int(g) for g in geom_ids]
    for g in selected:
      if not (0 <= g < ngeom):
        raise ValueError(f"Geom id {g} out of range [0, {ngeom})")
      gtype = int(mjm.geom_type[g])
      if gtype not in SUPPORTED_GEOM_TYPES:
        raise ValueError(f"Geom {g} has unsupported primitive type {gtype}")
    return selected

  excl = {int(b) for b in exclude_body_ids}
  groups = {int(g) for g in geom_groups}
  selected = []
  for g in range(ngeom):
    if int(mjm.geom_type[g]) not in SUPPORTED_GEOM_TYPES:
      continue
    if int(mjm.geom_bodyid[g]) in excl:
      continue
    if int(mjm.geom_group[g]) not in groups:
      continue
    if _geom_color(mjm, g)[3] <= 0.0:
      continue
    selected.append(g)
  return selected


def _vec3(v: Sequence[float], name: str) -> tuple[float, float, float]:
  arr = np.asarray(v, dtype=np.float64)
  if arr.shape != (3,):
    raise ValueError(f"Expected {name} shape (3,), got {arr.shape}")
  return float(arr[0]), float(arr[1]), float(arr[2])


def _pack_shade_cfg(
  *,
  znear: float,
  max_depth: float,
  checker_scale: float,
  ambient: float,
  diffuse: float,
  headlight: float,
  light_dir: Sequence[float],
  sky_horizon: Sequence[float],
  sky_zenith: Sequence[float],
  checker_rgb2: Sequence[float],
  haze_dist: float,
) -> np.ndarray:
  ldir = np.array(_vec3(light_dir, "light_dir"), dtype=np.float64)
  ldir = (ldir / max(np.linalg.norm(ldir), 1e-12)).astype(np.float32)
  return np.array(
    [
      float(znear),
      float(max_depth),
      float(checker_scale),
      float(ambient),
      float(diffuse),
      float(headlight),
      ldir[0],
      ldir[1],
      ldir[2],
      *_vec3(sky_horizon, "sky_horizon"),
      *_vec3(sky_zenith, "sky_zenith"),
      *_vec3(checker_rgb2, "checker_rgb2"),
      float(haze_dist),
    ],
    dtype=np.float32,
  )


def _is_seq(val) -> bool:
  return isinstance(val, Sequence) and not isinstance(val, (str, bytes))


def _expand_scalar_per_cam(val, n_cams: int, name: str) -> list:
  if _is_seq(val) or isinstance(val, np.ndarray):
    vals = list(val)
    if len(vals) != n_cams:
      raise ValueError(f"Expected {name} length {n_cams}, got {len(vals)}")
    return vals
  return [val] * n_cams


def _expand_vec_per_cam(val, n_cams: int, dim: int, name: str) -> list:
  if val is None:
    return [None] * n_cams
  if _is_seq(val) and any(v is None for v in val):
    vals = list(val)
    if len(vals) != n_cams:
      raise ValueError(f"Expected {name} length {n_cams}, got {len(vals)}")
    return [None if v is None else np.asarray(v, dtype=np.float32) for v in vals]
  arr = np.asarray(val, dtype=np.float32)
  if arr.ndim == 1 and arr.shape == (dim,):
    return [arr] * n_cams
  if arr.ndim == 2 and arr.shape == (n_cams, dim):
    return [arr[i] for i in range(n_cams)]
  raise ValueError(f"Expected {name} shape ({dim},) or ({n_cams}, {dim}), got {arr.shape}")


class BatchedRenderer:
  """World-batched Metal/MLX ray-traced renderer for `BatchedEngine` scenes.

  Renders RGB `(nworld, height, width, 3)` (or `(nworld, n_cams, height, width, 3)`
  when `camera` is a sequence of cameras) in `[0, 1]`, plus optional metric depth,
  directly on Apple silicon GPU.
  """

  def __init__(
    self,
    mjm: mujoco.MjModel,
    eng,
    *,
    camera: int | str | Sequence[int | str] | None = 0,
    width: int = 16,
    height: int = 16,
    fovy: float | Sequence[float] | None = None,
    cam_body: int | Sequence[int] | None = None,
    cam_pos: Sequence[float] | Sequence[Sequence[float]] | None = None,
    cam_quat: Sequence[float] | Sequence[Sequence[float]] | None = None,
    geom_ids: Sequence[int] | None = None,
    geom_groups: Sequence[int] = (0, 1, 2),
    exclude_body_ids: Sequence[int] = (),
    geom_rgba: np.ndarray | None = None,
    znear: float = 0.01,
    max_depth: float = 10.0,
    checker_scale: float = 4.0,
    checker_rgb1: Sequence[float] | None = None,
    checker_rgb2: Sequence[float] = (0.14, 0.22, 0.32),
    sky_horizon: Sequence[float] = (0.55, 0.70, 0.85),
    sky_zenith: Sequence[float] = (0.18, 0.34, 0.56),
    light_dir: Sequence[float] = (0.28, 0.22, 0.93),
    ambient: float = 0.34,
    diffuse: float = 0.52,
    headlight: float = 0.14,
    haze_dist: float = 12.0,
  ):
    """Initializes a renderer bound to `mjm` and `eng`'s geometry layout."""
    self.width = int(width)
    self.height = int(height)
    if self.width <= 0 or self.height <= 0:
      raise ValueError(f"Expected positive image size, got ({self.width}, {self.height})")
    if znear < 0.0 or max_depth <= znear:
      raise ValueError(f"Expected 0 <= znear < max_depth, got znear={znear}, max_depth={max_depth}")

    self.n_pixels = self.width * self.height
    self.nbody = int(eng.nbody)
    self.ngeom = int(eng.ngeom)
    if int(mjm.nbody) != self.nbody or int(mjm.ngeom) != self.ngeom:
      raise ValueError(
        f"Model shape (nbody={mjm.nbody}, ngeom={mjm.ngeom}) does not match engine (nbody={self.nbody}, ngeom={self.ngeom})"
      )
    self.gsize_off = int(eng.adr_f["geom_size"])
    self._cfg_cache: dict[tuple[int, int], mx.array] = {}

    if _is_seq(camera):
      cameras = list(camera)
      if not cameras:
        raise ValueError("Expected non-empty camera sequence")
      self.is_multicam = True
    else:
      cameras = [camera]
      self.is_multicam = False

    self.num_cams = len(cameras)
    bodies_in = _expand_scalar_per_cam(cam_body, self.num_cams, "cam_body")
    fovys_in = _expand_scalar_per_cam(fovy, self.num_cams, "fovy")
    poss_in = _expand_vec_per_cam(cam_pos, self.num_cams, 3, "cam_pos")
    quats_in = _expand_vec_per_cam(cam_quat, self.num_cams, 4, "cam_quat")

    self._cam_bodies_np = np.zeros(self.num_cams, dtype=np.int32)
    self._cam_cfgs_np = np.zeros((self.num_cams, 12), dtype=np.float32)
    fovys: list[float] = []
    rays_list: list[np.ndarray] = []

    for v, (cam, cb, cp, cq, fv) in enumerate(zip(cameras, bodies_in, poss_in, quats_in, fovys_in)):
      c_body, c_pos, c_quat, c_fovy = _resolve_camera(mjm, cam, cb, cp, cq, fv)
      if not (0.0 < c_fovy < 180.0):
        raise ValueError(f"Expected fovy in (0, 180), got {c_fovy}")
      fovys.append(c_fovy)
      rays_list.append(_build_pinhole_rays(self.width, self.height, c_fovy))
      self.set_camera_pose(c_pos, c_quat, cam_body=c_body, cam_idx=v)

    self.fovys = tuple(fovys)
    self.fovy = float(fovys[0])
    self._rays_mx = mx_f32_arr(np.concatenate(rays_list, axis=0))

    selected = _select_geoms(mjm, geom_ids, geom_groups, exclude_body_ids)
    self.geom_ids = np.asarray(selected, dtype=np.int32)
    self.geom_types = np.asarray([int(mjm.geom_type[g]) for g in selected], dtype=np.int32)
    self.k_geoms = len(selected)

    # Keep non-empty dummy buffers when scene has zero visible primitives
    if self.k_geoms == 0:
      self._geom_ids_mx = mx_int_arr(np.zeros(1, dtype=np.int32))
      self._geom_types_mx = mx_int_arr(np.zeros(1, dtype=np.int32))
    else:
      self._geom_ids_mx = mx_int_arr(self.geom_ids)
      self._geom_types_mx = mx_int_arr(self.geom_types)

    if geom_rgba is None:
      rgba_arr = np.stack([_geom_color(mjm, g) for g in selected], axis=0) if selected else np.zeros((0, 4), dtype=np.float32)
      if checker_rgb1 is not None:
        rgb1 = np.array(_vec3(checker_rgb1, "checker_rgb1"), dtype=np.float32)
        rgba_arr[self.geom_types == _GEOM_PLANE, :3] = rgb1
      self.set_geom_rgba(rgba_arr)
    else:
      self.set_geom_rgba(geom_rgba)

    self._shade_cfg_mx = mx_f32_arr(
      _pack_shade_cfg(
        znear=znear,
        max_depth=max_depth,
        checker_scale=checker_scale,
        ambient=ambient,
        diffuse=diffuse,
        headlight=headlight,
        light_dir=light_dir,
        sky_horizon=sky_horizon,
        sky_zenith=sky_zenith,
        checker_rgb2=checker_rgb2,
        haze_dist=haze_dist,
      )
    )
    self._kernel = _get_render_kernel()

  def set_geom_rgba(self, rgba: np.ndarray) -> None:
    """Updates geom colors: `(k_geoms, 4)` shared or `(nworld, k_geoms, 4)` per world."""
    arr = np.asarray(rgba, dtype=np.float32)
    if arr.ndim == 3:
      if arr.shape[1:] != (self.k_geoms, 4):
        raise ValueError(f"Expected per-world rgba shape (nworld, {self.k_geoms}, 4), got {arr.shape}")
      self._per_world_rgba = 1
      self._rgba_nworld: int | None = int(arr.shape[0])
    elif arr.ndim == 2:
      if arr.shape != (self.k_geoms, 4):
        raise ValueError(f"Expected rgba shape ({self.k_geoms}, 4), got {arr.shape}")
      self._per_world_rgba = 0
      self._rgba_nworld = None
    else:
      raise ValueError(f"Expected 2D or 3D rgba array, got ndim={arr.ndim}")

    self._geom_rgba_mx = mx_f32_arr(np.zeros((1, 4), dtype=np.float32) if self.k_geoms == 0 else arr)
    self._cfg_cache.clear()

  def set_camera_pose(
    self,
    pos: Sequence[float],
    quat: Sequence[float],
    cam_body: int | None = None,
    cam_idx: int = 0,
  ) -> None:
    """Updates local camera pose (and optionally its parent body) for `cam_idx`."""
    cam_idx = int(cam_idx)
    if not (0 <= cam_idx < self.num_cams):
      raise ValueError(f"cam_idx {cam_idx} out of range [0, {self.num_cams})")
    if cam_body is not None:
      cam_body = int(cam_body)
      if not (0 <= cam_body < self.nbody):
        raise ValueError(f"cam_body {cam_body} out of range [0, {self.nbody})")
      self._cam_bodies_np[cam_idx] = cam_body
      self.cam_bodies = self._cam_bodies_np.copy()
      self.cam_body = int(self._cam_bodies_np[0])
      self._cam_bodies_mx = mx_int_arr(self._cam_bodies_np)
    c_pos = np.asarray(pos, dtype=np.float32)
    c_quat = np.asarray(quat, dtype=np.float32)
    if c_pos.shape != (3,):
      raise ValueError(f"Expected cam_pos shape (3,), got {c_pos.shape}")
    if c_quat.shape != (4,):
      raise ValueError(f"Expected cam_quat shape (4,), got {c_quat.shape}")
    c_mat = _quat_to_mat_np(c_quat).reshape(9)
    self._cam_cfgs_np[cam_idx] = np.concatenate([c_pos, c_mat])
    self._cam_cfg_mx = mx_f32_arr(self._cam_cfgs_np.reshape(-1))

  def render(self, eng, *, return_depth: bool = False):
    """Renders all worlds on GPU from `eng`'s latest kinematics.

    Refreshes `eng.forward()` automatically if state or world tables changed
    since the last kinematics pass.

    Returns:
      `rgb` of shape `(nworld, height, width, 3)` float32 in `[0, 1]` (or
      `(nworld, n_cams, height, width, 3)` for multi-camera renderers), or
      `(rgb, depth)` where `depth` drops the trailing RGB channel.
    """
    if int(eng.nbody) != self.nbody or int(eng.ngeom) != self.ngeom:
      raise ValueError(
        f"Engine shape (nbody={eng.nbody}, ngeom={eng.ngeom}) does not match renderer (nbody={self.nbody}, ngeom={self.ngeom})"
      )

    if getattr(eng, "_kin_dirty", True) or not hasattr(eng, "xpos") or not hasattr(eng, "geom_xpos"):
      eng.forward()
    elif eng._mbf_dirty:
      eng.flush_world_tables()

    nw = int(eng.nworld)
    if self._rgba_nworld is not None and self._rgba_nworld != nw:
      raise ValueError(f"Per-world geom_rgba has {self._rgba_nworld} worlds, but engine has {nw}")

    stride = int(eng._mbf_stride)
    key = (nw, stride)
    cfg_i = self._cfg_cache.get(key)
    if cfg_i is None:
      cfg_i = mx_int_arr(
        np.array(
          [
            nw,
            stride,
            self.gsize_off,
            self.num_cams,
            self._per_world_rgba,
            self.nbody,
            self.ngeom,
            self.k_geoms,
            self.n_pixels,
          ],
          np.int32,
        )
      )
      self._cfg_cache[key] = cfg_i

    total = nw * self.num_cams * self.n_pixels
    tg = 64 if total >= 64 else max(1, total)
    grid_x = ((total + tg - 1) // tg) * tg
    lead = (nw, self.num_cams) if self.is_multicam else (nw,)

    rgb, depth = self._kernel(
      inputs=[
        eng.xpos,
        eng.xmat,
        eng.geom_xpos,
        eng.geom_xmat,
        eng.mbf,
        self._geom_ids_mx,
        self._geom_types_mx,
        self._geom_rgba_mx,
        self._rays_mx,
        self._cam_bodies_mx,
        self._cam_cfg_mx,
        self._shade_cfg_mx,
        cfg_i,
      ],
      grid=(grid_x, 1, 1),
      threadgroup=(tg, 1, 1),
      output_shapes=[(*lead, self.height, self.width, 3), (*lead, self.height, self.width)],
      output_dtypes=[mx.float32, mx.float32],
    )
    return (rgb, depth) if return_depth else rgb
