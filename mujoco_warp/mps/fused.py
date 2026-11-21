"""Fused Metal kernels for the world-batched MLX engine.

One thread per world per kernel, mirroring the `mujoco_warp` pipeline in float32:

  K1 ``dyn``    FK -> geoms -> CoM/cinert -> cdof -> cvel/cdof_dot -> CRB ->
                RNE -> mass matrix -> passive + actuation -> qfrc_smooth, then
                (fused) broadphase + primitive narrowphase + constraint rows
                (friction, hinge limits, pyramidal contacts)
  K2 ``solve``  qacc_smooth via in-thread Cholesky + mask Newton with line
                search, then (fused) Euler integration

Optionally emits per-stage intermediates (``kin=True``) for validation.
"""

from __future__ import annotations

import re

MJ_MINVAL = 1e-15

_MSL_HELPERS = r"""
static inline float3 g_cross(float3 a, float3 b) {
  return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

static inline float4 g_qmul(float4 u, float4 v) {
  return float4(
    u.x * v.x - u.y * v.y - u.z * v.z - u.w * v.w,
    u.x * v.y + u.y * v.x + u.z * v.w - u.w * v.z,
    u.x * v.z - u.y * v.w + u.z * v.x + u.w * v.y,
    u.x * v.w + u.y * v.z - u.z * v.y + u.w * v.x);
}

static inline float3 g_qrot(float4 q, float3 v) {
  float3 u = q.yzw;
  return v + 2.0f * q.x * g_cross(u, v) + 2.0f * g_cross(u, g_cross(u, v));
}

static inline float4 g_axis_angle(float3 axis, float angle) {
  float s = metal::sin(0.5f * angle);
  return float4(metal::cos(0.5f * angle), axis * s);
}

static inline float3 g_normalize3(float3 v) {
  float n = metal::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
  if (n > 0.0f) return v / n;
  return v;
}

static inline float4 g_normalize4(float4 v) {
  float n = metal::sqrt(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
  if (n > 0.0f) return v / n;
  return v;
}

static inline void g_qmat(float4 q, thread float* m) {
  float qw = q.x, qx = q.y, qy = q.z, qz = q.w;
  float q00 = qw * qw, q01 = qw * qx, q02 = qw * qy, q03 = qw * qz;
  float q11 = qx * qx, q12 = qx * qy, q13 = qx * qz;
  float q22 = qy * qy, q23 = qy * qz, q33 = qz * qz;
  m[0] = q00 + q11 - q22 - q33; m[1] = 2.0f * (q12 - q03); m[2] = 2.0f * (q13 + q02);
  m[3] = 2.0f * (q12 + q03);    m[4] = q00 - q11 + q22 - q33; m[5] = 2.0f * (q23 - q01);
  m[6] = 2.0f * (q13 - q02);    m[7] = 2.0f * (q23 + q01);    m[8] = q00 - q11 - q22 + q33;
}

static inline float g_dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

static inline float3 g_mv(const thread float* m, float3 v) {
  return float3(m[0] * v.x + m[1] * v.y + m[2] * v.z,
                m[3] * v.x + m[4] * v.y + m[5] * v.z,
                m[6] * v.x + m[7] * v.y + m[8] * v.z);
}

// 0.5 * |(c - a) x (d - b)|, the quadrilateral area MuJoCo's hull4f maximizes

static inline float g_area4(float3 va, float3 vb, float3 vc, float3 vd) {
  float3 ca = va - vc;
  float3 db = vb - vd;
  float3 cr = g_cross(ca, db);
  return 0.5f * metal::sqrt(g_dot3(cr, cr));
}

static inline void g_motion_cross(const thread float* u, const thread float* v, thread float* out) {
  float3 u0 = float3(u[0], u[1], u[2]);
  float3 u1 = float3(u[3], u[4], u[5]);
  float3 v0 = float3(v[0], v[1], v[2]);
  float3 v1 = float3(v[3], v[4], v[5]);
  float3 ang = g_cross(u0, v0);
  float3 vel = g_cross(u1, v0) + g_cross(u0, v1);
  out[0] = ang.x; out[1] = ang.y; out[2] = ang.z;
  out[3] = vel.x; out[4] = vel.y; out[5] = vel.z;
}

static inline void g_motion_cross_force(const thread float* v, const thread float* f, thread float* out) {
  float3 v0 = float3(v[0], v[1], v[2]);
  float3 v1 = float3(v[3], v[4], v[5]);
  float3 f0 = float3(f[0], f[1], f[2]);
  float3 f1 = float3(f[3], f[4], f[5]);
  float3 ang = g_cross(v0, f0) + g_cross(v1, f1);
  float3 vel = g_cross(v0, f1);
  out[0] = ang.x; out[1] = ang.y; out[2] = ang.z;
  out[3] = vel.x; out[4] = vel.y; out[5] = vel.z;
}

static inline void g_inert_vec(const thread float* i, const thread float* v, thread float* res) {
  res[0] = i[0] * v[0] + i[3] * v[1] + i[4] * v[2] - i[8] * v[4] + i[7] * v[5];
  res[1] = i[3] * v[0] + i[1] * v[1] + i[5] * v[2] + i[8] * v[3] - i[6] * v[5];
  res[2] = i[4] * v[0] + i[5] * v[1] + i[2] * v[2] - i[7] * v[3] + i[6] * v[4];
  res[3] = i[8] * v[1] - i[7] * v[2] + i[9] * v[3];
  res[4] = i[6] * v[2] - i[8] * v[0] + i[9] * v[4];
  res[5] = i[7] * v[0] - i[6] * v[1] + i[9] * v[5];
}

template <typename P1, typename P2>
static inline void g_kbimp(
  P1 solref, P2 solimp, float pos_imp, float timestep,
  thread float* kbimp
) {
  float timeconst = solref[0];
  float dampratio = solref[1];
  float dmin = solimp[0];
  float dmax = solimp[1];
  float width_raw = solimp[2];
  float width = width_raw;
  float mid = solimp[3];
  float power = solimp[4];

  timeconst = metal::max(timeconst, 2.0f * timestep);

  dmin = metal::clamp(dmin, 0.0001f, 0.9999f);
  dmax = metal::clamp(dmax, 0.0001f, 0.9999f);
  width = metal::max(1e-15f, width);
  mid = metal::clamp(mid, 0.0001f, 0.9999f);
  power = metal::max(1.0f, power);

  float dmax_sq = dmax * dmax;
  float k, b;
  if (solref[0] <= 0.0f) {
    k = -solref[0] / metal::max(1e-15f, dmax_sq);
  } else {
    k = 1.0f / metal::max(1e-15f, dmax_sq * timeconst * timeconst * dampratio * dampratio);
  }
  if (solref[1] <= 0.0f) {
    b = -solref[1] / metal::max(1e-15f, dmax);
  } else {
    b = 2.0f / metal::max(1e-15f, dmax * timeconst);
  }

  float imp_x = metal::abs(pos_imp) / width;
  float imp;
  if (dmin == dmax || width_raw <= 1e-15f) {
    imp = 0.5f * (dmin + dmax);
  } else if (imp_x <= 0.0f) {
    imp = dmin;
  } else if (imp_x >= 1.0f) {
    imp = dmax;
  } else if (power == 1.0f) {
    imp = dmin + imp_x * (dmax - dmin);
  } else if (imp_x <= mid) {
    float ratio = (1.0f / metal::pow(mid, power - 1.0f)) * metal::pow(imp_x, power);
    imp = metal::clamp(dmin + ratio * (dmax - dmin), dmin, dmax);
  } else {
    float ratio = 1.0f - (1.0f / metal::pow(1.0f - mid, power - 1.0f)) * metal::pow(1.0f - imp_x, power);
    imp = metal::clamp(dmin + ratio * (dmax - dmin), dmin, dmax);
  }
  kbimp[0] = k;
  kbimp[1] = b;
  kbimp[2] = imp;
}

static inline void g_make_frame(float3 a, thread float* frame) {
  float3 n = g_normalize3(a);
  float3 y = float3(0.0f, 1.0f, 0.0f);
  float3 z = float3(0.0f, 0.0f, 1.0f);
  float3 v = ((-0.5f < n.y) && (n.y < 0.5f)) ? y : z;
  v = v - n * g_dot3(n, v);
  v = g_normalize3(v);
  float3 c = g_cross(n, v);
  frame[0] = n.x; frame[1] = n.y; frame[2] = n.z;
  frame[3] = v.x; frame[4] = v.y; frame[5] = v.z;
  frame[6] = c.x; frame[7] = c.y; frame[8] = c.z;
}

static inline void g_make_nt1(float3 a, thread float3* n_out, thread float3* t1_out) {
  float3 n = g_normalize3(a);
  float3 y = float3(0.0f, 1.0f, 0.0f);
  float3 z = float3(0.0f, 0.0f, 1.0f);
  float3 v = ((-0.5f < n.y) && (n.y < 0.5f)) ? y : z;
  v = g_normalize3(v - n * g_dot3(n, v));
  *n_out = n;
  *t1_out = v;
}

static inline float3 g_mv_tg(const threadgroup float* m, float3 v) {
  return float3(m[0] * v.x + m[1] * v.y + m[2] * v.z,
                m[3] * v.x + m[4] * v.y + m[5] * v.z,
                m[6] * v.x + m[7] * v.y + m[8] * v.z);
}

static inline void g_motion_cross_tg(const thread float* u, const threadgroup float* v, thread float* out) {
  float3 u0 = float3(u[0], u[1], u[2]);
  float3 u1 = float3(u[3], u[4], u[5]);
  float3 v0 = float3(v[0], v[1], v[2]);
  float3 v1 = float3(v[3], v[4], v[5]);
  float3 ang = g_cross(u0, v0);
  float3 vel = g_cross(u1, v0) + g_cross(u0, v1);
  out[0] = ang.x; out[1] = ang.y; out[2] = ang.z;
  out[3] = vel.x; out[4] = vel.y; out[5] = vel.z;
}

static inline void g_inert_vec_tg(const threadgroup float* i, const thread float* v, thread float* res) {
  res[0] = i[0] * v[0] + i[3] * v[1] + i[4] * v[2] - i[8] * v[4] + i[7] * v[5];
  res[1] = i[3] * v[0] + i[1] * v[1] + i[5] * v[2] + i[8] * v[3] - i[6] * v[5];
  res[2] = i[4] * v[0] + i[5] * v[1] + i[2] * v[2] - i[7] * v[3] + i[6] * v[4];
  res[3] = i[8] * v[1] - i[7] * v[2] + i[9] * v[3];
  res[4] = i[6] * v[2] - i[8] * v[0] + i[9] * v[4];
  res[5] = i[7] * v[0] - i[6] * v[1] + i[9] * v[5];
}

static inline void g_inert_vec_tgtg(const threadgroup float* i, const threadgroup float* v, thread float* res) {
  res[0] = i[0] * v[0] + i[3] * v[1] + i[4] * v[2] - i[8] * v[4] + i[7] * v[5];
  res[1] = i[3] * v[0] + i[1] * v[1] + i[5] * v[2] + i[8] * v[3] - i[6] * v[5];
  res[2] = i[4] * v[0] + i[5] * v[1] + i[2] * v[2] - i[7] * v[3] + i[6] * v[4];
  res[3] = i[8] * v[1] - i[7] * v[2] + i[9] * v[3];
  res[4] = i[6] * v[2] - i[8] * v[0] + i[9] * v[4];
  res[5] = i[7] * v[0] - i[6] * v[1] + i[9] * v[5];
}

static inline void g_chol_inplace(thread float* L, int n) {
  for (int k = 0; k < n; ++k) {
    float d = metal::sqrt(L[k * n + k]);
    L[k * n + k] = d;
    for (int i = k + 1; i < n; ++i) L[i * n + k] = L[i * n + k] / d;
    for (int j = k + 1; j < n; ++j) {
      float ajk = L[j * n + k];
      if (ajk != 0.0f) {
        for (int i = j; i < n; ++i) L[i * n + j] -= L[i * n + k] * ajk;
      }
    }
  }
}

static inline void g_chol_solve_fact(const thread float* L, const thread float* b, thread float* x, int n) {
  for (int i = 0; i < n; ++i) {
    float s = b[i];
    for (int j = 0; j < i; ++j) s -= L[i * n + j] * x[j];
    x[i] = s / L[i * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    float s = x[i];
    for (int j = i + 1; j < n; ++j) s -= L[j * n + i] * x[j];
    x[i] = s / L[i * n + i];
  }
}

// Tree LDL^T: H has nonzeros only between a dof and its ancestors (pad is
// self-first, -1 padded).  Eliminate leaves first and form the unit upper factor
// H = U D U^T; U lives in the same lower-triangle slots as the input H.
// Same factor, H packed as one ancestor chain per dof: h[i*nch] is the diagonal
// and h[i*nch + c] is H[i, pad[i*nch + c]].
static inline void g_tree_chol_packed(
  thread float* h, const device int* pad, const device int* dptr, const device int* didx,
  const device int* depth, int nv, int nch
) {
  for (int d = nv - 1; d >= 0; --d) {
    int drow = d * nch;
    int dd = depth[d];
    float diag = h[drow];
    for (int t = dptr[d]; t < dptr[d + 1]; ++t) {
      int q = didx[t];
      int sq = depth[q] - dd;
      float u = h[q * nch + sq];
      diag -= u * u * h[q * nch];
    }
    h[drow] = diag;
    for (int c = 1; c < nch; ++c) {
      if (pad[drow + c] < 0) break;
      float u = h[drow + c];
      for (int t = dptr[d]; t < dptr[d + 1]; ++t) {
        int q = didx[t];
        int sq = depth[q] - dd;
        u -= h[q * nch + c + sq] * h[q * nch] * h[q * nch + sq];
      }
      h[drow + c] = u / diag;
    }
  }
}

static inline void g_tree_solve_packed(
  const thread float* h, const thread float* b, thread float* x,
  const device int* pad, const device int* dptr, const device int* didx, const device int* depth,
  int nv, int nch, thread float* z
) {
  for (int i = 0; i < nv; ++i) z[i] = b[i];
  for (int i = nv - 1; i >= 0; --i) {
    int di = depth[i];
    for (int t = dptr[i]; t < dptr[i + 1]; ++t) {
      int q = didx[t];
      z[i] -= h[q * nch + depth[q] - di] * z[q];
    }
  }
  for (int i = 0; i < nv; ++i) z[i] /= h[i * nch];
  for (int d = 0; d < nv; ++d) {
    float xd = z[d];
    int prowo = d * nch;
    for (int c = 1; c < nch; ++c) {
      int i = pad[prowo + c];
      if (i < 0) break;
      xd -= h[d * nch + c] * x[i];
    }
    x[d] = xd;
  }
}

// mask-Newton row cost/grad/hess for one constraint row (batched_engine.eval_rows)
static inline void g_row_cost(float x, float d, float fl, thread float* c, thread float* g, thread float* hs) {
  if (fl > 0.0f) {
    float rf = fl / metal::max(d, 1e-30f);
    if (x <= -rf) {
      *c = -fl * (0.5f * rf + x);
      *g = -fl;
      *hs = 0.0f;
    } else if (x >= rf) {
      *c = -fl * (0.5f * rf - x);
      *g = fl;
      *hs = 0.0f;
    } else {
      *c = 0.5f * d * x * x;
      *g = d * x;
      *hs = d;
    }
  } else {
    if (x >= 0.0f) {
      *c = 0.0f; *g = 0.0f; *hs = 0.0f;
    } else {
      *c = 0.5f * d * x * x;
      *g = d * x;
      *hs = d;
    }
  }
}

// shifted row cost: returns c(x0 + ajv) - c(x0), g(x0 + ajv), h(x0 + ajv)
static inline void g_row_cost_shifted(
  float x0, float ajv, float d, float fl,
  thread float* dc, thread float* g, thread float* hs
) {
  float x = x0 + ajv;
  if (fl > 0.0f) {
    float rf = fl / metal::max(d, 1e-30f);
    if ((x0 > -rf && x0 < rf) && (x > -rf && x < rf)) {
      *dc = d * ajv * (x0 + 0.5f * ajv);
      *g = d * x;
      *hs = d;
      return;
    }
    float c0, g0_u, h0_u, c1, g1, h1;
    g_row_cost(x0, d, fl, &c0, &g0_u, &h0_u);
    g_row_cost(x, d, fl, &c1, &g1, &h1);
    *dc = c1 - c0;
    *g = g1;
    *hs = h1;
  } else {
    if (x0 < 0.0f && x < 0.0f) {
      *dc = d * ajv * (x0 + 0.5f * ajv);
      *g = d * x;
      *hs = d;
    } else if (x0 >= 0.0f && x >= 0.0f) {
      *dc = 0.0f; *g = 0.0f; *hs = 0.0f;
    } else if (x < 0.0f) {
      *dc = 0.5f * d * x * x;
      *g = d * x;
      *hs = d;
    } else {
      *dc = -0.5f * d * x0 * x0;
      *g = 0.0f;
      *hs = 0.0f;
    }
  }
}
"""

# ------------------------------------------------------------------ SDF helpers
# Port of the mjwarp SDF collision path (collision_sdf.py: sdf/clearance/
# compute_grad/gradient_step + halton initpoints) with the metric NIST nut/bolt
# SDFs from examples/alphanist/sdf_m.py, evaluated in unit space and scaled
# back (the fixed absolute line-search constants need unit-sized geometry).
_MSL_SDF = r"""
static inline float g_frac(float x) { return x - metal::floor(x); }

static inline float g_iso_pitch(float r) {
  if (r > 0.0085f) return 0.0025f;   // M20
  if (r > 0.007f) return 0.0020f;    // M16
  if (r > 0.005f) return 0.00175f;   // M12
  if (r > 0.003f) return 0.00125f;   // M8
  return 0.0007f;                    // M4
}

// rotated hex apothem coordinate (kinds shared with the bolt/nut SDFs)
static inline float g_hex_coord_x(float3 p) {
  float k = 6.0f / 3.141592653589793f / 2.0f;
  float angle = -metal::floor(metal::atan2(p.y, p.x) * k + 0.5f) / k;
  float s0 = metal::sin(angle);
  float s1 = metal::sin(angle + 1.570796326794897f);
  return s1 * p.x - s0 * p.y;
}

static inline float g_sdf_thread(float3 p, float r, float pit) {
  float rho2 = metal::sqrt(p.x * p.x + p.y * p.y) - r;
  float az = metal::atan2(p.y, p.x);
  float tri = metal::abs(g_frac(p.z / pit - az / 6.283185307179586f) - 0.5f);
  return (rho2 + 0.5f * pit - tri * pit) * 0.7071067811865476f;
}

static inline float g_sdf_bolt_unit(float3 p, float r, float pit) {
  float U = 12.0f * pit;
  float rho2 = metal::sqrt(p.x * p.x + p.y * p.y) - r;
  float thr = g_sdf_thread(p, r, pit);
  float body = metal::max(thr, -(U * 0.5f - metal::abs(p.z + U * 0.5f)));
  float cone = (p.z - rho2) * 0.7071067811865476f;
  body = metal::max(body, -(cone + U * 0.7071067811865476f));
  float head = g_hex_coord_x(p) - 1.5f * r;
  head = metal::max(head, metal::abs(p.z + U * 0.25f) - U * 0.25f);
  head = metal::max(head, (p.z + rho2 - 0.22f * U) * 0.7071067811865476f);
  return metal::min(body, head);
}

static inline float g_sdf_nut_unit(float3 p, float r, float pit) {
  float U = 12.0f * pit;
  float rho2 = metal::sqrt(p.x * p.x + p.y * p.y) - r;
  float thr = g_sdf_thread(p, r, pit);
  float cone = (p.z - rho2) * 0.7071067811865476f;
  float hole = metal::max(thr, -(cone + U * 0.5f * 0.7071067811865476f));
  hole = metal::min(hole, -cone - 0.05f * U * 0.7071067811865476f);
  float head = g_hex_coord_x(p) - 1.5f * r;
  head = metal::max(head, metal::abs(p.z + U * 0.25f) - U * 0.25f);
  head = metal::max(head, (p.z + rho2 - 0.22f * U) * 0.7071067811865476f);
  return metal::max(head, -hole);
}

static inline float g_sdf_bolt_m(float3 p, float r) {
  float s = 2.0f * r / 0.51f;
  return s * g_sdf_bolt_unit(p / s, r / s, g_iso_pitch(r) / s);
}

static inline float g_sdf_nut_m(float3 p, float r) {
  float s = 2.0f * r / 0.51f;
  return s * g_sdf_nut_unit(p / s, r / s, g_iso_pitch(r) / s);
}

// geom types (mjtGeom): 0 plane, 2 sphere, 3 capsule, 6 box, 8 sdf
static inline float g_sdf_eval(int gtype, float3 p, float3 sz, int kind, float radius) {
  if (gtype == 0) return p.z;
  if (gtype == 2) return metal::sqrt(g_dot3(p, p)) - sz.x;
  if (gtype == 3) {
    float zc = metal::clamp(p.z, -sz.y, sz.y);
    float3 v = float3(p.x, p.y, p.z - zc);
    return metal::sqrt(g_dot3(v, v)) - sz.x;
  }
  if (gtype == 6) {
    float3 a = metal::abs(p) - sz;
    float3 b = metal::max(a, float3(0.0f));
    return metal::sqrt(g_dot3(b, b)) + metal::min(metal::max(a.x, metal::max(a.y, a.z)), 0.0f);
  }
  return kind == 0 ? g_sdf_bolt_m(p, radius) : g_sdf_nut_m(p, radius);
}

static inline float3 g_sdf_grad(int gtype, float3 p, float3 sz, int kind, float radius) {
  const float eps = 1e-6f;
  float f0 = g_sdf_eval(gtype, p, sz, kind, radius);
  float3 dx = float3(eps, 0.0f, 0.0f);
  float3 dy = float3(0.0f, eps, 0.0f);
  float3 dz = float3(0.0f, 0.0f, eps);
  return float3(
    (g_sdf_eval(gtype, p + dx, sz, kind, radius) - f0) / eps,
    (g_sdf_eval(gtype, p + dy, sz, kind, radius) - f0) / eps,
    (g_sdf_eval(gtype, p + dz, sz, kind, radius) - f0) / eps);
}

static inline float g_sdf_clearance(
  int t1, float3 p1, float3 p2, float3 s1, float3 s2, int k1, int k2, float r1, float r2, bool inter
) {
  float a = g_sdf_eval(t1, p1, s1, k1, r1);
  float b = g_sdf_eval(8, p2, s2, k2, r2);
  if (inter) return metal::max(a, b);
  return a + b + metal::abs(metal::max(a, b));
}

static inline float3 g_sdf_compute_grad(
  int t1, float3 p1, float3 p2, float3 s1, float3 s2, int k1, int k2, float r1, float r2,
  const thread float* rel_mat, bool inter
) {
  float A = g_sdf_eval(t1, p1, s1, k1, r1);
  float B = g_sdf_eval(8, p2, s2, k2, r2);
  float3 gr1 = g_sdf_grad(t1, p1, s1, k1, r1);
  float3 gr2 = g_sdf_grad(8, p2, s2, k2, r2);
  float3 g1t = float3(
    rel_mat[0] * gr1.x + rel_mat[3] * gr1.y + rel_mat[6] * gr1.z,
    rel_mat[1] * gr1.x + rel_mat[4] * gr1.y + rel_mat[7] * gr1.z,
    rel_mat[2] * gr1.x + rel_mat[5] * gr1.y + rel_mat[8] * gr1.z);
  if (inter) return A > B ? g1t : gr2;
  float mv = metal::max(A, B);
  float3 mg = A > B ? g1t : gr2;
  float sgn = mv > 0.0f ? 1.0f : (mv < 0.0f ? -1.0f : 0.0f);
  return gr2 + g1t + mg * sgn;
}

// one mjwarp gradient_step (x lives in g2-local, rel_mat maps g2 -> g1)
static inline void g_sdf_step(
  int t1, thread float* x, float3 s1, float3 s2, int k1, int k2, float r1, float r2,
  const thread float* rel_mat, float3 rel_pos, int niter, bool inter, thread float* dist_out, thread float* x_out
) {
  const float amin = 1e-4f;
  const float rho = 0.5f;
  const float c = 0.1f;
  float3 xv = float3(x[0], x[1], x[2]);
  float dist = 1e10f;
  for (int i = 0; i < niter; ++i) {
    float alpha = 2.0f;
    float3 x2 = xv;
    float3 x1 = g_mv(rel_mat, x2) + rel_pos;
    float3 grad = g_sdf_compute_grad(t1, x1, x2, s1, s2, k1, k2, r1, r2, rel_mat, inter);
    float dist0 = g_sdf_clearance(t1, x1, x2, s1, s2, k1, k2, r1, r2, inter);
    float gd = g_dot3(grad, grad);
    if (gd < 1e-12f) {
      dist_out[0] = dist0;
      x_out[0] = xv.x; x_out[1] = xv.y; x_out[2] = xv.z;
      return;
    }
    float wolfe = -c * alpha * gd;
    while (true) {
      alpha *= rho;
      wolfe *= rho;
      xv = x2 - grad * alpha;
      x1 = g_mv(rel_mat, xv) + rel_pos;
      dist = g_sdf_clearance(t1, x1, xv, s1, s2, k1, k2, r1, r2, inter);
      if (alpha <= amin || (dist - dist0) <= wolfe) break;
    }
    if (dist > dist0) {
      dist_out[0] = dist0;
      x_out[0] = x2.x; x_out[1] = x2.y; x_out[2] = x2.z;
      return;
    }
  }
  dist_out[0] = dist;
  x_out[0] = xv.x; x_out[1] = xv.y; x_out[2] = xv.z;
}

static inline float g_halton(int index, int base) {
  float f = 1.0f;
  float r = 0.0f;
  int i = index;
  while (i > 0) {
    f = f / (float)base;
    r = r + f * (float)(i % base);
    i = i / base;
  }
  return r;
}
"""


# --------------------------------------------------------------------- K1 dyn+rows
def dyn_source(
  t: dict,
  adr_f: dict[str, int],
  adr_i: dict[str, int],
  kin: bool = False,
  adr_s: dict[str, int] | None = None,
  packed: bool = True,
  packed_m: bool = False,
  jmeta: bool = False,
) -> tuple[str, str]:
  """Returns (source, header) for the K1 dyn kernel (source is the kernel body).

  Templates: NBODY NJNT NQ NV NGEOM NCHAIN NU NP RC NFR NLIM BF MBS MS.

  `adr_f`/`adr_i` give the packed-buffer offsets of the static model tables
  (fewer device buffers than Metal's per-kernel limit). Float tables are read
  per world (`mbf[w * MBS + adr]`), so any of them (gravity, geom_quat/pos,
  body_mass, actuator gains, pair friction, ...) can differ per world - that is
  what per-world ramps/terrain and per-world domain randomization ride on.
  `kin=True` adds intermediates for validation (cdof, subtree_com, geom poses).
  `packed_m=True` streams the mass matrix as one chain of entries per dof
  (`NV * NCHAIN` floats) instead of the dense `NV * NV` block.  `jmeta=True`
  emits the per-row meta table on the dense row layout (the cooperative v2
  solve walks support pairs while reading dense rows).
  """
  NB, NJ, NQ, NV = t["NBODY"], t["NJNT"], t["NQ"], t["NV"]
  NGE, NCH, NU = t["NGEOM"], t["NCHAIN"], t["NU"]
  NP, RC = t["NP"], t["RC"]
  NFR, NLIM, BF = t["NFR"], t["NLIM"], t["BF"]
  MS = t["MS"]
  MBS = t["MBS"]
  SDFPTS, SDFIT = t["SDFPTS"], t["SDFIT"]

  # mass matrix stream: dense `NV * NV` block, or one ancestor chain per dof
  m_build = (
    f"""  // ==================================================== mass matrix (packed by dof chain)
  // M is a tree matrix: row i holds only its ancestor chain (dof_pad), self first
  device float* Mw = M_out + ((long)w) * {NV} * {NCH};
  for (int i = 0; i < {NV}; ++i) {{
    int b = dof_bodyid[i];
    thread float buf[6];
    g_inert_vec(&crb[b * 10], &cdof[i * 6], buf);
    for (int c = 0; c < {NCH}; ++c) {{
      int j = dof_pad[i * {NCH} + c];
      if (j < 0) break;
      float val = 0.0f;
      for (int s = 0; s < 6; ++s) val += cdof[j * 6 + s] * buf[s];
      if (j == i) val += dof_armature[i];
      Mw[i * {NCH} + c] = val;
    }}
  }}"""
    if packed_m
    else f"""  // ==================================================== mass matrix (streamed to M_out)
  device float* Mw = M_out + ((long)w) * {NV} * {NV};
  for (int i = 0; i < {NV} * {NV}; ++i) Mw[i] = 0.0f;
  for (int i = 0; i < {NV}; ++i) {{
    int b = dof_bodyid[i];
    thread float buf[6];
    g_inert_vec(&crb[b * 10], &cdof[i * 6], buf);
    for (int c = 0; c < {NCH}; ++c) {{
      int j = dof_pad[i * {NCH} + c];
      if (j < 0) break;
      float val = 0.0f;
      for (int s = 0; s < 6; ++s) val += cdof[j * 6 + s] * buf[s];
      if (j == i) {{
        Mw[i * {NV} + i] = val + dof_armature[i];
      }} else {{
        Mw[i * {NV} + j] = val;
        Mw[j * {NV} + i] = val;
      }}
    }}
  }}"""
  )

  kin_geom = (
    f"""
  for (int g = 0; g < {NGE}; ++g) {{
    for (int k = 0; k < 3; ++k) geom_xpos_out[(w * {NGE} + g) * 3 + k] = gp[g * 3 + k];
    for (int k = 0; k < 9; ++k) geom_xmat_out[(w * {NGE} + g) * 9 + k] = gm[g * 9 + k];
  }}
"""
    if kin
    else ""
  )
  kin_sub = (
    f"""
  for (int b = 0; b < {NB}; ++b)
    for (int k = 0; k < 3; ++k)
      subtree_com_out[(w * {NB} + b) * 3 + k] = subcom[b * 3 + k];
"""
    if kin
    else ""
  )
  kin_cdof = (
    f"""
  for (int d = 0; d < {NV}; ++d)
    for (int k = 0; k < 6; ++k) cdof_out[(w * {NV} + d) * 6 + k] = cdof[d * 6 + k];
"""
    if kin
    else ""
  )
  kin_body = (
    f"""
  for (int b = 0; b < {NB}; ++b) {{
    for (int k = 0; k < 3; ++k) xpos_out[(w * {NB} + b) * 3 + k] = xp[b * 3 + k];
    for (int k = 0; k < 9; ++k) xmat_out[(w * {NB} + b) * 9 + k] = xm[b * 9 + k];
    for (int k = 0; k < 6; ++k) cvel_out[(w * {NB} + b) * 6 + k] = cvel[b * 6 + k];
    for (int k = 0; k < 3; ++k) xipos_out[(w * {NB} + b) * 3 + k] = xip[b * 3 + k];
    for (int k = 0; k < 10; ++k) cinert_out[(w * {NB} + b) * 10 + k] = cin[b * 10 + k];
  }}
"""
    if kin
    else ""
  )
  kin_pconct_init = (
    f"""
  for (int p = 0; p < {NP}; ++p) pair_conct_out[w * {NP} + p] = 0;
"""
    if kin
    else ""
  )
  kin_pconct_write = (
    f"""
    pair_conct_out[w * {NP} + p] = pct;
"""
    if kin
    else ""
  )

  # row storage: `packed` writes only the support entries (Jw[r * MS + k], dof
  # sup_dofs[meta * MS + k], meta = jmetaw[r]); else dense nv-wide rows for coop.
  # `jmeta` emits the per-row meta table independently of the row storage (coop-v2
  # walks support pairs while reading dense rows).
  emit_jmeta = packed or jmeta
  jmeta_ptr = f"\n  device int* jmetaw = jmeta_out + ((long)w) * {RC};" if emit_jmeta else ""
  jmeta_fr = "    jmetaw[rowidx] = k;\n" if emit_jmeta else ""
  jmeta_lim = f"    jmetaw[rowidx] = {NFR} + k;\n" if emit_jmeta else ""
  jmeta_pt = f"        jmetaw[rowidx + dim] = {NFR} + {NLIM} + p;\n" if emit_jmeta else ""
  if packed:
    jptr = f"  device float* Jw = J_out + ((long)w) * {RC} * {MS};{jmeta_ptr}"
    fr_write = f"{jmeta_fr}    Jw[rowidx * {MS} + 0] = 1.0f;"
    lim_write = f"{jmeta_lim}    Jw[rowidx * {MS} + 0] = sgn;"
    pt_meta = f"{jmeta_pt}        flw[rowidx + dim] = 0.0f;"
    pt_open = "      int kk = 0;\n"
    pt_val = f"          Jw[(rowidx + dim) * {MS} + kk] = val;"
    pt_close = "        kk += 1;\n"
    # keep bracketed table names out of comments: they get rewritten to mif offsets
    rows_comment = (
      f"  // packed rows: row r holds its support values packed at Jw[r * {MS} + k], k\n"
      "  // below the support's length (sup_num / jmeta give the row's dof list)"
    )
  else:
    jptr = f"  device float* Jw = J_out + ((long)w) * {RC} * {NV};{jmeta_ptr}"
    fr_write = (
      f"{jmeta_fr}    for (int d = 0; d < {NV}; ++d) Jw[rowidx * {NV} + d] = 0.0f;\n    Jw[rowidx * {NV} + dof] = 1.0f;"
    )
    lim_write = (
      f"{jmeta_lim}    for (int d = 0; d < {NV}; ++d) Jw[rowidx * {NV} + d] = 0.0f;\n    Jw[rowidx * {NV} + dof] = sgn;"
    )
    pt_meta = f"{jmeta_pt}        for (int d = 0; d < {NV}; ++d) Jw[(rowidx + dim) * {NV} + d] = 0.0f;\n        flw[rowidx + dim] = 0.0f;"
    pt_open = ""
    pt_val = f"          Jw[(rowidx + dim) * {NV} + dof] = val;"
    pt_close = ""
    rows_comment = "  // rows stream straight to global memory (no per-thread row arrays)"

  # SDF narrowphase (op 6): halton initpoints in the AABB intersection (g1
  # frame) + mjwarp's gradient descent; the deepest point wins. Port of
  # mjwarp _sdf_narrowphase + gradient_descent, single point per pair.
  sdf_branch = f"""    else if (op == 6) {{
      int k1s = geom_sdf_kind[g1];
      int k2s = geom_sdf_kind[g2];
      float r1sf = geom_sdf_attr[g1 * 3];
      float r2sf = geom_sdf_attr[g2 * 3];
      int t1sf = geom_type_i[g1];
      float3 sz1 = float3(geom_size[g1 * 3 + 0], geom_size[g1 * 3 + 1], geom_size[g1 * 3 + 2]);
      float3 sz2 = float3(geom_size[g2 * 3 + 0], geom_size[g2 * 3 + 1], geom_size[g2 * 3 + 2]);
      // rel_mat = gm1^T * gm2 (maps g2-local -> g1-local), rel_pos likewise
      thread float relmat[9];
      relmat[0] = gm[g1 * 9 + 0] * gm[g2 * 9 + 0] + gm[g1 * 9 + 3] * gm[g2 * 9 + 3] + gm[g1 * 9 + 6] * gm[g2 * 9 + 6];
      relmat[1] = gm[g1 * 9 + 0] * gm[g2 * 9 + 1] + gm[g1 * 9 + 3] * gm[g2 * 9 + 4] + gm[g1 * 9 + 6] * gm[g2 * 9 + 7];
      relmat[2] = gm[g1 * 9 + 0] * gm[g2 * 9 + 2] + gm[g1 * 9 + 3] * gm[g2 * 9 + 5] + gm[g1 * 9 + 6] * gm[g2 * 9 + 8];
      relmat[3] = gm[g1 * 9 + 1] * gm[g2 * 9 + 0] + gm[g1 * 9 + 4] * gm[g2 * 9 + 3] + gm[g1 * 9 + 7] * gm[g2 * 9 + 6];
      relmat[4] = gm[g1 * 9 + 1] * gm[g2 * 9 + 1] + gm[g1 * 9 + 4] * gm[g2 * 9 + 4] + gm[g1 * 9 + 7] * gm[g2 * 9 + 7];
      relmat[5] = gm[g1 * 9 + 1] * gm[g2 * 9 + 2] + gm[g1 * 9 + 4] * gm[g2 * 9 + 5] + gm[g1 * 9 + 7] * gm[g2 * 9 + 8];
      relmat[6] = gm[g1 * 9 + 2] * gm[g2 * 9 + 0] + gm[g1 * 9 + 5] * gm[g2 * 9 + 3] + gm[g1 * 9 + 8] * gm[g2 * 9 + 6];
      relmat[7] = gm[g1 * 9 + 2] * gm[g2 * 9 + 1] + gm[g1 * 9 + 5] * gm[g2 * 9 + 4] + gm[g1 * 9 + 8] * gm[g2 * 9 + 7];
      relmat[8] = gm[g1 * 9 + 2] * gm[g2 * 9 + 2] + gm[g1 * 9 + 5] * gm[g2 * 9 + 5] + gm[g1 * 9 + 8] * gm[g2 * 9 + 8];
      float3 dpos = xa2 - xa1;
      float3 relpos = float3(
        gm[g1 * 9 + 0] * dpos.x + gm[g1 * 9 + 3] * dpos.y + gm[g1 * 9 + 6] * dpos.z,
        gm[g1 * 9 + 1] * dpos.x + gm[g1 * 9 + 4] * dpos.y + gm[g1 * 9 + 7] * dpos.z,
        gm[g1 * 9 + 2] * dpos.x + gm[g1 * 9 + 5] * dpos.y + gm[g1 * 9 + 8] * dpos.z);
      float3 c1 = float3(geom_aabb[g1 * 6 + 0], geom_aabb[g1 * 6 + 1], geom_aabb[g1 * 6 + 2]);
      float3 h1 = float3(geom_aabb[g1 * 6 + 3], geom_aabb[g1 * 6 + 4], geom_aabb[g1 * 6 + 5]);
      float3 c2 = float3(geom_aabb[g2 * 6 + 0], geom_aabb[g2 * 6 + 1], geom_aabb[g2 * 6 + 2]);
      float3 h2 = float3(geom_aabb[g2 * 6 + 3], geom_aabb[g2 * 6 + 4], geom_aabb[g2 * 6 + 5]);
      // box2 in g1 frame: exact AABB of the 8 transformed corners (matches
      // mjwarp transform_aabb, which the halton initpoints depend on)
      float3 c2g_min = float3(1e30f);
      float3 c2g_max = float3(-1e30f);
      for (int jj = 0; jj < 8; ++jj) {{
        float3 v = float3(
          h2.x * ((jj & 1) != 0 ? 1.0f : -1.0f),
          h2.y * ((jj & 2) != 0 ? 1.0f : -1.0f),
          h2.z * ((jj & 4) != 0 ? 1.0f : -1.0f));
        float3 fv = g_mv(relmat, v + c2) + relpos;
        c2g_min = metal::min(c2g_min, fv);
        c2g_max = metal::max(c2g_max, fv);
      }}
      float3 bmin = metal::max(c1 - h1, c2g_min);
      float3 bmax = metal::min(c1 + h1, c2g_max);
      // keep the 6 smallest-distinct candidates (warp writes every initpoint
      // result; the row filter below drops the non-contacting ones)
      thread float cand_d[6];
      thread float cand_x[18];
      for (int ii = 0; ii < 6; ++ii) cand_d[ii] = 1e9f;
      if (bmax.x >= bmin.x && bmax.y >= bmin.y && bmax.z >= bmin.z) {{
        float3 bext = bmax - bmin;
        for (int ii = 0; ii < {SDFPTS}; ++ii) {{
          float3 xg1 = bmin + bext * float3(g_halton(ii, 2), g_halton(ii, 3), g_halton(ii, 5));
          float3 xw = g_mv(&gm[g1 * 9], xg1) + xa1;
          float3 dd = xw - xa2;
          thread float xx[3];
          xx[0] = gm[g2 * 9 + 0] * dd.x + gm[g2 * 9 + 3] * dd.y + gm[g2 * 9 + 6] * dd.z;
          xx[1] = gm[g2 * 9 + 1] * dd.x + gm[g2 * 9 + 4] * dd.y + gm[g2 * 9 + 7] * dd.z;
          xx[2] = gm[g2 * 9 + 2] * dd.x + gm[g2 * 9 + 5] * dd.y + gm[g2 * 9 + 8] * dd.z;
          thread float dout[1];
          thread float xout[3];
          dout[0] = 1e9f;
          xout[0] = xx[0]; xout[1] = xx[1]; xout[2] = xx[2];
          g_sdf_step(t1sf, xx, sz1, sz2, k1s, k2s, r1sf, r2sf, relmat, relpos, {SDFIT}, false, dout, xout);
          g_sdf_step(t1sf, xout, sz1, sz2, k1s, k2s, r1sf, r2sf, relmat, relpos, 1, true, dout, xout);
          if (dout[0] < cand_d[5]) {{
            int slot = 5;
            while (slot > 0 && cand_d[slot - 1] > dout[0]) {{
              cand_d[slot] = cand_d[slot - 1];
              cand_x[slot * 3 + 0] = cand_x[(slot - 1) * 3 + 0];
              cand_x[slot * 3 + 1] = cand_x[(slot - 1) * 3 + 1];
              cand_x[slot * 3 + 2] = cand_x[(slot - 1) * 3 + 2];
              slot -= 1;
            }}
            cand_d[slot] = dout[0];
            cand_x[slot * 3 + 0] = xout[0];
            cand_x[slot * 3 + 1] = xout[1];
            cand_x[slot * 3 + 2] = xout[2];
          }}
        }}
      }}
      int nc = 0;
      for (int ii = 0; ii < 6 && nc < 6; ++ii) {{
        if (cand_d[ii] > 1e8f) break;
        float3 xv = float3(cand_x[ii * 3 + 0], cand_x[ii * 3 + 1], cand_x[ii * 3 + 2]);
        float3 xv1 = g_mv(relmat, xv) + relpos;
        float3 gr1 = g_sdf_grad(t1sf, xv1, sz1, k1s, r1sf);
        float3 g1t = g_normalize3(float3(
          relmat[0] * gr1.x + relmat[3] * gr1.y + relmat[6] * gr1.z,
          relmat[1] * gr1.x + relmat[4] * gr1.y + relmat[7] * gr1.z,
          relmat[2] * gr1.x + relmat[5] * gr1.y + relmat[8] * gr1.z));
        float3 g2n = g_normalize3(g_sdf_grad(8, xv, sz2, k2s, r2sf));
        float3 nloc = g_normalize3(g1t - g2n);
        float3 posw = g_mv(&gm[g2 * 9], xv) + xa2;
        float3 nw = g_mv(&gm[g2 * 9], nloc);
        ds[nc] = cand_d[ii];
        psd[nc] = posw - nw * (0.5f * cand_d[ii]);
        g_make_frame(nw, frms[nc]);
        nc += 1;
      }}
      npts = nc;
    }}"""

  body = f"""
  int w = (int)thread_position_in_grid.x;
  if (w >= nworld_buf[0]) return;
  const long mbf_w = (long)w * (long)nworld_buf[1];

  // mesh vertex read (macro: expands after packed-table name substitution, so
  // it never depends on the buffer's Metal address space)

  #define G_MESH_VERT(vadr, idx) float3( \
    mesh_vert[((vadr) + (idx)) * 3 + 0], \
    mesh_vert[((vadr) + (idx)) * 3 + 1], \
    mesh_vert[((vadr) + (idx)) * 3 + 2])

  thread float qpos[{NQ}];
  for (int k = 0; k < {NQ}; ++k) qpos[k] = qpos_in[w * {NQ} + k];
  thread float v[{NV}];
  for (int k = 0; k < {NV}; ++k) v[k] = qvel_in[w * {NV} + k];
  const float timestep = opt_buf[0];

  thread float xp[{NB} * 3];
  thread float xq[{NB} * 4];
  thread float xa[{NJ} * 3];
  thread float xs[{NJ} * 3];
  thread float xm[{NB} * 9];
  thread float xip[{NB} * 3];
  thread float subcom[{NB} * 3];
  thread float cin[{NB} * 10];
  thread float crb[{NB} * 10];
  thread float cdof[{NV} * 6];
  thread float cvel[{NB} * 6];
  thread float cdofdot[{NV} * 6];
  thread float cacc[{NB} * 6];
  thread float cfrc[{NB} * 6];

  // ==================================================== FK (jtype: 0 free, 2 slide, 3 hinge)
  for (int b = 0; b < {NB}; ++b) {{
    int ja = body_jntadr[b];
    int jn = body_jntnum[b];
    if (jn == 1 && jnt_type[ja] == 0) {{
      int qa = jnt_qposadr[ja];
      xp[b * 3 + 0] = qpos[qa + 0];
      xp[b * 3 + 1] = qpos[qa + 1];
      xp[b * 3 + 2] = qpos[qa + 2];
      float4 quat = g_normalize4(float4(qpos[qa + 3], qpos[qa + 4], qpos[qa + 5], qpos[qa + 6]));
      xq[b * 4 + 0] = quat.x; xq[b * 4 + 1] = quat.y; xq[b * 4 + 2] = quat.z; xq[b * 4 + 3] = quat.w;
      for (int k = 0; k < 3; ++k) {{
        xa[ja * 3 + k] = xp[b * 3 + k];
        xs[ja * 3 + k] = jnt_axis[ja * 3 + k];
      }}
      continue;
    }}
    float3 bpos = float3(body_pos[b * 3 + 0], body_pos[b * 3 + 1], body_pos[b * 3 + 2]);
    float4 bquat = float4(body_quat[b * 4 + 0], body_quat[b * 4 + 1], body_quat[b * 4 + 2], body_quat[b * 4 + 3]);
    int pid = body_parentid[b];
    if (pid >= 0 && pid != b) {{
      float3 pn = float3(xp[pid * 3 + 0], xp[pid * 3 + 1], xp[pid * 3 + 2]);
      float4 pq = float4(xq[pid * 4 + 0], xq[pid * 4 + 1], xq[pid * 4 + 2], xq[pid * 4 + 3]);
      bpos = g_qrot(pq, bpos) + pn;
      bquat = g_qmul(pq, bquat);
    }}
    for (int k = 0; k < jn; ++k) {{
      int j = ja + k;
      int qa = jnt_qposadr[j];
      float3 ax = float3(jnt_axis[j * 3 + 0], jnt_axis[j * 3 + 1], jnt_axis[j * 3 + 2]);
      float3 jpos = float3(jnt_pos[j * 3 + 0], jnt_pos[j * 3 + 1], jnt_pos[j * 3 + 2]);
      float3 anchor = g_qrot(bquat, jpos) + bpos;
      float3 gaxis = g_qrot(bquat, ax);
      int jt = jnt_type[j];
      if (jt == 2) {{
        bpos += gaxis * (qpos[qa] - qpos0[qa]);
      }} else if (jt == 3) {{
        float angle = qpos[qa] - qpos0[qa];
        float4 qloc = g_axis_angle(ax, angle);
        bquat = g_qmul(bquat, qloc);
        bpos = anchor - g_qrot(bquat, jpos);
      }}
      xa[j * 3 + 0] = anchor.x; xa[j * 3 + 1] = anchor.y; xa[j * 3 + 2] = anchor.z;
      xs[j * 3 + 0] = gaxis.x; xs[j * 3 + 1] = gaxis.y; xs[j * 3 + 2] = gaxis.z;
    }}
    float4 nq4 = g_normalize4(bquat);
    xp[b * 3 + 0] = bpos.x; xp[b * 3 + 1] = bpos.y; xp[b * 3 + 2] = bpos.z;
    xq[b * 4 + 0] = nq4.x; xq[b * 4 + 1] = nq4.y; xq[b * 4 + 2] = nq4.z; xq[b * 4 + 3] = nq4.w;
  }}
  for (int b = 0; b < {NB}; ++b) {{
    float4 q4 = float4(xq[b * 4 + 0], xq[b * 4 + 1], xq[b * 4 + 2], xq[b * 4 + 3]);
    g_qmat(q4, &xm[b * 9]);
    float3 ipos = float3(body_ipos[b * 3 + 0], body_ipos[b * 3 + 1], body_ipos[b * 3 + 2]);
    float3 bpos3 = float3(xp[b * 3 + 0], xp[b * 3 + 1], xp[b * 3 + 2]);
    float3 gip = bpos3 + g_qrot(q4, ipos);
    xip[b * 3 + 0] = gip.x; xip[b * 3 + 1] = gip.y; xip[b * 3 + 2] = gip.z;
  }}

  // local geom transforms (world frame), kept in registers
  thread float gp[{NGE} * 3];
  thread float gm[{NGE} * 9];
  for (int g = 0; g < {NGE}; ++g) {{
    int b = geom_bodyid_i[g];
    float3 gp3 = float3(geom_pos[g * 3 + 0], geom_pos[g * 3 + 1], geom_pos[g * 3 + 2]);
    float4 gq4 = float4(geom_quat[g * 4 + 0], geom_quat[g * 4 + 1], geom_quat[g * 4 + 2], geom_quat[g * 4 + 3]);
    float3 bp3 = float3(xp[b * 3 + 0], xp[b * 3 + 1], xp[b * 3 + 2]);
    float4 bq4 = float4(xq[b * 4 + 0], xq[b * 4 + 1], xq[b * 4 + 2], xq[b * 4 + 3]);
    float3 xgp = bp3 + g_qrot(bq4, gp3);
    gp[g * 3 + 0] = xgp.x; gp[g * 3 + 1] = xgp.y; gp[g * 3 + 2] = xgp.z;
    thread float gmat[9];
    g_qmat(g_qmul(bq4, gq4), gmat);
    for (int k = 0; k < 9; ++k) gm[g * 9 + k] = gmat[k];
  }}
{kin_geom}
  // ==================================================== subtree com
  for (int b = 0; b < {NB}; ++b) {{
    float mss = body_mass[b];
    subcom[b * 3 + 0] = xip[b * 3 + 0] * mss;
    subcom[b * 3 + 1] = xip[b * 3 + 1] * mss;
    subcom[b * 3 + 2] = xip[b * 3 + 2] * mss;
  }}
  for (int b = {NB} - 1; b > 0; --b) {{
    int pid = body_parentid[b];
    if (pid != b) {{
      subcom[pid * 3 + 0] += subcom[b * 3 + 0];
      subcom[pid * 3 + 1] += subcom[b * 3 + 1];
      subcom[pid * 3 + 2] += subcom[b * 3 + 2];
    }}
  }}
  for (int b = 0; b < {NB}; ++b) {{
    float mss = body_subtreemass[b];
    float inv = mss > 1e-30f ? 1.0f / mss : 0.0f;
    subcom[b * 3 + 0] *= inv;
    subcom[b * 3 + 1] *= inv;
    subcom[b * 3 + 2] *= inv;
  }}
{kin_sub}
  // ==================================================== cinert
  for (int b = 0; b < {NB}; ++b) {{
    int root = body_rootid[b];
    float3 dif = float3(
      xip[b * 3 + 0] - subcom[root * 3 + 0],
      xip[b * 3 + 1] - subcom[root * 3 + 1],
      xip[b * 3 + 2] - subcom[root * 3 + 2]);
    float i0 = body_inertia[b * 3 + 0];
    float i1 = body_inertia[b * 3 + 1];
    float i2 = body_inertia[b * 3 + 2];
    float4 q4 = float4(xq[b * 4 + 0], xq[b * 4 + 1], xq[b * 4 + 2], xq[b * 4 + 3]);
    float4 iq4 = float4(body_iquat[b * 4 + 0], body_iquat[b * 4 + 1], body_iquat[b * 4 + 2], body_iquat[b * 4 + 3]);
    thread float im[9];
    g_qmat(g_qmul(q4, iq4), im);
    float t00 = im[0] * i0 * im[0] + im[1] * i1 * im[1] + im[2] * i2 * im[2];
    float t01 = im[0] * i0 * im[3] + im[1] * i1 * im[4] + im[2] * i2 * im[5];
    float t02 = im[0] * i0 * im[6] + im[1] * i1 * im[7] + im[2] * i2 * im[8];
    float t11 = im[3] * i0 * im[3] + im[4] * i1 * im[4] + im[5] * i2 * im[5];
    float t12 = im[3] * i0 * im[6] + im[4] * i1 * im[7] + im[5] * i2 * im[8];
    float t22 = im[6] * i0 * im[6] + im[7] * i1 * im[7] + im[8] * i2 * im[8];
    float mss = body_mass[b];
    thread float* dst = &cin[b * 10];
    dst[0] = t00 + mss * (dif.y * dif.y + dif.z * dif.z);
    dst[1] = t11 + mss * (dif.x * dif.x + dif.z * dif.z);
    dst[2] = t22 + mss * (dif.x * dif.x + dif.y * dif.y);
    dst[3] = t01 - mss * dif.x * dif.y;
    dst[4] = t02 - mss * dif.x * dif.z;
    dst[5] = t12 - mss * dif.y * dif.z;
    dst[6] = mss * dif.x;
    dst[7] = mss * dif.y;
    dst[8] = mss * dif.z;
    dst[9] = mss;
  }}

  // ==================================================== cdof
  for (int i = 0; i < {NV} * 6; ++i) cdof[i] = 0.0f;
  for (int j = 0; j < {NJ}; ++j) {{
    int b = jnt_bodyid[j];
    int dof = jnt_dofadr[j];
    int jt = jnt_type[j];
    int root = body_rootid[b];
    float3 com3 = float3(subcom[root * 3 + 0], subcom[root * 3 + 1], subcom[root * 3 + 2]);
    float3 anchor = float3(xa[j * 3 + 0], xa[j * 3 + 1], xa[j * 3 + 2]);
    float3 axis = float3(xs[j * 3 + 0], xs[j * 3 + 1], xs[j * 3 + 2]);
    float3 offset = com3 - anchor;
    if (jt == 0) {{
      for (int k = 0; k < 3; ++k) cdof[(dof + k) * 6 + 3 + k] = 1.0f;
      for (int k = 0; k < 3; ++k) {{
        float3 colk = float3(xm[b * 9 + 0 + k], xm[b * 9 + 3 + k], xm[b * 9 + 6 + k]);
        float3 cr = g_cross(colk, offset);
        cdof[(dof + 3 + k) * 6 + 0] = colk.x;
        cdof[(dof + 3 + k) * 6 + 1] = colk.y;
        cdof[(dof + 3 + k) * 6 + 2] = colk.z;
        cdof[(dof + 3 + k) * 6 + 3] = cr.x;
        cdof[(dof + 3 + k) * 6 + 4] = cr.y;
        cdof[(dof + 3 + k) * 6 + 5] = cr.z;
      }}
    }} else if (jt == 2) {{
      cdof[dof * 6 + 3] = axis.x;
      cdof[dof * 6 + 4] = axis.y;
      cdof[dof * 6 + 5] = axis.z;
    }} else if (jt == 3) {{
      float3 cr = g_cross(axis, offset);
      cdof[dof * 6 + 0] = axis.x;
      cdof[dof * 6 + 1] = axis.y;
      cdof[dof * 6 + 2] = axis.z;
      cdof[dof * 6 + 3] = cr.x;
      cdof[dof * 6 + 4] = cr.y;
      cdof[dof * 6 + 5] = cr.z;
    }}
  }}
{kin_cdof}
  // ==================================================== cvel + cdof_dot
  for (int i = 0; i < {NV} * 6; ++i) cdofdot[i] = 0.0f;
  for (int k = 0; k < 6; ++k) cvel[k] = 0.0f;
  for (int b = 1; b < {NB}; ++b) {{
    int pid = body_parentid[b];
    float cv[6];
    for (int k = 0; k < 6; ++k) cv[k] = cvel[pid * 6 + k];
    int ja = body_jntadr[b];
    int jn = body_jntnum[b];
    for (int jj = 0; jj < jn; ++jj) {{
      int j = ja + jj;
      int jt = jnt_type[j];
      int dof = jnt_dofadr[j];
      if (jt == 0) {{
        for (int k = 0; k < 3; ++k)
          for (int s = 0; s < 6; ++s)
            cv[s] += cdof[(dof + k) * 6 + s] * v[dof + k];
        for (int k = 3; k < 6; ++k) {{
          float md[6];
          g_motion_cross(cv, &cdof[(dof + k) * 6], md);
          for (int s = 0; s < 6; ++s) cdofdot[(dof + k) * 6 + s] = md[s];
        }}
        for (int k = 3; k < 6; ++k)
          for (int s = 0; s < 6; ++s)
            cv[s] += cdof[(dof + k) * 6 + s] * v[dof + k];
      }} else {{
        float md[6];
        g_motion_cross(cv, &cdof[dof * 6], md);
        for (int s = 0; s < 6; ++s) cdofdot[dof * 6 + s] = md[s];
        for (int s = 0; s < 6; ++s) cv[s] += cdof[dof * 6 + s] * v[dof];
      }}
    }}
    for (int k = 0; k < 6; ++k) cvel[b * 6 + k] = cv[k];
  }}
{kin_body}
  // ==================================================== crb
  for (int i = 0; i < {NB} * 10; ++i) crb[i] = cin[i];
  for (int b = {NB} - 1; b > 0; --b) {{
    int pid = body_parentid[b];
    if (pid != 0 && pid != b) {{
      for (int k = 0; k < 10; ++k) crb[pid * 10 + k] += crb[b * 10 + k];
    }}
  }}

  // ==================================================== rne: cacc
  cacc[0] = 0.0f; cacc[1] = 0.0f; cacc[2] = 0.0f;
  cacc[3] = -gravity[0]; cacc[4] = -gravity[1]; cacc[5] = -gravity[2];
  for (int b = 1; b < {NB}; ++b) {{
    int pid = body_parentid[b];
    float loc[6];
    for (int k = 0; k < 6; ++k) loc[k] = cacc[pid * 6 + k];
    int da = body_dofadr[b];
    int dn = body_dofnum[b];
    for (int d = da; d < da + dn; ++d) {{
      for (int s = 0; s < 6; ++s) loc[s] += cdofdot[d * 6 + s] * v[d];
    }}
    for (int k = 0; k < 6; ++k) cacc[b * 6 + k] = loc[k];
  }}

  // ==================================================== rne: cfrc + qfrc_bias
  thread float qbias[{NV}];
  for (int i = 0; i < {NB} * 6; ++i) cfrc[i] = 0.0f;
  for (int b = 1; b < {NB}; ++b) {{
    thread float f[6];
    g_inert_vec(&cin[b * 10], &cacc[b * 6], f);
    thread float ivb[6];
    g_inert_vec(&cin[b * 10], &cvel[b * 6], ivb);
    float mcf[6];
    g_motion_cross_force(&cvel[b * 6], ivb, mcf);
    for (int k = 0; k < 6; ++k) cfrc[b * 6 + k] = f[k] + mcf[k];
  }}
  for (int b = {NB} - 1; b > 0; --b) {{
    int pid = body_parentid[b];
    if (pid != b) {{
      for (int k = 0; k < 6; ++k) cfrc[pid * 6 + k] += cfrc[b * 6 + k];
    }}
  }}
  for (int d = 0; d < {NV}; ++d) {{
    int b = dof_bodyid[d];
    float s = 0.0f;
    for (int k = 0; k < 6; ++k) s += cdof[d * 6 + k] * cfrc[b * 6 + k];
    qbias[d] = s;
    bias_out[w * {NV} + d] = s;
  }}

{m_build}

  // ==================================================== qfrc_smooth = -bias+passive+actuation
  thread float smoothf[{NV}];
  for (int i = 0; i < {NV}; ++i) smoothf[i] = -qbias[i] - dof_damping[i] * v[i];
  for (int j = 0; j < {NJ}; ++j) {{
    int jt = jnt_type[j];
    if (jt == 2 || jt == 3) {{
      float kst = jnt_stiffness[j];
      if (kst != 0.0f) {{
        int dof = jnt_dofadr[j];
        int qa = jnt_qposadr[j];
        smoothf[dof] += -(qpos[qa] - qpos_spring[qa]) * kst;
      }}
    }}
  }}
  for (int u = 0; u < {NU}; ++u) {{
    int j = act_trnid[u];
    int dof = jnt_dofadr[j];
    int qa = jnt_qposadr[j];
    float gear = act_gear[u];
    float length = qpos[qa] * gear;
    float vel = gear * v[dof];
    float c = ctrl_in[w * {NU} + u];
    if (act_ctrllimited[u] != 0) {{
      c = metal::min(metal::max(c, act_ctrlrange[u * 2 + 0]), act_ctrlrange[u * 2 + 1]);
    }}
    float force = act_gainprm[u * 6 + 0] * c
      + (act_biasprm[u * 6 + 0] + act_biasprm[u * 6 + 1] * length + act_biasprm[u * 6 + 2] * vel);
    if (act_forcelimited[u] != 0) {{
      force = metal::min(metal::max(force, act_forcerange[u * 2 + 0]), act_forcerange[u * 2 + 1]);
    }}
    smoothf[dof] += gear * force;
  }}
  for (int i = 0; i < {NV}; ++i) {{
    smooth_out[w * {NV} + i] = smoothf[i];
  }}

  // ==================================================== constraint rows
{rows_comment}
{jptr}
  device float* Dw = D_out + ((long)w) * {RC};
  device float* arefw = aref_out + ((long)w) * {RC};
  device float* flw = fl_out + ((long)w) * {RC};
  int rowidx = 0;
  int conct = 0;
  int ovr = 0;

  // ---- friction-dof rows
  for (int k = 0; k < {NFR}; ++k) {{
    int dof = fr_dofs[k];
{fr_write}
    Dw[rowidx] = fr_D[k];
    arefw[rowidx] = -fr_b[k] * v[dof];
    flw[rowidx] = fr_fl[k];
    rowidx += 1;
  }}

  // ---- hinge limit rows
  for (int k = 0; k < {NLIM}; ++k) {{
    int j = lim_jnts[k];
    int qa = jnt_qposadr[j];
    int dof = jnt_dofadr[j];
    float lo = jnt_range[j * 2 + 0];
    float hi = jnt_range[j * 2 + 1];
    float mg = jnt_margin[j];
    float dmin = qpos[qa] - lo;
    float dmax = hi - qpos[qa];
    float pos_lim = metal::min(dmin, dmax) - mg;
    if (pos_lim >= 0.0f) continue;
    float sgn = dmin < dmax ? 1.0f : -1.0f;
{lim_write}
    flw[rowidx] = 0.0f;
    thread float kb[3];
    g_kbimp(&jnt_solref[j * 2], &jnt_solimp[j * 5], pos_lim, timestep, kb);
    float iw = dof_invweight0[dof];
    Dw[rowidx] = 1.0f / metal::max(iw * (1.0f - kb[2]) / kb[2], 1e-15f);
    float velr = sgn * v[dof];
    arefw[rowidx] = -kb[0] * kb[2] * pos_lim - kb[1] * velr;
    rowidx += 1;
  }}

  // ---- contact rows
{kin_pconct_init}
  for (int p = 0; p < {NP}; ++p) {{
    if (ovr != 0) break;
    int g1 = pair_g1[p];
    int g2 = pair_g2[p];
    float rb1 = geom_rbound[g1];
    float rb2 = geom_rbound[g2];
    float fm1 = geom_mg[g1];
    float fm2 = geom_mg[g2];
    float3 xa1 = float3(gp[g1 * 3 + 0], gp[g1 * 3 + 1], gp[g1 * 3 + 2]);
    float3 xa2 = float3(gp[g2 * 3 + 0], gp[g2 * 3 + 1], gp[g2 * 3 + 2]);
    float margin_c = pair_margin[p];

    bool pass = true;
    if (rb1 == 0.0f || rb2 == 0.0f) {{
      if ((BF & 1) != 0) {{
        int pgid = rb1 == 0.0f ? g1 : g2;
        int ogid = rb1 == 0.0f ? g2 : g1;
        float3 pnorm = float3(gm[pgid * 9 + 2], gm[pgid * 9 + 5], gm[pgid * 9 + 8]);
        float3 ppos = (pgid == g1) ? xa1 : xa2;
        float3 opos = (pgid == g1) ? xa2 : xa1;
        float dist_p = g_dot3(opos - ppos, pnorm);
        pass = dist_p <= geom_rbound[ogid] + fm1 + fm2;
      }}
    }} else {{
      if ((BF & 2) != 0) {{
        float bound = rb1 + rb2 + fm1 + fm2;
        float3 dvec = xa2 - xa1;
        if (g_dot3(dvec, dvec) > bound * bound) pass = false;
      }}
      if (pass && (BF & 8) != 0) {{
        float3 c1 = float3(geom_aabb[g1 * 6 + 0], geom_aabb[g1 * 6 + 1], geom_aabb[g1 * 6 + 2]);
        float3 s1 = float3(geom_aabb[g1 * 6 + 3], geom_aabb[g1 * 6 + 4], geom_aabb[g1 * 6 + 5]);
        float3 c2 = float3(geom_aabb[g2 * 6 + 0], geom_aabb[g2 * 6 + 1], geom_aabb[g2 * 6 + 2]);
        float3 s2 = float3(geom_aabb[g2 * 6 + 3], geom_aabb[g2 * 6 + 4], geom_aabb[g2 * 6 + 5]);
        float3 w1 = xa1 + g_mv(&gm[g1 * 9], c1);
        float3 w2 = xa2 + g_mv(&gm[g2 * 9], c2);
        const thread float* m1p = &gm[g1 * 9];
        const thread float* m2p = &gm[g2 * 9];
        float mobs = fm1 + fm2;
        for (int jx = 0; jx < 2 && pass; ++jx) {{
          const thread float* mp = jx == 0 ? m1p : m2p;
          for (int kx = 0; kx < 3; ++kx) {{
            float3 axv = float3(mp[0 + kx], mp[3 + kx], mp[6 + kx]);
            float proj1 = g_dot3(w1, axv);
            float proj2 = g_dot3(w2, axv);
            float rad1 = metal::abs(s1.x * g_dot3(float3(m1p[0], m1p[3], m1p[6]), axv))
              + metal::abs(s1.y * g_dot3(float3(m1p[1], m1p[4], m1p[7]), axv))
              + metal::abs(s1.z * g_dot3(float3(m1p[2], m1p[5], m1p[8]), axv));
            float rad2 = metal::abs(s2.x * g_dot3(float3(m2p[0], m2p[3], m2p[6]), axv))
              + metal::abs(s2.y * g_dot3(float3(m2p[1], m2p[4], m2p[7]), axv))
              + metal::abs(s2.z * g_dot3(float3(m2p[2], m2p[5], m2p[8]), axv));
            if (rad1 + rad2 + mobs < metal::abs(proj1 - proj2)) {{
              pass = false;
              break;
            }}
          }}
        }}
      }}
    }}
    if (!pass) continue;

    int op = pair_op[p];
    float r1s = geom_size[g1 * 3 + 0];
    float r2s = geom_size[g2 * 3 + 0];
    float hl1 = geom_size[g1 * 3 + 1];
    float hl2 = geom_size[g2 * 3 + 1];
    float ds[6];
    float3 psd[6];
    float frms[6][9];
    int npts = 1;
    for (int i = 0; i < 6; ++i) ds[i] = 1e6f;

    if (op == 0) {{
      float3 nrm = float3(gm[g1 * 9 + 2], gm[g1 * 9 + 5], gm[g1 * 9 + 8]);
      float d = g_dot3(xa2 - xa1, nrm) - r2s;
      float3 cp = xa2 - nrm * (r2s + 0.5f * d);
      ds[0] = d; psd[0] = cp;
      g_make_frame(nrm, frms[0]);
    }} else if (op == 1) {{
      npts = 2;
      float3 nrm = float3(gm[g1 * 9 + 2], gm[g1 * 9 + 5], gm[g1 * 9 + 8]);
      float3 ax = float3(gm[g2 * 9 + 2], gm[g2 * 9 + 5], gm[g2 * 9 + 8]);
      float3 bvec = ax - nrm * g_dot3(nrm, ax);
      float bnorm = metal::sqrt(g_dot3(bvec, bvec));
      if (bnorm < 0.5f) {{
        if (-0.5f < nrm.y && nrm.y < 0.5f) bvec = float3(0.0f, 1.0f, 0.0f);
        else bvec = float3(0.0f, 0.0f, 1.0f);
        bvec = bvec - nrm * g_dot3(nrm, bvec);
        bvec = g_normalize3(bvec);
      }} else {{
        bvec = bvec / bnorm;
      }}
      float3 cvec = g_cross(nrm, bvec);
      for (int kk = 0; kk < 3; ++kk) {{
        frms[0][kk] = nrm[kk]; frms[0][3 + kk] = bvec[kk]; frms[0][6 + kk] = cvec[kk];
        frms[1][kk] = nrm[kk]; frms[1][3 + kk] = bvec[kk]; frms[1][6 + kk] = cvec[kk];
      }}
      float3 seg = ax * hl2;
      for (int i = 0; i < 2; ++i) {{
        float3 sp = i == 0 ? xa2 + seg : xa2 - seg;
        float d = g_dot3(sp - xa1, nrm) - r2s;
        float3 cp = sp - nrm * (r2s + 0.5f * d);
        ds[i] = d; psd[i] = cp;
      }}
    }} else if (op == 2) {{
      float3 dif = xa2 - xa1;
      float dl = metal::sqrt(g_dot3(dif, dif));
      float3 n = dl == 0.0f ? float3(1.0f, 0.0f, 0.0f) : dif / dl;
      float d = dl - (r1s + r2s);
      float3 cp = xa1 + n * (r1s + 0.5f * d);
      ds[0] = d; psd[0] = cp;
      g_make_frame(n, frms[0]);
    }} else if (op == 3) {{
      float3 ax = float3(gm[g2 * 9 + 2], gm[g2 * 9 + 5], gm[g2 * 9 + 8]);
      float3 a = xa2 - ax * hl2;
      float3 bpt = xa2 + ax * hl2;
      float3 ab = bpt - a;
      float t = metal::clamp(g_dot3(xa1 - a, ab) / (g_dot3(ab, ab) + 1e-6f), 0.0f, 1.0f);
      float3 cpt = a + t * ab;
      float3 dif = cpt - xa1;
      float dl = metal::sqrt(g_dot3(dif, dif));
      float3 n = dl == 0.0f ? float3(1.0f, 0.0f, 0.0f) : dif / dl;
      float d = dl - (r1s + r2s);
      float3 cp = xa1 + n * (r1s + 0.5f * d);
      ds[0] = d; psd[0] = cp;
      g_make_frame(n, frms[0]);
    }} else if (op == 4) {{
      npts = 2;
      float3 ax1 = float3(gm[g1 * 9 + 2], gm[g1 * 9 + 5], gm[g1 * 9 + 8]);
      float3 ax2 = float3(gm[g2 * 9 + 2], gm[g2 * 9 + 5], gm[g2 * 9 + 8]);
      float3 sv1 = ax1 * hl1;
      float3 sv2 = ax2 * hl2;
      float3 dif = xa1 - xa2;
      float ma = g_dot3(sv1, sv1);
      float mb = -g_dot3(sv1, sv2);
      float mc = g_dot3(sv2, sv2);
      float ma_safe = metal::max(ma, 1e-15f);
      float mc_safe = metal::max(mc, 1e-15f);
      float uu = -g_dot3(sv1, dif);
      float vv = g_dot3(sv2, dif);
      // Gram determinant as |sv1 x sv2|^2: equal to ma*mc - mb*mb but exact
      // for parallel axes (fma contraction of the difference is not)
      float3 crs = g_cross(sv1, sv2);
      float det = g_dot3(crs, crs);
      float mrg = margin_c;
      float cdist[2];
      float3 cpos[2];
      float3 cnor[2];
      int cnt = 0;
      cdist[0] = 1e6f; cdist[1] = 1e6f;
      if (det >= 1e-15f) {{
        float inv_det = 1.0f / det;
        float x1 = (mc * uu - mb * vv) * inv_det;
        float x2 = (ma * vv - mb * uu) * inv_det;
        if (x1 > 1.0f) {{ x1 = 1.0f; x2 = (vv - mb) / mc_safe; }}
        else if (x1 < -1.0f) {{ x1 = -1.0f; x2 = (vv + mb) / mc_safe; }}
        if (x2 > 1.0f) {{
          x2 = 1.0f;
          float xx = (uu - mb) / ma_safe;
          x1 = metal::clamp(xx, -1.0f, 1.0f);
        }} else if (x2 < -1.0f) {{
          x2 = -1.0f;
          float xx = (uu + mb) / ma_safe;
          x1 = metal::clamp(xx, -1.0f, 1.0f);
        }}
        float3 vec1 = xa1 + sv1 * x1;
        float3 vec2 = xa2 + sv2 * x2;
        float3 dfaa = vec2 - vec1;
        float dlc = metal::sqrt(g_dot3(dfaa, dfaa));
        float3 nrmv = dlc == 0.0f ? float3(1.0f, 0.0f, 0.0f) : dfaa / dlc;
        float dcl = dlc - (r1s + r2s);
        float3 cpc = vec1 + nrmv * (r1s + 0.5f * dcl);
        if (dcl <= mrg) {{
          cdist[0] = dcl; cpos[0] = cpc; cnor[0] = nrmv;
          cnt = 1;
        }}
      }} else {{
        {{
          float3 v1 = xa1 + sv1;
          float xx = (vv - mb) / mc_safe;
          float x2c = metal::clamp(xx, -1.0f, 1.0f);
          float3 v2 = xa2 + sv2 * x2c;
          float3 dfaa = v2 - v1;
          float dlk = metal::sqrt(g_dot3(dfaa, dfaa));
          float3 nrmv = dlk == 0.0f ? float3(1.0f, 0.0f, 0.0f) : dfaa / dlk;
          float dcl = dlk - (r1s + r2s);
          if (dcl <= mrg) {{
            cdist[cnt] = dcl; cpos[cnt] = v1 + nrmv * (r1s + 0.5f * dcl); cnor[cnt] = nrmv;
            cnt++;
          }}
        }}
        {{
          float3 v1 = xa1 - sv1;
          float xx = (vv + mb) / mc_safe;
          float x2c = metal::clamp(xx, -1.0f, 1.0f);
          float3 v2 = xa2 + sv2 * x2c;
          float3 dfaa = v2 - v1;
          float dlk = metal::sqrt(g_dot3(dfaa, dfaa));
          float3 nrmv = dlk == 0.0f ? float3(1.0f, 0.0f, 0.0f) : dfaa / dlk;
          float dcl = dlk - (r1s + r2s);
          if (dcl <= mrg) {{
            cdist[cnt] = dcl; cpos[cnt] = v1 + nrmv * (r1s + 0.5f * dcl); cnor[cnt] = nrmv;
            cnt++;
          }}
        }}
        if (cnt < 2) {{
          float3 v2 = xa2 + sv2;
          float xx = (uu - mb) / ma_safe;
          float x1c = metal::clamp(xx, -1.0f, 1.0f);
          float3 v1 = xa1 + sv1 * x1c;
          float3 dfaa = v2 - v1;
          float dlk = metal::sqrt(g_dot3(dfaa, dfaa));
          float3 nrmv = dlk == 0.0f ? float3(1.0f, 0.0f, 0.0f) : dfaa / dlk;
          float dcl = dlk - (r1s + r2s);
          if (dcl <= mrg) {{
            cdist[cnt] = dcl; cpos[cnt] = v1 + nrmv * (r1s + 0.5f * dcl); cnor[cnt] = nrmv;
            cnt++;
          }}
        }}
        if (cnt < 2) {{
          float3 v2 = xa2 - sv2;
          float xx = (uu + mb) / ma_safe;
          float x1c = metal::clamp(xx, -1.0f, 1.0f);
          float3 v1 = xa1 + sv1 * x1c;
          float3 dfaa = v2 - v1;
          float dlk = metal::sqrt(g_dot3(dfaa, dfaa));
          float3 nrmv = dlk == 0.0f ? float3(1.0f, 0.0f, 0.0f) : dfaa / dlk;
          float dcl = dlk - (r1s + r2s);
          if (dcl <= mrg) {{
            cdist[cnt] = dcl; cpos[cnt] = v1 + nrmv * (r1s + 0.5f * dcl); cnor[cnt] = nrmv;
            cnt++;
          }}
        }}
      }}
      for (int i = 0; i < cnt; ++i) {{
        ds[i] = cdist[i]; psd[i] = cpos[i];
        g_make_frame(cnor[i], frms[i]);
      }}
    }} else if (op == 5) {{
      // plane (g1) x convex mesh (g2): port of warp plane_convex (graph climb
      // or exhaustive), mesh vertex/graph tables indexed by per-pair offsets
      const float huge = 1e6f;
      float3 pnrm = float3(gm[g1 * 9 + 2], gm[g1 * 9 + 5], gm[g1 * 9 + 8]);
      const thread float* mr = &gm[g2 * 9];
      float3 dv = xa1 - xa2;
      float3 pl = float3(
        mr[0] * dv.x + mr[3] * dv.y + mr[6] * dv.z,
        mr[1] * dv.x + mr[4] * dv.y + mr[7] * dv.z,
        mr[2] * dv.x + mr[5] * dv.y + mr[8] * dv.z);
      float3 nn = float3(
        mr[0] * pnrm.x + mr[3] * pnrm.y + mr[6] * pnrm.z,
        mr[1] * pnrm.x + mr[4] * pnrm.y + mr[7] * pnrm.z,
        mr[2] * pnrm.x + mr[5] * pnrm.y + mr[8] * pnrm.z);
      int vadr = pair_vadr[p];
      int gadr = pair_gadr[p];
      // graph offsets stride by the hull's vertex count (mesh_graph[graphadr])
      int vnum = (pair_usegraph[p] != 0) ? mesh_graph[gadr] : pair_vertnum[p];
      // support point: deepest mesh vertex (graph climb, else exhaustive),
      // then MuJoCo's mjc_PlaneConvex manifold: the max-area quad of the face
      // incident to the deepest vertex whose normal is most anti-aligned with
      // the plane normal, anchored at the deepest vertex

      int lv = -1;
      float max_support = -huge;

      if (pair_usegraph[p] == 0) {{
        for (int i = 0; i < vnum; ++i) {{
          float sup = g_dot3(pl - G_MESH_VERT(vadr, i), nn);
          if (sup > max_support) {{ max_support = sup; lv = i; }}
        }}
      }} else {{
        int prev = -1; int imax = 0;
        while (true) {{
          prev = imax;
          int ii = mesh_graph[gadr + 2 + imax];
          while (mesh_graph[gadr + 2 + 2 * vnum + ii] >= 0) {{
            int subidx = mesh_graph[gadr + 2 + 2 * vnum + ii];
            float sup = g_dot3(pl - G_MESH_VERT(vadr, mesh_graph[gadr + 2 + vnum + subidx]), nn);
            if (sup > max_support) {{ max_support = sup; imax = subidx; }}
            ii += 1;
          }}
          if (imax == prev) break;
        }}
        lv = mesh_graph[gadr + 2 + vnum + imax];
      }}

      if (lv < 0 || max_support <= -margin_c) continue;

      float d0 = -max_support;
      g_make_frame(pnrm, frms[0]);
      ds[0] = d0;
      psd[0] = (xa2 + g_mv(mr, G_MESH_VERT(vadr, lv))) - 0.5f * d0 * pnrm;
      int nc = 1;

      if (pair_polyadr[p] >= 0) {{
        int pmapadr = mesh_polymapadr[vadr + lv];
        int pmapnum = mesh_polymapnum[vadr + lv];
        int best_poly = -1;
        float best_dot = 1.0f;

        for (int i = 0; i < pmapnum; ++i) {{
          int pidx = mesh_polymap[pmapadr + i];
          int pn_adr = (pair_polyadr[p] + pidx) * 3;
          float ndot = mesh_polynormal[pn_adr + 0] * nn.x + mesh_polynormal[pn_adr + 1] * nn.y + mesh_polynormal[pn_adr + 2] * nn.z;
          if (ndot < best_dot) {{ best_dot = ndot; best_poly = pidx; }}
        }}

        if (best_poly >= 0) {{
          int fvadr = mesh_polyvertadr[pair_polyadr[p] + best_poly];
          int fvnum = mesh_polyvertnum[pair_polyadr[p] + best_poly];
          int a = 0;

          for (int i = 0; i < fvnum; ++i) {{
            if (mesh_polyvert[fvadr + i] == lv) {{ a = i; break; }}
          }}

          int ia = a, ib = (a + 1) % fvnum, ic = (a + 2) % fvnum, idd = (a + 3) % fvnum;
          int nf = fvnum <= 4 ? fvnum : 4;

          if (fvnum > 4) {{
            float m = g_area4(G_MESH_VERT(vadr, mesh_polyvert[fvadr + ia]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + ib]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + ic]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + idd]));
            while (true) {{
              int dn = (idd + 1) % fvnum;
              float mn = g_area4(G_MESH_VERT(vadr, mesh_polyvert[fvadr + ia]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + ib]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + ic]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + dn]));
              if (mn <= m) break;
              idd = dn; m = mn;
              while (true) {{
                int cn = (ic + 1) % fvnum;
                mn = g_area4(G_MESH_VERT(vadr, mesh_polyvert[fvadr + ia]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + ib]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + cn]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + idd]));
                if (mn <= m) break;
                ic = cn; m = mn;
              }}
              while (true) {{
                int bn = (ib + 1) % fvnum;
                mn = g_area4(G_MESH_VERT(vadr, mesh_polyvert[fvadr + ia]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + bn]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + ic]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + idd]));
                if (mn <= m) break;
                ib = bn; m = mn;
              }}
            }}
          }}

          for (int i = 1; i < nf && nc < 4; ++i) {{
            int fj = (i == 1) ? ib : ((i == 2) ? ic : idd);
            float3 wp = xa2 + g_mv(mr, G_MESH_VERT(vadr, mesh_polyvert[fvadr + fj]));
            float vdist = g_dot3(pnrm, wp - xa1);
            if (vdist > margin_c) continue;
            if (g_dot3(pnrm, wp - xa2) > 0.0f) continue;
            g_make_frame(pnrm, frms[nc]);
            ds[nc] = vdist;
            psd[nc] = wp - 0.5f * vdist * pnrm;
            nc += 1;
          }}
        }}
      }}

      npts = nc;
    }} else if (op == 7) {{
      // plane (g1) x box (g2): the box face most anti-aligned with the plane
      // normal; keep its corners inside the margin (up to 4 points).
      float3 pnrm = float3(gm[g1 * 9 + 2], gm[g1 * 9 + 5], gm[g1 * 9 + 8]);
      const thread float* mr = &gm[g2 * 9];
      float3 dv = xa1 - xa2;
      float3 nn = float3(
        mr[0] * pnrm.x + mr[3] * pnrm.y + mr[6] * pnrm.z,
        mr[1] * pnrm.x + mr[4] * pnrm.y + mr[7] * pnrm.z,
        mr[2] * pnrm.x + mr[5] * pnrm.y + mr[8] * pnrm.z);
      float3 hs = float3(geom_size[g2 * 3 + 0], geom_size[g2 * 3 + 1], geom_size[g2 * 3 + 2]);
      float ax = metal::abs(nn.x), ay = metal::abs(nn.y), az = metal::abs(nn.z);
      int face_axis = 0;
      float amax = ax;
      if (ay > amax) {{ face_axis = 1; amax = ay; }}
      if (az > amax) {{ face_axis = 2; amax = az; }}
      float nface = face_axis == 0 ? nn.x : (face_axis == 1 ? nn.y : nn.z);
      float fsgn = nface > 0.0f ? -1.0f : 1.0f;
      int nc = 0;
      for (int i = 0; i < 8; ++i) {{
        float3 v = float3(
          ((i & 1) != 0 ? 1.0f : -1.0f) * hs.x,
          ((i & 2) != 0 ? 1.0f : -1.0f) * hs.y,
          ((i & 4) != 0 ? 1.0f : -1.0f) * hs.z);
        float vface = face_axis == 0 ? v.x : (face_axis == 1 ? v.y : v.z);
        float hface = face_axis == 0 ? hs.x : (face_axis == 1 ? hs.y : hs.z);
        if (vface != fsgn * hface) continue;
        float3 wp = xa2 + g_mv(mr, v);
        float d = g_dot3(pnrm, wp - xa1);
        if (d > margin_c) continue;
        g_make_frame(pnrm, frms[nc]);
        ds[nc] = d;
        psd[nc] = wp - 0.5f * d * pnrm;
        nc += 1;
        if (nc >= 4) break;
      }}
      npts = nc;
    }} else if (op == 8 || op == 9) {{
      // capsule/sphere (g1) x box (g2): alternating projection of the segment
      // onto the box, then one point at the capsule surface.
      const thread float* mr = &gm[g2 * 9];
      float3 ax1 = float3(gm[g1 * 9 + 2], gm[g1 * 9 + 5], gm[g1 * 9 + 8]);
      float3 dv = xa1 - xa2;
      float3 al = float3(
        mr[0] * dv.x + mr[3] * dv.y + mr[6] * dv.z,
        mr[1] * dv.x + mr[4] * dv.y + mr[7] * dv.z,
        mr[2] * dv.x + mr[5] * dv.y + mr[8] * dv.z);
      float3 av = float3(
        mr[0] * ax1.x + mr[3] * ax1.y + mr[6] * ax1.z,
        mr[1] * ax1.x + mr[4] * ax1.y + mr[7] * ax1.z,
        mr[2] * ax1.x + mr[5] * ax1.y + mr[8] * ax1.z);
      float3 hs = float3(geom_size[g2 * 3 + 0], geom_size[g2 * 3 + 1], geom_size[g2 * 3 + 2]);
      float hl = (op == 8) ? hl1 : 0.0f;
      float3 a0 = al - av * hl;
      float3 a1p = al + av * hl;
      float3 ab = a1p - a0;
      float3 p = 0.5f * (a0 + a1p);
      for (int it = 0; it < 6; ++it) {{
        float3 q = float3(
          metal::clamp(p.x, -hs.x, hs.x),
          metal::clamp(p.y, -hs.y, hs.y),
          metal::clamp(p.z, -hs.z, hs.z));
        float t = g_dot3(q - a0, ab) / (g_dot3(ab, ab) + 1e-9f);
        t = metal::clamp(t, 0.0f, 1.0f);
        p = a0 + t * ab;
      }}
      float3 q = float3(
        metal::clamp(p.x, -hs.x, hs.x),
        metal::clamp(p.y, -hs.y, hs.y),
        metal::clamp(p.z, -hs.z, hs.z));
      float3 dloc = q - p;
      float dl = metal::sqrt(g_dot3(dloc, dloc));
      float3 nl = float3(0.0f, 0.0f, 1.0f);
      float d = 0.0f;
      float cpoff = 0.0f;
      if (dl > 1e-6f) {{
        nl = dloc / dl;
        d = dl - r1s;
        cpoff = r1s + 0.5f * d;
      }} else {{
        // segment point inside the box: push out through the nearest face
        float dx = hs.x - metal::abs(p.x);
        float dy = hs.y - metal::abs(p.y);
        float dz = hs.z - metal::abs(p.z);
        float depth = dx;
        nl = float3(p.x >= 0.0f ? 1.0f : -1.0f, 0.0f, 0.0f);
        if (dy < depth) {{ depth = dy; nl = float3(0.0f, p.y >= 0.0f ? 1.0f : -1.0f, 0.0f); }}
        if (dz < depth) {{ depth = dz; nl = float3(0.0f, 0.0f, p.z >= 0.0f ? 1.0f : -1.0f); }}
        d = -(depth + r1s);
        cpoff = 0.5f * (r1s + depth);
      }}
      float3 nw = g_mv(mr, nl);
      float3 pw = xa2 + g_mv(mr, p);
      ds[0] = d;
      psd[0] = pw + nw * cpoff;
      g_make_frame(nw, frms[0]);
      npts = 1;
    }}
{sdf_branch}

    float fric[5];
    for (int k = 0; k < 5; ++k) fric[k] = pair_friction[p * 5 + k];
    float invw = pair_invw[p];
    int nd = pair_ndim[p];
    int b1 = pair_body1[p];
    int b2 = pair_body2[p];
    int rt1 = body_rootid[b1];
    int rt2 = body_rootid[b2];
    float3 com1 = float3(subcom[rt1 * 3 + 0], subcom[rt1 * 3 + 1], subcom[rt1 * 3 + 2]);
    float3 com2 = float3(subcom[rt2 * 3 + 0], subcom[rt2 * 3 + 1], subcom[rt2 * 3 + 2]);

    int pct = 0;
    for (int i = 0; i < npts; ++i) {{
      float pos_c = ds[i] - margin_c;
      if (pos_c >= 0.0f) continue;
      if (rowidx + nd > {RC}) {{ ovr = 1; break; }}
      for (int dim = 0; dim < nd; ++dim) {{
{pt_meta}
      }}
      thread float kb[3];
      g_kbimp(&pair_solref[p * 2], &pair_solimp[p * 5], pos_c, timestep, kb);
      float Dv = 1.0f / metal::max(invw * (1.0f - kb[2]) / kb[2], 1e-15f);
      float3 cpt = psd[i];
      float3 off1 = cpt - com1;
      float3 off2 = cpt - com2;
      const thread float* frmi = frms[i];
      float qv[10];
      for (int dim = 0; dim < nd; ++dim) qv[dim] = 0.0f;
{pt_open}      for (int dof = 0; dof < {NV}; ++dof) {{
        int a1 = dof_anc[b1 * {NV} + dof];
        int a2 = dof_anc[b2 * {NV} + dof];
        if ((a1 | a2) == 0) continue;
        const thread float* cdof6 = &cdof[dof * 6];
        float3 ang = float3(cdof6[0], cdof6[1], cdof6[2]);
        float3 lin = float3(cdof6[3], cdof6[4], cdof6[5]);
        float3 jp1 = a1 != 0 ? lin + g_cross(ang, off1) : float3(0.0f);
        float3 jp2 = a2 != 0 ? lin + g_cross(ang, off2) : float3(0.0f);
        float3 jpd = jp2 - jp1;
        float3 jrd = (a2 != 0 ? ang : float3(0.0f)) - (a1 != 0 ? ang : float3(0.0f));
        float base0 = g_dot3(jpd, float3(frmi[0], frmi[1], frmi[2]));
        float e1 = (nd > 1) ? g_dot3(jpd, float3(frmi[3], frmi[4], frmi[5])) : 0.0f;
        float e2 = (nd > 2) ? g_dot3(jpd, float3(frmi[6], frmi[7], frmi[8])) : 0.0f;
        float e3 = (nd > 4) ? g_dot3(jrd, float3(frmi[0], frmi[1], frmi[2])) : 0.0f;
        float e4 = (nd > 6) ? g_dot3(jrd, float3(frmi[3], frmi[4], frmi[5])) : 0.0f;
        float e5 = (nd > 8) ? g_dot3(jrd, float3(frmi[6], frmi[7], frmi[8])) : 0.0f;
        for (int dim = 0; dim < nd; ++dim) {{
          int dimd2 = dim / 2 + 1;
          float fri = fric[dimd2 - 1];
          float sgnd = fri * (1.0f - 2.0f * (float)(dim & 1));
          float extra = 0.0f;
          if (dimd2 == 1) extra = e1;
          else if (dimd2 == 2) extra = e2;
          else if (dimd2 == 3) extra = e3;
          else if (dimd2 == 4) extra = e4;
          else extra = e5;
          float val = base0 + (nd > 1 ? sgnd * extra : 0.0f);
{pt_val}
          qv[dim] += val * v[dof];
        }}
{pt_close}      }}
      for (int dim = 0; dim < nd; ++dim) {{
        Dw[rowidx + dim] = Dv;
        arefw[rowidx + dim] = -kb[0] * kb[2] * pos_c - kb[1] * qv[dim];
      }}
      rowidx += nd;
      conct += 1;
      pct += 1;
    }}
{kin_pconct_write}
  }}

  nefc_out[w] = rowidx;
  ncon_out[w] = conct;
  overflow_out[w] = ovr;
"""
  for name, off in sorted((adr_s or {}).items(), key=lambda x: -len(x[0])):
    body = body.replace(f"{name}[", f"mbs[{off} + ")
  for name, off in sorted(adr_f.items(), key=lambda x: -len(x[0])):
    body = body.replace(f"{name}[", f"mbf[mbf_w + {off} + ")
  for name, off in sorted(adr_i.items(), key=lambda x: -len(x[0])):
    body = body.replace(f"{name}[", f"mif[{off} + ")
  return body, _MSL_HELPERS + _MSL_SDF


# --------------------------------------------------------------------- K2 solve+integrate
def solve_source(t: dict, adr_i: dict[str, int] | None = None, packed_m: bool = False, tree: bool = False) -> tuple[str, str]:
  """K2 source. Templates: NJNT NQ NV RC MS ITER LSITER WARMSTART EULERDAMP NCH RCH.

  `packed_m=True` consumes the ancestor-chain mass matrix (`NV * NCH` floats,
  `dof_pad`/`rev_dof` index tables) and applies it by walking the chain plus its
  transpose instead of a dense `NV * NV` block.

  `tree=True` factorizes the packed solver Hessian with the tree LDL^T
  (`g_tree_chol_packed`) instead of dense Cholesky.  Valid when every active
  constraint row is supported on one root-to-leaf dof chain, which keeps H
  tree-sparse; a row that couples two branches would be silently ignored, so
  callers must gate this on the model.
  """
  NJ, NQ, NV = t["NJNT"], t["NQ"], t["NV"]
  RC, ITER, LSITER = t["RC"], t["ITER"], t["LSITER"]
  MS = t["MS"]
  WS = t["WARMSTART"]
  ED = t["EULERDAMP"]
  NCH, RCH = t["NCH"], t["RCH"]

  # packed-M fragments (the dense path keeps the original inline code verbatim)
  m_load = (
    f"""
  // packed mass matrix: row i holds its ancestor chain (dof_pad), self first
  thread float M[{NV} * {NCH}];
  for (int i = 0; i < {NV} * {NCH}; ++i) M[i] = M_in[w * {NV} * {NCH} + i];
"""
    if packed_m
    else f"""
  thread float M[{NV} * {NV}];
  for (int i = 0; i < {NV} * {NV}; ++i) M[i] = M_in[w * {NV} * {NV} + i];
"""
  )

  def _matvec(vec: str, out: str, ind: str) -> str:
    """`out = M * vec` in the packed layout: row chain, then its transpose."""
    return (
      f"{ind}for (int i = 0; i < {NV}; ++i) {{\n"
      + f"{ind}  float ss = 0.0f;\n"
      + f"{ind}  for (int c = 0; c < {NCH}; ++c) {{ int j = dof_pad[i * {NCH} + c]; if (j < 0) break; ss += M[i * {NCH} + c] * {vec}[j]; }}\n"
      + f"{ind}  for (int t = 0; t < {RCH}; ++t) {{ int e = rev_dof[i * {RCH} + t]; if (e < 0) break; ss += M[(e >> 8) * {NCH} + (e & 255)] * {vec}[e >> 8]; }}\n"
      + f"{ind}  {out}[i] = ss;\n"
      + f"{ind}}}\n"
    )

  def _h_init_flat(ind: str) -> str:
    """`h = M` packed, statement-per-line form (used outside the REBUILD macro)."""
    return (
      f"{ind}for (int i = 0; i < {NV}; ++i) for (int j = 0; j <= i; ++j) h[i * {NV} + j] = 0.0f;\n"
      + f"{ind}for (int i = 0; i < {NV}; ++i) {{\n"
      + f"{ind}  for (int c = 0; c < {NCH}; ++c) {{ int j = dof_pad[i * {NCH} + c]; if (j < 0) break; h[i * {NV} + j] = M[i * {NCH} + c]; }}\n"
      + f"{ind}}}\n"
    )

  body = f"""
  int w = (int)thread_position_in_grid.x;
  if (w >= nworld_buf[0]) return;

  const float dt = opt_buf[0];
  const float tol = opt_buf[1];
  const float meaninertia = opt_buf[2];
  const float ls_tol = opt_buf[3];
{m_load}
  thread float smooth[{NV}];
  for (int i = 0; i < {NV}; ++i) smooth[i] = smooth_in[w * {NV} + i];
  int nefc = nefc_in[w];
  if (nefc > {RC}) nefc = {RC};

  thread float acc[{NV}];
  thread float h[{NV} * {NV}];
  int nit = 0;

  if (nefc == 0) {{
    for (int i = 0; i < {NV} * {NV}; ++i) h[i] = M[i];
    g_chol_inplace(h, {NV});
    g_chol_solve_fact(h, smooth, acc, {NV});
    for (int d = 0; d < {NV}; ++d) {{
      warm_out[w * {NV} + d] = acc[d];
      qacc_out[w * {NV} + d] = acc[d];
    }}
    if ({ED} != 0) {{
      for (int i = 0; i < {NV} * {NV}; ++i) h[i] = M[i];
      for (int i = 0; i < {NV}; ++i) h[i * {NV} + i] += dt * dof_damping[i];
      g_chol_inplace(h, {NV});
      g_chol_solve_fact(h, smooth, acc, {NV});
    }}
  }} else {{
    if ({WS} != 0) {{
      for (int i = 0; i < {NV}; ++i) acc[i] = warm_in[w * {NV} + i];
    }} else {{
      for (int i = 0; i < {NV} * {NV}; ++i) h[i] = M[i];
      g_chol_inplace(h, {NV});
      g_chol_solve_fact(h, smooth, acc, {NV});
    }}

    // hoist per-row state (constant across the Newton iterations)
    thread float Dd[{RC}];
    thread float fld[{RC}];
    thread float Jaref[{RC}];
    for (int r = 0; r < nefc; ++r) {{
      Dd[r] = D_in[w * {RC} + r];
      fld[r] = fl_in[w * {RC} + r];
      int meta = jmeta_in[w * {RC} + r];
      int num = sup_num[meta];
      int base = meta * {MS};
      float ss = 0.0f;
      // direct index: small inputs may be in the constant address space
      for (int k = 0; k < num; ++k) ss += J_in[((long)w * {RC} + r) * {MS} + k] * acc[sup_dofs[base + k]];
      Jaref[r] = ss - aref_in[w * {RC} + r];
    }}
    thread float Ma[{NV}];
    for (int i = 0; i < {NV}; ++i) {{
      float ss = 0.0f;
      for (int j = 0; j < {NV}; ++j) ss += M[i * {NV} + j] * acc[j];
      Ma[i] = ss;
    }}

    // row state (force + quadratic-active flag)
    thread float force[{RC}];
    thread float squad[{RC}];
    for (int r = 0; r < nefc; ++r) {{
      float c2, g2, h2;
      g_row_cost(Jaref[r], Dd[r], fld[r], &c2, &g2, &h2);
      force[r] = -g2;
      squad[r] = (h2 > 0.0f) ? 1.0f : 0.0f;
    }}

    thread float qc[{NV}];
    thread float grad[{NV}];
    for (int i = 0; i < {NV}; ++i) qc[i] = 0.0f;

    // lower-triangle Hessian rebuild (h is never read above the diagonal); deferred
    // past the convergence check so a converged last Newton iteration skips it;
    // dofs ascend within each support, so di >= dj keeps the lower triangle
#define REBUILD_LH() \\
    {{ \\
      for (int i = 0; i < {NV}; ++i) \\
        for (int j = 0; j <= i; ++j) h[i * {NV} + j] = M[i * {NV} + j]; \\
      for (int r = 0; r < nefc; ++r) {{ \\
        float dqr = squad[r] * Dd[r]; \\
        if (dqr == 0.0f) continue; \\
        int meta = jmeta_in[w * {RC} + r]; \\
        int num = sup_num[meta]; \\
        int base = meta * {MS}; \\
        const long jb = ((long)w * {RC} + r) * {MS}; \\
        for (int i = 0; i < num; ++i) {{ \\
          float dq2 = dqr * J_in[jb + i]; \\
          if (dq2 == 0.0f) continue; \\
          int di = sup_dofs[base + i]; \\
          for (int j = 0; j <= i; ++j) h[di * {NV} + sup_dofs[base + j]] += dq2 * J_in[jb + j]; \\
        }} \\
      }} \\
    }}
    REBUILD_LH();
    g_chol_inplace(h, {NV});
    for (int r = 0; r < nefc; ++r) {{
      int meta = jmeta_in[w * {RC} + r];
      float fr = force[r];
      for (int k = 0; k < sup_num[meta]; ++k) {{
        int d = sup_dofs[meta * {MS} + k];
        qc[d] += fr * J_in[((long)w * {RC} + r) * {MS} + k];
      }}
    }}
    for (int i = 0; i < {NV}; ++i) grad[i] = Ma[i] - smooth[i] - qc[i];

    int done = 0;
    thread float search[{NV}];
    thread float mv[{NV}];
    thread float jv[{RC}];
    for (int it = 0; it < {ITER}; ++it) {{
      nit = it + 1;
      thread float neggrad[{NV}];
      for (int i = 0; i < {NV}; ++i) neggrad[i] = -grad[i];
      g_chol_solve_fact(h, neggrad, search, {NV});

      for (int i = 0; i < {NV}; ++i) {{
        float sss = 0.0f;
        for (int j = 0; j < {NV}; ++j) sss += M[i * {NV} + j] * search[j];
        mv[i] = sss;
      }}
      float newton_dec = 0.0f;
      for (int i = 0; i < {NV}; ++i) newton_dec -= grad[i] * search[i];
      for (int r = 0; r < nefc; ++r) {{
        int meta = jmeta_in[w * {RC} + r];
        int num = sup_num[meta];
        int base = meta * {MS};
        float ssr = 0.0f;
        for (int k = 0; k < num; ++k) ssr += J_in[((long)w * {RC} + r) * {MS} + k] * search[sup_dofs[base + k]];
        jv[r] = ssr;
      }}

      float g_sm0 = 0.0f;
      for (int i = 0; i < {NV}; ++i) g_sm0 += (Ma[i] - smooth[i]) * search[i];
      float hs_pre = 0.0f;
      for (int i = 0; i < {NV}; ++i) hs_pre += search[i] * mv[i];

#define PHI(alpha, pc, pg, phs) \\
      {{ \\
        float arv = alpha; \\
        float cc = arv * g_sm0 + 0.5f * arv * arv * hs_pre; \\
        float gg = g_sm0 + arv * hs_pre; \\
        float hh = hs_pre; \\
        for (int r = 0; r < nefc; ++r) {{ \\
          float c2r, g2r, h2r; \\
          g_row_cost_shifted(Jaref[r], arv * jv[r], Dd[r], fld[r], &c2r, &g2r, &h2r); \\
          cc += c2r; \\
          gg += g2r * jv[r]; \\
          hh += h2r * jv[r] * jv[r]; \\
        }} \\
        *pc = cc; *pg = gg; *phs = hh; \\
      }}

#define PHI3(a0, a1, a2, c0p, g0p, h0p, c1p, g1p, h1p, c2p, g2p, h2p) \\
      {{ \\
        float av0 = a0, av1 = a1, av2 = a2; \\
        float cc0 = av0 * g_sm0 + 0.5f * av0 * av0 * hs_pre; \\
        float gg0 = g_sm0 + av0 * hs_pre; \\
        float hh0 = hs_pre; \\
        float cc1 = av1 * g_sm0 + 0.5f * av1 * av1 * hs_pre; \\
        float gg1 = g_sm0 + av1 * hs_pre; \\
        float hh1 = hs_pre; \\
        float cc2 = av2 * g_sm0 + 0.5f * av2 * av2 * hs_pre; \\
        float gg2 = g_sm0 + av2 * hs_pre; \\
        float hh2 = hs_pre; \\
        for (int r = 0; r < nefc; ++r) {{ \\
          float jar = Jaref[r], jvr = jv[r], ddr = Dd[r], flr = fld[r]; \\
          float jvr2 = jvr * jvr; \\
          float c2r, g2r, h2r; \\
          g_row_cost_shifted(jar, av0 * jvr, ddr, flr, &c2r, &g2r, &h2r); \\
          cc0 += c2r; gg0 += g2r * jvr; hh0 += h2r * jvr2; \\
          g_row_cost_shifted(jar, av1 * jvr, ddr, flr, &c2r, &g2r, &h2r); \\
          cc1 += c2r; gg1 += g2r * jvr; hh1 += h2r * jvr2; \\
          g_row_cost_shifted(jar, av2 * jvr, ddr, flr, &c2r, &g2r, &h2r); \\
          cc2 += c2r; gg2 += g2r * jvr; hh2 += h2r * jvr2; \\
        }} \\
        *c0p = cc0; *g0p = gg0; *h0p = hh0; \\
        *c1p = cc1; *g1p = gg1; *h1p = hh1; \\
        *c2p = cc2; *g2p = gg2; *h2p = hh2; \\
      }}

      const float c0 = 0.0f;
      float g0 = g_sm0;
      float hs0 = hs_pre;
      for (int r = 0; r < nefc; ++r) {{
        float jvr = jv[r];
        g0 -= force[r] * jvr;
        hs0 += squad[r] * Dd[r] * jvr * jvr;
      }}

      // warp-iterative line search (costs compared against c0 = shifted cost 0)
      float snorm = 0.0f;
      for (int i = 0; i < {NV}; ++i) snorm += search[i] * search[i];
      snorm = metal::sqrt(snorm);
      float gtol = metal::max(tol * ls_tol * snorm * (meaninertia * (float){NV}), 1e-6f);

      float lo_alpha_in = -g0 / metal::max(hs0, 1e-30f);
      float ic, ig, ih;
      PHI(lo_alpha_in, &ic, &ig, &ih);

      float al = 0.0f;
      float improvement = 0.0f;
      if (metal::abs(ig) < gtol && ic < c0) {{
        al = lo_alpha_in;
        improvement = c0 - ic;
      }} else {{
        int lo_less = ig < g0;
        float loc = lo_less ? ic : c0;
        float log_ = lo_less ? ig : g0;
        float loh = lo_less ? ih : hs0;
        float loa = lo_less ? lo_alpha_in : 0.0f;
        float hic = lo_less ? c0 : ic;
        float hig = lo_less ? g0 : ig;
        float hih = lo_less ? hs0 : ih;
        float hia = lo_less ? 0.0f : lo_alpha_in;
        for (int lsi = 0; lsi < {LSITER}; ++lsi) {{
          float lna = loa - log_ / metal::max(loh, 1e-30f);
          float hna = hia - hig / metal::max(hih, 1e-30f);
          float mna = 0.5f * (loa + hia);
          float lnc, lng, lnh, hnc, hng, hnh, mnc, mng, mnh;
          PHI3(lna, hna, mna, &lnc, &lng, &lnh, &hnc, &hng, &hnh, &mnc, &mng, &mnh);
          int conv_lo = (metal::abs(lng) < gtol) & (lnc < c0);
          int conv_hi = (metal::abs(hng) < gtol) & (hnc < c0);
          int conv_mid = (metal::abs(mng) < gtol) & (mnc < c0);
          int converged = conv_lo | conv_hi | conv_mid;
          int swap_lo = 0;
          int swap_hi = 0;
          if (converged != 0) {{
            float bcp = 1e30f; float bcd = 0.0f; float bch = 0.0f; float bca = 0.0f;
            if (conv_lo && lnc < bcp) {{ bcp = lnc; bcd = lng; bch = lnh; bca = lna; }}
            if (conv_hi && hnc < bcp) {{ bcp = hnc; bcd = hng; bch = hnh; bca = hna; }}
            if (conv_mid && mnc < bcp) {{ bcp = mnc; bcd = mng; bch = mnh; bca = mna; }}
            loc = bcp; log_ = bcd; loh = bch; loa = bca;
            hic = bcp; hig = bcd; hih = bch; hia = bca;
          }} else {{
            int s1 = ((log_ < lng && lng < 0.0f) || (log_ > lng && lng > 0.0f)) ? 1 : 0;
            if (s1) {{ loc = lnc; log_ = lng; loh = lnh; loa = lna; }}
            int s2 = ((log_ < mng && mng < 0.0f) || (log_ > mng && mng > 0.0f)) ? 1 : 0;
            if (s2) {{ loc = mnc; log_ = mng; loh = mnh; loa = mna; }}
            int s3 = ((log_ < hng && hng < 0.0f) || (log_ > hng && hng > 0.0f)) ? 1 : 0;
            if (s3) {{ loc = hnc; log_ = hng; loh = hnh; loa = hna; }}
            swap_lo = s1 | s2 | s3;
            int t1 = (((hig < hng && hng < 0.0f) || (hig > hng && hng > 0.0f)) || (hig < 0.0f && hng > 0.0f)) ? 1 : 0;
            if (t1) {{ hic = hnc; hig = hng; hih = hnh; hia = hna; }}
            int t2 = ((hig < mng && mng < 0.0f) || (hig > mng && mng > 0.0f)) ? 1 : 0;
            if (t2) {{ hic = mnc; hig = mng; hih = mnh; hia = mna; }}
            int t3 = ((hig < lng && lng < 0.0f) || (hig > lng && lng > 0.0f)) ? 1 : 0;
            if (t3) {{ hic = lnc; hig = lng; hih = lnh; hia = lna; }}
            swap_hi = t1 | t2 | t3;
          }}
          int ls_done = (converged != 0)
            | ((swap_lo | swap_hi) == 0 ? 1 : 0)
            | ((loc < c0 && log_ < 0.0f && log_ > -gtol) ? 1 : 0)
            | ((hic < c0 && hig > 0.0f && hig < gtol) ? 1 : 0);
          int improved = (loc < c0) | (hic < c0);
          int lo_better = loc < hic;
          float ba = lo_better ? loa : hia;
          float bdd = lo_better ? loc : hic;
          if (improved != 0) {{
            al = ba;
            improvement = c0 - bdd;
          }}
          if (ls_done != 0) break;
        }}
      }}
      if (done) al = 0.0f;

      for (int i = 0; i < {NV}; ++i) acc[i] += al * search[i];
      for (int i = 0; i < {NV}; ++i) Ma[i] += al * mv[i];
      for (int r = 0; r < nefc; ++r) Jaref[r] += al * jv[r];

      int squad_changed = 0;
      for (int r = 0; r < nefc; ++r) {{
        float c2, g2, h2;
        g_row_cost(Jaref[r], Dd[r], fld[r], &c2, &g2, &h2);
        force[r] = -g2;
        float new_sq = (h2 > 0.0f) ? 1.0f : 0.0f;
        if (new_sq != squad[r]) squad_changed = 1;
        squad[r] = new_sq;
      }}
      for (int i = 0; i < {NV}; ++i) qc[i] = 0.0f;
      for (int r = 0; r < nefc; ++r) {{
        int meta = jmeta_in[w * {RC} + r];
        float fr = force[r];
        for (int k = 0; k < sup_num[meta]; ++k) {{
          int d = sup_dofs[meta * {MS} + k];
          qc[d] += fr * J_in[((long)w * {RC} + r) * {MS} + k];
        }}
      }}
      float grad_dot = 0.0f;
      for (int i = 0; i < {NV}; ++i) {{
        grad[i] = Ma[i] - smooth[i] - qc[i];
        grad_dot += grad[i] * grad[i];
      }}
      float rescale = meaninertia * (float){NV};
      int newly_done = (al == 0.0f)
        | ((improvement / rescale < tol) ? 1 : 0)
        | ((metal::sqrt(grad_dot) / rescale < tol) ? 1 : 0)
        | ((0.5f * newton_dec / rescale < tol) ? 1 : 0);
      done = done | newly_done;
      if (done != 0) break;
      if (squad_changed != 0) {{
        REBUILD_LH();
        g_chol_inplace(h, {NV});
      }}
    }}

    for (int d = 0; d < {NV}; ++d) {{
      warm_out[w * {NV} + d] = acc[d];
      qacc_out[w * {NV} + d] = acc[d];
    }}

    if ({ED} != 0) {{
      float Ma2[{NV}];
      for (int i = 0; i < {NV}; ++i) {{
        float sss = 0.0f;
        for (int j = 0; j < {NV}; ++j) sss += M[i * {NV} + j] * acc[j];
        Ma2[i] = sss;
      }}
      for (int i = 0; i < {NV} * {NV}; ++i) h[i] = M[i];
      for (int i = 0; i < {NV}; ++i) h[i * {NV} + i] += dt * dof_damping[i];
      g_chol_inplace(h, {NV});
      for (int i = 0; i < {NV}; ++i) acc[i] = 0.0f;
      g_chol_solve_fact(h, Ma2, acc, {NV});
    }}
  }}

  thread float qpos[{NQ}];
  for (int k = 0; k < {NQ}; ++k) qpos[k] = qpos_in[w * {NQ} + k];
  thread float qvel[{NV}];
  for (int d = 0; d < {NV}; ++d) qvel[d] = qvel_in[w * {NV} + d] + dt * acc[d];

  for (int j = 0; j < {NJ}; ++j) {{  // advance positions (jtype: 0 free, 2 slide, 3 hinge)
    int jt = jnt_type[j];
    int qa = jnt_qposadr[j];
    int dof = jnt_dofadr[j];
    if (jt == 0) {{
      qpos[qa + 0] += dt * qvel[dof + 0];
      qpos[qa + 1] += dt * qvel[dof + 1];
      qpos[qa + 2] += dt * qvel[dof + 2];
      float4 quat = g_normalize4(float4(qpos[qa + 3], qpos[qa + 4], qpos[qa + 5], qpos[qa + 6]));
      float ax3 = dt * qvel[dof + 3];
      float ay3 = dt * qvel[dof + 4];
      float az3 = dt * qvel[dof + 5];
      float nrm = metal::sqrt(ax3 * ax3 + ay3 * ay3 + az3 * az3);
      float3 axis = nrm > 0.0f ? float3(ax3, ay3, az3) / nrm : float3(1.0f, 0.0f, 0.0f);
      float halfang = 0.5f * nrm;
      float4 qr = float4(metal::cos(halfang), axis * metal::sin(halfang));
      float4 resv = g_qmul(quat, qr);
      resv = g_normalize4(resv);
      qpos[qa + 3] = resv.x; qpos[qa + 4] = resv.y; qpos[qa + 5] = resv.z; qpos[qa + 6] = resv.w;
    }} else if (jt == 2 || jt == 3) {{
      qpos[qa] += dt * qvel[dof];
    }}
  }}

  for (int k = 0; k < {NQ}; ++k) qpos_out[w * {NQ} + k] = qpos[k];
  for (int d = 0; d < {NV}; ++d) {{
    qvel_out[w * {NV} + d] = qvel[d];
  }}
  niter_out[w] = nit;
"""
  if packed_m:
    body = _pack_m_body(body, NV, NCH, RCH, _matvec, _h_init_flat)
  if tree:
    if not packed_m:
      raise ValueError("tree solve requires the packed mass-matrix layout")
    body = _pack_h_body(body, NV, NCH)
    needed = ("dof_pad", "dof_desc_ptr", "dof_desc_idx", "dof_depth")
    if not adr_i or any(k not in adr_i for k in needed):
      raise ValueError(f"tree solve requires {needed}")
    pad_off = adr_i["dof_pad"]
    ptr_off = adr_i["dof_desc_ptr"]
    idx_off = adr_i["dof_desc_idx"]
    dep_off = adr_i["dof_depth"]
    assert "int nit = 0;" in body
    body = body.replace("int nit = 0;", f"int nit = 0;\n  thread float tree_z[{NV}];")
    args = f"&mif[{pad_off}], &mif[{ptr_off}], &mif[{idx_off}], &mif[{dep_off}], {NV}, {NCH}"
    body = body.replace(f"g_chol_inplace(h, {NV});", f"g_tree_chol_packed(h, {args});")
    body, nsub = re.subn(
      rf"g_chol_solve_fact\(h, ([^,]+), ([^,]+), {NV}\)",
      rf"g_tree_solve_packed(h, \1, \2, {args}, tree_z)",
      body,
    )
    assert nsub > 0, "tree solve found no Cholesky solve calls"
  for name, off in sorted((adr_i or {}).items(), key=lambda x: -len(x[0])):
    body = body.replace(f"{name}[", f"mif[{off} + ")
  return body, _MSL_HELPERS



def _pack_m_body(body: str, nv: int, nch: int, rch: int, matvec, h_init_flat) -> str:
  """Rewrites the solo solve's dense-M idioms into chain-packed form.

  The dense kernel reads `M[i * nv + j]` for the full square; the packed kernel
  stores `M[i * nch + c]` (chain `dof_pad`) and walks the transpose (`rev_dof`)
  for the descendant half of each matvec.  Arithmetic order per output element
  changes only in the matvecs (documented; parity validated numerically).
  """
  subs = []

  # h = M (whole-matrix copy sites: nefc == 0 branch, warmstart-else, euler damping)
  # anchored on the leading newline so the 4-space pattern cannot match inside the
  # 6-space lines; every occurrence must be rewritten (each has its own h init)
  subs.append(
    (
      f"\n    for (int i = 0; i < {nv} * {nv}; ++i) h[i] = M[i];",
      "\n" + h_init_flat("    ").rstrip("\n"),
    )
  )
  subs.append(
    (
      f"\n      for (int i = 0; i < {nv} * {nv}; ++i) h[i] = M[i];",
      "\n" + h_init_flat("      ").rstrip("\n"),
    )
  )
  # REBUILD_LH init (macro continuation lines end with a backslash)
  subs.append(
    (
      f"      for (int i = 0; i < {nv}; ++i) \\\n        for (int j = 0; j <= i; ++j) h[i * {nv} + j] = M[i * {nv} + j]; \\\n",
      f"      for (int i = 0; i < {nv}; ++i) \\\n"
      f"        for (int j = 0; j <= i; ++j) h[i * {nv} + j] = 0.0f; \\\n"
      f"      for (int i = 0; i < {nv}; ++i) {{ \\\n"
      f"        for (int c = 0; c < {nch}; ++c) {{ int j = dof_pad[i * {nch} + c]; if (j < 0) break; h[i * {nv} + j] = M[i * {nch} + c]; }} \\\n"
      f"      }} \\\n",
    )
  )
  # matvecs: Ma = M acc, mv = M search, Ma2 = M acc (euler damping)
  subs.append(
    (
      f"    for (int i = 0; i < {nv}; ++i) {{\n"
      f"      float ss = 0.0f;\n"
      f"      for (int j = 0; j < {nv}; ++j) ss += M[i * {nv} + j] * acc[j];\n"
      f"      Ma[i] = ss;\n"
      f"    }}\n",
      matvec("acc", "Ma", "    "),
    )
  )
  subs.append(
    (
      f"      for (int i = 0; i < {nv}; ++i) {{\n"
      f"        float sss = 0.0f;\n"
      f"        for (int j = 0; j < {nv}; ++j) sss += M[i * {nv} + j] * search[j];\n"
      f"        mv[i] = sss;\n"
      f"      }}\n",
      matvec("search", "mv", "      "),
    )
  )
  subs.append(
    (
      f"      float Ma2[{nv}];\n"
      f"      for (int i = 0; i < {nv}; ++i) {{\n"
      f"        float sss = 0.0f;\n"
      f"        for (int j = 0; j < {nv}; ++j) sss += M[i * {nv} + j] * acc[j];\n"
      f"        Ma2[i] = sss;\n"
      f"      }}\n",
      f"      float Ma2[{nv}];\n" + matvec("acc", "Ma2", "      "),
    )
  )
  for old, new in subs:
    assert old in body, f"packed-M rewrite missed a fragment:\n{old}"
    body = body.replace(old, new)
  # every dense-M read must be gone (the chain form uses M[i * nch + c])
  assert f"M[i * {nv} + j]" not in body, "packed-M rewrite left a dense M read"
  assert "h[i] = M[i]" not in body, "packed-M rewrite left a dense M copy"
  return body


def _pack_h_body(body: str, nv: int, nch: int) -> str:
  """Rewrites the tree solve's dense H into the (nv, nch) ancestor-chain layout."""
  subs = [
    (f"thread float h[{nv} * {nv}];", f"thread float h[{nv} * {nch}];"),
    (
      f"for (int i = 0; i < {nv}; ++i) for (int j = 0; j <= i; ++j) h[i * {nv} + j] = 0.0f;",
      f"for (int i = 0; i < {nv} * {nch}; ++i) h[i] = M[i];",
    ),
    (
      f"for (int i = 0; i < {nv}; ++i) \\\n        for (int j = 0; j <= i; ++j) h[i * {nv} + j] = 0.0f; \\\n",
      f"for (int i = 0; i < {nv} * {nch}; ++i) h[i] = M[i]; \\\n",
    ),
    (f"h[i * {nv} + j] = M[i * {nch} + c];", f"h[i * {nch} + c] = M[i * {nch} + c];"),
    (f"h[i * {nv} + i] += dt * dof_damping[i];", f"h[i * {nch}] += dt * dof_damping[i];"),
    (
      f"h[di * {nv} + sup_dofs[base + j]] += dq2 * J_in[jb + j];",
      f"h[di * {nch} + dof_depth[di] - dof_depth[sup_dofs[base + j]]] += dq2 * J_in[jb + j];",
    ),
  ]
  for old, new in subs:
    assert old in body, f"packed-H rewrite missed a fragment:\n{old}"
    body = body.replace(old, new)
  assert f"h[i * {nv}" not in body, "packed-H rewrite left a dense H read"
  assert f"h[di * {nv}" not in body, "packed-H rewrite left a dense H update"
  return body


# --------------------------------------------------------------------- K2 cooperative
def coop_v2_body(src: str, nv: int, tg: int, rc: int, ms: int, off: dict[str, int]) -> str:
  """Rewrites the cooperative solve into the balanced (coop-v2) form.

  * factor: the v1 factorization is row-owned - for column k, lane i updates its
    own row's trailing entries, so the warp issues `max_i(i - k)` divergent
    iterations and the last row (i = nv - 1) dominates the critical path.  v2
    walks the trailing triangle as a flat pair list (`tri_pairs`), so every lane
    handles the same ceil(count / TG) iterations with all lanes active; each
    element still receives its column-k update once, in ascending k order, so
    the arithmetic is unchanged.
  * rebuild: v1 loops the full `nv`-wide rows (each lane owns one matrix row and
    scans all `nv` columns, including the zeros outside the row's support); v2
    walks the support pairs (`tri_full` over `sup_dofs`) with all lanes sharing
    the work, reading the row's dense values at the support dofs only.

  `off` carries the packed int-table offsets (tri_pairs, tri_full, sup_dofs,
  sup_num); the caller passes them because the rendered source has already
  substituted table names to `mif` offsets.
  """
  assert tg == 32, "coop-v2 assumes a 32-lane threadgroup"
  pat = re.compile(
    r"(#define PAR_CHOL\(A\) \\\n  \{ \\\n    if \(" + str(tg) + r" == 32\) \{ \\\n).*?(\n    \} else \{ \\)", re.S
  )
  m = pat.search(src)
  assert m, "coop-v2: PAR_CHOL 32-lane branch not found"
  tri_off = off["tri_pairs"]
  body = (
    f"      for (int k = 0; k < {nv}; ++k) {{ \\\n"
    f"        float dk_loc = (lane == (k & 31)) ? metal::sqrt(metal::max((A)[k * {nv} + k], 1e-30f)) : 0.0f; \\\n"
    f"        float dk = metal::simd_broadcast(dk_loc, (ushort)(k & 31)); \\\n"
    f"        if (lane == (k & 31)) (A)[k * {nv} + k] = dk; \\\n"
    f"        for (int i = k + 1 + lane; i < {nv}; i += 32) (A)[i * {nv} + k] /= dk; \\\n"
    f"        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    f"        const int _m = {nv} - k; \\\n"
    f"        const int _npair = (_m - 1) * _m / 2; \\\n"
    f"        for (int t = lane; t < _npair; t += 32) {{ \\\n"
    f"          int _ii = mif[{tri_off} + 2 * t]; \\\n"
    f"          int _jj = mif[{tri_off} + 2 * t + 1]; \\\n"
    f"          (A)[(k + _ii) * {nv} + (k + _jj)] -= (A)[(k + _ii) * {nv} + k] * (A)[(k + _jj) * {nv} + k]; \\\n"
    f"        }} \\\n"
    f"      }} \\\n"
    f"      threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
  )
  out = src[: m.end(1)] + body + src[m.start(2) + 1 :]
  # a blank line inside a backslash-continued macro terminates it early
  start = out.index("#define PAR_CHOL")
  end = out.index("    } else { \\", start)
  assert "\n\n" not in out[start:end], "coop-v2: blank line inside the PAR_CHOL macro"

  # ---- support-pair Hessian rebuild
  pat_re = re.compile(r"(#define REBUILD_LH\(\) \\\n).*?(\n    \}\n)", re.S)
  m = pat_re.search(out)
  assert m, "coop-v2: REBUILD_LH macro not found"
  tf, sd, sn = off["tri_full"], off["sup_dofs"], off["sup_num"]
  rebuild = (
    f"    {{ \\\n"
    f"      for (int i = lane; i < {nv}; i += {tg}) \\\n"
    f"        for (int j = 0; j <= i; ++j) sh_h[i * {nv} + j] = sh_M[i * {nv} + j]; \\\n"
    f"      for (int r = 0; r < nefc; ++r) {{ \\\n"
    f"        float dqr = sh_squad[r] * sh_Dd[r]; \\\n"
    f"        if (dqr == 0.0f) continue; \\\n"
    f"        int _meta = jmeta_in[w * {rc} + r]; \\\n"
    f"        int _num = mif[{sn} + _meta]; \\\n"
    f"        int _base = _meta * {ms}; \\\n"
    f"        const long _jb = ((long)w * {rc} + r) * {nv}; \\\n"
    f"        const int _np = _num * (_num + 1) / 2; \\\n"
    f"        for (int t = lane; t < _np; t += {tg}) {{ \\\n"
    f"          int _da = mif[{sd} + _base + mif[{tf} + 2 * t]]; \\\n"
    f"          int _db = mif[{sd} + _base + mif[{tf} + 2 * t + 1]]; \\\n"
    f"          sh_h[_da * {nv} + _db] += dqr * J_in[_jb + _da] * J_in[_jb + _db]; \\\n"
    f"        }} \\\n"
    f"      }} \\\n"
    f"      threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    f"    }}\n"
  )
  out = out[: m.end(1)] + rebuild + out[m.end(2) :]
  return out


def solve_source_coop(t: dict, adr_i: dict[str, int] | None = None, tg: int = 32) -> tuple[str, str]:
  """K2 source, cooperative: one threadgroup (TG threads) per world.

  Templates: NJNT NQ NV RC MS ITER LSITER WARMSTART EULERDAMP TG.
  Matrices and vectors live in threadgroup memory; row loops are lane-strided.
  """
  subs = {
    "@NV@": str(t["NV"]),
    "@NQ@": str(t["NQ"]),
    "@NJ@": str(t["NJNT"]),
    "@RC@": str(t["RC"]),
    "@MS@": str(t["MS"]),
    "@ITER@": str(t["ITER"]),
    "@LSITER@": str(t["LSITER"]),
    "@WS@": str(t["WARMSTART"]),
    "@ED@": str(t["EULERDAMP"]),
    "@TG@": str(tg),
  }
  body = r"""
  int lane = (int)thread_position_in_threadgroup.x;
  int w = (int)threadgroup_position_in_grid.x;
  if (w >= nworld_buf[0]) return;

  const float dt = opt_buf[0];
  const float tol = opt_buf[1];
  const float meaninertia = opt_buf[2];
  const float ls_tol = opt_buf[3];

  threadgroup float sh_M[@NV@ * @NV@];
  threadgroup float sh_h[@NV@ * @NV@];
  threadgroup float sh_smooth[@NV@], sh_acc[@NV@], sh_Ma[@NV@], sh_qc[@NV@], sh_grad[@NV@];
  threadgroup float sh_search[@NV@], sh_mv[@NV@], sh_tmp[@NV@];
  threadgroup float sh_qpos[@NQ@], sh_qvel[@NV@];
  threadgroup float sh_Dd[@RC@], sh_fld[@RC@], sh_Jaref[@RC@], sh_force[@RC@], sh_squad[@RC@], sh_jv[@RC@];
  threadgroup float sh_red[3 * @TG@];

  // right-looking lower Cholesky on a threadgroup matrix; lane owns rows i%TG
#define PAR_CHOL(A) \
  { \
    if (@TG@ == 32) { \
      for (int k = 0; k < @NV@; ++k) { \
        float dk_loc = (lane == (k & 31)) ? metal::sqrt(metal::max((A)[k * @NV@ + k], 1e-30f)) : 0.0f; \
        float dk = metal::simd_broadcast(dk_loc, (ushort)(k & 31)); \
        if (lane == (k & 31)) (A)[k * @NV@ + k] = dk; \
        for (int i = lane; i < @NV@; i += 32) { \
          if (i > k) (A)[i * @NV@ + k] /= dk; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (int i = lane; i < @NV@; i += 32) { \
          if (i > k) { \
            float lik = (A)[i * @NV@ + k]; \
            for (int j = k + 1; j <= i; ++j) (A)[i * @NV@ + j] -= lik * (A)[j * @NV@ + k]; \
          } \
        } \
      } \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
    } else { \
      for (int k = 0; k < @NV@; ++k) { \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (lane == (k % @TG@)) (A)[k * @NV@ + k] = metal::sqrt(metal::max((A)[k * @NV@ + k], 1e-30f)); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float dk = (A)[k * @NV@ + k]; \
        for (int i = lane; i < @NV@; i += @TG@) { \
          if (i > k) (A)[i * @NV@ + k] = (A)[i * @NV@ + k] / dk; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (int i = lane; i < @NV@; i += @TG@) { \
          if (i > k) { \
            float lik = (A)[i * @NV@ + k]; \
            for (int j = k + 1; j <= i; ++j) (A)[i * @NV@ + j] -= lik * (A)[j * @NV@ + k]; \
          } \
        } \
      } \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
  }

  // forward/backward substitution with a factored threadgroup matrix (in-place safe)
#define PAR_SOLVE(A, b, x) \
  { \
    if (@TG@ == 32 && @NV@ <= 32) { \
      float yi = (lane < @NV@) ? (b)[lane] : 0.0f; \
      for (int k = 0; k < @NV@; ++k) { \
        if (lane == k) yi /= (A)[k * @NV@ + k]; \
        float yk = metal::simd_broadcast(yi, (ushort)k); \
        if (lane > k && lane < @NV@) yi -= (A)[lane * @NV@ + k] * yk; \
      } \
      for (int k = @NV@ - 1; k >= 0; --k) { \
        if (lane == k) yi /= (A)[k * @NV@ + k]; \
        float xk = metal::simd_broadcast(yi, (ushort)k); \
        if (lane < k) yi -= (A)[k * @NV@ + lane] * xk; \
      } \
      if (lane < @NV@) (x)[lane] = yi; \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
    } else if (@TG@ == 32) { \
      for (int i = 0; i < @NV@; ++i) { \
        float ps = 0.0f; \
        for (int j = lane; j < i; j += 32) ps += (A)[i * @NV@ + j] * (x)[j]; \
        float tot = metal::simd_sum(ps); \
        if (lane == 0) (x)[i] = ((b)[i] - tot) / (A)[i * @NV@ + i]; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
      } \
      for (int i = @NV@ - 1; i >= 0; --i) { \
        float ps = 0.0f; \
        for (int j = i + 1 + lane; j < @NV@; j += 32) ps += (A)[j * @NV@ + i] * (x)[j]; \
        float tot = metal::simd_sum(ps); \
        if (lane == 0) (x)[i] = ((x)[i] - tot) / (A)[i * @NV@ + i]; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
      } \
    } else { \
      for (int i = 0; i < @NV@; ++i) { \
        if (lane == (i % @TG@)) { \
          float s = (b)[i]; \
          for (int j = 0; j < i; ++j) s -= (A)[i * @NV@ + j] * (x)[j]; \
          (x)[i] = s / (A)[i * @NV@ + i]; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
      } \
      for (int i = @NV@ - 1; i >= 0; --i) { \
        if (lane == (i % @TG@)) { \
          float s = (x)[i]; \
          for (int j = i + 1; j < @NV@; ++j) s -= (A)[j * @NV@ + i] * (x)[j]; \
          (x)[i] = s / (A)[i * @NV@ + i]; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
      } \
    } \
  }

#define REDUCE3(a, b, c, r0, r1, r2) \
  { \
    if (@TG@ == 32) { \
      (r0) = metal::simd_sum(a); \
      (r1) = metal::simd_sum(b); \
      (r2) = metal::simd_sum(c); \
    } else { \
      sh_red[0 * @TG@ + lane] = (a); sh_red[1 * @TG@ + lane] = (b); sh_red[2 * @TG@ + lane] = (c); \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
      for (int s = @TG@ / 2; s > 0; s >>= 1) { \
        if (lane < s) { \
          sh_red[0 * @TG@ + lane] += sh_red[0 * @TG@ + lane + s]; \
          sh_red[1 * @TG@ + lane] += sh_red[1 * @TG@ + lane + s]; \
          sh_red[2 * @TG@ + lane] += sh_red[2 * @TG@ + lane + s]; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
      } \
      (r0) = sh_red[0 * @TG@]; (r1) = sh_red[1 * @TG@]; (r2) = sh_red[2 * @TG@]; \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
  }

#define REDUCE1(a, r0) \
  { \
    if (@TG@ == 32) { \
      (r0) = metal::simd_sum(a); \
    } else { \
      sh_red[lane] = (a); \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
      for (int s = @TG@ / 2; s > 0; s >>= 1) { \
        if (lane < s) sh_red[lane] += sh_red[lane + s]; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
      } \
      (r0) = sh_red[0]; \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
  }

  // ==================================================== load + acc start
  for (int i = lane; i < @NV@ * @NV@; i += @TG@) { sh_M[i] = M_in[w * @NV@ * @NV@ + i]; sh_h[i] = sh_M[i]; }
  for (int i = lane; i < @NV@; i += @TG@) sh_smooth[i] = smooth_in[w * @NV@ + i];
  for (int i = lane; i < @NQ@; i += @TG@) sh_qpos[i] = qpos_in[w * @NQ@ + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int nefc = nefc_in[w];
  if (nefc > @RC@) nefc = @RC@;
  int nit = 0;

  if (nefc == 0) {
    PAR_CHOL(sh_h);
    PAR_SOLVE(sh_h, sh_smooth, sh_acc);
    for (int d = lane; d < @NV@; d += @TG@) {
      warm_out[w * @NV@ + d] = sh_acc[d];
      qacc_out[w * @NV@ + d] = sh_acc[d];
    }
    if (@ED@ != 0) {
      for (int i = lane; i < @NV@ * @NV@; i += @TG@) sh_h[i] = sh_M[i];
      for (int i = lane; i < @NV@; i += @TG@) sh_h[i * @NV@ + i] += dt * dof_damping[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      PAR_CHOL(sh_h);
      PAR_SOLVE(sh_h, sh_smooth, sh_acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    if (@WS@ != 0) {
      for (int i = lane; i < @NV@; i += @TG@) sh_acc[i] = warm_in[w * @NV@ + i];
    } else {
      PAR_CHOL(sh_h);
      PAR_SOLVE(sh_h, sh_smooth, sh_acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ==================================================== hoist rows + Ma
    for (int r = lane; r < nefc; r += @TG@) {
      sh_Dd[r] = D_in[w * @RC@ + r];
      sh_fld[r] = fl_in[w * @RC@ + r];
      float ss = 0.0f;
      for (int i = 0; i < @NV@; ++i) ss += J_in[((long)w * @RC@ + r) * @NV@ + i] * sh_acc[i];
      sh_Jaref[r] = ss - aref_in[w * @RC@ + r];
    }
    for (int i = lane; i < @NV@; i += @TG@) {
      float ss = 0.0f;
      for (int j = 0; j < @NV@; ++j) ss += sh_M[i * @NV@ + j] * sh_acc[j];
      sh_Ma[i] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int r = lane; r < nefc; r += @TG@) {
      float c2, g2, h2;
      g_row_cost(sh_Jaref[r], sh_Dd[r], sh_fld[r], &c2, &g2, &h2);
      sh_force[r] = -g2;
      sh_squad[r] = (h2 > 0.0f) ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = lane; i < @NV@; i += @TG@) {
      float ss = 0.0f;
      for (int r = 0; r < nefc; ++r) ss += sh_force[r] * J_in[((long)w * @RC@ + r) * @NV@ + i];
      sh_qc[i] = ss;
      sh_grad[i] = sh_Ma[i] - sh_smooth[i] - ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // lower-triangle Hessian; each lane rebuilds only its own rows directly from J_in
#define REBUILD_LH() \
    { \
      for (int i = lane; i < @NV@; i += @TG@) \
        for (int j = 0; j <= i; ++j) sh_h[i * @NV@ + j] = sh_M[i * @NV@ + j]; \
      for (int r = 0; r < nefc; ++r) { \
        float dqr = sh_squad[r] * sh_Dd[r]; \
        if (dqr == 0.0f) continue; \
        const long jb = ((long)w * @RC@ + r) * @NV@; \
        for (int i = lane; i < @NV@; i += @TG@) { \
          float dq2 = dqr * J_in[jb + i]; \
          if (dq2 == 0.0f) continue; \
          for (int j = 0; j <= i; ++j) sh_h[i * @NV@ + j] += dq2 * J_in[jb + j]; \
        } \
      } \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
    }
    REBUILD_LH();
    PAR_CHOL(sh_h);

    // ==================================================== Newton
    int done = 0;
    for (int it = 0; it < @ITER@; ++it) {
      nit = it + 1;
      for (int i = lane; i < @NV@; i += @TG@) sh_search[i] = -sh_grad[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      PAR_SOLVE(sh_h, sh_search, sh_search);
      for (int i = lane; i < @NV@; i += @TG@) {
        float sss = 0.0f;
        for (int j = 0; j < @NV@; ++j) sss += sh_M[i * @NV@ + j] * sh_search[j];
        sh_mv[i] = sss;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float nd_loc = 0.0f;
      for (int i = lane; i < @NV@; i += @TG@) nd_loc -= sh_grad[i] * sh_search[i];
      float newton_dec;
      REDUCE1(nd_loc, newton_dec);

      for (int r = lane; r < nefc; r += @TG@) {
        float ssr = 0.0f;
        for (int i = 0; i < @NV@; ++i) ssr += J_in[((long)w * @RC@ + r) * @NV@ + i] * sh_search[i];
        sh_jv[r] = ssr;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float gs = 0.0f, hs = 0.0f, snorm_loc = 0.0f;
      for (int i = lane; i < @NV@; i += @TG@) {
        float mai = sh_Ma[i];
        float smi = sh_smooth[i];
        float si = sh_search[i];
        gs += (mai - smi) * si;
        hs += si * sh_mv[i];
        snorm_loc += si * si;
      }
      float g_sm0, hs_pre, snorm;
      REDUCE3(gs, hs, snorm_loc, g_sm0, hs_pre, snorm);
      snorm = metal::sqrt(snorm);
      float gtol = metal::max(tol * ls_tol * snorm * (meaninertia * (float)@NV@), 1e-6f);

#define PHI(alpha, pc, pg, phs) \
      { \
        float arv = alpha; \
        float cc = 0.0f; \
        float gg = 0.0f; \
        float hh = 0.0f; \
        for (int r = lane; r < nefc; r += @TG@) { \
          float jvr = sh_jv[r]; \
          float c2r, g2r, h2r; \
          g_row_cost_shifted(sh_Jaref[r], arv * jvr, sh_Dd[r], sh_fld[r], &c2r, &g2r, &h2r); \
          cc += c2r; \
          gg += g2r * jvr; \
          hh += h2r * jvr * jvr; \
        } \
        float cc_r, gg_r, hh_r; \
        REDUCE3(cc, gg, hh, cc_r, gg_r, hh_r); \
        *pc = arv * g_sm0 + 0.5f * arv * arv * hs_pre + cc_r; \
        *pg = g_sm0 + arv * hs_pre + gg_r; \
        *phs = hs_pre + hh_r; \
      }

#define PHI3(a0, a1, a2, c0p, g0p, h0p, c1p, g1p, h1p, c2p, g2p, h2p) \
      { \
        float av0 = a0, av1 = a1, av2 = a2; \
        float cc0 = 0.0f, gg0 = 0.0f, hh0 = 0.0f; \
        float cc1 = 0.0f, gg1 = 0.0f, hh1 = 0.0f; \
        float cc2 = 0.0f, gg2 = 0.0f, hh2 = 0.0f; \
        for (int r = lane; r < nefc; r += @TG@) { \
          float jar = sh_Jaref[r], jvr = sh_jv[r], ddr = sh_Dd[r], flr = sh_fld[r]; \
          float jvr2 = jvr * jvr; \
          float c2r, g2r, h2r; \
          g_row_cost_shifted(jar, av0 * jvr, ddr, flr, &c2r, &g2r, &h2r); \
          cc0 += c2r; gg0 += g2r * jvr; hh0 += h2r * jvr2; \
          g_row_cost_shifted(jar, av1 * jvr, ddr, flr, &c2r, &g2r, &h2r); \
          cc1 += c2r; gg1 += g2r * jvr; hh1 += h2r * jvr2; \
          g_row_cost_shifted(jar, av2 * jvr, ddr, flr, &c2r, &g2r, &h2r); \
          cc2 += c2r; gg2 += g2r * jvr; hh2 += h2r * jvr2; \
        } \
        float cc0_r, gg0_r, hh0_r, cc1_r, gg1_r, hh1_r, cc2_r, gg2_r, hh2_r; \
        REDUCE3(cc0, gg0, hh0, cc0_r, gg0_r, hh0_r); \
        REDUCE3(cc1, gg1, hh1, cc1_r, gg1_r, hh1_r); \
        REDUCE3(cc2, gg2, hh2, cc2_r, gg2_r, hh2_r); \
        *c0p = av0 * g_sm0 + 0.5f * av0 * av0 * hs_pre + cc0_r; \
        *g0p = g_sm0 + av0 * hs_pre + gg0_r; \
        *h0p = hs_pre + hh0_r; \
        *c1p = av1 * g_sm0 + 0.5f * av1 * av1 * hs_pre + cc1_r; \
        *g1p = g_sm0 + av1 * hs_pre + gg1_r; \
        *h1p = hs_pre + hh1_r; \
        *c2p = av2 * g_sm0 + 0.5f * av2 * av2 * hs_pre + cc2_r; \
        *g2p = g_sm0 + av2 * hs_pre + gg2_r; \
        *h2p = hs_pre + hh2_r; \
      }

      const float c0 = 0.0f;
      float g0_loc = 0.0f, hs0_loc = 0.0f, dummy_loc = 0.0f;
      for (int r = lane; r < nefc; r += @TG@) {
        float jvr = sh_jv[r];
        g0_loc -= sh_force[r] * jvr;
        hs0_loc += sh_squad[r] * sh_Dd[r] * jvr * jvr;
      }
      float g0_r, hs0_r, dummy_r;
      REDUCE3(g0_loc, hs0_loc, dummy_loc, g0_r, hs0_r, dummy_r);
      float g0 = g_sm0 + g0_r;
      float hs0 = hs_pre + hs0_r;

      float lo_alpha_in = -g0 / metal::max(hs0, 1e-30f);
      float ic, ig, ih;
      PHI(lo_alpha_in, &ic, &ig, &ih);

      float al = 0.0f;
      float improvement = 0.0f;
      if (metal::abs(ig) < gtol && ic < c0) {
        al = lo_alpha_in;
        improvement = c0 - ic;
      } else {
        int lo_less = ig < g0;
        float loc = lo_less ? ic : c0;
        float log_ = lo_less ? ig : g0;
        float loh = lo_less ? ih : hs0;
        float loa = lo_less ? lo_alpha_in : 0.0f;
        float hic = lo_less ? c0 : ic;
        float hig = lo_less ? g0 : ig;
        float hih = lo_less ? hs0 : ih;
        float hia = lo_less ? 0.0f : lo_alpha_in;
        for (int lsi = 0; lsi < @LSITER@; ++lsi) {
          float lna = loa - log_ / metal::max(loh, 1e-30f);
          float hna = hia - hig / metal::max(hih, 1e-30f);
          float mna = 0.5f * (loa + hia);
          float lnc, lng, lnh, hnc, hng, hnh, mnc, mng, mnh;
          PHI3(lna, hna, mna, &lnc, &lng, &lnh, &hnc, &hng, &hnh, &mnc, &mng, &mnh);
          int conv_lo = (metal::abs(lng) < gtol) & (lnc < c0);
          int conv_hi = (metal::abs(hng) < gtol) & (hnc < c0);
          int conv_mid = (metal::abs(mng) < gtol) & (mnc < c0);
          int converged = conv_lo | conv_hi | conv_mid;
          int swap_lo = 0;
          int swap_hi = 0;
          if (converged != 0) {
            float bcp = 1e30f; float bcd = 0.0f; float bch = 0.0f; float bca = 0.0f;
            if (conv_lo && lnc < bcp) { bcp = lnc; bcd = lng; bch = lnh; bca = lna; }
            if (conv_hi && hnc < bcp) { bcp = hnc; bcd = hng; bch = hnh; bca = hna; }
            if (conv_mid && mnc < bcp) { bcp = mnc; bcd = mng; bch = mnh; bca = mna; }
            loc = bcp; log_ = bcd; loh = bch; loa = bca;
            hic = bcp; hig = bcd; hih = bch; hia = bca;
          } else {
            int s1 = ((log_ < lng && lng < 0.0f) || (log_ > lng && lng > 0.0f)) ? 1 : 0;
            if (s1) { loc = lnc; log_ = lng; loh = lnh; loa = lna; }
            int s2 = ((log_ < mng && mng < 0.0f) || (log_ > mng && mng > 0.0f)) ? 1 : 0;
            if (s2) { loc = mnc; log_ = mng; loh = mnh; loa = mna; }
            int s3 = ((log_ < hng && hng < 0.0f) || (log_ > hng && hng > 0.0f)) ? 1 : 0;
            if (s3) { loc = hnc; log_ = hng; loh = hnh; loa = hna; }
            swap_lo = s1 | s2 | s3;
            int t1 = (((hig < hng && hng < 0.0f) || (hig > hng && hng > 0.0f)) || (hig < 0.0f && hng > 0.0f)) ? 1 : 0;
            if (t1) { hic = hnc; hig = hng; hih = hnh; hia = hna; }
            int t2 = ((hig < mng && mng < 0.0f) || (hig > mng && mng > 0.0f)) ? 1 : 0;
            if (t2) { hic = mnc; hig = mng; hih = mnh; hia = mna; }
            int t3 = ((hig < lng && lng < 0.0f) || (hig > lng && lng > 0.0f)) ? 1 : 0;
            if (t3) { hic = lnc; hig = lng; hih = lnh; hia = lna; }
            swap_hi = t1 | t2 | t3;
          }
          int ls_done = (converged != 0)
            | ((swap_lo | swap_hi) == 0 ? 1 : 0)
            | ((loc < c0 && log_ < 0.0f && log_ > -gtol) ? 1 : 0)
            | ((hic < c0 && hig > 0.0f && hig < gtol) ? 1 : 0);
          int improved = (loc < c0) | (hic < c0);
          int lo_better = loc < hic;
          float ba = lo_better ? loa : hia;
          float bdd = lo_better ? loc : hic;
          if (improved != 0) {
            al = ba;
            improvement = c0 - bdd;
          }
          if (ls_done != 0) break;
        }
      }
      if (done) al = 0.0f;

      for (int i = lane; i < @NV@; i += @TG@) {
        sh_acc[i] += al * sh_search[i];
        sh_Ma[i] += al * sh_mv[i];
      }
      for (int r = lane; r < nefc; r += @TG@) sh_Jaref[r] += al * sh_jv[r];
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float sq_chg_loc = 0.0f;
      for (int r = lane; r < nefc; r += @TG@) {
        float c2, g2, h2;
        g_row_cost(sh_Jaref[r], sh_Dd[r], sh_fld[r], &c2, &g2, &h2);
        sh_force[r] = -g2;
        float new_sq = (h2 > 0.0f) ? 1.0f : 0.0f;
        if (new_sq != sh_squad[r]) sq_chg_loc = 1.0f;
        sh_squad[r] = new_sq;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float gd_loc = 0.0f;
      for (int i = lane; i < @NV@; i += @TG@) {
        float ss = 0.0f;
        for (int r = 0; r < nefc; ++r) ss += sh_force[r] * J_in[((long)w * @RC@ + r) * @NV@ + i];
        sh_qc[i] = ss;
        sh_grad[i] = sh_Ma[i] - sh_smooth[i] - ss;
        gd_loc += sh_grad[i] * sh_grad[i];
      }
      float grad_dot, sq_chg_tot, dummy_chg;
      REDUCE3(gd_loc, sq_chg_loc, 0.0f, grad_dot, sq_chg_tot, dummy_chg);

      float rescale = meaninertia * (float)@NV@;
      int newly_done = (al == 0.0f)
        | ((improvement / rescale < tol) ? 1 : 0)
        | ((metal::sqrt(grad_dot) / rescale < tol) ? 1 : 0)
        | ((0.5f * newton_dec / rescale < tol) ? 1 : 0);
      done = done | newly_done;
      if (done != 0) break;
      if (sq_chg_tot > 0.0f) {
        REBUILD_LH();
        PAR_CHOL(sh_h);
      }
    }

    for (int d = lane; d < @NV@; d += @TG@) {
      warm_out[w * @NV@ + d] = sh_acc[d];
      qacc_out[w * @NV@ + d] = sh_acc[d];
    }

    // ==================================================== euler damping
    if (@ED@ != 0) {
      for (int i = lane; i < @NV@; i += @TG@) {
        float sss = 0.0f;
        for (int j = 0; j < @NV@; ++j) sss += sh_M[i * @NV@ + j] * sh_acc[j];
        sh_tmp[i] = sss;
      }
      for (int i = lane; i < @NV@ * @NV@; i += @TG@) sh_h[i] = sh_M[i];
      for (int i = lane; i < @NV@; i += @TG@) sh_h[i * @NV@ + i] += dt * dof_damping[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      PAR_CHOL(sh_h);
      PAR_SOLVE(sh_h, sh_tmp, sh_acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // ==================================================== integrate + write
  for (int d = lane; d < @NV@; d += @TG@) sh_qvel[d] = qvel_in[w * @NV@ + d] + dt * sh_acc[d];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = lane; j < @NJ@; j += @TG@) {
    int jt = jnt_type[j];
    int qa = jnt_qposadr[j];
    int dof = jnt_dofadr[j];
    if (jt == 0) {
      sh_qpos[qa + 0] += dt * sh_qvel[dof + 0];
      sh_qpos[qa + 1] += dt * sh_qvel[dof + 1];
      sh_qpos[qa + 2] += dt * sh_qvel[dof + 2];
      float4 quat = g_normalize4(float4(sh_qpos[qa + 3], sh_qpos[qa + 4], sh_qpos[qa + 5], sh_qpos[qa + 6]));
      float ax3 = dt * sh_qvel[dof + 3];
      float ay3 = dt * sh_qvel[dof + 4];
      float az3 = dt * sh_qvel[dof + 5];
      float nrm = metal::sqrt(ax3 * ax3 + ay3 * ay3 + az3 * az3);
      float3 axis = nrm > 0.0f ? float3(ax3, ay3, az3) / nrm : float3(1.0f, 0.0f, 0.0f);
      float halfang = 0.5f * nrm;
      float4 qr = float4(metal::cos(halfang), axis * metal::sin(halfang));
      float4 resv = g_normalize4(g_qmul(quat, qr));
      sh_qpos[qa + 3] = resv.x; sh_qpos[qa + 4] = resv.y; sh_qpos[qa + 5] = resv.z; sh_qpos[qa + 6] = resv.w;
    } else if (jt == 2 || jt == 3) {
      sh_qpos[qa] += dt * sh_qvel[dof];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int k = lane; k < @NQ@; k += @TG@) qpos_out[w * @NQ@ + k] = sh_qpos[k];
  for (int d = lane; d < @NV@; d += @TG@) {
    qvel_out[w * @NV@ + d] = sh_qvel[d];
  }
  if (lane == 0) niter_out[w] = nit;
"""
  for key, val in subs.items():
    body = body.replace(key, val)
  for name, off in sorted((adr_i or {}).items(), key=lambda x: -len(x[0])):
    body = body.replace(f"{name}[", f"mif[{off} + ")
  return body, _MSL_HELPERS


def _v3_layout(t: dict) -> dict[str, int]:
  """Computes exact threadgroup array capacities and byte budget for step_source_v3."""
  nb, nj, nq, nv = t["NBODY"], t["NJNT"], t["NQ"], t["NV"]
  nge, nch = t["NGEOM"], t["NCH"]
  rc, ms, nlim = t["RC"], t["MS"], t["NLIM"]
  con_cap = max(1, t["CON_CAP"])
  max_ndim = max(1, t["MAX_NDIM"])
  max_root = max(0, t.get("MAX_ROOT", nb - 1))
  ntree = max(1, t.get("NTREE", 1))
  max_tnv = max(1, t.get("MAX_TNV", nv))
  any_off_tree = bool(t.get("ANY_OFF_TREE", True))

  cw_str = 3 if max_ndim <= 4 else 6
  blk_only = 1 if (nv > 48 and ntree > 1) else 0
  blk_stride = max(1, max_tnv * (max_tnv + 1) // 2)
  m_cap = max(1, nv * nch)
  if not any_off_tree:
    h_cap = m_cap
  elif blk_only:
    h_cap = max(m_cap, ntree * blk_stride)
  else:
    h_cap = max(m_cap, nv * (nv + 1) // 2)

  nq_cap = max(1, nq)
  nv_cap = max(1, nv)
  cdof_cap = max(1, nv * 6)
  rcom_cap = max(3, (max_root + 1) * 3)
  rc_cap = max(1, rc)
  lim_cap = max(1, nlim)

  # Stage 1a: xp(3*nb) + xq(4*nb) + cin(10*nb) + xa(3*nj) + xs(3*nj) + xm(9*nb) + xip(3*nb) (NO subcom_tmp!)
  s1a = nb * 29 + nj * 6
  # Stage 1b: xp(3*nb) + xq(4*nb) + cin(10*nb) + cvel(6*nb) + cacc(6*nb) + cfrc(6*nb)
  s1b = nb * 35
  # Stage 2: xp(3*nb) + xq(4*nb) + dead(10*nb) + cvel(6*nb) + gp(3*nge) + gm(9*nge)
  s2 = nb * 23 + nge * 12
  # Stage 3: h_buf + acc + Ma + grad(aliases mv) + search + force + union(jv + V, cw, u_tmp, ed_rhs)
  tail_b = max(rc_cap + nb * 6, con_cap * cw_str, 6 * ms, nv_cap * 2, m_cap)
  s3 = h_cap + 4 * nv_cap + rc_cap + tail_b
  pool_cap = max(1, s1a, s1b, s2, s3)

  words = nq_cap + nv_cap + m_cap + nv_cap + cdof_cap + rcom_cap + 2 * rc_cap + con_cap * 9 + con_cap * 2 + lim_cap + pool_cap
  tg_bytes = words * 4 + ((rc_cap + 3) & ~3)
  return dict(
    CON_CAP=con_cap,
    CW_STR=cw_str,
    BLK_ONLY=blk_only,
    BLK_STRIDE=blk_stride,
    H_CAP=h_cap,
    M_CAP=m_cap,
    NQ_CAP=nq_cap,
    NV_CAP=nv_cap,
    CDOF_CAP=cdof_cap,
    RCOM_CAP=rcom_cap,
    RC_CAP=rc_cap,
    LIM_CAP=lim_cap,
    TAIL_B=tail_b,
    POOL_CAP=pool_cap,
    TG_BYTES=tg_bytes,
  )


def v3_tg_bytes(t: dict) -> int:
  """Returns exact threadgroup memory bytes required by step_source_v3."""
  return _v3_layout(t)["TG_BYTES"]


def _narrowphase_msl(ops_present: frozenset[int], SDFPTS: int, SDFIT: int) -> str:
  """Returns MSL narrowphase dispatch block for opcodes 0..9."""
  op_blocks = []
  if 0 in ops_present:
    op_blocks.append("""if (op == 0) {
          float3 nrm = float3(gm[g1 * 9 + 2], gm[g1 * 9 + 5], gm[g1 * 9 + 8]);
          float d = g_dot3(xa2 - xa1, nrm) - r2s;
          if (d < margin_c) {
            v_pos[0] = d - margin_c;
            v_cpt[0] = xa2 - nrm * (r2s + 0.5f * d);
            g_make_nt1(nrm, &v_nrm[0], &v_t1[0]);
            n_valid = 1;
          }
        }""")
  if 1 in ops_present:
    op_blocks.append("""if (op == 1) {
          float3 nrm = float3(gm[g1 * 9 + 2], gm[g1 * 9 + 5], gm[g1 * 9 + 8]);
          float3 ax = float3(gm[g2 * 9 + 2], gm[g2 * 9 + 5], gm[g2 * 9 + 8]);
          float3 bvec = ax - nrm * g_dot3(nrm, ax);
          float bnorm = metal::sqrt(g_dot3(bvec, bvec));
          if (bnorm < 0.5f) {
            bvec = (-0.5f < nrm.y && nrm.y < 0.5f) ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, 0.0f + 1.0f);
            bvec = g_normalize3(bvec - nrm * g_dot3(nrm, bvec));
          } else {
            bvec = bvec / bnorm;
          }
          float3 seg = ax * hl2;
          for (int i = 0; i < 2; ++i) {
            float3 sp = (i == 0) ? (xa2 + seg) : (xa2 - seg);
            float d = g_dot3(sp - xa1, nrm) - r2s;
            if (d < margin_c) {
              PUSH_PT(d - margin_c, sp - nrm * (r2s + 0.5f * d), nrm, bvec);
            }
          }
        }""")
  if 2 in ops_present:
    op_blocks.append("""if (op == 2) {
          float3 dif = xa2 - xa1;
          float dl = metal::sqrt(g_dot3(dif, dif));
          float3 n = (dl == 0.0f) ? float3(1.0f, 0.0f, 0.0f) : (dif / dl);
          float d = dl - (r1s + r2s);
          if (d < margin_c) {
            v_pos[0] = d - margin_c;
            v_cpt[0] = xa1 + n * (r1s + 0.5f * d);
            g_make_nt1(n, &v_nrm[0], &v_t1[0]);
            n_valid = 1;
          }
        }""")
  if 3 in ops_present:
    op_blocks.append("""if (op == 3) {
          float3 ax = float3(gm[g2 * 9 + 2], gm[g2 * 9 + 5], gm[g2 * 9 + 8]);
          float3 a = xa2 - ax * hl2;
          float3 ab = (xa2 + ax * hl2) - a;
          float t = metal::clamp(g_dot3(xa1 - a, ab) / (g_dot3(ab, ab) + 1e-6f), 0.0f, 1.0f);
          float3 dif = (a + t * ab) - xa1;
          float dl = metal::sqrt(g_dot3(dif, dif));
          float3 n = (dl == 0.0f) ? float3(1.0f, 0.0f, 0.0f) : (dif / dl);
          float d = dl - (r1s + r2s);
          if (d < margin_c) {
            v_pos[0] = d - margin_c;
            v_cpt[0] = xa1 + n * (r1s + 0.5f * d);
            g_make_nt1(n, &v_nrm[0], &v_t1[0]);
            n_valid = 1;
          }
        }""")
  if 4 in ops_present:
    op_blocks.append("""if (op == 4) {
          float3 ax1 = float3(gm[g1 * 9 + 2], gm[g1 * 9 + 5], gm[g1 * 9 + 8]);
          float3 ax2 = float3(gm[g2 * 9 + 2], gm[g2 * 9 + 5], gm[g2 * 9 + 8]);
          float3 sv1 = ax1 * hl1;
          float3 sv2 = ax2 * hl2;
          float3 dif = xa1 - xa2;
          float ma = g_dot3(sv1, sv1);
          float mb = -g_dot3(sv1, sv2);
          float mc = g_dot3(sv2, sv2);
          float ma_safe = metal::max(ma, 1e-15f);
          float mc_safe = metal::max(mc, 1e-15f);
          float uu = -g_dot3(sv1, dif);
          float vv = g_dot3(sv2, dif);
          float3 crs = g_cross(sv1, sv2);
          float det = g_dot3(crs, crs);
          float cd0 = 1e6f, cd1 = 1e6f;
          float3 cp0 = float3(0.0f), cp1 = float3(0.0f);
          float3 cn0 = float3(0.0f), cn1 = float3(0.0f);
          int cnt = 0;
          if (det >= 1e-15f) {
            float inv_det = 1.0f / det;
            float x1 = (mc * uu - mb * vv) * inv_det;
            float x2 = (ma * vv - mb * uu) * inv_det;
            if (x1 > 1.0f) { x1 = 1.0f; x2 = (vv - mb) / mc_safe; }
            else if (x1 < -1.0f) { x1 = -1.0f; x2 = (vv + mb) / mc_safe; }
            if (x2 > 1.0f) {
              x2 = 1.0f;
              x1 = metal::clamp((uu - mb) / ma_safe, -1.0f, 1.0f);
            } else if (x2 < -1.0f) {
              x2 = -1.0f;
              x1 = metal::clamp((uu + mb) / ma_safe, -1.0f, 1.0f);
            }
            float3 vec1 = xa1 + sv1 * x1;
            float3 vec2 = xa2 + sv2 * x2;
            float3 dfaa = vec2 - vec1;
            float dlc = metal::sqrt(g_dot3(dfaa, dfaa));
            float3 nrmv = (dlc == 0.0f) ? float3(1.0f, 0.0f, 0.0f) : (dfaa / dlc);
            float dcl = dlc - (r1s + r2s);
            if (dcl <= margin_c) {
              cd0 = dcl; cp0 = vec1 + nrmv * (r1s + 0.5f * dcl); cn0 = nrmv;
              cnt = 1;
            }
          } else {
            for (int ep = 0; ep < 4 && cnt < 2; ++ep) {
              float3 v1, v2;
              if (ep < 2) {
                float sgn = (ep == 0) ? 1.0f : -1.0f;
                v1 = xa1 + sv1 * sgn;
                float x2c = metal::clamp((vv - sgn * mb) / mc_safe, -1.0f, 1.0f);
                v2 = xa2 + sv2 * x2c;
              } else {
                float sgn = (ep == 2) ? 1.0f : -1.0f;
                v2 = xa2 + sv2 * sgn;
                float x1c = metal::clamp((uu - sgn * mb) / ma_safe, -1.0f, 1.0f);
                v1 = xa1 + sv1 * x1c;
              }
              float3 dfaa = v2 - v1;
              float dlk = metal::sqrt(g_dot3(dfaa, dfaa));
              float3 nrmv = (dlk == 0.0f) ? float3(1.0f, 0.0f, 0.0f) : (dfaa / dlk);
              float dcl = dlk - (r1s + r2s);
              if (dcl <= margin_c) {
                float3 cpp = v1 + nrmv * (r1s + 0.5f * dcl);
                if (cnt == 0) { cd0 = dcl; cp0 = cpp; cn0 = nrmv; }
                else { cd1 = dcl; cp1 = cpp; cn1 = nrmv; }
                cnt += 1;
              }
            }
          }
          if (cnt >= 1 && cd0 - margin_c < 0.0f) {
            float3 n0, t10; g_make_nt1(cn0, &n0, &t10);
            PUSH_PT(cd0 - margin_c, cp0, n0, t10);
          }
          if (cnt >= 2 && cd1 - margin_c < 0.0f) {
            float3 n0, t10; g_make_nt1(cn1, &n0, &t10);
            PUSH_PT(cd1 - margin_c, cp1, n0, t10);
          }
        }""")
  if 5 in ops_present:
    op_blocks.append("""if (op == 5) {
          const float huge = 1e6f;
          float3 pnrm = float3(gm[g1 * 9 + 2], gm[g1 * 9 + 5], gm[g1 * 9 + 8]);
          const threadgroup float* mr = &gm[g2 * 9];
          float3 dv = xa1 - xa2;
          float3 pl = float3(
            mr[0] * dv.x + mr[3] * dv.y + mr[6] * dv.z,
            mr[1] * dv.x + mr[4] * dv.y + mr[7] * dv.z,
            mr[2] * dv.x + mr[5] * dv.y + mr[8] * dv.z);
          float3 nn = float3(
            mr[0] * pnrm.x + mr[3] * pnrm.y + mr[6] * pnrm.z,
            mr[1] * pnrm.x + mr[4] * pnrm.y + mr[7] * pnrm.z,
            mr[2] * pnrm.x + mr[5] * pnrm.y + mr[8] * pnrm.z);
          int vadr = pair_vadr[p];
          int gadr = pair_gadr[p];
          int vnum = (pair_usegraph[p] != 0) ? mesh_graph[gadr] : pair_vertnum[p];
          int lv = -1;
          float max_support = -huge;
          if (pair_usegraph[p] == 0) {
            for (int i = 0; i < vnum; ++i) {
              float sup = g_dot3(pl - G_MESH_VERT(vadr, i), nn);
              if (sup > max_support) { max_support = sup; lv = i; }
            }
          } else {
            int prev = -1; int imax = 0;
            while (true) {
              prev = imax;
              int ii = mesh_graph[gadr + 2 + imax];
              while (mesh_graph[gadr + 2 + 2 * vnum + ii] >= 0) {
                int subidx = mesh_graph[gadr + 2 + 2 * vnum + ii];
                float sup = g_dot3(pl - G_MESH_VERT(vadr, mesh_graph[gadr + 2 + vnum + subidx]), nn);
                if (sup > max_support) { max_support = sup; imax = subidx; }
                ii += 1;
              }
              if (imax == prev) break;
            }
            lv = mesh_graph[gadr + 2 + vnum + imax];
          }
          if (lv >= 0 && max_support > -margin_c) {
            float3 n0, t10;
            g_make_nt1(pnrm, &n0, &t10);
            float d0 = -max_support;
            if (d0 - margin_c < 0.0f) {
              v_pos[0] = d0 - margin_c;
              v_cpt[0] = (xa2 + g_mv_tg(mr, G_MESH_VERT(vadr, lv))) - 0.5f * d0 * pnrm;
              v_nrm[0] = n0; v_t1[0] = t10;
              n_valid = 1;
            }
            int nc = 1;
            if (pair_polyadr[p] >= 0) {
              int pmapadr = mesh_polymapadr[vadr + lv];
              int pmapnum = mesh_polymapnum[vadr + lv];
              int best_poly = -1;
              float best_dot = 1.0f;
              for (int i = 0; i < pmapnum; ++i) {
                int pidx = mesh_polymap[pmapadr + i];
                int pn_adr = (pair_polyadr[p] + pidx) * 3;
                float ndot = mesh_polynormal[pn_adr + 0] * nn.x + mesh_polynormal[pn_adr + 1] * nn.y + mesh_polynormal[pn_adr + 2] * nn.z;
                if (ndot < best_dot) { best_dot = ndot; best_poly = pidx; }
              }
              if (best_poly >= 0) {
                int fvadr = mesh_polyvertadr[pair_polyadr[p] + best_poly];
                int fvnum = mesh_polyvertnum[pair_polyadr[p] + best_poly];
                int a = 0;
                for (int i = 0; i < fvnum; ++i) {
                  if (mesh_polyvert[fvadr + i] == lv) { a = i; break; }
                }
                int ia = a, ib = (a + 1) % fvnum, ic = (a + 2) % fvnum, idd = (a + 3) % fvnum;
                int nf = fvnum <= 4 ? fvnum : 4;
                if (fvnum > 4) {
                  float m = g_area4(G_MESH_VERT(vadr, mesh_polyvert[fvadr + ia]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + ib]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + ic]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + idd]));
                  while (true) {
                    int dn = (idd + 1) % fvnum;
                    float mn = g_area4(G_MESH_VERT(vadr, mesh_polyvert[fvadr + ia]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + ib]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + ic]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + dn]));
                    if (mn <= m) break;
                    idd = dn; m = mn;
                    while (true) {
                      int cn = (ic + 1) % fvnum;
                      mn = g_area4(G_MESH_VERT(vadr, mesh_polyvert[fvadr + ia]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + ib]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + cn]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + idd]));
                      if (mn <= m) break;
                      ic = cn; m = mn;
                    }
                    while (true) {
                      int bn = (ib + 1) % fvnum;
                      mn = g_area4(G_MESH_VERT(vadr, mesh_polyvert[fvadr + ia]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + bn]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + ic]), G_MESH_VERT(vadr, mesh_polyvert[fvadr + idd]));
                      if (mn <= m) break;
                      ib = bn; m = mn;
                    }
                  }
                }
                for (int i = 1; i < nf && nc < 4; ++i) {
                  int fj = (i == 1) ? ib : ((i == 2) ? ic : idd);
                  float3 wp = xa2 + g_mv_tg(mr, G_MESH_VERT(vadr, mesh_polyvert[fvadr + fj]));
                  float vdist = g_dot3(pnrm, wp - xa1);
                  if (vdist > margin_c) continue;
                  if (g_dot3(pnrm, wp - xa2) > 0.0f) continue;
                  nc += 1;
                  if (vdist - margin_c < 0.0f) {
                    PUSH_PT(vdist - margin_c, wp - 0.5f * vdist * pnrm, n0, t10);
                  }
                }
              }
            }
          }
        }""")
  if 6 in ops_present:
    op_blocks.append(f"""if (op == 6) {{
          int k1s = geom_sdf_kind[g1];
          int k2s = geom_sdf_kind[g2];
          float r1sf = geom_sdf_attr[g1 * 3];
          float r2sf = geom_sdf_attr[g2 * 3];
          int t1sf = geom_type_i[g1];
          float3 sz1 = float3(geom_size[g1 * 3 + 0], geom_size[g1 * 3 + 1], geom_size[g1 * 3 + 2]);
          float3 sz2 = float3(geom_size[g2 * 3 + 0], geom_size[g2 * 3 + 1], geom_size[g2 * 3 + 2]);
          thread float relmat[9];
          relmat[0] = gm[g1 * 9 + 0] * gm[g2 * 9 + 0] + gm[g1 * 9 + 3] * gm[g2 * 9 + 3] + gm[g1 * 9 + 6] * gm[g2 * 9 + 6];
          relmat[1] = gm[g1 * 9 + 0] * gm[g2 * 9 + 1] + gm[g1 * 9 + 3] * gm[g2 * 9 + 4] + gm[g1 * 9 + 6] * gm[g2 * 9 + 7];
          relmat[2] = gm[g1 * 9 + 0] * gm[g2 * 9 + 2] + gm[g1 * 9 + 3] * gm[g2 * 9 + 5] + gm[g1 * 9 + 6] * gm[g2 * 9 + 8];
          relmat[3] = gm[g1 * 9 + 1] * gm[g2 * 9 + 0] + gm[g1 * 9 + 4] * gm[g2 * 9 + 3] + gm[g1 * 9 + 7] * gm[g2 * 9 + 6];
          relmat[4] = gm[g1 * 9 + 1] * gm[g2 * 9 + 1] + gm[g1 * 9 + 4] * gm[g2 * 9 + 4] + gm[g1 * 9 + 7] * gm[g2 * 9 + 7];
          relmat[5] = gm[g1 * 9 + 1] * gm[g2 * 9 + 2] + gm[g1 * 9 + 4] * gm[g2 * 9 + 5] + gm[g1 * 9 + 7] * gm[g2 * 9 + 8];
          relmat[6] = gm[g1 * 9 + 2] * gm[g2 * 9 + 0] + gm[g1 * 9 + 5] * gm[g2 * 9 + 3] + gm[g1 * 9 + 8] * gm[g2 * 9 + 6];
          relmat[7] = gm[g1 * 9 + 2] * gm[g2 * 9 + 1] + gm[g1 * 9 + 5] * gm[g2 * 9 + 4] + gm[g1 * 9 + 8] * gm[g2 * 9 + 7];
          relmat[8] = gm[g1 * 9 + 2] * gm[g2 * 9 + 2] + gm[g1 * 9 + 5] * gm[g2 * 9 + 5] + gm[g1 * 9 + 8] * gm[g2 * 9 + 8];
          float3 dpos = xa2 - xa1;
          float3 relpos = float3(
            gm[g1 * 9 + 0] * dpos.x + gm[g1 * 9 + 3] * dpos.y + gm[g1 * 9 + 6] * dpos.z,
            gm[g1 * 9 + 1] * dpos.x + gm[g1 * 9 + 4] * dpos.y + gm[g1 * 9 + 7] * dpos.z,
            gm[g1 * 9 + 2] * dpos.x + gm[g1 * 9 + 5] * dpos.y + gm[g1 * 9 + 8] * dpos.z);
          float3 c1 = float3(geom_aabb[g1 * 6 + 0], geom_aabb[g1 * 6 + 1], geom_aabb[g1 * 6 + 2]);
          float3 h1 = float3(geom_aabb[g1 * 6 + 3], geom_aabb[g1 * 6 + 4], geom_aabb[g1 * 6 + 5]);
          float3 c2 = float3(geom_aabb[g2 * 6 + 0], geom_aabb[g2 * 6 + 1], geom_aabb[g2 * 6 + 2]);
          float3 h2 = float3(geom_aabb[g2 * 6 + 3], geom_aabb[g2 * 6 + 4], geom_aabb[g2 * 6 + 5]);
          float3 c2g_min = float3(1e30f);
          float3 c2g_max = float3(-1e30f);
          for (int jj = 0; jj < 8; ++jj) {{
            float3 v = float3(
              h2.x * ((jj & 1) != 0 ? 1.0f : -1.0f),
              h2.y * ((jj & 2) != 0 ? 1.0f : -1.0f),
              h2.z * ((jj & 4) != 0 ? 1.0f : -1.0f));
            float3 fv = g_mv(relmat, v + c2) + relpos;
            c2g_min = metal::min(c2g_min, fv);
            c2g_max = metal::max(c2g_max, fv);
          }}
          float3 bmin = metal::max(c1 - h1, c2g_min);
          float3 bmax = metal::min(c1 + h1, c2g_max);
          thread float cand_d[6];
          thread float cand_x[18];
          for (int ii = 0; ii < 6; ++ii) cand_d[ii] = 1e9f;
          if (bmax.x >= bmin.x && bmax.y >= bmin.y && bmax.z >= bmin.z) {{
            float3 bext = bmax - bmin;
            for (int ii = 0; ii < {SDFPTS}; ++ii) {{
              float3 xg1 = bmin + bext * float3(g_halton(ii, 2), g_halton(ii, 3), g_halton(ii, 5));
              float3 xw = g_mv_tg(&gm[g1 * 9], xg1) + xa1;
              float3 dd = xw - xa2;
              thread float xx[3];
              xx[0] = gm[g2 * 9 + 0] * dd.x + gm[g2 * 9 + 3] * dd.y + gm[g2 * 9 + 6] * dd.z;
              xx[1] = gm[g2 * 9 + 1] * dd.x + gm[g2 * 9 + 4] * dd.y + gm[g2 * 9 + 7] * dd.z;
              xx[2] = gm[g2 * 9 + 2] * dd.x + gm[g2 * 9 + 5] * dd.y + gm[g2 * 9 + 8] * dd.z;
              thread float dout[1];
              thread float xout[3];
              dout[0] = 1e9f;
              xout[0] = xx[0]; xout[1] = xx[1]; xout[2] = xx[2];
              g_sdf_step(t1sf, xx, sz1, sz2, k1s, k2s, r1sf, r2sf, relmat, relpos, {SDFIT}, false, dout, xout);
              g_sdf_step(t1sf, xout, sz1, sz2, k1s, k2s, r1sf, r2sf, relmat, relpos, 1, true, dout, xout);
              if (dout[0] < cand_d[5]) {{
                int slot = 5;
                while (slot > 0 && cand_d[slot - 1] > dout[0]) {{
                  cand_d[slot] = cand_d[slot - 1];
                  cand_x[slot * 3 + 0] = cand_x[(slot - 1) * 3 + 0];
                  cand_x[slot * 3 + 1] = cand_x[(slot - 1) * 3 + 1];
                  cand_x[slot * 3 + 2] = cand_x[(slot - 1) * 3 + 2];
                  slot -= 1;
                }}
                cand_d[slot] = dout[0];
                cand_x[slot * 3 + 0] = xout[0];
                cand_x[slot * 3 + 1] = xout[1];
                cand_x[slot * 3 + 2] = xout[2];
              }}
            }}
          }}
          for (int ii = 0; ii < 6; ++ii) {{
            if (cand_d[ii] > 1e8f) break;
            if (cand_d[ii] - margin_c >= 0.0f) continue;
            float3 xv = float3(cand_x[ii * 3 + 0], cand_x[ii * 3 + 1], cand_x[ii * 3 + 2]);
            float3 xv1 = g_mv(relmat, xv) + relpos;
            float3 gr1 = g_sdf_grad(t1sf, xv1, sz1, k1s, r1sf);
            float3 g1t = g_normalize3(float3(
              relmat[0] * gr1.x + relmat[3] * gr1.y + relmat[6] * gr1.z,
              relmat[1] * gr1.x + relmat[4] * gr1.y + relmat[7] * gr1.z,
              relmat[2] * gr1.x + relmat[5] * gr1.y + relmat[8] * gr1.z));
            float3 g2n = g_normalize3(g_sdf_grad(8, xv, sz2, k2s, r2sf));
            float3 nloc = g_normalize3(g1t - g2n);
            float3 posw = g_mv_tg(&gm[g2 * 9], xv) + xa2;
            float3 nw = g_mv_tg(&gm[g2 * 9], nloc);
            float3 n0, t10;
            g_make_nt1(nw, &n0, &t10);
            PUSH_PT(cand_d[ii] - margin_c, posw - nw * (0.5f * cand_d[ii]), n0, t10);
          }}
        }}""")
  if 7 in ops_present:
    op_blocks.append("""if (op == 7) {
          float3 pnrm = float3(gm[g1 * 9 + 2], gm[g1 * 9 + 5], gm[g1 * 9 + 8]);
          const threadgroup float* mr = &gm[g2 * 9];
          float3 nn = float3(
            mr[0] * pnrm.x + mr[3] * pnrm.y + mr[6] * pnrm.z,
            mr[1] * pnrm.x + mr[4] * pnrm.y + mr[7] * pnrm.z,
            mr[2] * pnrm.x + mr[5] * pnrm.y + mr[8] * pnrm.z);
          float3 hs = float3(geom_size[g2 * 3 + 0], geom_size[g2 * 3 + 1], geom_size[g2 * 3 + 2]);
          float ax = metal::abs(nn.x), ay = metal::abs(nn.y), az = metal::abs(nn.z);
          int face_axis = 0;
          float amax = ax;
          if (ay > amax) { face_axis = 1; amax = ay; }
          if (az > amax) { face_axis = 2; }
          float nface = face_axis == 0 ? nn.x : (face_axis == 1 ? nn.y : nn.z);
          float fsgn = nface > 0.0f ? -1.0f : 1.0f;
          float3 n0, t10;
          g_make_nt1(pnrm, &n0, &t10);
          int nc = 0;
          for (int i = 0; i < 8; ++i) {
            float3 v = float3(
              ((i & 1) != 0 ? 1.0f : -1.0f) * hs.x,
              ((i & 2) != 0 ? 1.0f : -1.0f) * hs.y,
              ((i & 4) != 0 ? 1.0f : -1.0f) * hs.z);
            float vface = face_axis == 0 ? v.x : (face_axis == 1 ? v.y : v.z);
            float hface = face_axis == 0 ? hs.x : (face_axis == 1 ? hs.y : hs.z);
            if (vface != fsgn * hface) continue;
            float3 wp = xa2 + g_mv_tg(mr, v);
            float d = g_dot3(pnrm, wp - xa1);
            if (d > margin_c) continue;
            nc += 1;
            if (d - margin_c < 0.0f) {
              PUSH_PT(d - margin_c, wp - 0.5f * d * pnrm, n0, t10);
            }
            if (nc >= 4) break;
          }
        }""")
  if 8 in ops_present or 9 in ops_present:
    op_blocks.append("""if (op == 8 || op == 9) {
          const threadgroup float* mr = &gm[g2 * 9];
          float3 ax1 = float3(gm[g1 * 9 + 2], gm[g1 * 9 + 5], gm[g1 * 9 + 8]);
          float3 dv = xa1 - xa2;
          float3 al = float3(
            mr[0] * dv.x + mr[3] * dv.y + mr[6] * dv.z,
            mr[1] * dv.x + mr[4] * dv.y + mr[7] * dv.z,
            mr[2] * dv.x + mr[5] * dv.y + mr[8] * dv.z);
          float3 av = float3(
            mr[0] * ax1.x + mr[3] * ax1.y + mr[6] * ax1.z,
            mr[1] * ax1.x + mr[4] * ax1.y + mr[7] * ax1.z,
            mr[2] * ax1.x + mr[5] * ax1.y + mr[8] * ax1.z);
          float3 hs = float3(geom_size[g2 * 3 + 0], geom_size[g2 * 3 + 1], geom_size[g2 * 3 + 2]);
          float hl = (op == 8) ? hl1 : 0.0f;
          float3 a0 = al - av * hl;
          float3 a1p = al + av * hl;
          float3 ab = a1p - a0;
          float3 pt = 0.5f * (a0 + a1p);
          for (int it = 0; it < 6; ++it) {
            float3 q = float3(
              metal::clamp(pt.x, -hs.x, hs.x),
              metal::clamp(pt.y, -hs.y, hs.y),
              metal::clamp(pt.z, -hs.z, hs.z));
            float t = metal::clamp(g_dot3(q - a0, ab) / (g_dot3(ab, ab) + 1e-9f), 0.0f, 1.0f);
            pt = a0 + t * ab;
          }
          float3 q = float3(
            metal::clamp(pt.x, -hs.x, hs.x),
            metal::clamp(pt.y, -hs.y, hs.y),
            metal::clamp(pt.z, -hs.z, hs.z));
          float3 dloc = q - pt;
          float dl = metal::sqrt(g_dot3(dloc, dloc));
          float3 nl = float3(0.0f, 0.0f, 1.0f);
          float d = 0.0f;
          float cpoff = 0.0f;
          if (dl > 1e-6f) {
            nl = dloc / dl;
            d = dl - r1s;
            cpoff = r1s + 0.5f * d;
          } else {
            float dx = hs.x - metal::abs(pt.x);
            float dy = hs.y - metal::abs(pt.y);
            float dz = hs.z - metal::abs(pt.z);
            float depth = dx;
            nl = float3(pt.x >= 0.0f ? 1.0f : -1.0f, 0.0f, 0.0f);
            if (dy < depth) { depth = dy; nl = float3(0.0f, pt.y >= 0.0f ? 1.0f : -1.0f, 0.0f); }
            if (dz < depth) { depth = dz; nl = float3(0.0f, 0.0f, pt.z >= 0.0f ? 1.0f : -1.0f); }
            d = -(depth + r1s);
            cpoff = 0.5f * (r1s + depth);
          }
          if (d - margin_c < 0.0f) {
            float3 nw = g_mv_tg(mr, nl);
            float3 pw = xa2 + g_mv_tg(mr, pt);
            v_pos[0] = d - margin_c;
            v_cpt[0] = pw + nw * cpoff;
            g_make_nt1(nw, &v_nrm[0], &v_t1[0]);
            n_valid = 1;
          }
        }""")
  narrowphase_code = " else ".join(op_blocks) if op_blocks else "{}"
  return narrowphase_code


def _build_const_tables(
  i_sources: dict | None,
  used_inames: list[str],
  mbf_np,
  adr_f: dict[str, int] | None = None,
  used_fnames: list[str] | None = None,
  max_const_bytes: int = 56 * 1024,
  i_caps: dict[str, int] | None = None,
) -> tuple[str, dict[str, int], dict[str, int], bool, bool]:
  """Builds Metal `constant` address-space arrays when tables fit in hardware constant cache."""
  if i_sources is None:
    return "", {}, {}, False, False
  import numpy as np

  raw_i = []
  for nm in used_inames:
    arr = np.asarray(i_sources[nm], np.int32).reshape(-1)
    if i_caps is not None and nm in i_caps:
      arr = arr[: max(1, i_caps[nm])]
    raw_i.append((nm, arr))
  all_min = min((int(a.min()) for _, a in raw_i if a.size > 0), default=0)
  all_max = max((int(a.max()) for _, a in raw_i if a.size > 0), default=0)
  tot_i = sum(a.size for _, a in raw_i)
  use_short = bool(tot_i * 4 > 48 * 1024 and all_min >= -32768 and all_max <= 32767)
  elem_b = 2 if use_short else 4

  c_arrs, c_adr, cur_i = [], {}, 0
  for nm, arr in raw_i:
    if (cur_i + arr.size) * elem_b <= 48 * 1024:
      c_adr[nm] = cur_i
      c_arrs.append(arr)
      cur_i += arr.size
  if not c_adr:
    return "", {}, {}, False, False
  c_mif = np.concatenate(c_arrs) if cur_i > 0 else np.zeros(1, np.int32)
  mif_bytes = c_mif.size * elem_b
  ctype = "short" if use_short else "int"
  cmif_lit = ",".join(str(int(x)) for x in c_mif)
  hdr = f"\nstatic constant {ctype} c_mif[{c_mif.size}] = {{{cmif_lit}}};\n"
  c_fadr: dict[str, int] = {}
  embed_mbf = False
  if mbf_np is not None:
    flat_f = np.asarray(mbf_np, np.float32).reshape(-1)
    if adr_f is not None:
      ordered_f = sorted(adr_f.items(), key=lambda kv: kv[1])
      f_bounds = {
        nm: (off, ordered_f[i + 1][1] if i + 1 < len(ordered_f) else int(flat_f.size))
        for i, (nm, off) in enumerate(ordered_f)
      }
      cand_f = [nm for nm in (used_fnames if used_fnames is not None else list(adr_f.keys())) if nm in f_bounds]
      cand_f.sort(key=lambda nm: (f_bounds[nm][1] - f_bounds[nm][0], adr_f[nm]))
      f_arrs, cur_f = [], 0
      for nm in cand_f:
        s0, s1 = f_bounds[nm]
        sz = max(0, s1 - s0)
        if sz == 0:
          c_fadr[nm] = cur_f
          continue
        if mif_bytes + (cur_f + sz) * 4 <= max_const_bytes:
          c_fadr[nm] = cur_f
          f_arrs.append(flat_f[s0:s1])
          cur_f += sz
      if cur_f > 0:
        c_mbf = np.concatenate(f_arrs)
        cmbf_lit = ",".join(f"{float(x)!r}f" for x in c_mbf)
        hdr += f"static constant float c_mbf[{c_mbf.size}] = {{{cmbf_lit}}};\n"
        embed_mbf = True
    elif (mif_bytes + flat_f.size * 4) <= max_const_bytes:
      cmbf_lit = ",".join(f"{float(x)!r}f" for x in flat_f)
      hdr += f"static constant float c_mbf[{flat_f.size}] = {{{cmbf_lit}}};\n"
      embed_mbf = True
  return hdr, c_adr, c_fadr, True, embed_mbf


def step_source_v3(
  t: dict,
  adr_f: dict[str, int],
  adr_i: dict[str, int],
  adr_s: dict[str, int],
  ops_present: frozenset[int],
  i_sources: dict | None = None,
  mbf_np=None,
) -> tuple[str, str]:
  """Fused single-kernel 32-lane SIMDgroup-per-world step (dyn + solve + Euler)."""
  lay = _v3_layout(t)
  NB, NJ, NQ, NV = t["NBODY"], t["NJNT"], t["NQ"], t["NV"]
  NGE, NCH, RCH, NU = t["NGEOM"], t["NCH"], t["RCH"], t["NU"]
  NP, RC, NFR, NLIM = t["NP"], t["RC"], t["NFR"], t["NLIM"]
  BF, MS = t["BF"], t["MS"]
  SDFPTS, SDFIT = t["SDFPTS"], t["SDFIT"]
  NL = t["NL"]
  NTREE, MAX_TNV, UTNV = t["NTREE"], t["MAX_TNV"], t["UTNV"]
  NROOTS = max(1, t.get("NROOTS", 1))
  ANY_OFF_TREE = 1 if t.get("ANY_OFF_TREE", True) else 0
  MAX_PTS = max(1, t["MAX_PTS"])
  MAX_NDIM = max(1, t["MAX_NDIM"])
  ACT_UNIQ = 1 if t["ACT_UNIQ"] else 0
  ITER, LSITER = t["ITER"], t["LSITER"]
  WS, ED = t["WARMSTART"], t["EULERDAMP"]

  CON_CAP = lay["CON_CAP"]
  CW_STR = lay["CW_STR"]
  BLK_ONLY = lay["BLK_ONLY"]
  BLK_STRIDE = lay["BLK_STRIDE"]
  H_CAP = lay["H_CAP"]
  M_CAP = lay["M_CAP"]
  NQ_CAP = lay["NQ_CAP"]
  NV_CAP = lay["NV_CAP"]
  CDOF_CAP = lay["CDOF_CAP"]
  RCOM_CAP = lay["RCOM_CAP"]
  RC_CAP = lay["RC_CAP"]
  LIM_CAP = lay["LIM_CAP"]
  POOL_CAP = lay["POOL_CAP"]

  narrowphase_code = _narrowphase_msl(ops_present, SDFPTS, SDFIT)

  act_code = ""
  if NU > 0:
    if ACT_UNIQ:
      act_code = f"""
    for (int u = lane; u < {NU}; u += 32) {{
      int j = act_trnid[u];
      int dof = jnt_dofadr[j];
      int qa = jnt_qposadr[j];
      float gear = act_gear[u];
      float c = ctrl_in[w * {NU} + u];
      if (act_ctrllimited[u] != 0) c = metal::clamp(c, act_ctrlrange[u * 2 + 0], act_ctrlrange[u * 2 + 1]);
      float force = act_gainprm[u * 6 + 0] * c
        + (act_biasprm[u * 6 + 0] + act_biasprm[u * 6 + 1] * (sh_qpos[qa] * gear) + act_biasprm[u * 6 + 2] * (gear * sh_qvel[dof]));
      if (act_forcelimited[u] != 0) force = metal::clamp(force, act_forcerange[u * 2 + 0], act_forcerange[u * 2 + 1]);
      sh_smooth[dof] += gear * force;
    }}
    SBAR();"""
    else:
      act_code = f"""
    if (lane == 0) {{
      for (int u = 0; u < {NU}; ++u) {{
        int j = act_trnid[u];
        int dof = jnt_dofadr[j];
        int qa = jnt_qposadr[j];
        float gear = act_gear[u];
        float c = ctrl_in[w * {NU} + u];
        if (act_ctrllimited[u] != 0) c = metal::clamp(c, act_ctrlrange[u * 2 + 0], act_ctrlrange[u * 2 + 1]);
        float force = act_gainprm[u * 6 + 0] * c
          + (act_biasprm[u * 6 + 0] + act_biasprm[u * 6 + 1] * (sh_qpos[qa] * gear) + act_biasprm[u * 6 + 2] * (gear * sh_qvel[dof]));
        if (act_forcelimited[u] != 0) force = metal::clamp(force, act_forcerange[u * 2 + 0], act_forcerange[u * 2 + 1]);
        sh_smooth[dof] += gear * force;
      }}
    }}
    SBAR();"""

  fl_expr = f"((r < {NFR}) ? fr_fl[r] : 0.0f)" if NFR > 0 else "0.0f"
  push_cases = "\n".join(
    f"      case {k}: v_pos[{k}] = (_p); v_cpt[{k}] = (_c); v_nrm[{k}] = (_n); v_t1[{k}] = (_t); break; \\"
    for k in range(MAX_PTS)
  )

  rot_emit_rows = (
    """
              float3 jrd = va2 - va1;
              if (nd > 4) {
                float e3 = pair_friction[p * 5 + 2] * g_dot3(jrd, nrm);
                sh_Dd[r0 + 4] = Dv; sh_Dd[r0 + 5] = Dv;
                sh_Jaref[r0 + 4] = pterm + kb3[1] * (base0 + e3);
                sh_Jaref[r0 + 5] = pterm + kb3[1] * (base0 - e3);
              }
              if (nd > 6) {
                float e4 = pair_friction[p * 5 + 3] * g_dot3(jrd, t1);
                sh_Dd[r0 + 6] = Dv; sh_Dd[r0 + 7] = Dv;
                sh_Jaref[r0 + 6] = pterm + kb3[1] * (base0 + e4);
                sh_Jaref[r0 + 7] = pterm + kb3[1] * (base0 - e4);
              }
              if (nd > 8) {
                float e5 = pair_friction[p * 5 + 4] * g_dot3(jrd, t2);
                sh_Dd[r0 + 8] = Dv; sh_Dd[r0 + 9] = Dv;
                sh_Jaref[r0 + 8] = pterm + kb3[1] * (base0 + e5);
                sh_Jaref[r0 + 9] = pterm + kb3[1] * (base0 - e5);
              }"""
    if MAX_NDIM > 4
    else ""
  )
  def _mac(s: str) -> str:
    return s.replace("\n", " \\\n")

  rot_jv_rows = _mac(
    """
              float3 jrd = va2 - va1;
              if (nd > 4) {
                float e3 = pair_friction[p * 5 + 2] * g_dot3(jrd, nrm);
                float v4 = base0 + e3, v5 = base0 - e3;
                (OUT_ARR)[r0 + 4] = (ADD_INPLACE) ? (v4 + (OUT_ARR)[r0 + 4]) : v4;
                (OUT_ARR)[r0 + 5] = (ADD_INPLACE) ? (v5 + (OUT_ARR)[r0 + 5]) : v5;
              }
              if (nd > 6) {
                float e4 = pair_friction[p * 5 + 3] * g_dot3(jrd, t1);
                float v6 = base0 + e4, v7 = base0 - e4;
                (OUT_ARR)[r0 + 6] = (ADD_INPLACE) ? (v6 + (OUT_ARR)[r0 + 6]) : v6;
                (OUT_ARR)[r0 + 7] = (ADD_INPLACE) ? (v7 + (OUT_ARR)[r0 + 7]) : v7;
              }
              if (nd > 8) {
                float e5 = pair_friction[p * 5 + 4] * g_dot3(jrd, t2);
                float v8 = base0 + e5, v9 = base0 - e5;
                (OUT_ARR)[r0 + 8] = (ADD_INPLACE) ? (v8 + (OUT_ARR)[r0 + 8]) : v8;
                (OUT_ARR)[r0 + 9] = (ADD_INPLACE) ? (v9 + (OUT_ARR)[r0 + 9]) : v9;
              }"""
    if MAX_NDIM > 4
    else ""
  )
  rot_fric_cw = _mac(
    f"""
          float3 tauc = float3(0.0f);
          if (nd > 4) {{
            float f4 = sh_force[r0 + 4], f5 = sh_force[r0 + 5];
            w0 += f4 + f5;
            tauc += (pair_friction[p * 5 + 2] * (f4 - f5)) * nrm;
          }}
          if (nd > 6) {{
            float f6 = sh_force[r0 + 6], f7 = sh_force[r0 + 7];
            w0 += f6 + f7;
            tauc += (pair_friction[p * 5 + 3] * (f6 - f7)) * t1;
          }}
          if (nd > 8) {{
            float f8 = sh_force[r0 + 8], f9 = sh_force[r0 + 9];
            w0 += f8 + f9;
            tauc += (pair_friction[p * 5 + 4] * (f8 - f9)) * t2;
          }}
          sh_cw[c * {CW_STR} + 3] = tauc.x;
          sh_cw[c * {CW_STR} + 4] = tauc.y;
          sh_cw[c * {CW_STR} + 5] = tauc.z;"""
    if MAX_NDIM > 4
    else ""
  )
  rot_fric_grad = (
    f" + g_dot3(ang, float3(sh_cw[c * {CW_STR} + 3], sh_cw[c * {CW_STR} + 4], sh_cw[c * {CW_STR} + 5]))"
    if MAX_NDIM > 4
    else ""
  )
  rot_fric_utmp = _mac(
    f"""
            if (nd > 4) {{
              float3 jrd = (a2 != 0 ? ang : float3(0.0f)) - (a1 != 0 ? ang : float3(0.0f));
              sh_u_tmp[3 * {MS} + k] = pair_friction[p * 5 + 2] * g_dot3(jrd, nrm);
              if (nd > 6) sh_u_tmp[4 * {MS} + k] = pair_friction[p * 5 + 3] * g_dot3(jrd, t1);
              if (nd > 8) sh_u_tmp[5 * {MS} + k] = pair_friction[p * 5 + 4] * g_dot3(jrd, t2);
            }}"""
    if MAX_NDIM > 4
    else ""
  )
  rot_rebuild_sd = _mac(
    """
            if (nd > 4) {
              float d4 = sh_squad[r0 + 4] ? dv : 0.0f, d5 = sh_squad[r0 + 5] ? dv : 0.0f;
              sm2 = d4 + d5; dm2 = d4 - d5; s0 += sm2;
            }
            if (nd > 6) {
              float d6 = sh_squad[r0 + 6] ? dv : 0.0f, d7 = sh_squad[r0 + 7] ? dv : 0.0f;
              sm3 = d6 + d7; dm3 = d6 - d7; s0 += sm3;
            }
            if (nd > 8) {
              float d8 = sh_squad[r0 + 8] ? dv : 0.0f, d9 = sh_squad[r0 + 9] ? dv : 0.0f;
              sm4 = d8 + d9; dm4 = d8 - d9; s0 += sm4;
            }"""
    if MAX_NDIM > 4
    else ""
  )
  rot_rebuild_acc = _mac(
    f"""
              if (nd > 4) {{
                float u2a = sh_u_tmp[3 * {MS} + ka], u2b = sh_u_tmp[3 * {MS} + kb];
                acc_h += dm2 * (u0a * u2b + u2a * u0b) + sm2 * u2a * u2b;
              }}
              if (nd > 6) {{
                float u3a = sh_u_tmp[4 * {MS} + ka], u3b = sh_u_tmp[4 * {MS} + kb];
                acc_h += dm3 * (u0a * u3b + u3a * u0b) + sm3 * u3a * u3b;
              }}
              if (nd > 8) {{
                float u4a = sh_u_tmp[5 * {MS} + ka], u4b = sh_u_tmp[5 * {MS} + kb];
                acc_h += dm4 * (u0a * u4b + u4a * u0b) + sm4 * u4a * u4b;
              }}"""
    if MAX_NDIM > 4
    else ""
  )

  _v3_prio = (
    "dof_pad", "dof_desc_ptr", "dof_desc_idx", "dof_depth",
    "tree_dof_adr", "tree_dof_num", "tri_full", "dof_cnum",
    "dof_local_mask", "dof_lvl_ptr", "dof_lvl_idx",
  )
  _v3_skip = {"tri_pairs", "tree_root", "tree_geom_ptr", "tree_geom_idx", "pair_tree12", "pair_order"}
  v3_inames = [k for k in _v3_prio if k in adr_i] + [
    k for k in adr_i.keys() if k not in _v3_skip and k not in _v3_prio
  ]
  v3_fnames = [k for k in adr_f.keys() if k != "opt_buf"]
  v3_icaps = {"tri_full": max(2, NCH * (NCH + 1), MS * (MS + 1))}
  const_hdr, c_adr_i, c_adr_f, has_cmif, has_cmbf = _build_const_tables(
    i_sources, v3_inames, mbf_np, adr_f=adr_f, used_fnames=v3_fnames, i_caps=v3_icaps
  )
  if has_cmif and not all(k in c_adr_i for k in _v3_prio):
    const_hdr, c_adr_i, c_adr_f, has_cmif, has_cmbf = "", {}, {}, False, False
  eff_i = c_adr_i if has_cmif else adr_i
  mif_tok = "c_mif" if has_cmif else "mif"

  pad_off = eff_i["dof_pad"]
  dptr_off = eff_i["dof_desc_ptr"]
  didx_off = eff_i["dof_desc_idx"]
  dep_off = eff_i["dof_depth"]
  tadr_off = eff_i["tree_dof_adr"]
  tnum_off = eff_i["tree_dof_num"]
  tf_off = eff_i["tri_full"]
  cnum_off = eff_i["dof_cnum"]
  lmask_off = eff_i["dof_local_mask"]
  dlp_off = eff_i["dof_lvl_ptr"]
  dli_off = eff_i["dof_lvl_idx"]
  NDL = max(1, t.get("NDL", 1))
  LPT = max(1, min(32, 32 // max(1, NTREE)))

  blk_static = UTNV if (NTREE > 1 and 0 < UTNV <= 32) else 0
  full_static = NV if (0 < NV <= 32) else 0
  tree_bn_static = UTNV if (0 < UTNV <= 32) else (NV if (NTREE == 1 and 0 < NV <= 32) else 0)

  tree_args = (
    f"{mif_tok}, {pad_off}, {dptr_off}, {didx_off}, {dep_off}, "
    f"{tadr_off}, {tnum_off}, {tf_off}, {cnum_off}, {lmask_off}, {dlp_off}, {dli_off}, lane"
  )

  if ED != 0:
    nefc0_code = f"""
      threadgroup float* sh_m_tmp = sh_tail;
      for (int i = lane; i < {M_CAP}; i += 32) sh_m_tmp[i] = sh_M[i];
      SBAR();
      v3_tree_chol<{NCH}, {NTREE}>(sh_m_tmp, {tree_args});
      v3_tree_solve<{NCH}, {NTREE}>(sh_m_tmp, sh_smooth, sh_acc, sh_search, {tree_args});
      for (int d = lane; d < {NV}; d += 32) {{
        warm_out[w * {NV} + d] = sh_acc[d];
        sh_M[d * {NCH}] += dt * dof_damping[d];
      }}
      SBAR();
      v3_tree_chol<{NCH}, {NTREE}>(sh_M, {tree_args});
      v3_tree_solve<{NCH}, {NTREE}>(sh_M, sh_smooth, sh_acc, sh_search, {tree_args});"""
    ed_tail_code = f"""
      threadgroup float* sh_ed_rhs = sh_tail;
      MATVEC_M(sh_acc, sh_ed_rhs);
      for (int d = lane; d < {NV}; d += 32) sh_M[d * {NCH}] += dt * dof_damping[d];
      SBAR();
      v3_tree_chol<{NCH}, {NTREE}>(sh_M, {tree_args});
      v3_tree_solve<{NCH}, {NTREE}>(sh_M, sh_ed_rhs, sh_acc, sh_search, {tree_args});"""
  else:
    nefc0_code = f"""
      v3_tree_chol<{NCH}, {NTREE}>(sh_M, {tree_args});
      v3_tree_solve<{NCH}, {NTREE}>(sh_M, sh_smooth, sh_acc, sh_search, {tree_args});
      for (int d = lane; d < {NV}; d += 32) warm_out[w * {NV} + d] = sh_acc[d];"""
    ed_tail_code = ""

  if WS != 0:
    ws_init_code = f"""
      for (int i = lane; i < {NV}; i += 32) {{
        sh_acc[i] = (sub == 0) ? warm_in[w * {NV} + i] : warm_out[w * {NV} + i];
      }}
      SBAR();"""
  else:
    ws_init_code = f"""
      threadgroup float* sh_m_tmp = sh_tail;
      for (int i = lane; i < {M_CAP}; i += 32) sh_m_tmp[i] = sh_M[i];
      SBAR();
      v3_tree_chol<{NCH}, {NTREE}>(sh_m_tmp, {tree_args});
      v3_tree_solve<{NCH}, {NTREE}>(sh_m_tmp, sh_smooth, sh_acc, sh_search, {tree_args});"""

  if BLK_ONLY:
    dense_chol_call = f"""for (int tb = 0; tb < {NTREE}; ++tb) {{
          v3_chol_row(sh_h_tri + tb * {BLK_STRIDE}, tree_dof_num[tb], lane);
        }}"""
    dense_solve_call = f"""for (int tb = 0; tb < {NTREE}; ++tb) {{
          int b0 = tree_dof_adr[tb];
          v3_solve_sub<{blk_static}>(sh_h_tri + tb * {BLK_STRIDE}, sh_search + b0, sh_search + b0, 0, tree_dof_num[tb], lane);
        }}"""
  elif NTREE > 1:
    dense_chol_call = f"""if (allow_blk) {{
          for (int tb = 0; tb < {NTREE}; ++tb) {{
            v3_chol_row_off(sh_h_tri, tree_dof_adr[tb], tree_dof_num[tb], lane);
          }}
        }} else {{
          v3_chol_row(sh_h_tri, {NV}, lane);
        }}"""
    dense_solve_call = f"""if (allow_blk) {{
          for (int tb = 0; tb < {NTREE}; ++tb) {{
            v3_solve_sub<{blk_static}>(sh_h_tri, sh_search, sh_search, tree_dof_adr[tb], tree_dof_num[tb], lane);
          }}
        }} else {{
          v3_solve_sub<{full_static}>(sh_h_tri, sh_search, sh_search, 0, {NV}, lane);
        }}"""
  else:
    dense_chol_call = f"v3_chol_row(sh_h_tri, {NV}, lane);"
    dense_solve_call = f"v3_solve_sub<{full_static}>(sh_h_tri, sh_search, sh_search, 0, {NV}, lane);"

  if ANY_OFF_TREE:
    h_write_tri = _mac(
      f"""if ({BLK_ONLY}) {{
              int tba = 0, tbb = 0;
              for (int ti = 1; ti < {NTREE}; ++ti) {{
                if (da >= tree_dof_adr[ti]) tba = ti;
                if (db >= tree_dof_adr[ti]) tbb = ti;
              }}
              if (tba == tbb) {{
                int b0 = tree_dof_adr[tba];
                float sc_c = (pair_cross[p] != 0) ? 2.0f : 1.0f;
                sh_h_tri[tba * {BLK_STRIDE} + TRI(da - b0, db - b0)] += sc_c * acc_h;
              }}
            }} else {{
              sh_h_tri[TRI(da, db)] += acc_h;
            }}"""
    )
    rebuild_and_chol = f"""if (use_tree_h) {{
        REBUILD_TREE_H();
        v3_tree_chol<{NCH}, {NTREE}>(sh_h_tri, {tree_args});
      }} else {{
        REBUILD_DENSE_H();
        {dense_chol_call}
      }}"""
    solve_step_code = f"""if (use_tree_h) {{
          v3_tree_solve<{NCH}, {NTREE}>(sh_h_tri, sh_search, sh_search, sh_tail + {NV_CAP}, {tree_args});
        }} else {{
          {dense_solve_call}
        }}"""
  else:
    h_write_tri = "{}"
    rebuild_and_chol = f"""REBUILD_TREE_H();
      v3_tree_chol<{NCH}, {NTREE}>(sh_h_tri, {tree_args});"""
    solve_step_code = f"v3_tree_solve<{NCH}, {NTREE}>(sh_h_tri, sh_search, sh_search, sh_tail + {NV_CAP}, {tree_args});"

  v3_helpers = """
static inline void v3_chol_row(threadgroup float* A, int bn, int lane) {
  for (int k = 0; k < bn; ++k) {
    int diag = ((k * (k + 1)) >> 1) + k;
    if (lane == 0) A[diag] = metal::sqrt(metal::max(A[diag], 1e-30f));
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    float inv_dk = 1.0f / A[diag];
    for (int i = k + 1 + lane; i < bn; i += 32) {
      A[((i * (i + 1)) >> 1) + k] *= inv_dk;
    }
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int i = k + 1 + lane; i < bn; i += 32) {
      int rbase = (i * (i + 1)) >> 1;
      float lik = A[rbase + k];
      if (lik != 0.0f) {
        for (int j = k + 1; j <= i; ++j) {
          A[rbase + j] -= lik * A[((j * (j + 1)) >> 1) + k];
        }
      }
    }
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  }
}

static inline void v3_chol_row_off(threadgroup float* A, int b0, int bn, int lane) {
  for (int k = 0; k < bn; ++k) {
    int gk = b0 + k;
    int diag = ((gk * (gk + 1)) >> 1) + gk;
    if (lane == 0) A[diag] = metal::sqrt(metal::max(A[diag], 1e-30f));
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    float inv_dk = 1.0f / A[diag];
    for (int i = k + 1 + lane; i < bn; i += 32) {
      int gi = b0 + i;
      A[((gi * (gi + 1)) >> 1) + gk] *= inv_dk;
    }
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int i = k + 1 + lane; i < bn; i += 32) {
      int gi = b0 + i;
      int rbase = (gi * (gi + 1)) >> 1;
      float lik = A[rbase + gk];
      if (lik != 0.0f) {
        for (int j = k + 1; j <= i; ++j) {
          int gj = b0 + j;
          A[rbase + gj] -= lik * A[((gj * (gj + 1)) >> 1) + gk];
        }
      }
    }
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  }
}

template <int BN_STATIC>
static inline void v3_solve_sub(
  const threadgroup float* sh_h_tri, const threadgroup float* rhs, threadgroup float* dst,
  int b0, int bn, int lane
) {
  if (BN_STATIC > 0 && BN_STATIC <= 32) {
    float yi = (lane < BN_STATIC) ? rhs[b0 + lane] : 0.0f;
    #pragma clang loop unroll(full)
    for (int k = 0; k < BN_STATIC; ++k) {
      int gk = b0 + k;
      if (lane == k) yi /= sh_h_tri[((gk * (gk + 1)) >> 1) + gk];
      float yk = metal::simd_broadcast(yi, (ushort)k);
      if (lane > k && lane < BN_STATIC) {
        int gl = b0 + lane;
        yi -= sh_h_tri[((gl * (gl + 1)) >> 1) + gk] * yk;
      }
    }
    #pragma clang loop unroll(full)
    for (int k = BN_STATIC - 1; k >= 0; --k) {
      int gk = b0 + k;
      if (lane == k) yi /= sh_h_tri[((gk * (gk + 1)) >> 1) + gk];
      float xk = metal::simd_broadcast(yi, (ushort)k);
      if (lane < k) {
        yi -= sh_h_tri[((gk * (gk + 1)) >> 1) + (b0 + lane)] * xk;
      }
    }
    if (lane < BN_STATIC) dst[b0 + lane] = yi;
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  } else {
    for (int i = 0; i < bn; ++i) {
      int gi = b0 + i;
      int rbase = (gi * (gi + 1)) >> 1;
      float ps = 0.0f;
      for (int j = lane; j < i; j += 32) ps += sh_h_tri[rbase + b0 + j] * dst[b0 + j];
      float tot = metal::simd_sum(ps);
      if (lane == 0) dst[gi] = (rhs[gi] - tot) / sh_h_tri[rbase + gi];
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    for (int i = bn - 1; i >= 0; --i) {
      int gi = b0 + i;
      float ps = 0.0f;
      for (int j = i + 1 + lane; j < bn; j += 32) {
        int gj = b0 + j;
        ps += sh_h_tri[((gj * (gj + 1)) >> 1) + gi] * dst[gj];
      }
      float tot = metal::simd_sum(ps);
      if (lane == 0) dst[gi] = (dst[gi] - tot) / sh_h_tri[((gi * (gi + 1)) >> 1) + gi];
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
  }
}

""" + f"""
// Multi-Tree 32-Lane Parallel Exact LDL^T & 0-Barrier Register-Broadcast Solve
template <int NCH_S, int NTREE_S, typename IntPtr>
static inline void v3_tree_chol(
  threadgroup float* h, IntPtr mif, int pad_off, int dptr_off, int didx_off, int dep_off,
  int tadr_off, int tnum_off, int tf_off, int cnum_off, int lmask_off, int dlp_off, int dli_off, int lane
) {{
  (void)dptr_off; (void)didx_off; (void)dep_off; (void)lmask_off; (void)dlp_off; (void)dli_off;
  if (NTREE_S > 1 && NTREE_S <= 16) {{
    const int LPT_S = 32 / NTREE_S;
    const int tb = lane / LPT_S;
    const int sub = lane - tb * LPT_S;
    const bool t_ok = (tb < NTREE_S);
    const int b0 = t_ok ? (int)mif[tadr_off + tb] : 0;
    const int bn = t_ok ? (int)mif[tnum_off + tb] : 0;
    for (int lq = {max(1, t["MAX_TNV"]) - 1}; lq > 0; --lq) {{
      int q = b0 + lq;
      int deg = (t_ok && lq < bn) ? (int)mif[cnum_off + q] : 0;
      int qrow = q * NCH_S;
      float inv_dq = (deg > 0) ? (1.0f / metal::max(h[qrow], 1e-30f)) : 0.0f;
      if (deg > 0) {{
        int np = (deg * (deg + 1)) >> 1;
        for (int t_i = sub; t_i < np; t_i += LPT_S) {{
          int ka = mif[tf_off + 2 * t_i], kb = mif[tf_off + 2 * t_i + 1];
          int c1 = kb + 1, c2 = ka + 1;
          int da = mif[pad_off + qrow + c1];
          h[da * NCH_S + (c2 - c1)] -= h[qrow + c1] * (h[qrow + c2] * inv_dq);
        }}
      }}
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
      if (deg > 0) {{
        for (int c = 1 + sub; c <= deg; c += LPT_S) h[qrow + c] *= inv_dq;
      }}
    }}
  }} else {{
    for (int tb = 0; tb < NTREE_S; ++tb) {{
      int b0 = mif[tadr_off + tb], bn = mif[tnum_off + tb];
      for (int q = b0 + bn - 1; q > b0; --q) {{
        int deg = mif[cnum_off + q];
        if (deg > 0) {{
          int qrow = q * NCH_S;
          float inv_dq = 1.0f / metal::max(h[qrow], 1e-30f);
          int np = (deg * (deg + 1)) >> 1;
          for (int t_i = lane; t_i < np; t_i += 32) {{
            int ka = mif[tf_off + 2 * t_i], kb = mif[tf_off + 2 * t_i + 1];
            int c1 = kb + 1, c2 = ka + 1;
            int da = mif[pad_off + qrow + c1];
            h[da * NCH_S + (c2 - c1)] -= h[qrow + c1] * (h[qrow + c2] * inv_dq);
          }}
          metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
          for (int c = 1 + lane; c <= deg; c += 32) h[qrow + c] *= inv_dq;
        }}
      }}
    }}
  }}
  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
}}

template <int NCH_S, int NTREE_S, typename IntPtr>
static inline void v3_tree_solve(
  const threadgroup float* h, const threadgroup float* rhs, threadgroup float* dst, threadgroup float* z,
  IntPtr mif, int pad_off, int dptr_off, int didx_off, int dep_off,
  int tadr_off, int tnum_off, int tf_off, int cnum_off, int lmask_off, int dlp_off, int dli_off, int lane
) {{
  (void)tnum_off; (void)tf_off;
  const int BN_S = {tree_bn_static};
  if (BN_S > 0 && BN_S <= 32) {{
    (void)z; (void)pad_off; (void)dptr_off; (void)didx_off; (void)cnum_off; (void)dlp_off; (void)dli_off;
    for (int tb = 0; tb < NTREE_S; ++tb) {{
      int b0 = mif[tadr_off + tb];
      int gl = b0 + lane;
      float yi = (lane < BN_S) ? rhs[gl] : 0.0f;
      uint my_mask = (lane < BN_S) ? (uint)((int)mif[lmask_off + gl]) : 0u;
      int my_dep = (lane < BN_S) ? (int)mif[dep_off + gl] : 0;
      #pragma clang loop unroll(full)
      for (int k = BN_S - 1; k >= 0; --k) {{
        float zk = metal::simd_broadcast(yi, (ushort)k);
        uint mk = metal::simd_broadcast(my_mask, (ushort)k);
        int dk = metal::simd_broadcast(my_dep, (ushort)k);
        if ((mk >> lane) & 1u) yi -= h[(b0 + k) * NCH_S + (dk - my_dep)] * zk;
      }}
      if (lane < BN_S) yi /= h[gl * NCH_S];
      #pragma clang loop unroll(full)
      for (int k = 0; k < BN_S; ++k) {{
        float xk = metal::simd_broadcast(yi, (ushort)k);
        int dk = metal::simd_broadcast(my_dep, (ushort)k);
        if ((my_mask >> k) & 1u) yi -= h[gl * NCH_S + (my_dep - dk)] * xk;
      }}
      if (lane < BN_S) dst[gl] = yi;
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }}
  }} else {{
    for (int lv = {NDL - 1}; lv >= 0; --lv) {{
      int s0 = mif[dlp_off + lv], s1 = mif[dlp_off + lv + 1];
      for (int idx = s0 + lane; idx < s1; idx += 32) {{
        int i = mif[dli_off + idx], di = mif[dep_off + i];
        float zi = rhs[i];
        for (int t_i = mif[dptr_off + i]; t_i < mif[dptr_off + i + 1]; ++t_i) {{
          int q = mif[didx_off + t_i];
          zi -= h[q * NCH_S + (mif[dep_off + q] - di)] * z[q];
        }}
        z[i] = zi;
      }}
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }}
    for (int i = lane; i < {NV}; i += 32) z[i] /= h[i * NCH_S];
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int lv = 0; lv < {NDL}; ++lv) {{
      int s0 = mif[dlp_off + lv], s1 = mif[dlp_off + lv + 1];
      for (int idx = s0 + lane; idx < s1; idx += 32) {{
        int d = mif[dli_off + idx], deg = mif[cnum_off + d], prowo = d * NCH_S;
        float xd = z[d];
        for (int c = 1; c <= deg; ++c) xd -= h[prowo + c] * dst[mif[pad_off + prowo + c]];
        dst[d] = xd;
      }}
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }}
  }}
}}
"""

  body = f"""
  const int lane = (int)thread_position_in_threadgroup.x;
  const int w = (int)threadgroup_position_in_grid.x;
  if (w >= nworld_buf[0]) return;
  const long mbf_w = (long)w * (long)nworld_buf[1];
  const int nsub = nworld_buf[2];

  const float dt = solve_opt[0];
  const float tol = solve_opt[1];
  const float meaninertia = solve_opt[2];
  const float ls_tol = solve_opt[3];

  #define SBAR() metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup)
  #define TRI(i, j) ((((i) * ((i) + 1)) >> 1) + (j))
  #define G_MESH_VERT(vadr, idx) float3( \
    mesh_vert[((vadr) + (idx)) * 3 + 0], \
    mesh_vert[((vadr) + (idx)) * 3 + 1], \
    mesh_vert[((vadr) + (idx)) * 3 + 2])
  #define PUSH_PT(_p, _c, _n, _t) \
    {{ \
      switch (n_valid) {{ \
{push_cases}
      default: break; \
      }} \
      n_valid += 1; \
    }}

  threadgroup float sh_qpos[{NQ_CAP}];
  threadgroup float sh_qvel[{NV_CAP}];
  threadgroup float sh_M[{M_CAP}];
  threadgroup float sh_smooth[{NV_CAP}];
  threadgroup float sh_cdof[{CDOF_CAP}];
  threadgroup float sh_rcom[{RCOM_CAP}];
  threadgroup float sh_Dd[{RC_CAP}];
  threadgroup float sh_Jaref[{RC_CAP}];
  threadgroup float sh_c_pos[{CON_CAP * 3}];
  threadgroup float sh_c_frm6[{CON_CAP * 6}];
  threadgroup int sh_c_meta[{CON_CAP * 2}];
  threadgroup int sh_lim_meta[{LIM_CAP}];
  threadgroup uchar sh_squad[{RC_CAP}];
  threadgroup float sh_pool[{POOL_CAP}];

  for (int k = lane; k < {NQ}; k += 32) sh_qpos[k] = qpos_in[w * {NQ} + k];
  for (int d = lane; d < {NV}; d += 32) sh_qvel[d] = qvel_in[w * {NV} + d];
  SBAR();

  for (int sub = 0; sub < nsub; ++sub) {{
    // ================================================== Stage 1a: FK, 1-wave subcom, cinert, cdof
    threadgroup float* xp = sh_pool;
    threadgroup float* xq = xp + {NB * 3};
    threadgroup float* cin = xq + {NB * 4};
    threadgroup float* xa = cin + {NB * 10};
    threadgroup float* xs = xa + {NJ * 3};
    threadgroup float* xm = xs + {NJ * 3};
    threadgroup float* xip = xm + {NB * 9};

    for (int lv = 0; lv < {NL}; ++lv) {{
      int s0 = body_lvl_ptr[lv], s1 = body_lvl_ptr[lv + 1];
      for (int bi = s0 + lane; bi < s1; bi += 32) {{
        int b = body_lvl_idx[bi];
        int ja = body_jntadr[b];
        int jn = body_jntnum[b];
        if (jn == 1 && jnt_type[ja] == 0) {{
          int qa = jnt_qposadr[ja];
          float3 bp = float3(sh_qpos[qa + 0], sh_qpos[qa + 1], sh_qpos[qa + 2]);
          float4 quat = g_normalize4(float4(sh_qpos[qa + 3], sh_qpos[qa + 4], sh_qpos[qa + 5], sh_qpos[qa + 6]));
          xp[b * 3 + 0] = bp.x; xp[b * 3 + 1] = bp.y; xp[b * 3 + 2] = bp.z;
          xq[b * 4 + 0] = quat.x; xq[b * 4 + 1] = quat.y; xq[b * 4 + 2] = quat.z; xq[b * 4 + 3] = quat.w;
          xa[ja * 3 + 0] = bp.x; xa[ja * 3 + 1] = bp.y; xa[ja * 3 + 2] = bp.z;
          xs[ja * 3 + 0] = jnt_axis[ja * 3 + 0];
          xs[ja * 3 + 1] = jnt_axis[ja * 3 + 1];
          xs[ja * 3 + 2] = jnt_axis[ja * 3 + 2];
        }} else {{
          float3 bpos = float3(body_pos[b * 3 + 0], body_pos[b * 3 + 1], body_pos[b * 3 + 2]);
          float4 bquat = float4(body_quat[b * 4 + 0], body_quat[b * 4 + 1], body_quat[b * 4 + 2], body_quat[b * 4 + 3]);
          int pid = body_parentid[b];
          if (pid >= 0 && pid != b) {{
            float3 pn = float3(xp[pid * 3 + 0], xp[pid * 3 + 1], xp[pid * 3 + 2]);
            float4 pq = float4(xq[pid * 4 + 0], xq[pid * 4 + 1], xq[pid * 4 + 2], xq[pid * 4 + 3]);
            bpos = g_qrot(pq, bpos) + pn;
            bquat = g_qmul(pq, bquat);
          }}
          for (int k = 0; k < jn; ++k) {{
            int j = ja + k;
            int qa = jnt_qposadr[j];
            float3 ax = float3(jnt_axis[j * 3 + 0], jnt_axis[j * 3 + 1], jnt_axis[j * 3 + 2]);
            float3 jpos = float3(jnt_pos[j * 3 + 0], jnt_pos[j * 3 + 1], jnt_pos[j * 3 + 2]);
            float3 anchor = g_qrot(bquat, jpos) + bpos;
            float3 gaxis = g_qrot(bquat, ax);
            int jt = jnt_type[j];
            if (jt == 2) {{
              bpos += gaxis * (sh_qpos[qa] - qpos0[qa]);
            }} else if (jt == 3) {{
              float4 qloc = g_axis_angle(ax, sh_qpos[qa] - qpos0[qa]);
              bquat = g_qmul(bquat, qloc);
              bpos = anchor - g_qrot(bquat, jpos);
            }}
            xa[j * 3 + 0] = anchor.x; xa[j * 3 + 1] = anchor.y; xa[j * 3 + 2] = anchor.z;
            xs[j * 3 + 0] = gaxis.x; xs[j * 3 + 1] = gaxis.y; xs[j * 3 + 2] = gaxis.z;
          }}
          float4 nq4 = g_normalize4(bquat);
          xp[b * 3 + 0] = bpos.x; xp[b * 3 + 1] = bpos.y; xp[b * 3 + 2] = bpos.z;
          xq[b * 4 + 0] = nq4.x; xq[b * 4 + 1] = nq4.y; xq[b * 4 + 2] = nq4.z; xq[b * 4 + 3] = nq4.w;
        }}
      }}
      SBAR();
    }}

    for (int b = lane; b < {NB}; b += 32) {{
      float4 q4 = float4(xq[b * 4 + 0], xq[b * 4 + 1], xq[b * 4 + 2], xq[b * 4 + 3]);
      thread float lm[9];
      g_qmat(q4, lm);
      #pragma clang loop unroll(full)
      for (int k = 0; k < 9; ++k) xm[b * 9 + k] = lm[k];
      float3 ipos = float3(body_ipos[b * 3 + 0], body_ipos[b * 3 + 1], body_ipos[b * 3 + 2]);
      float3 bpos3 = float3(xp[b * 3 + 0], xp[b * 3 + 1], xp[b * 3 + 2]);
      float3 gip = bpos3 + g_qrot(q4, ipos);
      xip[b * 3 + 0] = gip.x; xip[b * 3 + 1] = gip.y; xip[b * 3 + 2] = gip.z;
    }}
    for (int i = lane; i < {NV * 6}; i += 32) sh_cdof[i] = 0.0f;
    SBAR();

    // 1-wave subtree CoM via CSR (eliminates 6 upward level barriers & subcom_tmp!)
    for (int ri = lane; ri < {NROOTS}; ri += 32) {{
      int r = root_ids[ri];
      float3 sc = float3(0.0f);
      for (int ti = body_sub_ptr[r]; ti < body_sub_ptr[r + 1]; ++ti) {{
        int c = body_sub_idx[ti];
        sc += float3(xip[c * 3 + 0], xip[c * 3 + 1], xip[c * 3 + 2]) * body_mass[c];
      }}
      float mss = body_subtreemass[r];
      float inv = mss > 1e-30f ? 1.0f / mss : 0.0f;
      sh_rcom[r * 3 + 0] = sc.x * inv;
      sh_rcom[r * 3 + 1] = sc.y * inv;
      sh_rcom[r * 3 + 2] = sc.z * inv;
    }}
    SBAR();

    for (int b = lane; b < {NB}; b += 32) {{
      int root = body_rootid[b];
      float3 dif = float3(
        xip[b * 3 + 0] - sh_rcom[root * 3 + 0],
        xip[b * 3 + 1] - sh_rcom[root * 3 + 1],
        xip[b * 3 + 2] - sh_rcom[root * 3 + 2]);
      float i0 = body_inertia[b * 3 + 0], i1 = body_inertia[b * 3 + 1], i2 = body_inertia[b * 3 + 2];
      float4 q4 = float4(xq[b * 4 + 0], xq[b * 4 + 1], xq[b * 4 + 2], xq[b * 4 + 3]);
      float4 iq4 = float4(body_iquat[b * 4 + 0], body_iquat[b * 4 + 1], body_iquat[b * 4 + 2], body_iquat[b * 4 + 3]);
      thread float im[9];
      g_qmat(g_qmul(q4, iq4), im);
      float t00 = im[0] * i0 * im[0] + im[1] * i1 * im[1] + im[2] * i2 * im[2];
      float t01 = im[0] * i0 * im[3] + im[1] * i1 * im[4] + im[2] * i2 * im[5];
      float t02 = im[0] * i0 * im[6] + im[1] * i1 * im[7] + im[2] * i2 * im[8];
      float t11 = im[3] * i0 * im[3] + im[4] * i1 * im[4] + im[5] * i2 * im[5];
      float t12 = im[3] * i0 * im[6] + im[4] * i1 * im[7] + im[5] * i2 * im[8];
      float t22 = im[6] * i0 * im[6] + im[7] * i1 * im[7] + im[8] * i2 * im[8];
      float mss = body_mass[b];
      cin[b * 10 + 0] = t00 + mss * (dif.y * dif.y + dif.z * dif.z);
      cin[b * 10 + 1] = t11 + mss * (dif.x * dif.x + dif.z * dif.z);
      cin[b * 10 + 2] = t22 + mss * (dif.x * dif.x + dif.y * dif.y);
      cin[b * 10 + 3] = t01 - mss * dif.x * dif.y;
      cin[b * 10 + 4] = t02 - mss * dif.x * dif.z;
      cin[b * 10 + 5] = t12 - mss * dif.y * dif.z;
      cin[b * 10 + 6] = mss * dif.x;
      cin[b * 10 + 7] = mss * dif.y;
      cin[b * 10 + 8] = mss * dif.z;
      cin[b * 10 + 9] = mss;
    }}
    for (int j = lane; j < {NJ}; j += 32) {{
      int b = jnt_bodyid[j];
      int dof = jnt_dofadr[j];
      int jt = jnt_type[j];
      int root = body_rootid[b];
      float3 com3 = float3(sh_rcom[root * 3 + 0], sh_rcom[root * 3 + 1], sh_rcom[root * 3 + 2]);
      float3 anchor = float3(xa[j * 3 + 0], xa[j * 3 + 1], xa[j * 3 + 2]);
      float3 axis = float3(xs[j * 3 + 0], xs[j * 3 + 1], xs[j * 3 + 2]);
      float3 offset = com3 - anchor;
      if (jt == 0) {{
        #pragma clang loop unroll(full)
        for (int k = 0; k < 3; ++k) sh_cdof[(dof + k) * 6 + 3 + k] = 1.0f;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 3; ++k) {{
          float3 colk = float3(xm[b * 9 + 0 + k], xm[b * 9 + 3 + k], xm[b * 9 + 6 + k]);
          float3 cr = g_cross(colk, offset);
          sh_cdof[(dof + 3 + k) * 6 + 0] = colk.x;
          sh_cdof[(dof + 3 + k) * 6 + 1] = colk.y;
          sh_cdof[(dof + 3 + k) * 6 + 2] = colk.z;
          sh_cdof[(dof + 3 + k) * 6 + 3] = cr.x;
          sh_cdof[(dof + 3 + k) * 6 + 4] = cr.y;
          sh_cdof[(dof + 3 + k) * 6 + 5] = cr.z;
        }}
      }} else if (jt == 2) {{
        sh_cdof[dof * 6 + 3] = axis.x;
        sh_cdof[dof * 6 + 4] = axis.y;
        sh_cdof[dof * 6 + 5] = axis.z;
      }} else if (jt == 3) {{
        float3 cr = g_cross(axis, offset);
        sh_cdof[dof * 6 + 0] = axis.x;
        sh_cdof[dof * 6 + 1] = axis.y;
        sh_cdof[dof * 6 + 2] = axis.z;
        sh_cdof[dof * 6 + 3] = cr.x;
        sh_cdof[dof * 6 + 4] = cr.y;
        sh_cdof[dof * 6 + 5] = cr.z;
      }}
    }}
    SBAR();

    // ================================================== Stage 1b: fused cvel/cacc/cfrc + 0-barrier subtree M/smooth
    threadgroup float* cvel = cin + {NB * 10};
    threadgroup float* cacc = cvel + {NB * 6};
    threadgroup float* cfrc = cacc + {NB * 6};

    if (lane < 6) {{
      cvel[lane] = 0.0f;
      cfrc[lane] = 0.0f;
      cacc[lane] = (lane >= 3) ? -gravity[lane - 3] : 0.0f;
    }}
    SBAR();

    for (int lv = 1; lv < {NL}; ++lv) {{
      int s0 = body_lvl_ptr[lv], s1 = body_lvl_ptr[lv + 1];
      for (int bi = s0 + lane; bi < s1; bi += 32) {{
        int b = body_lvl_idx[bi];
        int pid = body_parentid[b];
        thread float cv[6], ca[6];
        #pragma clang loop unroll(full)
        for (int k = 0; k < 6; ++k) {{
          cv[k] = cvel[pid * 6 + k];
          ca[k] = cacc[pid * 6 + k];
        }}
        int ja = body_jntadr[b];
        int jn = body_jntnum[b];
        for (int jj = 0; jj < jn; ++jj) {{
          int j = ja + jj;
          int jt = jnt_type[j];
          int dof = jnt_dofadr[j];
          if (jt == 0) {{
            #pragma clang loop unroll(full)
            for (int k = 0; k < 3; ++k) {{
              float vk = sh_qvel[dof + k];
              #pragma clang loop unroll(full)
              for (int s = 0; s < 6; ++s) cv[s] += sh_cdof[(dof + k) * 6 + s] * vk;
            }}
            #pragma clang loop unroll(full)
            for (int k = 3; k < 6; ++k) {{
              thread float md[6];
              g_motion_cross_tg(cv, &sh_cdof[(dof + k) * 6], md);
              float vk = sh_qvel[dof + k];
              #pragma clang loop unroll(full)
              for (int s = 0; s < 6; ++s) ca[s] += md[s] * vk;
            }}
            #pragma clang loop unroll(full)
            for (int k = 3; k < 6; ++k) {{
              float vk = sh_qvel[dof + k];
              #pragma clang loop unroll(full)
              for (int s = 0; s < 6; ++s) cv[s] += sh_cdof[(dof + k) * 6 + s] * vk;
            }}
          }} else {{
            thread float md[6];
            g_motion_cross_tg(cv, &sh_cdof[dof * 6], md);
            float vd = sh_qvel[dof];
            #pragma clang loop unroll(full)
            for (int s = 0; s < 6; ++s) {{
              ca[s] += md[s] * vd;
              cv[s] += sh_cdof[dof * 6 + s] * vd;
            }}
          }}
        }}
        #pragma clang loop unroll(full)
        for (int k = 0; k < 6; ++k) {{
          cvel[b * 6 + k] = cv[k];
          cacc[b * 6 + k] = ca[k];
        }}
        thread float f[6], ivb[6], mcf[6];
        g_inert_vec_tg(&cin[b * 10], ca, f);
        g_inert_vec_tg(&cin[b * 10], cv, ivb);
        g_motion_cross_force(cv, ivb, mcf);
        #pragma clang loop unroll(full)
        for (int k = 0; k < 6; ++k) cfrc[b * 6 + k] = f[k] + mcf[k];
      }}
      SBAR();
    }}

    // 1-wave subtree crb & cfrc sum directly in registers per dof (0 upward barriers!)
    for (int d = lane; d < {NV}; d += 32) {{
      int b = dof_bodyid[d];
      thread float crb_b[10] = {{0,0,0,0,0,0,0,0,0,0}};
      thread float cfr_b[6] = {{0,0,0,0,0,0}};
      for (int ti = body_sub_ptr[b]; ti < body_sub_ptr[b + 1]; ++ti) {{
        int c = body_sub_idx[ti];
        #pragma clang loop unroll(full)
        for (int k = 0; k < 10; ++k) crb_b[k] += cin[c * 10 + k];
        #pragma clang loop unroll(full)
        for (int k = 0; k < 6; ++k) cfr_b[k] += cfrc[c * 6 + k];
      }}
      thread float cd6[6], buf[6];
      #pragma clang loop unroll(full)
      for (int k = 0; k < 6; ++k) cd6[k] = sh_cdof[d * 6 + k];
      g_inert_vec(crb_b, cd6, buf);
      for (int c = 0; c < {NCH}; ++c) {{
        int j = dof_pad[d * {NCH} + c];
        if (j < 0) break;
        float val = 0.0f;
        #pragma clang loop unroll(full)
        for (int s = 0; s < 6; ++s) val += sh_cdof[j * 6 + s] * buf[s];
        if (j == d) val += dof_armature[d];
        sh_M[d * {NCH} + c] = val;
      }}
      float qb = 0.0f;
      #pragma clang loop unroll(full)
      for (int k = 0; k < 6; ++k) qb += cd6[k] * cfr_b[k];
      sh_smooth[d] = -qb - dof_damping[d] * sh_qvel[d];
    }}
    SBAR();

    for (int j = lane; j < {NJ}; j += 32) {{
      int jt = jnt_type[j];
      if (jt == 2 || jt == 3) {{
        float kst = jnt_stiffness[j];
        if (kst != 0.0f) {{
          int dof = jnt_dofadr[j];
          int qa = jnt_qposadr[j];
          sh_smooth[dof] += -(sh_qpos[qa] - qpos_spring[qa]) * kst;
        }}
      }}
    }}
    SBAR();
{act_code}

    // ================================================== Stage 2: Geoms + Parallel Rows & Collisions
    threadgroup float* gp = cvel + {NB * 6};
    threadgroup float* gm = gp + {NGE * 3};
    for (int g = lane; g < {NGE}; g += 32) {{
      int b = geom_bodyid_i[g];
      float3 gp3 = float3(geom_pos[g * 3 + 0], geom_pos[g * 3 + 1], geom_pos[g * 3 + 2]);
      float4 gq4 = float4(geom_quat[g * 4 + 0], geom_quat[g * 4 + 1], geom_quat[g * 4 + 2], geom_quat[g * 4 + 3]);
      float3 bp3 = float3(xp[b * 3 + 0], xp[b * 3 + 1], xp[b * 3 + 2]);
      float4 bq4 = float4(xq[b * 4 + 0], xq[b * 4 + 1], xq[b * 4 + 2], xq[b * 4 + 3]);
      float3 xgp = bp3 + g_qrot(bq4, gp3);
      gp[g * 3 + 0] = xgp.x; gp[g * 3 + 1] = xgp.y; gp[g * 3 + 2] = xgp.z;
      thread float gmat[9];
      g_qmat(g_qmul(bq4, gq4), gmat);
      #pragma clang loop unroll(full)
      for (int k = 0; k < 9; ++k) gm[g * 9 + k] = gmat[k];
    }}

    for (int k = lane; k < {NFR}; k += 32) {{
      int dof = fr_dofs[k];
      sh_Dd[k] = fr_D[k];
      sh_Jaref[k] = fr_b[k] * sh_qvel[dof];
    }}

    int n_lim_act = 0;
    for (int kb = 0; kb < {NLIM}; kb += 32) {{
      int k = kb + lane;
      bool l_act = false;
      int j = 0, dof = 0;
      float pos_lim = 0.0f, sgn = 1.0f;
      if (k < {NLIM}) {{
        j = lim_jnts[k];
        int qa = jnt_qposadr[j];
        dof = jnt_dofadr[j];
        float dmin = sh_qpos[qa] - jnt_range[j * 2 + 0];
        float dmax = jnt_range[j * 2 + 1] - sh_qpos[qa];
        pos_lim = metal::min(dmin, dmax) - jnt_margin[j];
        if (pos_lim < 0.0f) {{
          l_act = true;
          sgn = dmin < dmax ? 1.0f : -1.0f;
        }}
      }}
      int l_off = metal::simd_prefix_exclusive_sum(l_act ? 1 : 0);
      int l_tot = metal::simd_sum(l_act ? 1 : 0);
      if (l_act && ({NFR} + n_lim_act + l_off < {RC})) {{
        int r = {NFR} + n_lim_act + l_off;
        int idx = n_lim_act + l_off;
        thread float kb3[3];
        g_kbimp(&jnt_solref[j * 2], &jnt_solimp[j * 5], pos_lim, dt, kb3);
        float iw = dof_invweight0[dof];
        sh_Dd[r] = 1.0f / metal::max(iw * (1.0f - kb3[2]) / kb3[2], 1e-15f);
        sh_Jaref[r] = kb3[0] * kb3[2] * pos_lim + kb3[1] * (sgn * sh_qvel[dof]);
        sh_lim_meta[idx] = (dof << 1) | (sgn < 0.0f ? 1 : 0);
      }}
      n_lim_act = metal::min(n_lim_act + l_tot, {RC} - {NFR});
    }}
    SBAR();

    int rowidx = {NFR} + n_lim_act;
    int conct = 0;
    int ovr = 0;
    int cross_any = 0;
    int off_tree_any = 0;

    for (int p_base = 0; p_base < {NP}; p_base += 32) {{
      if (ovr != 0) break;
      int p = p_base + lane;
      bool pass = (p < {NP});
      int g1 = 0, g2 = 0;
      float3 xa1 = float3(0.0f), xa2 = float3(0.0f);
      float margin_c = 0.0f;
      if (pass) {{
        g1 = pair_g1[p];
        g2 = pair_g2[p];
        float rb1 = geom_rbound[g1];
        float rb2 = geom_rbound[g2];
        float fm1 = geom_mg[g1];
        float fm2 = geom_mg[g2];
        xa1 = float3(gp[g1 * 3 + 0], gp[g1 * 3 + 1], gp[g1 * 3 + 2]);
        xa2 = float3(gp[g2 * 3 + 0], gp[g2 * 3 + 1], gp[g2 * 3 + 2]);
        margin_c = pair_margin[p];
        if (rb1 == 0.0f || rb2 == 0.0f) {{
          if (({BF} & 1) != 0) {{
            int pgid = rb1 == 0.0f ? g1 : g2;
            int ogid = rb1 == 0.0f ? g2 : g1;
            float3 pnorm = float3(gm[pgid * 9 + 2], gm[pgid * 9 + 5], gm[pgid * 9 + 8]);
            float3 ppos = (pgid == g1) ? xa1 : xa2;
            float3 opos = (pgid == g1) ? xa2 : xa1;
            pass = g_dot3(opos - ppos, pnorm) <= geom_rbound[ogid] + fm1 + fm2;
          }}
        }} else {{
          if (({BF} & 2) != 0) {{
            float bound = rb1 + rb2 + fm1 + fm2;
            float3 dvec = xa2 - xa1;
            if (g_dot3(dvec, dvec) > bound * bound) pass = false;
          }}
          if (pass && ({BF} & 8) != 0) {{
            float3 c1 = float3(geom_aabb[g1 * 6 + 0], geom_aabb[g1 * 6 + 1], geom_aabb[g1 * 6 + 2]);
            float3 s1 = float3(geom_aabb[g1 * 6 + 3], geom_aabb[g1 * 6 + 4], geom_aabb[g1 * 6 + 5]);
            float3 c2 = float3(geom_aabb[g2 * 6 + 0], geom_aabb[g2 * 6 + 1], geom_aabb[g2 * 6 + 2]);
            float3 s2 = float3(geom_aabb[g2 * 6 + 3], geom_aabb[g2 * 6 + 4], geom_aabb[g2 * 6 + 5]);
            float3 w1 = xa1 + g_mv_tg(&gm[g1 * 9], c1);
            float3 w2 = xa2 + g_mv_tg(&gm[g2 * 9], c2);
            const threadgroup float* m1p = &gm[g1 * 9];
            const threadgroup float* m2p = &gm[g2 * 9];
            float mobs = fm1 + fm2;
            for (int jx = 0; jx < 2 && pass; ++jx) {{
              const threadgroup float* mp = jx == 0 ? m1p : m2p;
              for (int kx = 0; kx < 3; ++kx) {{
                float3 axv = float3(mp[0 + kx], mp[3 + kx], mp[6 + kx]);
                float rad1 = metal::abs(s1.x * g_dot3(float3(m1p[0], m1p[3], m1p[6]), axv))
                  + metal::abs(s1.y * g_dot3(float3(m1p[1], m1p[4], m1p[7]), axv))
                  + metal::abs(s1.z * g_dot3(float3(m1p[2], m1p[5], m1p[8]), axv));
                float rad2 = metal::abs(s2.x * g_dot3(float3(m2p[0], m2p[3], m2p[6]), axv))
                  + metal::abs(s2.y * g_dot3(float3(m2p[1], m2p[4], m2p[7]), axv))
                  + metal::abs(s2.z * g_dot3(float3(m2p[2], m2p[5], m2p[8]), axv));
                if (rad1 + rad2 + mobs < metal::abs(g_dot3(w1 - w2, axv))) {{
                  pass = false;
                  break;
                }}
              }}
            }}
          }}
        }}
      }}
      if (metal::simd_all(!pass)) continue;

      int n_valid = 0;
      int nd = 0;
      thread float v_pos[{MAX_PTS}];
      thread float3 v_cpt[{MAX_PTS}];
      thread float3 v_nrm[{MAX_PTS}];
      thread float3 v_t1[{MAX_PTS}];
      if (pass) {{
        int op = pair_op[p];
        float r1s = geom_size[g1 * 3 + 0];
        float r2s = geom_size[g2 * 3 + 0];
        float hl1 = geom_size[g1 * 3 + 1];
        float hl2 = geom_size[g2 * 3 + 1];
        {narrowphase_code}
        nd = pair_ndim[p];
      }}
      if (metal::simd_all(n_valid == 0)) continue;

      int r_pref = metal::simd_prefix_exclusive_sum(n_valid * nd);
      int c_cand_pref = metal::simd_prefix_exclusive_sum(n_valid);
      int my_emit_con = 0;
      int my_emit_rows = 0;
      int my_ovr = 0;
      for (int vi = 0; vi < n_valid; ++vi) {{
        int r0 = rowidx + r_pref + vi * nd;
        int c_cand = conct + c_cand_pref + vi;
        if (r0 + nd <= {RC} && c_cand < {CON_CAP}) {{
          my_emit_con += 1;
          my_emit_rows += nd;
        }} else {{
          my_ovr = 1;
        }}
      }}
      int c_pref = metal::simd_prefix_exclusive_sum(my_emit_con);
      if (my_emit_con > 0) {{
        int b1 = pair_body1[p], b2 = pair_body2[p];
        int rt1 = body_rootid[b1], rt2 = body_rootid[b2];
        float3 com1 = float3(sh_rcom[rt1 * 3 + 0], sh_rcom[rt1 * 3 + 1], sh_rcom[rt1 * 3 + 2]);
        float3 com2 = float3(sh_rcom[rt2 * 3 + 0], sh_rcom[rt2 * 3 + 1], sh_rcom[rt2 * 3 + 2]);
        float3 va1 = float3(cvel[b1 * 6 + 0], cvel[b1 * 6 + 1], cvel[b1 * 6 + 2]);
        float3 vl1 = float3(cvel[b1 * 6 + 3], cvel[b1 * 6 + 4], cvel[b1 * 6 + 5]);
        float3 va2 = float3(cvel[b2 * 6 + 0], cvel[b2 * 6 + 1], cvel[b2 * 6 + 2]);
        float3 vl2 = float3(cvel[b2 * 6 + 3], cvel[b2 * 6 + 4], cvel[b2 * 6 + 5]);
        float invw = pair_invw[p];
        float fr0 = pair_friction[p * 5 + 0];
        float fr1 = pair_friction[p * 5 + 1];
        #pragma clang loop unroll(full)
        for (int vi = 0; vi < {MAX_PTS}; ++vi) {{
          if (vi >= my_emit_con) break;
          int r0 = rowidx + r_pref + vi * nd;
          int c0 = conct + c_pref + vi;
          float pos_c = v_pos[vi];
          float3 cpt = v_cpt[vi];
          float3 nrm = v_nrm[vi];
          float3 t1 = v_t1[vi];
          thread float kb3[3];
          g_kbimp(&pair_solref[p * 2], &pair_solimp[p * 5], pos_c, dt, kb3);
          float Dv = 1.0f / metal::max(invw * (1.0f - kb3[2]) / kb3[2], 1e-15f);
          float3 jp1 = (b1 != 0) ? (vl1 + g_cross(va1, cpt - com1)) : float3(0.0f);
          float3 jp2 = (b2 != 0) ? (vl2 + g_cross(va2, cpt - com2)) : float3(0.0f);
          float3 jpd = jp2 - jp1;
          float base0 = g_dot3(jpd, nrm);
          float pterm = kb3[0] * kb3[2] * pos_c;
          if (nd == 1) {{
            sh_Dd[r0] = Dv;
            sh_Jaref[r0] = pterm + kb3[1] * base0;
          }} else {{
            float3 t2 = g_cross(nrm, t1);
            float e1 = fr0 * g_dot3(jpd, t1);
            float e2 = fr1 * g_dot3(jpd, t2);
            sh_Dd[r0 + 0] = Dv; sh_Dd[r0 + 1] = Dv;
            sh_Dd[r0 + 2] = Dv; sh_Dd[r0 + 3] = Dv;
            sh_Jaref[r0 + 0] = pterm + kb3[1] * (base0 + e1);
            sh_Jaref[r0 + 1] = pterm + kb3[1] * (base0 - e1);
            sh_Jaref[r0 + 2] = pterm + kb3[1] * (base0 + e2);
            sh_Jaref[r0 + 3] = pterm + kb3[1] * (base0 - e2);{rot_emit_rows}
          }}
          sh_c_pos[c0 * 3 + 0] = cpt.x; sh_c_pos[c0 * 3 + 1] = cpt.y; sh_c_pos[c0 * 3 + 2] = cpt.z;
          sh_c_frm6[c0 * 6 + 0] = nrm.x; sh_c_frm6[c0 * 6 + 1] = nrm.y; sh_c_frm6[c0 * 6 + 2] = nrm.z;
          sh_c_frm6[c0 * 6 + 3] = t1.x;  sh_c_frm6[c0 * 6 + 4] = t1.y;  sh_c_frm6[c0 * 6 + 5] = t1.z;
          sh_c_meta[c0 * 2 + 0] = p;
          sh_c_meta[c0 * 2 + 1] = r0;
        }}
      }}
      ovr = metal::simd_or(my_ovr);
      rowidx += metal::simd_sum(my_emit_rows);
      conct += metal::simd_sum(my_emit_con);
      if ({NTREE} > 1) {{
        cross_any |= metal::simd_or((my_emit_con > 0 && pair_cross[p] != 0) ? 1 : 0);
      }}
      if ({ANY_OFF_TREE} != 0) {{
        off_tree_any |= metal::simd_or((my_emit_con > 0 && pair_off_tree[p] != 0) ? 1 : 0);
      }}
    }}
    const int nefc = rowidx;
    SBAR();

    // ================================================== Stage 3: Newton Solver + Euler Integration
    threadgroup float* sh_h_tri = sh_pool;
    threadgroup float* sh_acc = sh_h_tri + {H_CAP};
    threadgroup float* sh_Ma = sh_acc + {NV_CAP};
    threadgroup float* sh_grad = sh_Ma + {NV_CAP};
    threadgroup float* sh_mv = sh_grad;
    threadgroup float* sh_search = sh_grad + {NV_CAP};
    threadgroup float* sh_force = sh_search + {NV_CAP};
    threadgroup float* sh_tail = sh_force + {RC_CAP};
    threadgroup float* sh_jv = sh_tail;

    #define MATVEC_M(VEC, OUT) \
      {{ \
        for (int i = lane; i < {NV}; i += 32) {{ \
          float ss = 0.0f; \
          for (int c = 0; c < {NCH}; ++c) {{ \
            int j = dof_pad[i * {NCH} + c]; \
            if (j < 0) break; \
            ss += sh_M[i * {NCH} + c] * (VEC)[j]; \
          }} \
          for (int t = 0; t < {RCH}; ++t) {{ \
            int e = rev_dof[i * {RCH} + t]; \
            if (e < 0) break; \
            ss += sh_M[(e >> 8) * {NCH} + (e & 255)] * (VEC)[e >> 8]; \
          }} \
          (OUT)[i] = ss; \
        }} \
      }}

    #define EVAL_JV(VEC_IN, OUT_ARR, ADD_INPLACE, V_BUF) \
      {{ \
        for (int k = lane; k < {NFR}; k += 32) {{ \
          float jv = (VEC_IN)[fr_dofs[k]]; \
          (OUT_ARR)[k] = (ADD_INPLACE) ? (jv + (OUT_ARR)[k]) : jv; \
        }} \
        for (int idx = lane; idx < n_lim_act; idx += 32) {{ \
          int meta = sh_lim_meta[idx]; \
          float jv = ((meta & 1) ? -1.0f : 1.0f) * (VEC_IN)[meta >> 1]; \
          int r = {NFR} + idx; \
          (OUT_ARR)[r] = (ADD_INPLACE) ? (jv + (OUT_ARR)[r]) : jv; \
        }} \
        if (conct > 0) {{ \
          threadgroup float* sh_V = (V_BUF); \
          if (lane < 6) sh_V[lane] = 0.0f; \
          for (int b = 1 + lane; b < {NB}; b += 32) {{ \
            thread float vb[6] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}}; \
            for (int ti = body_anc_ptr[b]; ti < body_anc_ptr[b + 1]; ++ti) {{ \
              int d = body_anc_idx[ti]; \
              float xd = (VEC_IN)[d]; \
              _Pragma("clang loop unroll(full)") \
              for (int s = 0; s < 6; ++s) vb[s] += sh_cdof[d * 6 + s] * xd; \
            }} \
            _Pragma("clang loop unroll(full)") \
            for (int s = 0; s < 6; ++s) sh_V[b * 6 + s] = vb[s]; \
          }} \
          SBAR(); \
          for (int c = lane; c < conct; c += 32) {{ \
            int p = sh_c_meta[c * 2 + 0], r0 = sh_c_meta[c * 2 + 1]; \
            int nd = pair_ndim[p], b1 = pair_body1[p], b2 = pair_body2[p]; \
            int rt1 = body_rootid[b1], rt2 = body_rootid[b2]; \
            float3 cpt = float3(sh_c_pos[c * 3 + 0], sh_c_pos[c * 3 + 1], sh_c_pos[c * 3 + 2]); \
            float3 off1 = cpt - float3(sh_rcom[rt1 * 3 + 0], sh_rcom[rt1 * 3 + 1], sh_rcom[rt1 * 3 + 2]); \
            float3 off2 = cpt - float3(sh_rcom[rt2 * 3 + 0], sh_rcom[rt2 * 3 + 1], sh_rcom[rt2 * 3 + 2]); \
            float3 va1 = float3(sh_V[b1 * 6 + 0], sh_V[b1 * 6 + 1], sh_V[b1 * 6 + 2]); \
            float3 vl1 = float3(sh_V[b1 * 6 + 3], sh_V[b1 * 6 + 4], sh_V[b1 * 6 + 5]); \
            float3 va2 = float3(sh_V[b2 * 6 + 0], sh_V[b2 * 6 + 1], sh_V[b2 * 6 + 2]); \
            float3 vl2 = float3(sh_V[b2 * 6 + 3], sh_V[b2 * 6 + 4], sh_V[b2 * 6 + 5]); \
            float3 jp1 = (b1 != 0) ? (vl1 + g_cross(va1, off1)) : float3(0.0f); \
            float3 jp2 = (b2 != 0) ? (vl2 + g_cross(va2, off2)) : float3(0.0f); \
            float3 jpd = jp2 - jp1; \
            float3 nrm = float3(sh_c_frm6[c * 6 + 0], sh_c_frm6[c * 6 + 1], sh_c_frm6[c * 6 + 2]); \
            float3 t1 = float3(sh_c_frm6[c * 6 + 3], sh_c_frm6[c * 6 + 4], sh_c_frm6[c * 6 + 5]); \
            float base0 = g_dot3(jpd, nrm); \
            if (nd == 1) {{ \
              (OUT_ARR)[r0] = (ADD_INPLACE) ? (base0 + (OUT_ARR)[r0]) : base0; \
            }} else {{ \
              float3 t2 = g_cross(nrm, t1); \
              float e1 = pair_friction[p * 5 + 0] * g_dot3(jpd, t1); \
              float e2 = pair_friction[p * 5 + 1] * g_dot3(jpd, t2); \
              float v0 = base0 + e1, v1 = base0 - e1, v2 = base0 + e2, v3 = base0 - e2; \
              (OUT_ARR)[r0 + 0] = (ADD_INPLACE) ? (v0 + (OUT_ARR)[r0 + 0]) : v0; \
              (OUT_ARR)[r0 + 1] = (ADD_INPLACE) ? (v1 + (OUT_ARR)[r0 + 1]) : v1; \
              (OUT_ARR)[r0 + 2] = (ADD_INPLACE) ? (v2 + (OUT_ARR)[r0 + 2]) : v2; \
              (OUT_ARR)[r0 + 3] = (ADD_INPLACE) ? (v3 + (OUT_ARR)[r0 + 3]) : v3;{rot_jv_rows} \
            }} \
          }} \
        }} \
        SBAR(); \
      }}

    #define EVAL_GRAD(GD_LOC) \
      {{ \
        threadgroup float* sh_cw = sh_tail; \
        if (conct > 0) {{ \
          for (int c = lane; c < conct; c += 32) {{ \
            int p = sh_c_meta[c * 2 + 0], r0 = sh_c_meta[c * 2 + 1], nd = pair_ndim[p]; \
            float3 nrm = float3(sh_c_frm6[c * 6 + 0], sh_c_frm6[c * 6 + 1], sh_c_frm6[c * 6 + 2]); \
            float3 t1 = float3(sh_c_frm6[c * 6 + 3], sh_c_frm6[c * 6 + 4], sh_c_frm6[c * 6 + 5]); \
            float3 Fc; \
            if (nd == 1) {{ \
              Fc = sh_force[r0] * nrm; \
              if ({CW_STR} == 6) {{ sh_cw[c * 6 + 3] = 0.0f; sh_cw[c * 6 + 4] = 0.0f; sh_cw[c * 6 + 5] = 0.0f; }} \
            }} else {{ \
              float3 t2 = g_cross(nrm, t1); \
              float f0 = sh_force[r0 + 0], f1 = sh_force[r0 + 1]; \
              float f2 = sh_force[r0 + 2], f3 = sh_force[r0 + 3]; \
              float w0 = (f0 + f1) + (f2 + f3); \
              float w1 = pair_friction[p * 5 + 0] * (f0 - f1); \
              float w2 = pair_friction[p * 5 + 1] * (f2 - f3);{rot_fric_cw} \
              Fc = w0 * nrm + w1 * t1 + w2 * t2; \
            }} \
            sh_cw[c * {CW_STR} + 0] = Fc.x; sh_cw[c * {CW_STR} + 1] = Fc.y; sh_cw[c * {CW_STR} + 2] = Fc.z; \
          }} \
        }} \
        for (int d = lane; d < {NV}; d += 32) sh_grad[d] = 0.0f; \
        SBAR(); \
        if ({NFR} > 0) {{ \
          for (int k = lane; k < {NFR}; k += 32) sh_grad[fr_dofs[k]] += sh_force[k]; \
          SBAR(); \
        }} \
        if (n_lim_act > 0) {{ \
          for (int idx = lane; idx < n_lim_act; idx += 32) {{ \
            int meta = sh_lim_meta[idx]; \
            sh_grad[meta >> 1] += ((meta & 1) ? -1.0f : 1.0f) * sh_force[{NFR} + idx]; \
          }} \
          SBAR(); \
        }} \
        (GD_LOC) = 0.0f; \
        for (int d = lane; d < {NV}; d += 32) {{ \
          float ss = sh_grad[d]; \
          float3 ang = float3(sh_cdof[d * 6 + 0], sh_cdof[d * 6 + 1], sh_cdof[d * 6 + 2]); \
          float3 lin = float3(sh_cdof[d * 6 + 3], sh_cdof[d * 6 + 4], sh_cdof[d * 6 + 5]); \
          for (int c = 0; c < conct; ++c) {{ \
            int p = sh_c_meta[c * 2 + 0]; \
            int b1 = pair_body1[p], b2 = pair_body2[p]; \
            int a1 = dof_anc[b1 * {NV} + d], a2 = dof_anc[b2 * {NV} + d]; \
            if (a1 == a2) continue; \
            int rt = (a2 != 0) ? body_rootid[b2] : body_rootid[b1]; \
            float sgn_c = (a2 != 0) ? 1.0f : -1.0f; \
            float3 cpt = float3(sh_c_pos[c * 3 + 0], sh_c_pos[c * 3 + 1], sh_c_pos[c * 3 + 2]); \
            float3 off = cpt - float3(sh_rcom[rt * 3 + 0], sh_rcom[rt * 3 + 1], sh_rcom[rt * 3 + 2]); \
            float3 Fc = float3(sh_cw[c * {CW_STR} + 0], sh_cw[c * {CW_STR} + 1], sh_cw[c * {CW_STR} + 2]); \
            ss += sgn_c * (g_dot3(lin + g_cross(ang, off), Fc){rot_fric_grad}); \
          }} \
          float gd = sh_Ma[d] - sh_smooth[d] - ss; \
          sh_grad[d] = gd; \
          (GD_LOC) += gd * gd; \
        }} \
        SBAR(); \
      }}

    #define REBUILD_TREE_H() \
      {{ \
        for (int idx = lane; idx < {M_CAP}; idx += 32) sh_h_tri[idx] = sh_M[idx]; \
        SBAR(); \
        if ({NFR} > 0) {{ \
          for (int k = lane; k < {NFR}; k += 32) {{ \
            if (sh_squad[k]) sh_h_tri[fr_dofs[k] * {NCH}] += sh_Dd[k]; \
          }} \
          SBAR(); \
        }} \
        if (n_lim_act > 0) {{ \
          for (int idx = lane; idx < n_lim_act; idx += 32) {{ \
            int r = {NFR} + idx; \
            if (sh_squad[r]) sh_h_tri[(sh_lim_meta[idx] >> 1) * {NCH}] += sh_Dd[r]; \
          }} \
          SBAR(); \
        }} \
        threadgroup float* sh_u_tmp = sh_tail; \
        for (int c = 0; c < conct; ++c) {{ \
          int p = sh_c_meta[c * 2 + 0], r0 = sh_c_meta[c * 2 + 1], nd = pair_ndim[p]; \
          float dv = sh_Dd[r0]; \
          float s0 = 0.0f, sm0 = 0.0f, dm0 = 0.0f, sm1 = 0.0f, dm1 = 0.0f; \
          float sm2 = 0.0f, dm2 = 0.0f, sm3 = 0.0f, dm3 = 0.0f, sm4 = 0.0f, dm4 = 0.0f; \
          (void)sm2; (void)dm2; (void)sm3; (void)dm3; (void)sm4; (void)dm4; \
          if (nd == 1) {{ \
            s0 = sh_squad[r0] ? dv : 0.0f; \
          }} else {{ \
            float d0 = sh_squad[r0 + 0] ? dv : 0.0f, d1 = sh_squad[r0 + 1] ? dv : 0.0f; \
            float d2 = sh_squad[r0 + 2] ? dv : 0.0f, d3 = sh_squad[r0 + 3] ? dv : 0.0f; \
            sm0 = d0 + d1; dm0 = d0 - d1; sm1 = d2 + d3; dm1 = d2 - d3; \
            s0 = sm0 + sm1;{rot_rebuild_sd} \
          }} \
          if (s0 == 0.0f) continue; \
          int b1 = pair_body1[p], b2 = pair_body2[p]; \
          int rt1 = body_rootid[b1], rt2 = body_rootid[b2]; \
          float3 cpt = float3(sh_c_pos[c * 3 + 0], sh_c_pos[c * 3 + 1], sh_c_pos[c * 3 + 2]); \
          float3 off1 = cpt - float3(sh_rcom[rt1 * 3 + 0], sh_rcom[rt1 * 3 + 1], sh_rcom[rt1 * 3 + 2]); \
          float3 off2 = cpt - float3(sh_rcom[rt2 * 3 + 0], sh_rcom[rt2 * 3 + 1], sh_rcom[rt2 * 3 + 2]); \
          float3 nrm = float3(sh_c_frm6[c * 6 + 0], sh_c_frm6[c * 6 + 1], sh_c_frm6[c * 6 + 2]); \
          float3 t1 = float3(sh_c_frm6[c * 6 + 3], sh_c_frm6[c * 6 + 4], sh_c_frm6[c * 6 + 5]); \
          float3 t2 = g_cross(nrm, t1); \
          int meta = {NFR + NLIM} + p; \
          int sn = sup_num[meta]; \
          int sbase = meta * {MS}; \
          for (int k = lane; k < sn; k += 32) {{ \
            int dof = sup_dofs[sbase + k]; \
            int a1 = dof_anc[b1 * {NV} + dof], a2 = dof_anc[b2 * {NV} + dof]; \
            float3 ang = float3(sh_cdof[dof * 6 + 0], sh_cdof[dof * 6 + 1], sh_cdof[dof * 6 + 2]); \
            float3 lin = float3(sh_cdof[dof * 6 + 3], sh_cdof[dof * 6 + 4], sh_cdof[dof * 6 + 5]); \
            float3 jp1 = (a1 != 0) ? (lin + g_cross(ang, off1)) : float3(0.0f); \
            float3 jp2 = (a2 != 0) ? (lin + g_cross(ang, off2)) : float3(0.0f); \
            float3 jpd = jp2 - jp1; \
            sh_u_tmp[k] = g_dot3(jpd, nrm); \
            if (nd > 1) {{ \
              sh_u_tmp[{MS} + k] = pair_friction[p * 5 + 0] * g_dot3(jpd, t1); \
              sh_u_tmp[2 * {MS} + k] = pair_friction[p * 5 + 1] * g_dot3(jpd, t2);{rot_fric_utmp} \
            }} \
          }} \
          SBAR(); \
          int np = (sn * (sn + 1)) >> 1; \
          for (int t = lane; t < np; t += 32) {{ \
            int ka = tri_full[2 * t], kb = tri_full[2 * t + 1]; \
            int da = sup_dofs[sbase + ka], db = sup_dofs[sbase + kb]; \
            int slot = dof_depth[da] - dof_depth[db]; \
            float u0a = sh_u_tmp[ka], u0b = sh_u_tmp[kb]; \
            float acc_h = s0 * u0a * u0b; \
            if (nd > 1) {{ \
              float u1a = sh_u_tmp[{MS} + ka], u1b = sh_u_tmp[{MS} + kb]; \
              float u2a = sh_u_tmp[2 * {MS} + ka], u2b = sh_u_tmp[2 * {MS} + kb]; \
              acc_h += dm0 * (u0a * u1b + u1a * u0b) + sm0 * u1a * u1b \
                     + dm1 * (u0a * u2b + u2a * u0b) + sm1 * u2a * u2b;{rot_rebuild_acc} \
            }} \
            sh_h_tri[da * {NCH} + slot] += acc_h; \
          }} \
          SBAR(); \
        }} \
      }}

    #define REBUILD_DENSE_H() \
      {{ \
        for (int idx = lane; idx < {H_CAP}; idx += 32) sh_h_tri[idx] = 0.0f; \
        SBAR(); \
        for (int i = lane; i < {NV}; i += 32) {{ \
          int tb = 0, b0 = 0; \
          if ({BLK_ONLY}) {{ \
            for (int ti = 1; ti < {NTREE}; ++ti) {{ if (i >= tree_dof_adr[ti]) tb = ti; }} \
            b0 = tree_dof_adr[tb]; \
          }} \
          for (int c = 0; c < {NCH}; ++c) {{ \
            int j = dof_pad[i * {NCH} + c]; \
            if (j < 0) break; \
            if ({BLK_ONLY}) {{ \
              int li = i - b0, lj = j - b0; \
              sh_h_tri[tb * {BLK_STRIDE} + TRI(li, lj)] = sh_M[i * {NCH} + c]; \
            }} else {{ \
              sh_h_tri[TRI(i, j)] = sh_M[i * {NCH} + c]; \
            }} \
          }} \
        }} \
        SBAR(); \
        if ({NFR} > 0) {{ \
          for (int k = lane; k < {NFR}; k += 32) {{ \
            if (sh_squad[k]) {{ \
              int d = fr_dofs[k]; \
              if ({BLK_ONLY}) {{ \
                int tb = 0; for (int ti = 1; ti < {NTREE}; ++ti) {{ if (d >= tree_dof_adr[ti]) tb = ti; }} \
                int ld = d - tree_dof_adr[tb]; sh_h_tri[tb * {BLK_STRIDE} + TRI(ld, ld)] += sh_Dd[k]; \
              }} else sh_h_tri[TRI(d, d)] += sh_Dd[k]; \
            }} \
          }} \
          SBAR(); \
        }} \
        if (n_lim_act > 0) {{ \
          for (int idx = lane; idx < n_lim_act; idx += 32) {{ \
            int r = {NFR} + idx; \
            if (sh_squad[r]) {{ \
              int d = sh_lim_meta[idx] >> 1; \
              if ({BLK_ONLY}) {{ \
                int tb = 0; for (int ti = 1; ti < {NTREE}; ++ti) {{ if (d >= tree_dof_adr[ti]) tb = ti; }} \
                int ld = d - tree_dof_adr[tb]; sh_h_tri[tb * {BLK_STRIDE} + TRI(ld, ld)] += sh_Dd[r]; \
              }} else sh_h_tri[TRI(d, d)] += sh_Dd[r]; \
            }} \
          }} \
          SBAR(); \
        }} \
        threadgroup float* sh_u_tmp = sh_tail; \
        for (int c = 0; c < conct; ++c) {{ \
          int p = sh_c_meta[c * 2 + 0], r0 = sh_c_meta[c * 2 + 1], nd = pair_ndim[p]; \
          float dv = sh_Dd[r0]; \
          float s0 = 0.0f, sm0 = 0.0f, dm0 = 0.0f, sm1 = 0.0f, dm1 = 0.0f; \
          float sm2 = 0.0f, dm2 = 0.0f, sm3 = 0.0f, dm3 = 0.0f, sm4 = 0.0f, dm4 = 0.0f; \
          (void)sm2; (void)dm2; (void)sm3; (void)dm3; (void)sm4; (void)dm4; \
          if (nd == 1) {{ \
            s0 = sh_squad[r0] ? dv : 0.0f; \
          }} else {{ \
            float d0 = sh_squad[r0 + 0] ? dv : 0.0f, d1 = sh_squad[r0 + 1] ? dv : 0.0f; \
            float d2 = sh_squad[r0 + 2] ? dv : 0.0f, d3 = sh_squad[r0 + 3] ? dv : 0.0f; \
            sm0 = d0 + d1; dm0 = d0 - d1; sm1 = d2 + d3; dm1 = d2 - d3; \
            s0 = sm0 + sm1;{rot_rebuild_sd} \
          }} \
          if (s0 == 0.0f) continue; \
          int b1 = pair_body1[p], b2 = pair_body2[p]; \
          int rt1 = body_rootid[b1], rt2 = body_rootid[b2]; \
          float3 cpt = float3(sh_c_pos[c * 3 + 0], sh_c_pos[c * 3 + 1], sh_c_pos[c * 3 + 2]); \
          float3 off1 = cpt - float3(sh_rcom[rt1 * 3 + 0], sh_rcom[rt1 * 3 + 1], sh_rcom[rt1 * 3 + 2]); \
          float3 off2 = cpt - float3(sh_rcom[rt2 * 3 + 0], sh_rcom[rt2 * 3 + 1], sh_rcom[rt2 * 3 + 2]); \
          float3 nrm = float3(sh_c_frm6[c * 6 + 0], sh_c_frm6[c * 6 + 1], sh_c_frm6[c * 6 + 2]); \
          float3 t1 = float3(sh_c_frm6[c * 6 + 3], sh_c_frm6[c * 6 + 4], sh_c_frm6[c * 6 + 5]); \
          float3 t2 = g_cross(nrm, t1); \
          int meta = {NFR + NLIM} + p; \
          int sn = sup_num[meta]; \
          int sbase = meta * {MS}; \
          for (int k = lane; k < sn; k += 32) {{ \
            int dof = sup_dofs[sbase + k]; \
            int a1 = dof_anc[b1 * {NV} + dof], a2 = dof_anc[b2 * {NV} + dof]; \
            float3 ang = float3(sh_cdof[dof * 6 + 0], sh_cdof[dof * 6 + 1], sh_cdof[dof * 6 + 2]); \
            float3 lin = float3(sh_cdof[dof * 6 + 3], sh_cdof[dof * 6 + 4], sh_cdof[dof * 6 + 5]); \
            float3 jp1 = (a1 != 0) ? (lin + g_cross(ang, off1)) : float3(0.0f); \
            float3 jp2 = (a2 != 0) ? (lin + g_cross(ang, off2)) : float3(0.0f); \
            float3 jpd = jp2 - jp1; \
            sh_u_tmp[k] = g_dot3(jpd, nrm); \
            if (nd > 1) {{ \
              sh_u_tmp[{MS} + k] = pair_friction[p * 5 + 0] * g_dot3(jpd, t1); \
              sh_u_tmp[2 * {MS} + k] = pair_friction[p * 5 + 1] * g_dot3(jpd, t2);{rot_fric_utmp} \
            }} \
          }} \
          SBAR(); \
          int np = (sn * (sn + 1)) >> 1; \
          for (int t = lane; t < np; t += 32) {{ \
            int ka = tri_full[2 * t], kb = tri_full[2 * t + 1]; \
            int da = sup_dofs[sbase + ka], db = sup_dofs[sbase + kb]; \
            float u0a = sh_u_tmp[ka], u0b = sh_u_tmp[kb]; \
            float acc_h = s0 * u0a * u0b; \
            if (nd > 1) {{ \
              float u1a = sh_u_tmp[{MS} + ka], u1b = sh_u_tmp[{MS} + kb]; \
              float u2a = sh_u_tmp[2 * {MS} + ka], u2b = sh_u_tmp[2 * {MS} + kb]; \
              acc_h += dm0 * (u0a * u1b + u1a * u0b) + sm0 * u1a * u1b \
                     + dm1 * (u0a * u2b + u2a * u0b) + sm1 * u2a * u2b;{rot_rebuild_acc} \
            }} \
            {h_write_tri} \
          }} \
          SBAR(); \
        }} \
      }}

    const bool allow_blk = (cross_any == 0);
    const bool use_tree_h = (off_tree_any == 0);
    (void)allow_blk; (void)use_tree_h;

    if (nefc == 0) {{{nefc0_code}
    }} else {{{ws_init_code}

      MATVEC_M(sh_acc, sh_Ma);
      EVAL_JV(sh_acc, sh_Jaref, true, sh_tail);

      for (int r = lane; r < nefc; r += 32) {{
        float c2, g2, h2;
        g_row_cost(sh_Jaref[r], sh_Dd[r], {fl_expr}, &c2, &g2, &h2);
        sh_force[r] = -g2;
        sh_squad[r] = (h2 > 0.0f) ? (uchar)1 : (uchar)0;
      }}
      SBAR();

      float init_gd_unused = 0.0f;
      EVAL_GRAD(init_gd_unused);
      {rebuild_and_chol}

      int done = 0;
      for (int it = 0; it < {ITER}; ++it) {{
        for (int i = lane; i < {NV}; i += 32) sh_search[i] = -sh_grad[i];
        SBAR();
        {solve_step_code}

        float nd_loc = 0.0f;
        for (int i = lane; i < {NV}; i += 32) nd_loc -= sh_grad[i] * sh_search[i];
        float newton_dec = metal::simd_sum(nd_loc);
        SBAR();

        MATVEC_M(sh_search, sh_mv);
        EVAL_JV(sh_search, sh_jv, false, sh_tail + {RC_CAP});

        float gs = 0.0f, hs = 0.0f, snorm_loc = 0.0f;
        for (int i = lane; i < {NV}; i += 32) {{
          float si = sh_search[i];
          gs += (sh_Ma[i] - sh_smooth[i]) * si;
          hs += si * sh_mv[i];
          snorm_loc += si * si;
        }}
        float g_sm0 = metal::simd_sum(gs);
        float hs_pre = metal::simd_sum(hs);
        float snorm = metal::sqrt(metal::simd_sum(snorm_loc));
        float gtol = metal::max(tol * ls_tol * snorm * (meaninertia * (float){NV}), 1e-6f);

        float g0_loc = 0.0f, hs0_loc = 0.0f;
        for (int r = lane; r < nefc; r += 32) {{
          float jvr = sh_jv[r];
          g0_loc -= sh_force[r] * jvr;
          if (sh_squad[r]) hs0_loc += sh_Dd[r] * jvr * jvr;
        }}
        float g0 = g_sm0 + metal::simd_sum(g0_loc);
        float hs0 = hs_pre + metal::simd_sum(hs0_loc);

        #define PHI_V3(ALPHA, PC, PG, PHS) \
          {{ \
            float arv = (ALPHA); \
            float cc = 0.0f, gg = 0.0f, hh = 0.0f; \
            for (int r = lane; r < nefc; r += 32) {{ \
              float jvr = sh_jv[r]; \
              float c2r, g2r, h2r; \
              g_row_cost_shifted(sh_Jaref[r], arv * jvr, sh_Dd[r], {fl_expr}, &c2r, &g2r, &h2r); \
              cc += c2r; gg += g2r * jvr; hh += h2r * jvr * jvr; \
            }} \
            *(PC) = arv * g_sm0 + 0.5f * arv * arv * hs_pre + metal::simd_sum(cc); \
            *(PG) = g_sm0 + arv * hs_pre + metal::simd_sum(gg); \
            *(PHS) = hs_pre + metal::simd_sum(hh); \
          }}

        #define PHI3_V3(A0, A1, A2, C0P, G0P, H0P, C1P, G1P, H1P, C2P, G2P, H2P) \
          {{ \
            float av0 = (A0), av1 = (A1), av2 = (A2); \
            float cc0 = 0.0f, gg0 = 0.0f, hh0 = 0.0f; \
            float cc1 = 0.0f, gg1 = 0.0f, hh1 = 0.0f; \
            float cc2 = 0.0f, gg2 = 0.0f, hh2 = 0.0f; \
            for (int r = lane; r < nefc; r += 32) {{ \
              float jar = sh_Jaref[r], jvr = sh_jv[r], ddr = sh_Dd[r], flr = {fl_expr}; \
              float jvr2 = jvr * jvr; \
              float c2r, g2r, h2r; \
              g_row_cost_shifted(jar, av0 * jvr, ddr, flr, &c2r, &g2r, &h2r); \
              cc0 += c2r; gg0 += g2r * jvr; hh0 += h2r * jvr2; \
              g_row_cost_shifted(jar, av1 * jvr, ddr, flr, &c2r, &g2r, &h2r); \
              cc1 += c2r; gg1 += g2r * jvr; hh1 += h2r * jvr2; \
              g_row_cost_shifted(jar, av2 * jvr, ddr, flr, &c2r, &g2r, &h2r); \
              cc2 += c2r; gg2 += g2r * jvr; hh2 += h2r * jvr2; \
            }} \
            *(C0P) = av0 * g_sm0 + 0.5f * av0 * av0 * hs_pre + metal::simd_sum(cc0); \
            *(G0P) = g_sm0 + av0 * hs_pre + metal::simd_sum(gg0); \
            *(H0P) = hs_pre + metal::simd_sum(hh0); \
            *(C1P) = av1 * g_sm0 + 0.5f * av1 * av1 * hs_pre + metal::simd_sum(cc1); \
            *(G1P) = g_sm0 + av1 * hs_pre + metal::simd_sum(gg1); \
            *(H1P) = hs_pre + metal::simd_sum(hh1); \
            *(C2P) = av2 * g_sm0 + 0.5f * av2 * av2 * hs_pre + metal::simd_sum(cc2); \
            *(G2P) = g_sm0 + av2 * hs_pre + metal::simd_sum(gg2); \
            *(H2P) = hs_pre + metal::simd_sum(hh2); \
          }}

        const float c0 = 0.0f;
        float lo_alpha_in = -g0 / metal::max(hs0, 1e-30f);
        float ic, ig, ih;
        PHI_V3(lo_alpha_in, &ic, &ig, &ih);

        float al = 0.0f;
        float improvement = 0.0f;
        if (metal::abs(ig) < gtol && ic < c0) {{
          al = lo_alpha_in;
          improvement = c0 - ic;
        }} else {{
          int lo_less = ig < g0;
          float loc = lo_less ? ic : c0;
          float log_ = lo_less ? ig : g0;
          float loh = lo_less ? ih : hs0;
          float loa = lo_less ? lo_alpha_in : 0.0f;
          float hic = lo_less ? c0 : ic;
          float hig = lo_less ? g0 : ig;
          float hih = lo_less ? hs0 : ih;
          float hia = lo_less ? 0.0f : lo_alpha_in;
          for (int lsi = 0; lsi < {LSITER}; ++lsi) {{
            float lna = loa - log_ / metal::max(loh, 1e-30f);
            float hna = hia - hig / metal::max(hih, 1e-30f);
            float mna = 0.5f * (loa + hia);
            float lnc, lng, lnh, hnc, hng, hnh, mnc, mng, mnh;
            PHI3_V3(lna, hna, mna, &lnc, &lng, &lnh, &hnc, &hng, &hnh, &mnc, &mng, &mnh);
            int conv_lo = (metal::abs(lng) < gtol) & (lnc < c0);
            int conv_hi = (metal::abs(hng) < gtol) & (hnc < c0);
            int conv_mid = (metal::abs(mng) < gtol) & (mnc < c0);
            int converged = conv_lo | conv_hi | conv_mid;
            int swap_lo = 0, swap_hi = 0;
            if (converged != 0) {{
              float bcp = 1e30f, bcd = 0.0f, bch = 0.0f, bca = 0.0f;
              if (conv_lo && lnc < bcp) {{ bcp = lnc; bcd = lng; bch = lnh; bca = lna; }}
              if (conv_hi && hnc < bcp) {{ bcp = hnc; bcd = hng; bch = hnh; bca = hna; }}
              if (conv_mid && mnc < bcp) {{ bcp = mnc; bcd = mng; bch = mnh; bca = mna; }}
              loc = bcp; log_ = bcd; loh = bch; loa = bca;
              hic = bcp; hig = bcd; hih = bch; hia = bca;
            }} else {{
              int s1 = ((log_ < lng && lng < 0.0f) || (log_ > lng && lng > 0.0f)) ? 1 : 0;
              if (s1) {{ loc = lnc; log_ = lng; loh = lnh; loa = lna; }}
              int s2 = ((log_ < mng && mng < 0.0f) || (log_ > mng && mng > 0.0f)) ? 1 : 0;
              if (s2) {{ loc = mnc; log_ = mng; loh = mnh; loa = mna; }}
              int s3 = ((log_ < hng && hng < 0.0f) || (log_ > hng && hng > 0.0f)) ? 1 : 0;
              if (s3) {{ loc = hnc; log_ = hng; loh = hnh; loa = hna; }}
              swap_lo = s1 | s2 | s3;
              int t1c = (((hig < hng && hng < 0.0f) || (hig > hng && hng > 0.0f)) || (hig < 0.0f && hng > 0.0f)) ? 1 : 0;
              if (t1c) {{ hic = hnc; hig = hng; hih = hnh; hia = hna; }}
              int t2c = ((hig < mng && mng < 0.0f) || (hig > mng && mng > 0.0f)) ? 1 : 0;
              if (t2c) {{ hic = mnc; hig = mng; hih = mnh; hia = mna; }}
              int t3c = ((hig < lng && lng < 0.0f) || (hig > lng && lng > 0.0f)) ? 1 : 0;
              if (t3c) {{ hic = lnc; hig = lng; hih = lnh; hia = lna; }}
              swap_hi = t1c | t2c | t3c;
            }}
            int ls_done = (converged != 0)
              | ((swap_lo | swap_hi) == 0 ? 1 : 0)
              | ((loc < c0 && log_ < 0.0f && log_ > -gtol) ? 1 : 0)
              | ((hic < c0 && hig > 0.0f && hig < gtol) ? 1 : 0);
            int improved = (loc < c0) | (hic < c0);
            int lo_better = loc < hic;
            if (improved != 0) {{
              al = lo_better ? loa : hia;
              improvement = c0 - (lo_better ? loc : hic);
            }}
            if (ls_done != 0) break;
          }}
        }}
        if (done) al = 0.0f;

        for (int i = lane; i < {NV}; i += 32) {{
          sh_acc[i] += al * sh_search[i];
          sh_Ma[i] += al * sh_mv[i];
        }}
        for (int r = lane; r < nefc; r += 32) sh_Jaref[r] += al * sh_jv[r];
        SBAR();

        int sq_chg_loc = 0;
        for (int r = lane; r < nefc; r += 32) {{
          float c2, g2, h2;
          g_row_cost(sh_Jaref[r], sh_Dd[r], {fl_expr}, &c2, &g2, &h2);
          sh_force[r] = -g2;
          uchar new_sq = (h2 > 0.0f) ? (uchar)1 : (uchar)0;
          if (new_sq != sh_squad[r]) sq_chg_loc = 1;
          sh_squad[r] = new_sq;
        }}
        SBAR();

        float gd_loc = 0.0f;
        EVAL_GRAD(gd_loc);
        float grad_dot = metal::simd_sum(gd_loc);
        bool sq_chg = metal::simd_any(sq_chg_loc != 0);

        float rescale = meaninertia * (float){NV};
        int newly_done = (al == 0.0f)
          | ((improvement / rescale < tol) ? 1 : 0)
          | ((metal::sqrt(grad_dot) / rescale < tol) ? 1 : 0)
          | ((0.5f * newton_dec / rescale < tol) ? 1 : 0);
        done = done | newly_done;
        if (done != 0) break;
        if (sq_chg) {{
          {rebuild_and_chol}
        }}
      }}

      for (int d = lane; d < {NV}; d += 32) warm_out[w * {NV} + d] = sh_acc[d];
{ed_tail_code}
    }}

    // ================================================== Integrate
    for (int d = lane; d < {NV}; d += 32) sh_qvel[d] += dt * sh_acc[d];
    SBAR();
    for (int j = lane; j < {NJ}; j += 32) {{
      int jt = jnt_type[j];
      int qa = jnt_qposadr[j];
      int dof = jnt_dofadr[j];
      if (jt == 0) {{
        sh_qpos[qa + 0] += dt * sh_qvel[dof + 0];
        sh_qpos[qa + 1] += dt * sh_qvel[dof + 1];
        sh_qpos[qa + 2] += dt * sh_qvel[dof + 2];
        float4 quat = g_normalize4(float4(sh_qpos[qa + 3], sh_qpos[qa + 4], sh_qpos[qa + 5], sh_qpos[qa + 6]));
        float ax3 = dt * sh_qvel[dof + 3];
        float ay3 = dt * sh_qvel[dof + 4];
        float az3 = dt * sh_qvel[dof + 5];
        float nrm = metal::sqrt(ax3 * ax3 + ay3 * ay3 + az3 * az3);
        float3 axis = nrm > 0.0f ? float3(ax3, ay3, az3) / nrm : float3(1.0f, 0.0f, 0.0f);
        float halfang = 0.5f * nrm;
        float4 qr = float4(metal::cos(halfang), axis * metal::sin(halfang));
        float4 resv = g_normalize4(g_qmul(quat, qr));
        sh_qpos[qa + 3] = resv.x; sh_qpos[qa + 4] = resv.y; sh_qpos[qa + 5] = resv.z; sh_qpos[qa + 6] = resv.w;
      }} else if (jt == 2 || jt == 3) {{
        sh_qpos[qa] += dt * sh_qvel[dof];
      }}
    }}
    SBAR();
  }}

  for (int k = lane; k < {NQ}; k += 32) qpos_out[w * {NQ} + k] = sh_qpos[k];
  for (int d = lane; d < {NV}; d += 32) qvel_out[w * {NV} + d] = sh_qvel[d];
"""
  for name, off in sorted(adr_s.items(), key=lambda x: -len(x[0])):
    body = re.sub(rf"\b{re.escape(name)}\[", f"mbs[{off} + ", body)
  if has_cmbf and c_adr_f:
    for name, off in sorted(c_adr_f.items(), key=lambda x: -len(x[0])):
      body = re.sub(rf"\b{re.escape(name)}\[", f"c_mbf[{off} + ", body)
    for name, off in sorted(adr_f.items(), key=lambda x: -len(x[0])):
      if name not in c_adr_f:
        body = re.sub(rf"\b{re.escape(name)}\[", f"mbf[mbf_w + {off} + ", body)
  else:
    f_prefix = "c_mbf[" if has_cmbf else "mbf[mbf_w + "
    for name, off in sorted(adr_f.items(), key=lambda x: -len(x[0])):
      body = re.sub(rf"\b{re.escape(name)}\[", f"{f_prefix}{off} + ", body)
  for name, off in sorted(eff_i.items(), key=lambda x: -len(x[0])):
    body = re.sub(rf"\b{re.escape(name)}\[", f"{mif_tok}[{off} + ", body)
  for name, off in sorted(adr_i.items(), key=lambda x: -len(x[0])):
    if name not in eff_i:
      body = re.sub(rf"\b{re.escape(name)}\[", f"mif[{off} + ", body)
  if "mbf[" not in body:
    body = body.replace("const long mbf_w = (long)w * (long)nworld_buf[1];", "(void)mbf;")
  else:
    body = body.replace(
      "const long mbf_w = (long)w * (long)nworld_buf[1];",
      "const long mbf_w = (long)w * (long)nworld_buf[1]; (void)mbf_w; (void)mbf;",
    )
  if has_cmif and "mif[" not in body:
    body = body.replace("const int nsub = nworld_buf[2];", "const int nsub = nworld_buf[2]; (void)mif;")
  hdr = _MSL_HELPERS + const_hdr + v3_helpers + (_MSL_SDF if (6 in ops_present) else "")
  return body, hdr



def step_source_v4_pair(
  t: dict,
  adr_f: dict[str, int],
  adr_i: dict[str, int],
  adr_s: dict[str, int],
  ops_present: frozenset[int],
  i_sources: dict,
  mbf_np,
) -> dict | None:
  """Builds decoupled high-occupancy K1 (sub-warp kinematics/collision) + K2 (Spatial CRBA / Tree-LDL^T)."""
  NB, NJ, NQ, NV = t["NBODY"], t["NJNT"], t["NQ"], t["NV"]
  NGE, NCH, RCH, NU = t["NGEOM"], t["NCH"], t["RCH"], t["NU"]
  NP, RC, NFR, NLIM = t["NP"], t["RC"], t["NFR"], t["NLIM"]
  BF, MS = t["BF"], t["MS"]
  SDFPTS, SDFIT = t["SDFPTS"], t["SDFIT"]
  NL, NDL = t["NL"], max(1, t.get("NDL", 1))
  NTREE, MAX_TNV, UTNV = t["NTREE"], t["MAX_TNV"], t["UTNV"]
  NROOTS = max(1, t.get("NROOTS", 1))
  ANY_OFF_TREE = 1 if t.get("ANY_OFF_TREE", True) else 0
  MAX_PTS = max(1, t["MAX_PTS"])
  MAX_NDIM = max(1, t["MAX_NDIM"])
  ACT_UNIQ = 1 if t["ACT_UNIQ"] else 0
  ITER, LSITER = t["ITER"], t["LSITER"]
  WS, ED = t["WARMSTART"], t["EULERDAMP"]
  NZ_H = max(1, t.get("NZ_H", NV * NCH))

  if NV == 0 or MAX_NDIM > 4:
    return None

  MAX_R = max(0, t.get("MAX_ROOT", NB - 1))
  RCOM_CAP = max(3, (MAX_R + 1) * 3)
  CON_CAP = min(max(1, t["CON_CAP"]), 12 if NV <= 32 else max(32, t["CON_CAP"]))
  RC_CAP = max(1, min(RC, NFR + NLIM + CON_CAP * MAX_NDIM))
  LIM_CAP = max(1, NLIM)

  # Choose sub-warp width K1 (WPTG1 = 32 // K1) for K1 so TG SRAM stays in 3+ SGs/core sweet spot
  s1a_extra = NJ * 6 + NB * 3
  s1b_extra = NB * 12
  s2_extra = max(0, NGE * 12 - (NV * 6 + NB * 10))
  pw1 = RCOM_CAP + NB * 7 + NB * 6 + NV * 6 + NB * 10 + max(s1a_extra, s1b_extra, s2_extra)
  if 4 * pw1 * 4 <= 11264:
    WPTG1, K1, SH_B1 = 4, 8, 3
  elif 2 * pw1 * 4 <= 11264:
    WPTG1, K1, SH_B1 = 2, 16, 4
  elif pw1 * 4 <= 28672:
    WPTG1, K1, SH_B1 = 1, 32, 5
  else:
    return None

  # Check K2 SRAM capacity
  BLK_ONLY = 1 if (NV > 48 and NTREE > 1) else 0
  BLK_STRIDE = max(1, MAX_TNV * (MAX_TNV + 1) // 2)
  if not ANY_OFF_TREE:
    H_CAP = NZ_H
  elif BLK_ONLY:
    H_CAP = max(NZ_H, NTREE * BLK_STRIDE)
  else:
    H_CAP = max(NZ_H, NV * (NV + 1) // 2)

  CRBA_CHUNK = min(CON_CAP, 10)
  V_CAP = max(NB * 6, CRBA_CHUNK * 21, 3 * MS, CON_CAP * 6, NV * 2)
  k2_bytes = (H_CAP + 4 * NV + 3 * RC_CAP + V_CAP) * 4 + ((RC_CAP + 3) & ~3)
  if k2_bytes > 28672:
    return None
  ws_cache_bytes = (NV + NV * 6 + RCOM_CAP + RC_CAP + CON_CAP * 11) * 4
  CACHE_WS = NV > 32 and (k2_bytes + ws_cache_bytes) <= 16000

  # Compact per-world workspace `ws[w * WS_S + ...]`:
  OFF_M = 0
  OFF_SM = OFF_M + NZ_H
  OFF_CD = OFF_SM + NV
  OFF_RC = OFF_CD + NV * 6
  OFF_HDR = OFF_RC + RCOM_CAP  # 6 ints: nefc, conct, n_lim_act, cross_any, off_tree_any, world_all
  OFF_LIM = OFF_HDR + 6
  OFF_DD = OFF_LIM + LIM_CAP
  OFF_JA = OFF_DD + RC_CAP
  OFF_CP = OFF_JA + RC_CAP
  OFF_CF = OFF_CP + CON_CAP * 3
  OFF_CM = OFF_CF + CON_CAP * 6
  WS_S = OFF_CM + CON_CAP * 2

  NP_INTRA = int(t.get("NP_INTRA", NP))
  use_tree_cull = 1 < NTREE <= 8 and (BF & 2) != 0 and NP_INTRA < NP

  k1_inames = [
    "body_lvl_ptr", "body_lvl_idx", "body_jntadr", "body_jntnum", "jnt_type", "jnt_qposadr", "jnt_dofadr", "jnt_bodyid",
    "body_parentid", "body_rootid", "body_sub_ptr", "body_sub_idx", "root_ids", "dof_bodyid", "dof_pad", "dof_h_rowadr",
    "act_trnid", "act_ctrllimited", "act_forcelimited", "geom_bodyid_i", "geom_type_i", "geom_sdf_kind",
    "fr_dofs", "lim_jnts", "pair_g1", "pair_g2", "pair_op", "pair_body1", "pair_body2", "pair_ndim",
    "pair_cross", "pair_off_tree", "pair_is_world",
  ]
  if use_tree_cull:
    k1_inames.extend(["tree_root", "tree_geom_ptr", "tree_geom_idx", "pair_tree12", "pair_order"])
  if 5 in ops_present:
    k1_inames.extend([
      "mesh_graph", "mesh_polymapadr", "mesh_polymapnum", "mesh_polymap", "mesh_polyadr",
      "mesh_polyvertadr", "mesh_polyvertnum", "mesh_polyvert",
      "pair_vadr", "pair_polyadr", "pair_gadr", "pair_vertnum", "pair_usegraph",
    ])
  k2_inames = [
    "dof_pad", "rev_dof", "dof_cnum", "dof_h_rowadr", "dof_local_mask",
    "tree_dof_adr", "tree_dof_num", "dof_lvl_ptr", "dof_lvl_idx",
    "dof_depth", "dof_desc_ptr", "dof_desc_idx", "tri_full",
    "jnt_type", "jnt_qposadr", "jnt_dofadr", "body_rootid", "fr_dofs",
    "pair_body1", "pair_body2", "pair_ndim", "pair_cross",
    "body_anc_ptr", "body_anc_idx", "dof_anc", "sup_num",
  ]
  k1_fnames = [k for k in adr_f.keys() if k not in ("fr_fl", "opt_buf")]
  k2_fnames = ["dof_damping", "fr_fl", "pair_friction"]
  k2_icaps = {"tri_full": max(2, NCH * (NCH + 1), MS * (MS + 1))}

  k1_chdr, k1_cadr, k1_cfadr, k1_cmif, k1_cmbf = _build_const_tables(
    i_sources, k1_inames, mbf_np, adr_f=adr_f, used_fnames=k1_fnames
  )
  k2_chdr, k2_cadr, k2_cfadr, k2_cmif, k2_cmbf = _build_const_tables(
    i_sources, k2_inames, mbf_np, adr_f=adr_f, used_fnames=k2_fnames, i_caps=k2_icaps
  )
  _k2_prio = (
    "dof_pad", "dof_depth", "dof_desc_ptr", "dof_desc_idx", "tree_dof_adr", "tree_dof_num",
    "dof_lvl_ptr", "dof_lvl_idx", "tri_full", "dof_cnum", "dof_h_rowadr", "dof_local_mask",
  )
  if k2_cmif and not all(k in k2_cadr for k in _k2_prio):
    k2_chdr, k2_cadr, k2_cfadr, k2_cmif, k2_cmbf = "", {}, {}, False, False

  def _sub_src(code: str, cadr: dict[str, int], cfadr: dict[str, int], cmif: bool, cmbf: bool) -> str:
    for name, off in sorted(adr_s.items(), key=lambda x: -len(x[0])):
      code = re.sub(rf"\b{re.escape(name)}\[", f"mbs[{off} + ", code)
    if cmbf and cfadr:
      for name, off in sorted(cfadr.items(), key=lambda x: -len(x[0])):
        code = re.sub(rf"\b{re.escape(name)}\[", f"c_mbf[{off} + ", code)
      for name, off in sorted(adr_f.items(), key=lambda x: -len(x[0])):
        if name not in cfadr:
          code = re.sub(rf"\b{re.escape(name)}\[", f"mbf[mbf_w + {off} + ", code)
    else:
      fp = "c_mbf[" if cmbf else "mbf[mbf_w + "
      for name, off in sorted(adr_f.items(), key=lambda x: -len(x[0])):
        code = re.sub(rf"\b{re.escape(name)}\[", f"{fp}{off} + ", code)
    if cmif:
      for name, off in sorted(cadr.items(), key=lambda x: -len(x[0])):
        code = re.sub(rf"\b{re.escape(name)}\[", f"c_mif[{off} + ", code)
    for name, off in sorted(adr_i.items(), key=lambda x: -len(x[0])):
      if not cmif or name not in cadr:
        code = re.sub(rf"\b{re.escape(name)}\[", f"mif[{off} + ", code)
    return code

  # Sub-warp reductions for K1 (compile-time xor / up shuffles!)
  if K1 == 32:
    sub_or_body = "return metal::simd_or(v);"
    sub_sum_int = "return metal::simd_sum(v);"
    sub_max_flt = "return metal::simd_max(v);"
    sub_excl = "return metal::simd_prefix_exclusive_sum(v);"
  else:
    or_l = " ".join(f"v |= metal::simd_shuffle_xor(v, {d});" for d in (16, 8, 4, 2, 1) if d < K1)
    sm_l = " ".join(f"v += metal::simd_shuffle_xor(v, {d});" for d in (16, 8, 4, 2, 1) if d < K1)
    mx_l = " ".join(f"v = metal::max(v, metal::simd_shuffle_xor(v, {d}));" for d in (16, 8, 4, 2, 1) if d < K1)
    up_l = " ".join(
      f"{{ int _t = metal::simd_shuffle_up(sc, {d}); if (s >= {d}) sc += _t; }}" for d in (1, 2, 4, 8, 16) if d < K1
    )
    sub_or_body = f"{or_l} return v;"
    sub_sum_int = f"{sm_l} return v;"
    sub_max_flt = f"{mx_l} return v;"
    sub_excl = f"int sc = v; {up_l} return sc - v;"

  narrow_k1 = _narrowphase_msl(ops_present, SDFPTS, SDFIT)
  push_cases = "\n".join(
    f"      case {k}: v_pos[{k}] = (_p); v_cpt[{k}] = (_c); v_nrm[{k}] = (_n); v_t1[{k}] = (_t); break; \\"
    for k in range(MAX_PTS)
  )
  act_k1 = ""
  if NU > 0:
    if ACT_UNIQ:
      act_k1 = f"""
  if (w_ok) {{
    for (int u = sub; u < {NU}; u += {K1}) {{
      int jid = act_trnid[u], dof = jnt_dofadr[jid], qa = jnt_qposadr[jid];
      float gear = act_gear[u];
      float c = ct_in[u];
      if (act_ctrllimited[u] != 0) c = metal::clamp(c, act_ctrlrange[u*2+0], act_ctrlrange[u*2+1]);
      float f = act_gainprm[u*6+0] * c
              + (act_biasprm[u*6+0] + act_biasprm[u*6+1] * (qp_in[qa] * gear) + act_biasprm[u*6+2] * (gear * qv_in[dof]));
      if (act_forcelimited[u] != 0) f = metal::clamp(f, act_forcerange[u*2+0], act_forcerange[u*2+1]);
      sh_sm[dof] += gear * f;
    }}
  }}
  SBAR();"""
    else:
      act_k1 = f"""
  if (w_ok && sub == 0) {{
    for (int u = 0; u < {NU}; ++u) {{
      int jid = act_trnid[u], dof = jnt_dofadr[jid], qa = jnt_qposadr[jid];
      float gear = act_gear[u];
      float c = ct_in[u];
      if (act_ctrllimited[u] != 0) c = metal::clamp(c, act_ctrlrange[u*2+0], act_ctrlrange[u*2+1]);
      float f = act_gainprm[u*6+0] * c
              + (act_biasprm[u*6+0] + act_biasprm[u*6+1] * (qp_in[qa] * gear) + act_biasprm[u*6+2] * (gear * qv_in[dof]));
      if (act_forcelimited[u] != 0) f = metal::clamp(f, act_forcerange[u*2+0], act_forcerange[u*2+1]);
      sh_sm[dof] += gear * f;
    }}
  }}
  SBAR();"""

  fr_init_k1 = (
    f"""
  if (w_ok) {{
    for (int k = sub; k < {NFR}; k += {K1}) {{
      my_ws[{OFF_DD} + k] = fr_D[k];
      my_ws[{OFF_JA} + k] = fr_b[k] * qv_in[fr_dofs[k]];
    }}
  }}"""
    if NFR > 0
    else ""
  )

  k1_src = f"""
  const int lane = (int)thread_position_in_threadgroup.x;
  const int wid = lane >> {SH_B1};
  const int sub = lane & {K1 - 1};
  const int w = (int)threadgroup_position_in_grid.x * {WPTG1} + wid;
  const bool w_ok = (w < nworld_buf[0]);
  const long mbf_w = w_ok ? ((long)w * (long)nworld_buf[1]) : 0L;
  (void)mbf_w; (void)mbf; (void)mif; (void)mbs;
  const float dt = solve_opt[0];

  #define SBAR() metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup)
  #define G_MESH_VERT(vadr, idx) float3( \
    mesh_vert[((vadr) + (idx)) * 3 + 0], \
    mesh_vert[((vadr) + (idx)) * 3 + 1], \
    mesh_vert[((vadr) + (idx)) * 3 + 2])
  #define PUSH_PT(_p, _c, _n, _t) \
    {{ \
      switch (n_valid) {{ \
{push_cases}
      default: break; \
      }} \
      n_valid += 1; \
    }}

  auto sub_or = [](int v) -> int {{ {sub_or_body} }};
  auto sub_sum_i = [](int v) -> int {{ {sub_sum_int} }};
  auto sub_max_f = [](float v) -> float {{ {sub_max_flt} }};
  auto sub_excl = [](int v, int s) -> int {{ (void)s; {sub_excl} }};
  (void)sub_max_f;

  threadgroup float sh_all[{WPTG1 * pw1}];
  threadgroup float* my_sh = sh_all + wid * {pw1};
  threadgroup float* sh_rcom = my_sh;
  threadgroup float* xp = sh_rcom + {RCOM_CAP};
  threadgroup float* xq = xp + {NB * 3};
  threadgroup float* cvel = xq + {NB * 4};
  threadgroup float* sh_cdof = cvel + {NB * 6};
  threadgroup float* cin = sh_cdof + {NV * 6};
  threadgroup float* xa = cin + {NB * 10};
  threadgroup float* xs = xa + {NJ * 3};
  threadgroup float* xip = xs + {NJ * 3};

  auto qp_in = w_ok ? (qpos_in + w * {NQ}) : qpos_in;
  auto qv_in = w_ok ? (qvel_in + w * {NV}) : qvel_in;
  auto ct_in = w_ok ? (ctrl_in + w * {NU}) : ctrl_in;
  device float* my_ws = ws_out + (w_ok ? (w * {WS_S}) : 0);

  for (int lv = 0; lv < {NL}; ++lv) {{
    int s0 = body_lvl_ptr[lv], s1 = body_lvl_ptr[lv + 1];
    if (w_ok) {{
      for (int bi = s0 + sub; bi < s1; bi += {K1}) {{
        int b = body_lvl_idx[bi], ja = body_jntadr[b], jn = body_jntnum[b];
        if (jn == 1 && jnt_type[ja] == 0) {{
          int qa = jnt_qposadr[ja];
          float3 bp = float3(qp_in[qa+0], qp_in[qa+1], qp_in[qa+2]);
          float4 quat = g_normalize4(float4(qp_in[qa+3], qp_in[qa+4], qp_in[qa+5], qp_in[qa+6]));
          xp[b*3+0]=bp.x; xp[b*3+1]=bp.y; xp[b*3+2]=bp.z;
          xq[b*4+0]=quat.x; xq[b*4+1]=quat.y; xq[b*4+2]=quat.z; xq[b*4+3]=quat.w;
          xa[ja*3+0]=bp.x; xa[ja*3+1]=bp.y; xa[ja*3+2]=bp.z;
          xs[ja*3+0]=jnt_axis[ja*3+0]; xs[ja*3+1]=jnt_axis[ja*3+1]; xs[ja*3+2]=jnt_axis[ja*3+2];
        }} else {{
          float3 bpos = float3(body_pos[b*3+0], body_pos[b*3+1], body_pos[b*3+2]);
          float4 bquat = float4(body_quat[b*4+0], body_quat[b*4+1], body_quat[b*4+2], body_quat[b*4+3]);
          int pid = body_parentid[b];
          if (pid >= 0 && pid != b) {{
            float3 pn = float3(xp[pid*3+0], xp[pid*3+1], xp[pid*3+2]);
            float4 pq = float4(xq[pid*4+0], xq[pid*4+1], xq[pid*4+2], xq[pid*4+3]);
            bpos = g_qrot(pq, bpos) + pn;
            bquat = g_qmul(pq, bquat);
          }}
          for (int k = 0; k < jn; ++k) {{
            int j = ja + k, qa = jnt_qposadr[j], jt = jnt_type[j];
            float3 ax = float3(jnt_axis[j*3+0], jnt_axis[j*3+1], jnt_axis[j*3+2]);
            float3 jpos = float3(jnt_pos[j*3+0], jnt_pos[j*3+1], jnt_pos[j*3+2]);
            float3 anchor = g_qrot(bquat, jpos) + bpos;
            float3 gaxis = g_qrot(bquat, ax);
            if (jt == 2) bpos += gaxis * (qp_in[qa] - qpos0[qa]);
            else if (jt == 3) {{
              bquat = g_qmul(bquat, g_axis_angle(ax, qp_in[qa] - qpos0[qa]));
              bpos = anchor - g_qrot(bquat, jpos);
            }}
            xa[j*3+0]=anchor.x; xa[j*3+1]=anchor.y; xa[j*3+2]=anchor.z;
            xs[j*3+0]=gaxis.x;  xs[j*3+1]=gaxis.y;  xs[j*3+2]=gaxis.z;
          }}
          float4 nq4 = g_normalize4(bquat);
          xp[b*3+0]=bpos.x; xp[b*3+1]=bpos.y; xp[b*3+2]=bpos.z;
          xq[b*4+0]=nq4.x; xq[b*4+1]=nq4.y; xq[b*4+2]=nq4.z; xq[b*4+3]=nq4.w;
        }}
      }}
    }}
    SBAR();
  }}

  if (w_ok) {{
    for (int b = sub; b < {NB}; b += {K1}) {{
      float4 q4 = float4(xq[b*4+0], xq[b*4+1], xq[b*4+2], xq[b*4+3]);
      float3 ipos = float3(body_ipos[b*3+0], body_ipos[b*3+1], body_ipos[b*3+2]);
      float3 gip = float3(xp[b*3+0], xp[b*3+1], xp[b*3+2]) + g_qrot(q4, ipos);
      xip[b*3+0]=gip.x; xip[b*3+1]=gip.y; xip[b*3+2]=gip.z;
    }}
    for (int i = sub; i < {NV * 6}; i += {K1}) sh_cdof[i] = 0.0f;
  }}
  SBAR();

  if (w_ok) {{
    for (int ri = sub; ri < {NROOTS}; ri += {K1}) {{
      int r = root_ids[ri];
      float3 sc = float3(0.0f);
      for (int ti = body_sub_ptr[r]; ti < body_sub_ptr[r + 1]; ++ti) {{
        int c = body_sub_idx[ti];
        sc += float3(xip[c*3+0], xip[c*3+1], xip[c*3+2]) * body_mass[c];
      }}
      float mss = body_subtreemass[r];
      float inv = mss > 1e-30f ? 1.0f / mss : 0.0f;
      sh_rcom[r*3+0]=sc.x*inv; sh_rcom[r*3+1]=sc.y*inv; sh_rcom[r*3+2]=sc.z*inv;
      my_ws[{OFF_RC}+r*3+0]=sc.x*inv; my_ws[{OFF_RC}+r*3+1]=sc.y*inv; my_ws[{OFF_RC}+r*3+2]=sc.z*inv;
    }}
  }}
  SBAR();

  if (w_ok) {{
    for (int b = sub; b < {NB}; b += {K1}) {{
      int root = body_rootid[b];
      float3 dif = float3(xip[b*3+0]-sh_rcom[root*3+0], xip[b*3+1]-sh_rcom[root*3+1], xip[b*3+2]-sh_rcom[root*3+2]);
      float i0=body_inertia[b*3+0], i1=body_inertia[b*3+1], i2=body_inertia[b*3+2];
      float4 q4=float4(xq[b*4+0],xq[b*4+1],xq[b*4+2],xq[b*4+3]);
      float4 iq4=float4(body_iquat[b*4+0],body_iquat[b*4+1],body_iquat[b*4+2],body_iquat[b*4+3]);
      thread float im[9]; g_qmat(g_qmul(q4, iq4), im);
      float t00=im[0]*i0*im[0]+im[1]*i1*im[1]+im[2]*i2*im[2], t01=im[0]*i0*im[3]+im[1]*i1*im[4]+im[2]*i2*im[5];
      float t02=im[0]*i0*im[6]+im[1]*i1*im[7]+im[2]*i2*im[8], t11=im[3]*i0*im[3]+im[4]*i1*im[4]+im[5]*i2*im[5];
      float t12=im[3]*i0*im[6]+im[4]*i1*im[7]+im[5]*i2*im[8], t22=im[6]*i0*im[6]+im[7]*i1*im[7]+im[8]*i2*im[8];
      float mss = body_mass[b];
      cin[b*10+0]=t00+mss*(dif.y*dif.y+dif.z*dif.z); cin[b*10+1]=t11+mss*(dif.x*dif.x+dif.z*dif.z);
      cin[b*10+2]=t22+mss*(dif.x*dif.x+dif.y*dif.y); cin[b*10+3]=t01-mss*dif.x*dif.y;
      cin[b*10+4]=t02-mss*dif.x*dif.z; cin[b*10+5]=t12-mss*dif.y*dif.z;
      cin[b*10+6]=mss*dif.x; cin[b*10+7]=mss*dif.y; cin[b*10+8]=mss*dif.z; cin[b*10+9]=mss;
    }}
    for (int j = sub; j < {NJ}; j += {K1}) {{
      int b=jnt_bodyid[j], dof=jnt_dofadr[j], jt=jnt_type[j], root=body_rootid[b];
      float3 offset = float3(sh_rcom[root*3+0],sh_rcom[root*3+1],sh_rcom[root*3+2]) - float3(xa[j*3+0],xa[j*3+1],xa[j*3+2]);
      float3 axis = float3(xs[j*3+0], xs[j*3+1], xs[j*3+2]);
      if (jt == 0) {{
        thread float lm[9]; g_qmat(float4(xq[b*4+0],xq[b*4+1],xq[b*4+2],xq[b*4+3]), lm);
        for (int k = 0; k < 3; ++k) sh_cdof[(dof+k)*6 + 3 + k] = 1.0f;
        for (int k = 0; k < 3; ++k) {{
          float3 colk = float3(lm[0+k], lm[3+k], lm[6+k]), cr = g_cross(colk, offset);
          sh_cdof[(dof+3+k)*6+0]=colk.x; sh_cdof[(dof+3+k)*6+1]=colk.y; sh_cdof[(dof+3+k)*6+2]=colk.z;
          sh_cdof[(dof+3+k)*6+3]=cr.x;   sh_cdof[(dof+3+k)*6+4]=cr.y;   sh_cdof[(dof+3+k)*6+5]=cr.z;
        }}
      }} else if (jt == 2) {{
        sh_cdof[dof*6+3]=axis.x; sh_cdof[dof*6+4]=axis.y; sh_cdof[dof*6+5]=axis.z;
      }} else if (jt == 3) {{
        float3 cr = g_cross(axis, offset);
        sh_cdof[dof*6+0]=axis.x; sh_cdof[dof*6+1]=axis.y; sh_cdof[dof*6+2]=axis.z;
        sh_cdof[dof*6+3]=cr.x;   sh_cdof[dof*6+4]=cr.y;   sh_cdof[dof*6+5]=cr.z;
      }}
    }}
  }}
  SBAR();

  threadgroup float* cacc = cin + {NB * 10};
  threadgroup float* cfrc = cacc + {NB * 6};
  if (w_ok) {{
    for (int i = sub; i < {NV * 6}; i += {K1}) my_ws[{OFF_CD} + i] = sh_cdof[i];
    for (int k = sub; k < 6; k += {K1}) {{
      cvel[k] = 0.0f; cfrc[k] = 0.0f; cacc[k] = (k >= 3) ? -gravity[k - 3] : 0.0f;
    }}
  }}
  SBAR();

  for (int lv = 1; lv < {NL}; ++lv) {{
    int s0 = body_lvl_ptr[lv], s1 = body_lvl_ptr[lv + 1];
    if (w_ok) {{
      for (int bi = s0 + sub; bi < s1; bi += {K1}) {{
        int b = body_lvl_idx[bi], pid = body_parentid[b];
        thread float cv[6], ca[6];
        for (int k = 0; k < 6; ++k) {{ cv[k] = cvel[pid*6+k]; ca[k] = cacc[pid*6+k]; }}
        int ja = body_jntadr[b], jn = body_jntnum[b];
        for (int jj = 0; jj < jn; ++jj) {{
          int j = ja + jj, jt = jnt_type[j], dof = jnt_dofadr[j];
          if (jt == 0) {{
            for (int k = 0; k < 3; ++k) {{ float vk = qv_in[dof+k]; for (int s=0;s<6;++s) cv[s] += sh_cdof[(dof+k)*6+s]*vk; }}
            for (int k = 3; k < 6; ++k) {{ thread float md[6]; g_motion_cross_tg(cv,&sh_cdof[(dof+k)*6],md); float vk=qv_in[dof+k]; for (int s=0;s<6;++s) ca[s]+=md[s]*vk; }}
            for (int k = 3; k < 6; ++k) {{ float vk = qv_in[dof+k]; for (int s=0;s<6;++s) cv[s] += sh_cdof[(dof+k)*6+s]*vk; }}
          }} else {{
            thread float md[6]; g_motion_cross_tg(cv, &sh_cdof[dof*6], md);
            float vd = qv_in[dof];
            for (int s = 0; s < 6; ++s) {{ ca[s] += md[s] * vd; cv[s] += sh_cdof[dof*6+s] * vd; }}
          }}
        }}
        for (int k = 0; k < 6; ++k) {{ cvel[b*6+k] = cv[k]; cacc[b*6+k] = ca[k]; }}
        thread float f[6], ivb[6], mcf[6];
        g_inert_vec_tg(&cin[b*10], ca, f); g_inert_vec_tg(&cin[b*10], cv, ivb); g_motion_cross_force(cv, ivb, mcf);
        for (int k = 0; k < 6; ++k) cfrc[b*6+k] = f[k] + mcf[k];
      }}
    }}
    SBAR();
  }}

  threadgroup float* sh_sm = cacc;
  if (w_ok) {{
    for (int d = sub; d < {NV}; d += {K1}) {{
      int b = dof_bodyid[d], radr = dof_h_rowadr[d];
      thread float crb_b[10] = {{0,0,0,0,0,0,0,0,0,0}};
      thread float cfr_b[6] = {{0,0,0,0,0,0}};
      for (int ti = body_sub_ptr[b]; ti < body_sub_ptr[b + 1]; ++ti) {{
        int c = body_sub_idx[ti];
        for (int k = 0; k < 10; ++k) crb_b[k] += cin[c*10+k];
        for (int k = 0; k < 6; ++k) cfr_b[k] += cfrc[c*6+k];
      }}
      thread float cd6[6], buf[6];
      for (int k = 0; k < 6; ++k) cd6[k] = sh_cdof[d*6+k];
      g_inert_vec(crb_b, cd6, buf);
      for (int c = 0; c < {NCH}; ++c) {{
        int j = dof_pad[d*{NCH}+c];
        if (j < 0) break;
        float val = 0.0f;
        for (int s = 0; s < 6; ++s) val += sh_cdof[j*6+s] * buf[s];
        if (j == d) val += dof_armature[d];
        my_ws[{OFF_M} + radr + c] = val;
      }}
      float qb = 0.0f;
      for (int k = 0; k < 6; ++k) qb += cd6[k] * cfr_b[k];
      sh_sm[d] = -qb - dof_damping[d] * qv_in[d];
    }}
  }}
  SBAR();

  if (w_ok) {{
    for (int j = sub; j < {NJ}; j += {K1}) {{
      int jt = jnt_type[j];
      if (jt == 2 || jt == 3) {{
        float kst = jnt_stiffness[j];
        if (kst != 0.0f) sh_sm[jnt_dofadr[j]] += -(qp_in[jnt_qposadr[j]] - qpos_spring[jnt_qposadr[j]]) * kst;
      }}
    }}
  }}
  SBAR();{act_k1}
  if (w_ok) {{
    for (int d = sub; d < {NV}; d += {K1}) my_ws[{OFF_SM} + d] = sh_sm[d];
  }}{fr_init_k1}
  SBAR();

  threadgroup float* gp = sh_cdof;
  threadgroup float* gm = gp + {NGE * 3};
  if (w_ok) {{
    for (int g = sub; g < {NGE}; g += {K1}) {{
      int b = geom_bodyid_i[g];
      float3 gp3 = float3(geom_pos[g*3+0], geom_pos[g*3+1], geom_pos[g*3+2]);
      float4 gq4 = float4(geom_quat[g*4+0], geom_quat[g*4+1], geom_quat[g*4+2], geom_quat[g*4+3]);
      float3 bp3 = float3(xp[b*3+0], xp[b*3+1], xp[b*3+2]);
      float4 bq4 = float4(xq[b*4+0], xq[b*4+1], xq[b*4+2], xq[b*4+3]);
      float3 xgp = bp3 + g_qrot(bq4, gp3);
      gp[g*3+0]=xgp.x; gp[g*3+1]=xgp.y; gp[g*3+2]=xgp.z;
      thread float gmat[9]; g_qmat(g_qmul(bq4, gq4), gmat);
      for (int k = 0; k < 9; ++k) gm[g*9+k] = gmat[k];
    }}
  }}
  SBAR();

  int rowidx = {NFR};
  int n_lim_act = 0;
  int ovr = 0;
  for (int base_i = 0; base_i < {NLIM}; base_i += {K1}) {{
    int li = base_i + sub;
    int act = 0, dof = 0, sgn_neg = 0;
    float Dv = 0.0f, aref_v = 0.0f;
    if (w_ok && li < {NLIM}) {{
      int j = lim_jnts[li];
      float q = qp_in[jnt_qposadr[j]], rmin = jnt_range[j*2+0], rmax = jnt_range[j*2+1];
      float dmin = q - rmin, dmax = rmax - q, dm = metal::min(dmin, dmax);
      float pos_v = dm - jnt_margin[j];
      if (pos_v < 0.0f) {{
        act = 1; dof = jnt_dofadr[j]; sgn_neg = (dmin < dmax) ? 0 : 1;
        float sgn = sgn_neg ? -1.0f : 1.0f;
        thread float kb3[3]; g_kbimp(&jnt_solref[j*2], &jnt_solimp[j*5], pos_v, dt, kb3);
        Dv = 1.0f / metal::max(dof_invweight0[dof] * (1.0f - kb3[2]) / kb3[2], 1e-15f);
        aref_v = -(kb3[1] * (sgn * qv_in[dof]) + kb3[0] * kb3[2] * pos_v);
      }}
    }}
    int pref = sub_excl(act, sub);
    int tot = sub_sum_i(act);
    if (w_ok && act) {{
      int r = rowidx + pref;
      if (r < {RC_CAP}) {{
        my_ws[{OFF_DD} + r] = Dv;
        my_ws[{OFF_JA} + r] = -aref_v;
        my_ws[{OFF_LIM} + n_lim_act + pref] = (float)((dof << 1) | sgn_neg);
      }} else ovr = 1;
    }}
    ovr = sub_or(ovr);
    int added = metal::min(tot, metal::max(0, {RC_CAP} - rowidx));
    rowidx += added;
    n_lim_act += added;
  }}

  int conct = 0, cross_any = 0, off_tree_any = 0, non_world_any = 0;
  uint tree_ov_mask = 0u;
  int p_lim = {NP};
  if ({1 if use_tree_cull else 0}) {{
    thread float3 t_cen[{max(1, NTREE)}];
    thread float t_rad[{max(1, NTREE)}];
    for (int ti = 0; ti < {NTREE}; ++ti) {{
      int rt = tree_root[ti];
      float3 rc = (w_ok && rt >= 0) ? float3(sh_rcom[rt*3+0], sh_rcom[rt*3+1], sh_rcom[rt*3+2]) : float3(0.0f);
      t_cen[ti] = rc;
      float rmax = 0.0f;
      if (w_ok && rt >= 0) {{
        int gs0 = tree_geom_ptr[ti], gs1 = tree_geom_ptr[ti + 1];
        for (int gi = gs0 + sub; gi < gs1; gi += {K1}) {{
          int g = tree_geom_idx[gi];
          float3 dg = float3(gp[g*3+0], gp[g*3+1], gp[g*3+2]) - rc;
          rmax = metal::max(rmax, metal::length(dg) + geom_rbound[g] + geom_mg[g]);
        }}
      }}
      t_rad[ti] = sub_max_f(rmax);
    }}
    int bit_k = 0;
    for (int tb = 1; tb < {NTREE}; ++tb) {{
      for (int ta = 0; ta < tb; ++ta) {{
        float3 dc = t_cen[tb] - t_cen[ta];
        float rsum = (t_rad[tb] + t_rad[ta]) * 1.0001f + 1e-5f;
        if (g_dot3(dc, dc) <= rsum * rsum) tree_ov_mask |= (1u << bit_k);
        bit_k += 1;
      }}
    }}
    p_lim = (metal::simd_or(w_ok ? tree_ov_mask : 0u) == 0u) ? {NP_INTRA} : {NP};
  }}
  for (int base_p = 0; base_p < p_lim; base_p += {K1}) {{
    if (sub_or(ovr == 0 ? 1 : 0) == 0) break;
    int pi = base_p + sub;
    int p = ({1 if use_tree_cull else 0}) ? ((pi < p_lim) ? (int)pair_order[pi] : 0) : pi;
    bool pass = (w_ok && ovr == 0 && pi < p_lim);
    if ({1 if use_tree_cull else 0} && pass && pi >= {NP_INTRA}) {{
      int pt12 = pair_tree12[p];
      if (pt12 >= 0 && ((tree_ov_mask >> pt12) & 1u) == 0u) pass = false;
    }}
    if (sub_or(pass ? 1 : 0) == 0) continue;
    int g1 = 0, g2 = 0;
    float3 xa1 = float3(0.0f), xa2 = float3(0.0f);
    float margin_c = 0.0f;
    if (pass) {{
      g1 = pair_g1[p]; g2 = pair_g2[p];
      float rb1 = geom_rbound[g1], rb2 = geom_rbound[g2];
      float fm1 = geom_mg[g1], fm2 = geom_mg[g2];
      xa1 = float3(gp[g1*3+0], gp[g1*3+1], gp[g1*3+2]);
      xa2 = float3(gp[g2*3+0], gp[g2*3+1], gp[g2*3+2]);
      margin_c = pair_margin[p];
      if (rb1 == 0.0f || rb2 == 0.0f) {{
        if (({BF} & 1) != 0) {{
          int pgid = rb1 == 0.0f ? g1 : g2, ogid = rb1 == 0.0f ? g2 : g1;
          float3 pnorm = float3(gm[pgid*9+2], gm[pgid*9+5], gm[pgid*9+8]);
          pass = g_dot3(((pgid==g1)?xa2:xa1) - ((pgid==g1)?xa1:xa2), pnorm) <= geom_rbound[ogid] + fm1 + fm2;
        }}
      }} else {{
        if (({BF} & 2) != 0) {{
          float bound = rb1 + rb2 + fm1 + fm2;
          float3 dvec = xa2 - xa1;
          if (g_dot3(dvec, dvec) > bound * bound) pass = false;
        }}
        if (pass && ({BF} & 8) != 0) {{
          float3 c1 = float3(geom_aabb[g1*6+0], geom_aabb[g1*6+1], geom_aabb[g1*6+2]);
          float3 s1 = float3(geom_aabb[g1*6+3], geom_aabb[g1*6+4], geom_aabb[g1*6+5]);
          float3 c2 = float3(geom_aabb[g2*6+0], geom_aabb[g2*6+1], geom_aabb[g2*6+2]);
          float3 s2 = float3(geom_aabb[g2*6+3], geom_aabb[g2*6+4], geom_aabb[g2*6+5]);
          float3 w1 = xa1 + g_mv_tg(&gm[g1*9], c1), w2 = xa2 + g_mv_tg(&gm[g2*9], c2);
          const threadgroup float* m1p = &gm[g1*9]; const threadgroup float* m2p = &gm[g2*9];
          float mobs = fm1 + fm2;
          for (int jx = 0; jx < 2 && pass; ++jx) {{
            const threadgroup float* ba = (jx == 0) ? m1p : m2p;
            const threadgroup float* oa = (jx == 0) ? m2p : m1p;
            float3 bs = (jx == 0) ? s1 : s2, os = (jx == 0) ? s2 : s1;
            float3 df = (jx == 0) ? (w2 - w1) : (w1 - w2);
            for (int i = 0; i < 3; ++i) {{
              float3 ax = float3(ba[0 + i], ba[3 + i], ba[6 + i]);
              float pr = metal::abs(g_dot3(ax, float3(oa[0],oa[3],oa[6])))*os.x
                       + metal::abs(g_dot3(ax, float3(oa[1],oa[4],oa[7])))*os.y
                       + metal::abs(g_dot3(ax, float3(oa[2],oa[5],oa[8])))*os.z;
              float bi_s = (i==0)?bs.x:((i==1)?bs.y:bs.z);
              if (metal::abs(g_dot3(df, ax)) > bi_s + pr + mobs) {{ pass = false; break; }}
            }}
          }}
        }}
      }}
    }}
    if (sub_or(pass ? 1 : 0) == 0) continue;

    int n_valid = 0, nd = 0;
    thread float v_pos[{MAX_PTS}];
    thread float3 v_cpt[{MAX_PTS}], v_nrm[{MAX_PTS}], v_t1[{MAX_PTS}];
    if (pass) {{
      int op = pair_op[p];
      float r1s = geom_size[g1*3+0], r2s = geom_size[g2*3+0], hl1 = geom_size[g1*3+1], hl2 = geom_size[g2*3+1];
      (void)r1s; (void)r2s; (void)hl1; (void)hl2;
      {narrow_k1}
      nd = pair_ndim[p];
    }}
    if (sub_or(n_valid) == 0) continue;

    int r_pref = sub_excl(n_valid * nd, sub);
    int c_cand_pref = sub_excl(n_valid, sub);
    int my_ec = 0, my_er = 0, my_ovr = 0;
    for (int vi = 0; vi < n_valid; ++vi) {{
      if (rowidx + r_pref + vi*nd + nd <= {RC_CAP} && conct + c_cand_pref + vi < {CON_CAP}) {{ my_ec += 1; my_er += nd; }}
      else my_ovr = 1;
    }}
    int c_pref = sub_excl(my_ec, sub);
    if (w_ok && my_ec > 0) {{
      int b1 = pair_body1[p], b2 = pair_body2[p], rt1 = body_rootid[b1], rt2 = body_rootid[b2];
      float3 com1 = float3(sh_rcom[rt1*3+0], sh_rcom[rt1*3+1], sh_rcom[rt1*3+2]);
      float3 com2 = float3(sh_rcom[rt2*3+0], sh_rcom[rt2*3+1], sh_rcom[rt2*3+2]);
      float3 va1 = float3(cvel[b1*6+0], cvel[b1*6+1], cvel[b1*6+2]), vl1 = float3(cvel[b1*6+3], cvel[b1*6+4], cvel[b1*6+5]);
      float3 va2 = float3(cvel[b2*6+0], cvel[b2*6+1], cvel[b2*6+2]), vl2 = float3(cvel[b2*6+3], cvel[b2*6+4], cvel[b2*6+5]);
      float invw = pair_invw[p], fr0 = pair_friction[p*5+0], fr1 = pair_friction[p*5+1];
      for (int vi = 0; vi < my_ec; ++vi) {{
        int r0 = rowidx + r_pref + vi * nd, c0 = conct + c_pref + vi;
        float pos_c = v_pos[vi]; float3 cpt = v_cpt[vi], nrm = v_nrm[vi], t1 = v_t1[vi];
        thread float kb3[3]; g_kbimp(&pair_solref[p*2], &pair_solimp[p*5], pos_c, dt, kb3);
        float Dv = 1.0f / metal::max(invw * (1.0f - kb3[2]) / kb3[2], 1e-15f);
        float3 jpd = ((b2!=0)?(vl2+g_cross(va2,cpt-com2)):float3(0.0f)) - ((b1!=0)?(vl1+g_cross(va1,cpt-com1)):float3(0.0f));
        float base0 = g_dot3(jpd, nrm), pterm = kb3[0] * kb3[2] * pos_c;
        if (nd == 1) {{
          my_ws[{OFF_DD} + r0] = Dv;
          my_ws[{OFF_JA} + r0] = pterm + kb3[1] * base0;
        }} else {{
          float3 t2 = g_cross(nrm, t1);
          float e1 = fr0 * g_dot3(jpd, t1), e2 = fr1 * g_dot3(jpd, t2);
          my_ws[{OFF_DD} + r0 + 0] = Dv; my_ws[{OFF_DD} + r0 + 1] = Dv;
          my_ws[{OFF_DD} + r0 + 2] = Dv; my_ws[{OFF_DD} + r0 + 3] = Dv;
          my_ws[{OFF_JA} + r0 + 0] = pterm + kb3[1]*(base0+e1);
          my_ws[{OFF_JA} + r0 + 1] = pterm + kb3[1]*(base0-e1);
          my_ws[{OFF_JA} + r0 + 2] = pterm + kb3[1]*(base0+e2);
          my_ws[{OFF_JA} + r0 + 3] = pterm + kb3[1]*(base0-e2);
        }}
        my_ws[{OFF_CP} + c0*3 + 0] = cpt.x; my_ws[{OFF_CP} + c0*3 + 1] = cpt.y; my_ws[{OFF_CP} + c0*3 + 2] = cpt.z;
        my_ws[{OFF_CF} + c0*6 + 0] = nrm.x; my_ws[{OFF_CF} + c0*6 + 1] = nrm.y; my_ws[{OFF_CF} + c0*6 + 2] = nrm.z;
        my_ws[{OFF_CF} + c0*6 + 3] = t1.x;  my_ws[{OFF_CF} + c0*6 + 4] = t1.y;  my_ws[{OFF_CF} + c0*6 + 5] = t1.z;
        my_ws[{OFF_CM} + c0*2 + 0] = (float)p;
        my_ws[{OFF_CM} + c0*2 + 1] = (float)r0;
      }}
    }}
    ovr |= sub_or(my_ovr);
    rowidx += sub_sum_i(my_er);
    conct += sub_sum_i(my_ec);
    if ({NTREE} > 1) cross_any |= sub_or((w_ok && my_ec > 0 && pair_cross[p] != 0) ? 1 : 0);
    if ({ANY_OFF_TREE} != 0) off_tree_any |= sub_or((w_ok && my_ec > 0 && pair_off_tree[p] != 0) ? 1 : 0);
    non_world_any |= sub_or((w_ok && my_ec > 0 && pair_is_world[p] == 0) ? 1 : 0);
  }}
  if (w_ok && sub == 0) {{
    my_ws[{OFF_HDR} + 0] = (float)rowidx;
    my_ws[{OFF_HDR} + 1] = (float)conct;
    my_ws[{OFF_HDR} + 2] = (float)n_lim_act;
    my_ws[{OFF_HDR} + 3] = (float)cross_any;
    my_ws[{OFF_HDR} + 4] = (float)off_tree_any;
    my_ws[{OFF_HDR} + 5] = (float)(non_world_any == 0 ? 1 : 0);
  }}
"""

  # ===================== K2: Spatial-CRBA + Multi-Tree Parallel CSR-LDL^T + Dense/Block Fallback =====================
  ei2 = k2_cadr if k2_cmif else adr_i
  ip2 = "c_mif" if k2_cmif else "mif"
  pad_o2 = ei2["dof_pad"]
  dep_o2 = ei2["dof_depth"]
  dptr_o2 = ei2["dof_desc_ptr"]
  didx_o2 = ei2["dof_desc_idx"]
  tadr_o2 = ei2["tree_dof_adr"]
  tnum_o2 = ei2["tree_dof_num"]
  dlp_o2 = ei2["dof_lvl_ptr"]
  dli_o2 = ei2["dof_lvl_idx"]
  tf_o2 = ei2["tri_full"]
  cnum_o2 = ei2["dof_cnum"]
  radr_o2 = ei2["dof_h_rowadr"]
  lmask_o2 = ei2["dof_local_mask"]

  tree_bn_s = UTNV if (0 < UTNV <= 32) else (NV if (NTREE == 1 and 0 < NV <= 32) else 0)
  blk_s = UTNV if (NTREE > 1 and 0 < UTNV <= 32) else 0
  full_s = NV if (0 < NV <= 32) else 0
  fl_expr = f"((r < {NFR}) ? fr_fl[r] : 0.0f)" if NFR > 0 else "0.0f"

  # Unroll single-tree CSR Cholesky when NV <= 32 and k2_cmif is active!
  import numpy as np
  cnum_arr = np.asarray(i_sources["dof_cnum"], np.int32).reshape(-1)
  radr_arr = np.asarray(i_sources["dof_h_rowadr"], np.int32).reshape(-1)
  if NTREE == 1 and NV <= 32 and k2_cmif:
    clines = []
    for q in range(NV - 1, 0, -1):
      deg = int(cnum_arr[q])
      if deg > 0:
        qa_h = int(radr_arr[q])
        np_q = deg * (deg + 1) // 2
        tl = (
          f"if (lane < {np_q}) {{ int ka=c_mif[{tf_o2}+2*lane], kb=c_mif[{tf_o2}+2*lane+1]; "
          f"int c1=kb+1, c2=ka+1, da=c_mif[{pad_o2+q*NCH}+c1]; "
          f"h[c_mif[{radr_o2}+da]+(c2-c1)] -= h[{qa_h}+c1]*(h[{qa_h}+c2]*inv_dq); }}"
          if np_q <= 32
          else f"for (int t_i=lane;t_i<{np_q};t_i+=32) {{ int ka=c_mif[{tf_o2}+2*t_i], kb=c_mif[{tf_o2}+2*t_i+1]; "
          f"int c1=kb+1, c2=ka+1, da=c_mif[{pad_o2+q*NCH}+c1]; "
          f"h[c_mif[{radr_o2}+da]+(c2-c1)] -= h[{qa_h}+c1]*(h[{qa_h}+c2]*inv_dq); }}"
        )
        clines.append(
          f"  {{ float inv_dq = 1.0f / metal::max(h[{qa_h}], 1e-30f); {tl} "
          f"metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup); "
          f"if (lane >= 1 && lane <= {deg}) h[{qa_h} + lane] *= inv_dq; }}"
        )
    csr_chol_body = "(void)mif;\n" + "\n".join(clines) + "\n  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);"
  elif NTREE > 1 and NTREE <= 16:
    csr_chol_body = f"""
  const int LPT_S = 32 / {NTREE};
  const int tb = lane / LPT_S;
  const int sub = lane - tb * LPT_S;
  const bool t_ok = (tb < {NTREE});
  const int b0 = t_ok ? (int){ip2}[{tadr_o2} + tb] : 0;
  const int bn = t_ok ? (int){ip2}[{tnum_o2} + tb] : 0;
  for (int lq = {max(1, MAX_TNV) - 1}; lq > 0; --lq) {{
    int q = b0 + lq;
    int deg = (t_ok && lq < bn) ? (int){ip2}[{cnum_o2} + q] : 0;
    int qa_h = (deg > 0) ? (int){ip2}[{radr_o2} + q] : 0;
    float inv_dq = (deg > 0) ? (1.0f / metal::max(h[qa_h], 1e-30f)) : 0.0f;
    if (deg > 0) {{
      int np = (deg * (deg + 1)) >> 1;
      for (int t_i = sub; t_i < np; t_i += LPT_S) {{
        int ka = {ip2}[{tf_o2} + 2 * t_i], kb = {ip2}[{tf_o2} + 2 * t_i + 1];
        int c1 = kb + 1, c2 = ka + 1;
        int da = {ip2}[{pad_o2} + q * {NCH} + c1];
        h[{ip2}[{radr_o2} + da] + (c2 - c1)] -= h[qa_h + c1] * (h[qa_h + c2] * inv_dq);
      }}
    }}
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (deg > 0) {{
      for (int c = 1 + sub; c <= deg; c += LPT_S) h[qa_h + c] *= inv_dq;
    }}
  }}
  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  (void)mif;"""
  else:
    csr_chol_body = f"""
  for (int tb = 0; tb < {NTREE}; ++tb) {{
    int b0 = {ip2}[{tadr_o2} + tb], bn = {ip2}[{tnum_o2} + tb];
    for (int q = b0 + bn - 1; q > b0; --q) {{
      int deg = {ip2}[{cnum_o2} + q];
      if (deg > 0) {{
        int qa_h = {ip2}[{radr_o2} + q];
        float inv_dq = 1.0f / metal::max(h[qa_h], 1e-30f);
        int np = (deg * (deg + 1)) >> 1;
        for (int t_i = lane; t_i < np; t_i += 32) {{
          int ka = {ip2}[{tf_o2} + 2 * t_i], kb = {ip2}[{tf_o2} + 2 * t_i + 1];
          int c1 = kb + 1, c2 = ka + 1;
          int da = {ip2}[{pad_o2} + q * {NCH} + c1];
          h[{ip2}[{radr_o2} + da] + (c2 - c1)] -= h[qa_h + c1] * (h[qa_h + c2] * inv_dq);
        }}
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (int c = 1 + lane; c <= deg; c += 32) h[qa_h + c] *= inv_dq;
      }}
    }}
  }}
  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  (void)mif;"""

  k2_hdr = (
    _MSL_HELPERS
    + k2_chdr
    + f"""
template <typename FloatPtr>
static inline void g_sym6_mv_dev(const thread float* K, FloatPtr x, thread float* y) {{
  y[0] = K[0]*x[0] + K[1]*x[1] + K[3]*x[2] + K[6]*x[3]  + K[10]*x[4] + K[15]*x[5];
  y[1] = K[1]*x[0] + K[2]*x[1] + K[4]*x[2] + K[7]*x[3]  + K[11]*x[4] + K[16]*x[5];
  y[2] = K[3]*x[0] + K[4]*x[1] + K[5]*x[2] + K[8]*x[3]  + K[12]*x[4] + K[17]*x[5];
  y[3] = K[6]*x[0] + K[7]*x[1] + K[8]*x[2] + K[9]*x[3]  + K[13]*x[4] + K[18]*x[5];
  y[4] = K[10]*x[0]+ K[11]*x[1]+ K[12]*x[2]+ K[13]*x[3] + K[14]*x[4] + K[19]*x[5];
  y[5] = K[15]*x[0]+ K[16]*x[1]+ K[17]*x[2]+ K[18]*x[3] + K[19]*x[4] + K[20]*x[5];
}}

static inline void v4_chol_row(threadgroup float* A, int bn, int lane) {{
  for (int k = 0; k < bn; ++k) {{
    int diag = ((k * (k + 1)) >> 1) + k;
    if (lane == 0) A[diag] = metal::sqrt(metal::max(A[diag], 1e-30f));
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    float inv_dk = 1.0f / A[diag];
    for (int i = k + 1 + lane; i < bn; i += 32) A[((i * (i + 1)) >> 1) + k] *= inv_dk;
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int i = k + 1 + lane; i < bn; i += 32) {{
      int rbase = (i * (i + 1)) >> 1;
      float lik = A[rbase + k];
      if (lik != 0.0f) {{
        for (int j = k + 1; j <= i; ++j) A[rbase + j] -= lik * A[((j * (j + 1)) >> 1) + k];
      }}
    }}
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  }}
}}

static inline void v4_chol_row_off(threadgroup float* A, int b0, int bn, int lane) {{
  for (int k = 0; k < bn; ++k) {{
    int gk = b0 + k, diag = ((gk * (gk + 1)) >> 1) + gk;
    if (lane == 0) A[diag] = metal::sqrt(metal::max(A[diag], 1e-30f));
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    float inv_dk = 1.0f / A[diag];
    for (int i = k + 1 + lane; i < bn; i += 32) {{ int gi = b0 + i; A[((gi * (gi + 1)) >> 1) + gk] *= inv_dk; }}
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int i = k + 1 + lane; i < bn; i += 32) {{
      int gi = b0 + i, rbase = (gi * (gi + 1)) >> 1;
      float lik = A[rbase + gk];
      if (lik != 0.0f) {{
        for (int j = k + 1; j <= i; ++j) {{ int gj = b0 + j; A[rbase + gj] -= lik * A[((gj * (gj + 1)) >> 1) + gk]; }}
      }}
    }}
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  }}
}}

template <int BN_STATIC>
static inline void v4_solve_sub(
  const threadgroup float* sh_h_tri, const threadgroup float* rhs, threadgroup float* dst, int b0, int bn, int lane
) {{
  if (BN_STATIC > 0 && BN_STATIC <= 32) {{
    float yi = (lane < BN_STATIC) ? rhs[b0 + lane] : 0.0f;
    #pragma clang loop unroll(full)
    for (int k = 0; k < BN_STATIC; ++k) {{
      int gk = b0 + k;
      if (lane == k) yi /= sh_h_tri[((gk * (gk + 1)) >> 1) + gk];
      float yk = metal::simd_broadcast(yi, (ushort)k);
      if (lane > k && lane < BN_STATIC) yi -= sh_h_tri[(((b0 + lane) * (b0 + lane + 1)) >> 1) + gk] * yk;
    }}
    #pragma clang loop unroll(full)
    for (int k = BN_STATIC - 1; k >= 0; --k) {{
      int gk = b0 + k;
      if (lane == k) yi /= sh_h_tri[((gk * (gk + 1)) >> 1) + gk];
      float xk = metal::simd_broadcast(yi, (ushort)k);
      if (lane < k) yi -= sh_h_tri[((gk * (gk + 1)) >> 1) + (b0 + lane)] * xk;
    }}
    if (lane < BN_STATIC) dst[b0 + lane] = yi;
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  }} else {{
    for (int i = 0; i < bn; ++i) {{
      int gi = b0 + i, rbase = (gi * (gi + 1)) >> 1;
      float ps = 0.0f;
      for (int j = lane; j < i; j += 32) ps += sh_h_tri[rbase + b0 + j] * dst[b0 + j];
      float tot = metal::simd_sum(ps);
      if (lane == 0) dst[gi] = (rhs[gi] - tot) / sh_h_tri[rbase + gi];
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }}
    for (int i = bn - 1; i >= 0; --i) {{
      int gi = b0 + i;
      float ps = 0.0f;
      for (int j = i + 1 + lane; j < bn; j += 32) {{ int gj = b0 + j; ps += sh_h_tri[((gj * (gj + 1)) >> 1) + gi] * dst[gj]; }}
      float tot = metal::simd_sum(ps);
      if (lane == 0) dst[gi] = (dst[gi] - tot) / sh_h_tri[((gi * (gi + 1)) >> 1) + gi];
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }}
  }}
}}

template <typename IntPtr>
static inline void v4_csr_chol(threadgroup float* h, IntPtr mif, int lane) {{
{csr_chol_body}
}}

template <typename IntPtr>
static inline void v4_csr_solve(
  const threadgroup float* h, const threadgroup float* rhs, threadgroup float* dst, threadgroup float* z,
  IntPtr mif, int lane
) {{
  (void)mif;
  const int BN_S = {tree_bn_s};
  if (BN_S > 0 && BN_S <= 32) {{
    (void)z;
    for (int tb = 0; tb < {NTREE}; ++tb) {{
      int b0 = {ip2}[{tadr_o2} + tb], gl = b0 + lane;
      float yi = (lane < BN_S) ? rhs[gl] : 0.0f;
      uint my_mask = (lane < BN_S) ? (uint)((int){ip2}[{lmask_o2} + gl]) : 0u;
      int my_dep = (lane < BN_S) ? (int){ip2}[{dep_o2} + gl] : 0;
      int my_radr = (lane < BN_S) ? (int){ip2}[{radr_o2} + gl] : 0;
      #pragma clang loop unroll(full)
      for (int k = BN_S - 1; k >= 0; --k) {{
        float zk = metal::simd_broadcast(yi, (ushort)k);
        uint mk = metal::simd_broadcast(my_mask, (ushort)k);
        int dk = metal::simd_broadcast(my_dep, (ushort)k);
        int rk = metal::simd_broadcast(my_radr, (ushort)k);
        if ((mk >> lane) & 1u) yi -= h[rk + (dk - my_dep)] * zk;
      }}
      if (lane < BN_S) yi /= h[my_radr];
      #pragma clang loop unroll(full)
      for (int k = 0; k < BN_S; ++k) {{
        float xk = metal::simd_broadcast(yi, (ushort)k);
        int dk = metal::simd_broadcast(my_dep, (ushort)k);
        if ((my_mask >> k) & 1u) yi -= h[my_radr + (my_dep - dk)] * xk;
      }}
      if (lane < BN_S) dst[gl] = yi;
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }}
  }} else {{
    for (int lv = {NDL - 1}; lv >= 0; --lv) {{
      int s0 = {ip2}[{dlp_o2} + lv], s1 = {ip2}[{dlp_o2} + lv + 1];
      for (int idx = s0 + lane; idx < s1; idx += 32) {{
        int i = {ip2}[{dli_o2} + idx], di = {ip2}[{dep_o2} + i];
        float zi = rhs[i];
        for (int t_i = {ip2}[{dptr_o2} + i]; t_i < {ip2}[{dptr_o2} + i + 1]; ++t_i) {{
          int q = {ip2}[{didx_o2} + t_i];
          zi -= h[{ip2}[{radr_o2} + q] + ({ip2}[{dep_o2} + q] - di)] * z[q];
        }}
        z[i] = zi;
      }}
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }}
    for (int i = lane; i < {NV}; i += 32) z[i] /= h[{ip2}[{radr_o2} + i]];
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int lv = 0; lv < {NDL}; ++lv) {{
      int s0 = {ip2}[{dlp_o2} + lv], s1 = {ip2}[{dlp_o2} + lv + 1];
      for (int idx = s0 + lane; idx < s1; idx += 32) {{
        int d = {ip2}[{dli_o2} + idx], deg = {ip2}[{cnum_o2} + d], radr = {ip2}[{radr_o2} + d];
        float xd = z[d];
        for (int c = 1; c <= deg; ++c) xd -= h[radr + c] * dst[{ip2}[{pad_o2} + d * {NCH} + c]];
        dst[d] = xd;
      }}
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }}
  }}
}}
"""
  )

  if BLK_ONLY:
    d_chol_call = f"for (int tb = 0; tb < {NTREE}; ++tb) v4_chol_row(sh_h + tb * {BLK_STRIDE}, tree_dof_num[tb], lane);"
    d_solve_call = (
      f"for (int tb = 0; tb < {NTREE}; ++tb) {{ int b0 = tree_dof_adr[tb]; "
      f"v4_solve_sub<{blk_s}>(sh_h + tb * {BLK_STRIDE}, sh_search + b0, sh_search + b0, 0, tree_dof_num[tb], lane); }}"
    )
  elif NTREE > 1:
    d_chol_call = (
      f"if (allow_blk) {{ for (int tb = 0; tb < {NTREE}; ++tb) v4_chol_row_off(sh_h, tree_dof_adr[tb], tree_dof_num[tb], lane); }} "
      f"else v4_chol_row(sh_h, {NV}, lane);"
    )
    d_solve_call = (
      f"if (allow_blk) {{ for (int tb = 0; tb < {NTREE}; ++tb) "
      f"v4_solve_sub<{blk_s}>(sh_h, sh_search, sh_search, tree_dof_adr[tb], tree_dof_num[tb], lane); }} "
      f"else v4_solve_sub<{full_s}>(sh_h, sh_search, sh_search, 0, {NV}, lane);"
    )
  else:
    d_chol_call = f"v4_chol_row(sh_h, {NV}, lane);"
    d_solve_call = f"v4_solve_sub<{full_s}>(sh_h, sh_search, sh_search, 0, {NV}, lane);"

  sup_tree_fallback = ""
  if int(np.asarray(i_sources["pair_is_world"]).min()) == 0:
    sup_tree_fallback = f""" else {{
      for (int c = 0; c < conct; ++c) {{
        int p = (int)(ws_cm[c*2+0]), r0 = (int)(ws_cm[c*2+1]), nd = pair_ndim[p];
        float dv = ws_Dd[r0], s0 = 0.0f, sm0 = 0.0f, dm0 = 0.0f, sm1 = 0.0f, dm1 = 0.0f;
        if (nd == 1) s0 = sh_squad[r0] ? dv : 0.0f;
        else {{
          float d0=sh_squad[r0+0]?dv:0.0f, d1=sh_squad[r0+1]?dv:0.0f, d2=sh_squad[r0+2]?dv:0.0f, d3=sh_squad[r0+3]?dv:0.0f;
          sm0 = d0+d1; dm0 = d0-d1; sm1 = d2+d3; dm1 = d2-d3; s0 = sm0+sm1;
        }}
        if (s0 == 0.0f) continue;
        int b1 = pair_body1[p], b2 = pair_body2[p], rt1 = body_rootid[b1], rt2 = body_rootid[b2];
        float3 cpt = float3(ws_cp[c*3+0], ws_cp[c*3+1], ws_cp[c*3+2]);
        float3 off1 = cpt - float3(ws_rc[rt1*3+0], ws_rc[rt1*3+1], ws_rc[rt1*3+2]);
        float3 off2 = cpt - float3(ws_rc[rt2*3+0], ws_rc[rt2*3+1], ws_rc[rt2*3+2]);
        float3 nrm = float3(ws_cf[c*6+0], ws_cf[c*6+1], ws_cf[c*6+2]);
        float3 t1 = float3(ws_cf[c*6+3], ws_cf[c*6+4], ws_cf[c*6+5]), t2 = g_cross(nrm, t1);
        int meta = {NFR + NLIM} + p, sn = sup_num[meta], sbase = meta * {MS};
        for (int k = lane; k < sn; k += 32) {{
          int dof = sup_dofs[sbase + k];
          int a1 = dof_anc[b1*{NV}+dof], a2 = dof_anc[b2*{NV}+dof];
          float3 ang = float3(ws_cd[dof*6+0], ws_cd[dof*6+1], ws_cd[dof*6+2]);
          float3 lin = float3(ws_cd[dof*6+3], ws_cd[dof*6+4], ws_cd[dof*6+5]);
          float3 jpd = ((a2!=0)?(lin+g_cross(ang,off2)):float3(0.0f)) - ((a1!=0)?(lin+g_cross(ang,off1)):float3(0.0f));
          sh_V[k] = g_dot3(jpd, nrm);
          if (nd > 1) {{ sh_V[{MS}+k] = pair_friction[p*5+0]*g_dot3(jpd,t1); sh_V[2*{MS}+k] = pair_friction[p*5+1]*g_dot3(jpd,t2); }}
        }}
        SBAR();
        int np = (sn * (sn + 1)) >> 1;
        for (int t_i = lane; t_i < np; t_i += 32) {{
          int ka = tri_full[2*t_i], kb = tri_full[2*t_i+1];
          int da = sup_dofs[sbase+ka], db = sup_dofs[sbase+kb];
          float u0a = sh_V[ka], u0b = sh_V[kb], acc_h = s0 * u0a * u0b;
          if (nd > 1) {{
            float u1a=sh_V[{MS}+ka], u1b=sh_V[{MS}+kb], u2a=sh_V[2*{MS}+ka], u2b=sh_V[2*{MS}+kb];
            acc_h += dm0*(u0a*u1b+u1a*u0b) + sm0*u1a*u1b + dm1*(u0a*u2b+u2a*u0b) + sm1*u2a*u2b;
          }}
          sh_h[dof_h_rowadr[da] + (dof_depth[da] - dof_depth[db])] += acc_h;
        }}
        SBAR();
      }}
    }}"""

  dense_rebuild_branch = ""
  if ANY_OFF_TREE:
    dense_rebuild_branch = f"""
  auto rebuild_dense_h = [&]() __attribute__((noinline)) {{
    for (int i = lane; i < {H_CAP}; i += 32) sh_h[i] = 0.0f;
    SBAR();
    for (int d = lane; d < {NV}; d += 32) {{
      int tb = 0, b0 = 0;
      if ({BLK_ONLY}) {{ for (int ti = 1; ti < {NTREE}; ++ti) {{ if (d >= tree_dof_adr[ti]) tb = ti; }} b0 = tree_dof_adr[tb]; }}
      int radr = dof_h_rowadr[d], deg = dof_cnum[d];
      for (int c = 0; c <= deg; ++c) {{
        int j = dof_pad[d*{NCH}+c];
        if ({BLK_ONLY}) sh_h[tb*{BLK_STRIDE} + TRI(d-b0, j-b0)] = ws_M[radr+c];
        else sh_h[TRI(d, j)] = ws_M[radr+c];
      }}
    }}
    SBAR();
    if ({NFR} > 0) {{
      for (int k = lane; k < {NFR}; k += 32) {{
        if (sh_squad[k]) {{
          int d = fr_dofs[k];
          if ({BLK_ONLY}) {{ int tb=0; for(int ti=1;ti<{NTREE};++ti) if(d>=tree_dof_adr[ti]) tb=ti; int ld=d-tree_dof_adr[tb]; sh_h[tb*{BLK_STRIDE}+TRI(ld,ld)]+=ws_Dd[k]; }}
          else sh_h[TRI(d, d)] += ws_Dd[k];
        }}
      }}
      SBAR();
    }}
    if (n_lim_act > 0) {{
      for (int idx = lane; idx < n_lim_act; idx += 32) {{
        int r = {NFR} + idx;
        if (sh_squad[r]) {{
          int d = ((int)(ws_lim[idx])) >> 1;
          if ({BLK_ONLY}) {{ int tb=0; for(int ti=1;ti<{NTREE};++ti) if(d>=tree_dof_adr[ti]) tb=ti; int ld=d-tree_dof_adr[tb]; sh_h[tb*{BLK_STRIDE}+TRI(ld,ld)]+=ws_Dd[r]; }}
          else sh_h[TRI(d, d)] += ws_Dd[r];
        }}
      }}
      SBAR();
    }}
    for (int c = 0; c < conct; ++c) {{
      int p = (int)(ws_cm[c*2+0]), r0 = (int)(ws_cm[c*2+1]), nd = pair_ndim[p];
      float dv = ws_Dd[r0], s0 = 0.0f, sm0 = 0.0f, dm0 = 0.0f, sm1 = 0.0f, dm1 = 0.0f;
      if (nd == 1) s0 = sh_squad[r0] ? dv : 0.0f;
      else {{
        float d0=sh_squad[r0+0]?dv:0.0f, d1=sh_squad[r0+1]?dv:0.0f, d2=sh_squad[r0+2]?dv:0.0f, d3=sh_squad[r0+3]?dv:0.0f;
        sm0 = d0+d1; dm0 = d0-d1; sm1 = d2+d3; dm1 = d2-d3; s0 = sm0+sm1;
      }}
      if (s0 == 0.0f) continue;
      int b1 = pair_body1[p], b2 = pair_body2[p], rt1 = body_rootid[b1], rt2 = body_rootid[b2];
      float3 cpt = float3(ws_cp[c*3+0], ws_cp[c*3+1], ws_cp[c*3+2]);
      float3 off1 = cpt - float3(ws_rc[rt1*3+0], ws_rc[rt1*3+1], ws_rc[rt1*3+2]);
      float3 off2 = cpt - float3(ws_rc[rt2*3+0], ws_rc[rt2*3+1], ws_rc[rt2*3+2]);
      float3 nrm = float3(ws_cf[c*6+0], ws_cf[c*6+1], ws_cf[c*6+2]);
      float3 t1 = float3(ws_cf[c*6+3], ws_cf[c*6+4], ws_cf[c*6+5]), t2 = g_cross(nrm, t1);
      int meta = {NFR + NLIM} + p, sn = sup_num[meta], sbase = meta * {MS};
      for (int k = lane; k < sn; k += 32) {{
        int dof = sup_dofs[sbase + k];
        int a1 = dof_anc[b1*{NV}+dof], a2 = dof_anc[b2*{NV}+dof];
        float3 ang = float3(ws_cd[dof*6+0], ws_cd[dof*6+1], ws_cd[dof*6+2]);
        float3 lin = float3(ws_cd[dof*6+3], ws_cd[dof*6+4], ws_cd[dof*6+5]);
        float3 jpd = ((a2!=0)?(lin+g_cross(ang,off2)):float3(0.0f)) - ((a1!=0)?(lin+g_cross(ang,off1)):float3(0.0f));
        sh_V[k] = g_dot3(jpd, nrm);
        if (nd > 1) {{ sh_V[{MS}+k] = pair_friction[p*5+0]*g_dot3(jpd,t1); sh_V[2*{MS}+k] = pair_friction[p*5+1]*g_dot3(jpd,t2); }}
      }}
      SBAR();
      int np = (sn * (sn + 1)) >> 1;
      for (int t_i = lane; t_i < np; t_i += 32) {{
        int ka = tri_full[2*t_i], kb = tri_full[2*t_i+1];
        int da = sup_dofs[sbase+ka], db = sup_dofs[sbase+kb];
        float u0a = sh_V[ka], u0b = sh_V[kb], acc_h = s0 * u0a * u0b;
        if (nd > 1) {{
          float u1a=sh_V[{MS}+ka], u1b=sh_V[{MS}+kb], u2a=sh_V[2*{MS}+ka], u2b=sh_V[2*{MS}+kb];
          acc_h += dm0*(u0a*u1b+u1a*u0b) + sm0*u1a*u1b + dm1*(u0a*u2b+u2a*u0b) + sm1*u2a*u2b;
        }}
        if ({BLK_ONLY}) {{
          int tba = 0, tbb = 0;
          for (int ti = 1; ti < {NTREE}; ++ti) {{
            if (da >= tree_dof_adr[ti]) tba = ti;
            if (db >= tree_dof_adr[ti]) tbb = ti;
          }}
          if (tba == tbb) {{
            int b0 = tree_dof_adr[tba];
            float sc_c = (pair_cross[p] != 0) ? 2.0f : 1.0f;
            sh_h[tba*{BLK_STRIDE}+TRI(da-b0,db-b0)] += sc_c * acc_h;
          }}
        }} else sh_h[TRI(da, db)] += acc_h;
      }}
      SBAR();
    }}
    {d_chol_call}
  }};"""

  if ANY_OFF_TREE:
    do_rebuild_call = "if (use_tree_h) rebuild_tree_h(); else rebuild_dense_h();"
    do_solve_call = f"if (use_tree_h) v4_csr_solve(sh_h, sh_search, sh_search, sh_V, mif, lane); else {{ {d_solve_call} }}"
  else:
    do_rebuild_call = "rebuild_tree_h();"
    do_solve_call = "v4_csr_solve(sh_h, sh_search, sh_search, sh_V, mif, lane);"

  if WS != 0:
    ws_k2_init = f"for (int i = lane; i < {NV}; i += 32) sh_acc[i] = warm_in[w * {NV} + i]; SBAR();"
  else:
    ws_k2_init = f"""
    for (int i = lane; i < {NZ_H}; i += 32) sh_h[i] = ws_M[i];
    for (int d = lane; d < {NV}; d += 32) sh_grad[d] = ws_sm[d];
    SBAR();
    v4_csr_chol(sh_h, mif, lane);
    v4_csr_solve(sh_h, sh_grad, sh_acc, sh_V, mif, lane);"""

  if ED != 0:
    nefc0_k2 = f"""
    for (int i = lane; i < {NZ_H}; i += 32) sh_h[i] = ws_M[i];
    for (int d = lane; d < {NV}; d += 32) sh_grad[d] = ws_sm[d];
    SBAR();
    v4_csr_chol(sh_h, mif, lane);
    v4_csr_solve(sh_h, sh_grad, sh_acc, sh_V, mif, lane);
    for (int d = lane; d < {NV}; d += 32) warm_out[w * {NV} + d] = sh_acc[d];
    for (int i = lane; i < {NZ_H}; i += 32) sh_h[i] = ws_M[i];
    SBAR();
    for (int d = lane; d < {NV}; d += 32) sh_h[dof_h_rowadr[d]] += dt * dof_damping[d];
    SBAR();
    v4_csr_chol(sh_h, mif, lane);
    v4_csr_solve(sh_h, sh_grad, sh_acc, sh_V, mif, lane);"""
    ed_tail_k2 = f"""
    matvec_m(sh_acc, sh_grad);
    for (int i = lane; i < {NZ_H}; i += 32) sh_h[i] = ws_M[i];
    SBAR();
    for (int d = lane; d < {NV}; d += 32) {{
      warm_out[w * {NV} + d] = sh_acc[d];
      sh_h[dof_h_rowadr[d]] += dt * dof_damping[d];
    }}
    SBAR();
    v4_csr_chol(sh_h, mif, lane);
    v4_csr_solve(sh_h, sh_grad, sh_acc, sh_V, mif, lane);"""
    save_warm_ep = ""
  else:
    nefc0_k2 = f"""
    for (int i = lane; i < {NZ_H}; i += 32) sh_h[i] = ws_M[i];
    for (int d = lane; d < {NV}; d += 32) sh_grad[d] = ws_sm[d];
    SBAR();
    v4_csr_chol(sh_h, mif, lane);
    v4_csr_solve(sh_h, sh_grad, sh_acc, sh_V, mif, lane);
    for (int d = lane; d < {NV}; d += 32) warm_out[w * {NV} + d] = sh_acc[d];"""
    ed_tail_k2 = f"for (int d = lane; d < {NV}; d += 32) warm_out[w * {NV} + d] = sh_acc[d];"
    save_warm_ep = ""

  k2_src = f"""
  const int lane = (int)thread_position_in_threadgroup.x;
  const int w = (int)threadgroup_position_in_grid.x;
  if (w >= nworld_buf[0]) return;
  const long mbf_w = (long)w * (long)nworld_buf[1];
  (void)mbf_w; (void)mbf; (void)mif;
  const float dt = solve_opt[0], tol = solve_opt[1], meaninertia = solve_opt[2], ls_tol = solve_opt[3];

  #define SBAR() metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup)
  #define TRI(i, j) ((((i) * ((i) + 1)) >> 1) + (j))
  auto my_ws = ws_in + w * {WS_S};
  auto ws_Ja = my_ws + {OFF_JA};

  const int nefc = (int)(my_ws[{OFF_HDR} + 0]);
  const int conct = (int)(my_ws[{OFF_HDR} + 1]);
  const int n_lim_act = (int)(my_ws[{OFF_HDR} + 2]);
  const bool allow_blk = ((int)(my_ws[{OFF_HDR} + 3]) == 0);
  const bool use_tree_h = ((int)(my_ws[{OFF_HDR} + 4]) == 0);
  const bool world_all = ((int)(my_ws[{OFF_HDR} + 5]) != 0);
  (void)allow_blk; (void)use_tree_h;

  threadgroup float sh_h[{H_CAP}];
  threadgroup float sh_acc[{NV}];
  threadgroup float sh_Ma[{NV}];
  threadgroup float sh_grad[{NV}];
  threadgroup float sh_search[{NV}];
  threadgroup float sh_Jaref[{RC_CAP}];
  threadgroup float sh_force[{RC_CAP}];
  threadgroup float sh_jv[{RC_CAP}];
  threadgroup float sh_V[{V_CAP}];
  threadgroup uchar sh_squad[{RC_CAP}];
  threadgroup float sh_ws_sm[{NV if CACHE_WS else 1}];
  threadgroup float sh_ws_cd[{NV * 6 if CACHE_WS else 1}];
  threadgroup float sh_ws_rc[{RCOM_CAP if CACHE_WS else 1}];
  threadgroup float sh_ws_Dd[{RC_CAP if CACHE_WS else 1}];
  threadgroup float sh_ws_cp[{CON_CAP * 3 if CACHE_WS else 1}];
  threadgroup float sh_ws_cf[{CON_CAP * 6 if CACHE_WS else 1}];
  threadgroup float sh_ws_cm[{CON_CAP * 2 if CACHE_WS else 1}];
  (void)sh_ws_sm; (void)sh_ws_cd; (void)sh_ws_rc; (void)sh_ws_Dd;
  (void)sh_ws_cp; (void)sh_ws_cf; (void)sh_ws_cm;
  if ({1 if CACHE_WS else 0}) {{
    for (int i = lane; i < {NV}; i += 32) sh_ws_sm[i] = my_ws[{OFF_SM} + i];
    if (nefc > 0) {{
      for (int i = lane; i < nefc; i += 32) sh_ws_Dd[i] = my_ws[{OFF_DD} + i];
      if (conct > 0) {{
        for (int i = lane; i < {NV * 6}; i += 32) sh_ws_cd[i] = my_ws[{OFF_CD} + i];
        for (int i = lane; i < {RCOM_CAP}; i += 32) sh_ws_rc[i] = my_ws[{OFF_RC} + i];
        for (int i = lane; i < conct * 3; i += 32) sh_ws_cp[i] = my_ws[{OFF_CP} + i];
        for (int i = lane; i < conct * 6; i += 32) sh_ws_cf[i] = my_ws[{OFF_CF} + i];
        for (int i = lane; i < conct * 2; i += 32) sh_ws_cm[i] = my_ws[{OFF_CM} + i];
      }}
    }}
    SBAR();
  }}
  auto ws_M = my_ws + {OFF_M};
  auto ws_sm = {"sh_ws_sm" if CACHE_WS else f"(my_ws + {OFF_SM})"};
  auto ws_cd = {"sh_ws_cd" if CACHE_WS else f"(my_ws + {OFF_CD})"};
  auto ws_rc = {"sh_ws_rc" if CACHE_WS else f"(my_ws + {OFF_RC})"};
  auto ws_lim = my_ws + {OFF_LIM};
  auto ws_Dd = {"sh_ws_Dd" if CACHE_WS else f"(my_ws + {OFF_DD})"};
  auto ws_cp = {"sh_ws_cp" if CACHE_WS else f"(my_ws + {OFF_CP})"};
  auto ws_cf = {"sh_ws_cf" if CACHE_WS else f"(my_ws + {OFF_CF})"};
  auto ws_cm = {"sh_ws_cm" if CACHE_WS else f"(my_ws + {OFF_CM})"};

  auto matvec_m = [&](const threadgroup float* vec, threadgroup float* out) {{
    for (int i = lane; i < {NV}; i += 32) {{
      float ss = 0.0f;
      int radr = dof_h_rowadr[i], deg = dof_cnum[i];
      for (int c = 0; c <= deg; ++c) ss += ws_M[radr + c] * vec[dof_pad[i*{NCH}+c]];
      for (int t_i = 0; t_i < {RCH}; ++t_i) {{
        int e = rev_dof[i*{RCH}+t_i]; if (e < 0) break;
        ss += ws_M[dof_h_rowadr[(e >> 8)] + (e & 255)] * vec[(e >> 8)];
      }}
      out[i] = ss;
    }}
  }};

  auto eval_jv = [&](const threadgroup float* vec, threadgroup float* out, bool add_inp) {{
    for (int k = lane; k < {NFR}; k += 32) {{
      float jv = vec[fr_dofs[k]];
      out[k] = add_inp ? (jv + ws_Ja[k]) : jv;
    }}
    for (int idx = lane; idx < n_lim_act; idx += 32) {{
      int meta = (int)(ws_lim[idx]);
      float jv = ((meta & 1) ? -1.0f : 1.0f) * vec[meta >> 1];
      int r = {NFR} + idx; out[r] = add_inp ? (jv + ws_Ja[r]) : jv;
    }}
    if (conct > 0) {{
      if (lane < 6) sh_V[lane] = 0.0f;
      for (int b = 1 + lane; b < {NB}; b += 32) {{
        thread float vb[6] = {{0,0,0,0,0,0}};
        for (int ti = body_anc_ptr[b]; ti < body_anc_ptr[b + 1]; ++ti) {{
          int d = body_anc_idx[ti]; float xd = vec[d];
          for (int s = 0; s < 6; ++s) vb[s] += ws_cd[d*6+s] * xd;
        }}
        for (int s = 0; s < 6; ++s) sh_V[b*6+s] = vb[s];
      }}
      SBAR();
      for (int c = lane; c < conct; c += 32) {{
        int p = (int)(ws_cm[c*2+0]), r0 = (int)(ws_cm[c*2+1]), nd = pair_ndim[p];
        int b1 = pair_body1[p], b2 = pair_body2[p], rt1 = body_rootid[b1], rt2 = body_rootid[b2];
        float3 cpt = float3(ws_cp[c*3+0], ws_cp[c*3+1], ws_cp[c*3+2]);
        float3 off1 = cpt - float3(ws_rc[rt1*3+0], ws_rc[rt1*3+1], ws_rc[rt1*3+2]);
        float3 off2 = cpt - float3(ws_rc[rt2*3+0], ws_rc[rt2*3+1], ws_rc[rt2*3+2]);
        float3 va1 = float3(sh_V[b1*6+0], sh_V[b1*6+1], sh_V[b1*6+2]), vl1 = float3(sh_V[b1*6+3], sh_V[b1*6+4], sh_V[b1*6+5]);
        float3 va2 = float3(sh_V[b2*6+0], sh_V[b2*6+1], sh_V[b2*6+2]), vl2 = float3(sh_V[b2*6+3], sh_V[b2*6+4], sh_V[b2*6+5]);
        float3 jpd = ((b2!=0)?(vl2+g_cross(va2,off2)):float3(0.0f)) - ((b1!=0)?(vl1+g_cross(va1,off1)):float3(0.0f));
        float3 nrm = float3(ws_cf[c*6+0], ws_cf[c*6+1], ws_cf[c*6+2]);
        float3 t1 = float3(ws_cf[c*6+3], ws_cf[c*6+4], ws_cf[c*6+5]);
        float base0 = g_dot3(jpd, nrm);
        if (nd == 1) out[r0] = add_inp ? (base0 + ws_Ja[r0]) : base0;
        else {{
          float e1 = pair_friction[p*5+0] * g_dot3(jpd, t1), e2 = pair_friction[p*5+1] * g_dot3(jpd, g_cross(nrm, t1));
          float v0 = base0+e1, v1 = base0-e1, v2 = base0+e2, v3 = base0-e2;
          out[r0+0] = add_inp ? (v0 + ws_Ja[r0+0]) : v0;
          out[r0+1] = add_inp ? (v1 + ws_Ja[r0+1]) : v1;
          out[r0+2] = add_inp ? (v2 + ws_Ja[r0+2]) : v2;
          out[r0+3] = add_inp ? (v3 + ws_Ja[r0+3]) : v3;
        }}
      }}
    }}
    SBAR();
  }};

  auto eval_grad = [&](thread float& gd_loc) {{
    for (int c = lane; c < conct; c += 32) {{
      int p = (int)(ws_cm[c*2+0]), r0 = (int)(ws_cm[c*2+1]), nd = pair_ndim[p];
      float3 nrm = float3(ws_cf[c*6+0], ws_cf[c*6+1], ws_cf[c*6+2]);
      float3 t1 = float3(ws_cf[c*6+3], ws_cf[c*6+4], ws_cf[c*6+5]);
      float3 Fc;
      if (nd == 1) Fc = sh_force[r0] * nrm;
      else {{
        float f0=sh_force[r0+0], f1=sh_force[r0+1], f2=sh_force[r0+2], f3=sh_force[r0+3];
        Fc = ((f0+f1)+(f2+f3))*nrm + (pair_friction[p*5+0]*(f0-f1))*t1 + (pair_friction[p*5+1]*(f2-f3))*g_cross(nrm, t1);
      }}
      if (allow_blk) {{
        int b1 = pair_body1[p], b2 = pair_body2[p];
        int rt = (b2 != 0) ? body_rootid[b2] : body_rootid[b1];
        float3 cpt = float3(ws_cp[c*3+0], ws_cp[c*3+1], ws_cp[c*3+2]);
        float3 tau = g_cross(cpt - float3(ws_rc[rt*3+0], ws_rc[rt*3+1], ws_rc[rt*3+2]), Fc);
        sh_V[c*6+0]=tau.x; sh_V[c*6+1]=tau.y; sh_V[c*6+2]=tau.z;
        sh_V[c*6+3]=Fc.x;  sh_V[c*6+4]=Fc.y;  sh_V[c*6+5]=Fc.z;
      }} else {{
        sh_V[c*3+0]=Fc.x; sh_V[c*3+1]=Fc.y; sh_V[c*3+2]=Fc.z;
      }}
    }}
    for (int d = lane; d < {NV}; d += 32) sh_grad[d] = 0.0f;
    SBAR();
    if ({NFR} > 0) {{
      for (int k = lane; k < {NFR}; k += 32) sh_grad[fr_dofs[k]] += sh_force[k];
      SBAR();
    }}
    if (n_lim_act > 0) {{
      for (int idx = lane; idx < n_lim_act; idx += 32) {{
        int meta = (int)(ws_lim[idx]);
        sh_grad[meta >> 1] += ((meta & 1) ? -1.0f : 1.0f) * sh_force[{NFR} + idx];
      }}
      SBAR();
    }}
    gd_loc = 0.0f;
    for (int d = lane; d < {NV}; d += 32) {{
      float ss = sh_grad[d];
      float3 ang = float3(ws_cd[d*6+0], ws_cd[d*6+1], ws_cd[d*6+2]);
      float3 lin = float3(ws_cd[d*6+3], ws_cd[d*6+4], ws_cd[d*6+5]);
      if (allow_blk) {{
        for (int c = 0; c < conct; ++c) {{
          int p = (int)(ws_cm[c*2+0]);
          int a1 = dof_anc[pair_body1[p]*{NV}+d], a2 = dof_anc[pair_body2[p]*{NV}+d];
          if (a1 == a2) continue;
          float sgn_c = (a2 != 0) ? 1.0f : -1.0f;
          ss += sgn_c * (ang.x*sh_V[c*6+0] + ang.y*sh_V[c*6+1] + ang.z*sh_V[c*6+2]
                       + lin.x*sh_V[c*6+3] + lin.y*sh_V[c*6+4] + lin.z*sh_V[c*6+5]);
        }}
      }} else {{
        for (int c = 0; c < conct; ++c) {{
          int p = (int)(ws_cm[c*2+0]);
          int b1 = pair_body1[p], b2 = pair_body2[p];
          int a1 = dof_anc[b1*{NV}+d], a2 = dof_anc[b2*{NV}+d];
          if (a1 == a2) continue;
          int rt = (a2!=0) ? body_rootid[b2] : body_rootid[b1];
          float sgn_c = (a2!=0) ? 1.0f : -1.0f;
          float3 cpt = float3(ws_cp[c*3+0], ws_cp[c*3+1], ws_cp[c*3+2]);
          float3 off = cpt - float3(ws_rc[rt*3+0], ws_rc[rt*3+1], ws_rc[rt*3+2]);
          ss += sgn_c * g_dot3(lin + g_cross(ang, off), float3(sh_V[c*3+0], sh_V[c*3+1], sh_V[c*3+2]));
        }}
      }}
      float gd = sh_Ma[d] - ws_sm[d] - ss; sh_grad[d] = gd; gd_loc += gd * gd;
    }}
    SBAR();
  }};

  auto rebuild_tree_h = [&]() {{
    for (int i = lane; i < {NZ_H}; i += 32) sh_h[i] = ws_M[i];
    SBAR();
    if ({NFR} > 0) {{
      for (int k = lane; k < {NFR}; k += 32) {{ if (sh_squad[k]) sh_h[dof_h_rowadr[fr_dofs[k]]] += ws_Dd[k]; }}
      SBAR();
    }}
    if (n_lim_act > 0) {{
      for (int idx = lane; idx < n_lim_act; idx += 32) {{
        int r = {NFR} + idx;
        if (sh_squad[r]) sh_h[dof_h_rowadr[(((int)(ws_lim[idx])) >> 1)]] += ws_Dd[r];
      }}
      SBAR();
    }}
    if (world_all) {{
      for (int c_base = 0; c_base < conct; c_base += {CRBA_CHUNK}) {{
        int chunk = metal::min({CRBA_CHUNK}, conct - c_base);
        if (lane < chunk) {{
          int c = c_base + lane;
          int p = (int)(ws_cm[c*2+0]), r0 = (int)(ws_cm[c*2+1]), nd = pair_ndim[p];
          float dv = ws_Dd[r0], s0 = 0.0f, sm0 = 0.0f, dm0 = 0.0f, sm1 = 0.0f, dm1 = 0.0f;
          if (nd == 1) s0 = sh_squad[r0] ? dv : 0.0f;
          else {{
            float d0=sh_squad[r0+0]?dv:0.0f, d1=sh_squad[r0+1]?dv:0.0f, d2=sh_squad[r0+2]?dv:0.0f, d3=sh_squad[r0+3]?dv:0.0f;
            sm0 = d0+d1; dm0 = d0-d1; sm1 = d2+d3; dm1 = d2-d3; s0 = sm0+sm1;
          }}
          if (s0 == 0.0f) sh_V[lane * 21] = -1.0f;
          else {{
            int b1 = pair_body1[p], b2 = pair_body2[p], wb = (b2!=0)?b2:b1, rt = body_rootid[wb];
            float3 cpt = float3(ws_cp[c*3+0], ws_cp[c*3+1], ws_cp[c*3+2]);
            float3 rv = cpt - float3(ws_rc[rt*3+0], ws_rc[rt*3+1], ws_rc[rt*3+2]);
            float3 nrm = float3(ws_cf[c*6+0], ws_cf[c*6+1], ws_cf[c*6+2]);
            float3 t1 = float3(ws_cf[c*6+3], ws_cf[c*6+4], ws_cf[c*6+5]), t2 = g_cross(nrm, t1);
            float fr0 = (nd > 1) ? pair_friction[p*5+0] : 0.0f, fr1 = (nd > 1) ? pair_friction[p*5+1] : 0.0f;
            float3 rn = g_cross(rv, nrm), rt1v = g_cross(rv, t1)*fr0, rt2v = g_cross(rv, t2)*fr1;
            thread float u0[6] = {{rn.x,rn.y,rn.z,nrm.x,nrm.y,nrm.z}};
            thread float u1[6] = {{rt1v.x,rt1v.y,rt1v.z,t1.x*fr0,t1.y*fr0,t1.z*fr0}};
            thread float u2[6] = {{rt2v.x,rt2v.y,rt2v.z,t2.x*fr1,t2.y*fr1,t2.z*fr1}};
            int idx21 = 0;
            for (int ii = 0; ii < 6; ++ii)
              for (int jj = 0; jj <= ii; ++jj)
                sh_V[lane*21 + idx21++] = s0*u0[ii]*u0[jj] + dm0*(u0[ii]*u1[jj]+u1[ii]*u0[jj]) + sm0*u1[ii]*u1[jj] + dm1*(u0[ii]*u2[jj]+u2[ii]*u0[jj]) + sm1*u2[ii]*u2[jj];
          }}
        }}
        SBAR();
        for (int d = lane; d < {NV}; d += 32) {{
          thread float Ksub[21] = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}};
          bool any_k = false;
          for (int ci = 0; ci < chunk; ++ci) {{
            if (sh_V[ci * 21] < 0.0f) continue;
            int p = (int)(ws_cm[(c_base + ci) * 2 + 0]);
            int wb = (pair_body2[p] != 0) ? pair_body2[p] : pair_body1[p];
            if (dof_anc[wb * {NV} + d]) {{ any_k = true; for (int k = 0; k < 21; ++k) Ksub[k] += sh_V[ci * 21 + k]; }}
          }}
          if (any_k) {{
            thread float Kv[6]; g_sym6_mv_dev(Ksub, &ws_cd[d * 6], Kv);
            int radr = dof_h_rowadr[d], deg = dof_cnum[d];
            for (int col = 0; col <= deg; ++col) {{
              int j = dof_pad[d * {NCH} + col]; float v = 0.0f;
              for (int s = 0; s < 6; ++s) v += ws_cd[j * 6 + s] * Kv[s];
              sh_h[radr + col] += v;
            }}
          }}
        }}
        SBAR();
      }}
    }}{sup_tree_fallback}
    v4_csr_chol(sh_h, mif, lane);
  }};{dense_rebuild_branch}

  if (nefc == 0) {{{nefc0_k2}
  }} else {{{ws_k2_init}
    matvec_m(sh_acc, sh_Ma);
    eval_jv(sh_acc, sh_Jaref, true);
    for (int r = lane; r < nefc; r += 32) {{
      float c2, g2, h2; g_row_cost(sh_Jaref[r], ws_Dd[r], {fl_expr}, &c2, &g2, &h2);
      sh_force[r] = -g2; sh_squad[r] = (h2 > 0.0f) ? 1 : 0;
    }}
    SBAR();
    float gd0_u = 0.0f;
    eval_grad(gd0_u);
    {do_rebuild_call}

    for (int it = 0; it < {ITER}; ++it) {{
      for (int i = lane; i < {NV}; i += 32) sh_search[i] = -sh_grad[i];
      SBAR();
      {do_solve_call}
      float nd_loc = 0.0f;
      for (int i = lane; i < {NV}; i += 32) nd_loc -= sh_grad[i] * sh_search[i];
      float newton_dec = metal::simd_sum(nd_loc);
      SBAR();
      matvec_m(sh_search, sh_grad);
      eval_jv(sh_search, sh_jv, false);
      float gs = 0.0f, hs = 0.0f, sn_loc = 0.0f;
      for (int i = lane; i < {NV}; i += 32) {{
        float si = sh_search[i];
        gs += (sh_Ma[i] - ws_sm[i]) * si; hs += si * sh_grad[i]; sn_loc += si * si;
      }}
      float g_sm0 = metal::simd_sum(gs), hs_pre = metal::simd_sum(hs);
      float gtol = metal::max(tol * ls_tol * metal::sqrt(metal::simd_sum(sn_loc)) * (meaninertia * (float){NV}), 1e-6f);
      float g0_loc = 0.0f, hs0_loc = 0.0f;
      for (int r = lane; r < nefc; r += 32) {{
        float jvr = sh_jv[r]; g0_loc -= sh_force[r] * jvr;
        if (sh_squad[r]) hs0_loc += ws_Dd[r] * jvr * jvr;
      }}
      float g0 = g_sm0 + metal::simd_sum(g0_loc), hs0 = hs_pre + metal::simd_sum(hs0_loc);
      float lo_a = -g0 / metal::max(hs0, 1e-30f);
      float cc = 0.0f, gg = 0.0f, hh = 0.0f;
      for (int r = lane; r < nefc; r += 32) {{
        float jvr = sh_jv[r], c2r, g2r, h2r;
        g_row_cost_shifted(sh_Jaref[r], lo_a * jvr, ws_Dd[r], {fl_expr}, &c2r, &g2r, &h2r);
        cc += c2r; gg += g2r * jvr; hh += h2r * jvr * jvr;
      }}
      float ic = lo_a*g_sm0 + 0.5f*lo_a*lo_a*hs_pre + metal::simd_sum(cc);
      float ig = g_sm0 + lo_a*hs_pre + metal::simd_sum(gg);
      float ih = hs_pre + metal::simd_sum(hh);
      float al = 0.0f, imp = 0.0f;
      if (metal::abs(ig) < gtol && ic < 0.0f) {{
        al = lo_a; imp = -ic;
      }} else {{
        int ll = ig < g0;
        float loc = ll?ic:0.0f, log_ = ll?ig:g0, loh = ll?ih:hs0, loa = ll?lo_a:0.0f;
        float hic = ll?0.0f:ic, hig = ll?g0:ig, hih = ll?hs0:ih, hia = ll?0.0f:lo_a;
        for (int lsi = 0; lsi < {LSITER}; ++lsi) {{
          float lna = loa - log_ / metal::max(loh, 1e-30f), hna = hia - hig / metal::max(hih, 1e-30f), mna = 0.5f*(loa+hia);
          float cc0=0,gg0=0,hh0=0,cc1=0,gg1=0,hh1=0,cc2=0,gg2=0,hh2=0;
          for (int r = lane; r < nefc; r += 32) {{
            float jar=sh_Jaref[r], jvr=sh_jv[r], ddr=ws_Dd[r], flr={fl_expr}, jvr2=jvr*jvr, c2r,g2r,h2r;
            g_row_cost_shifted(jar, lna*jvr, ddr, flr, &c2r, &g2r, &h2r); cc0+=c2r; gg0+=g2r*jvr; hh0+=h2r*jvr2;
            g_row_cost_shifted(jar, hna*jvr, ddr, flr, &c2r, &g2r, &h2r); cc1+=c2r; gg1+=g2r*jvr; hh1+=h2r*jvr2;
            g_row_cost_shifted(jar, mna*jvr, ddr, flr, &c2r, &g2r, &h2r); cc2+=c2r; gg2+=g2r*jvr; hh2+=h2r*jvr2;
          }}
          float lnc = lna*g_sm0 + 0.5f*lna*lna*hs_pre + metal::simd_sum(cc0), lng = g_sm0 + lna*hs_pre + metal::simd_sum(gg0), lnh = hs_pre + metal::simd_sum(hh0);
          float hnc = hna*g_sm0 + 0.5f*hna*hna*hs_pre + metal::simd_sum(cc1), hng = g_sm0 + hna*hs_pre + metal::simd_sum(gg1), hnh = hs_pre + metal::simd_sum(hh1);
          float mnc = mna*g_sm0 + 0.5f*mna*mna*hs_pre + metal::simd_sum(cc2), mng = g_sm0 + mna*hs_pre + metal::simd_sum(gg2), mnh = hs_pre + metal::simd_sum(hh2);
          int clo = (metal::abs(lng)<gtol)&(lnc<0.0f), chi = (metal::abs(hng)<gtol)&(hnc<0.0f), cmid = (metal::abs(mng)<gtol)&(mnc<0.0f);
          if (clo | chi | cmid) {{
            float bcp=1e30f, bca=0.0f;
            if (clo && lnc<bcp) {{ bcp=lnc; bca=lna; }}
            if (chi && hnc<bcp) {{ bcp=hnc; bca=hna; }}
            if (cmid && mnc<bcp) {{ bcp=mnc; bca=mna; }}
            loc=bcp; loa=bca; hic=bcp; hia=bca; break;
          }}
          int dbr = ((log_<0.0f)&&(hig>0.0f)) | ((log_>0.0f)&&(hig<0.0f));
          int slo = (dbr && lng<0.0f) | (!dbr && lng<log_ && lnc<=0.0f);
          int shi = (dbr && hng>0.0f) | (!dbr && hng>hig && hnc<=0.0f);
          int smlo = dbr && (mng<0.0f) && (!slo || (mng>lng));
          int smhi = dbr && (mng>0.0f) && (!shi || (mng<hng));
          if (smlo) {{ loc=mnc; log_=mng; loh=mnh; loa=mna; }} else if (slo) {{ loc=lnc; log_=lng; loh=lnh; loa=lna; }}
          if (smhi) {{ hic=mnc; hig=mng; hih=mnh; hia=mna; }} else if (shi) {{ hic=hnc; hig=hng; hih=hnh; hia=hna; }}
          if (!(slo | shi | smlo | smhi) || ((hia-loa)*g0 >= -1e-6f)) break;
        }}
        if (loc<0.0f && (loc<hic || hic>=0.0f)) {{ al=loa; imp=-loc; }}
        else if (hic<0.0f) {{ al=hia; imp=-hic; }}
      }}
      if (al == 0.0f) break;
      for (int i = lane; i < {NV}; i += 32) {{ sh_acc[i] += al * sh_search[i]; sh_Ma[i] += al * sh_grad[i]; }}
      int my_chg = 0;
      for (int r = lane; r < nefc; r += 32) {{
        float jar = sh_Jaref[r] + al * sh_jv[r]; sh_Jaref[r] = jar;
        float c2, g2, h2; g_row_cost(jar, ws_Dd[r], {fl_expr}, &c2, &g2, &h2);
        sh_force[r] = -g2; uchar nq = (h2 > 0.0f) ? 1 : 0;
        if (nq != sh_squad[r]) {{ my_chg = 1; sh_squad[r] = nq; }}
      }}
      int changed = metal::simd_or(my_chg);
      SBAR();
      float gd_loc = 0.0f;
      eval_grad(gd_loc);
      float scale = 1.0f / (meaninertia * (float){NV});
      float grad_norm = scale * metal::sqrt(metal::simd_sum(gd_loc));
      if (scale * imp < tol || scale * 0.5f * newton_dec < tol || grad_norm < tol) break;
      if (changed != 0 && it + 1 < {ITER}) {{ {do_rebuild_call} }}
    }}
    {ed_tail_k2}
  }}{save_warm_ep}
  for (int d = lane; d < {NV}; d += 32) {{
    float nv = qvel_in[w*{NV}+d] + dt * sh_acc[d];
    qvel_out[w*{NV}+d] = nv;
    sh_Ma[d] = nv;
  }}
  SBAR();
  for (int j = lane; j < {NJ}; j += 32) {{
    int jt = jnt_type[j], qa = jnt_qposadr[j], da = jnt_dofadr[j];
    if (jt == 0) {{
      for (int k = 0; k < 3; ++k) qpos_out[w*{NQ}+qa+k] = qpos_in[w*{NQ}+qa+k] + dt * sh_Ma[da+k];
      float4 quat = g_normalize4(float4(qpos_in[w*{NQ}+qa+3], qpos_in[w*{NQ}+qa+4], qpos_in[w*{NQ}+qa+5], qpos_in[w*{NQ}+qa+6]));
      float ax3 = dt * sh_Ma[da+3], ay3 = dt * sh_Ma[da+4], az3 = dt * sh_Ma[da+5];
      float nrm = metal::sqrt(ax3*ax3 + ay3*ay3 + az3*az3);
      float3 axis = nrm > 0.0f ? float3(ax3, ay3, az3) / nrm : float3(1,0,0);
      float4 qr = float4(metal::cos(0.5f * nrm), axis * metal::sin(0.5f * nrm));
      float4 nq4 = g_normalize4(g_qmul(quat, qr));
      qpos_out[w*{NQ}+qa+3]=nq4.x; qpos_out[w*{NQ}+qa+4]=nq4.y; qpos_out[w*{NQ}+qa+5]=nq4.z; qpos_out[w*{NQ}+qa+6]=nq4.w;
    }} else if (jt == 2 || jt == 3) {{
      qpos_out[w*{NQ}+qa] = qpos_in[w*{NQ}+qa] + dt * sh_Ma[da];
    }}
  }}
"""

  k1_hdr = _MSL_HELPERS + k1_chdr + (_MSL_SDF if (6 in ops_present) else "")
  return dict(
    k1_src=_sub_src(k1_src, k1_cadr, k1_cfadr, k1_cmif, k1_cmbf),
    k1_hdr=k1_hdr,
    k2_src=_sub_src(k2_src, k2_cadr, k2_cfadr, k2_cmif, k2_cmbf),
    k2_hdr=k2_hdr,
    ws_stride=WS_S,
    wptg1=WPTG1,
    has_cmbf=(k1_cmbf or k2_cmbf),
  )
