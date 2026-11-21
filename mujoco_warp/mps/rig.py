"""Static rig data for the world-batched MLX engine.

Ports the pair filtering (`io.py` nxn pair tables), contact material mixing
(`collision_core.contact_material_params`) and constraint sizing to plain numpy,
reusing a `mujoco_warp.put_model` result so candidate pairs match the warp
backend exactly. Everything here is per-run constant; per-world variation lives
in the kernels driven by these tables.

Collision scope: primitives, plane-convex meshes, and plugin SDFs (bolt/nut
kinds; metric NIST threading needs `examples/alphanist` scenes + AABB patch).
"""

from __future__ import annotations

import mujoco
import numpy as np

import mujoco_warp
from mujoco_warp._src.types import ConeType
from mujoco_warp._src.types import IntegratorType
from mujoco_warp._src.types import SolverType

MJ_MINVAL = 1e-15
MJ_MINMU = 1e-5

# disable bits that change the dynamics; the engine mirrors warp only for
# warmstart / euler damping (and the static nxn pair list honors filterparent)
_DISABLE_UNSUPPORTED = int(
  mujoco_warp.DisableBit.CONSTRAINT
  | mujoco_warp.DisableBit.FRICTIONLOSS
  | mujoco_warp.DisableBit.LIMIT
  | mujoco_warp.DisableBit.CONTACT
  | mujoco_warp.DisableBit.SPRING
  | mujoco_warp.DisableBit.DAMPER
  | mujoco_warp.DisableBit.GRAVITY
  | mujoco_warp.DisableBit.CLAMPCTRL
  | mujoco_warp.DisableBit.ACTUATION
  | mujoco_warp.DisableBit.REFSAFE
)

# narrowphase opcode ids (index = opcode)
OP_PLANE_SPHERE = 0  # 1 point
OP_PLANE_CAPSULE = 1  # 2 points
OP_SPHERE_SPHERE = 2  # 1 point
OP_SPHERE_CAPSULE = 3  # 1 point
OP_CAPSULE_CAPSULE = 4  # 2 points
OP_PLANE_MESH = 5  # up to 4 convex-hull points
OP_SDF = 6  # 1 point (halton initpoints + gradient descent, mjwarp-style)
OP_PLANE_BOX = 7  # up to 4 face points
OP_CAPSULE_BOX = 8  # 1 point (alternating projection)
OP_SPHERE_BOX = 9  # 1 point (alternating projection)

_GEOM = mujoco.mjtGeom
_OPCODE_TABLE = {
  (_GEOM.mjGEOM_PLANE, _GEOM.mjGEOM_SPHERE): OP_PLANE_SPHERE,
  (_GEOM.mjGEOM_PLANE, _GEOM.mjGEOM_CAPSULE): OP_PLANE_CAPSULE,
  (_GEOM.mjGEOM_SPHERE, _GEOM.mjGEOM_SPHERE): OP_SPHERE_SPHERE,
  (_GEOM.mjGEOM_SPHERE, _GEOM.mjGEOM_CAPSULE): OP_SPHERE_CAPSULE,
  (_GEOM.mjGEOM_CAPSULE, _GEOM.mjGEOM_CAPSULE): OP_CAPSULE_CAPSULE,
  (_GEOM.mjGEOM_PLANE, _GEOM.mjGEOM_MESH): OP_PLANE_MESH,
  (_GEOM.mjGEOM_PLANE, _GEOM.mjGEOM_BOX): OP_PLANE_BOX,
  (_GEOM.mjGEOM_CAPSULE, _GEOM.mjGEOM_BOX): OP_CAPSULE_BOX,
  (_GEOM.mjGEOM_SPHERE, _GEOM.mjGEOM_BOX): OP_SPHERE_BOX,
}

# geom types a plugin SDF can pair with (analytic SDFs in the MSL helper)
_SDF_PARTNER_TYPES = {
  _GEOM.mjGEOM_SDF,
  _GEOM.mjGEOM_PLANE,
  _GEOM.mjGEOM_SPHERE,
  _GEOM.mjGEOM_CAPSULE,
  _GEOM.mjGEOM_BOX,
}

# SDF kinds implemented by the MSL helpers (see fused._MSL_SDF)
KIND_BOLT = 0
KIND_NUT = 1

# max points emitted per opcode (plane-capsule: both capsule ends;
# SDF: the 6 smallest-distinct candidates, matching the mps kernel arrays)
POINTS_PER_OPCODE = (1, 2, 1, 1, 2, 4, 6, 4, 1, 1)


def _sdf_plugin_kinds() -> dict:
  """Resolves the global plugin type ids of the supported metric SDF plugins."""
  xml = """<mujoco><extension>
    <plugin plugin="mujoco.sdf.bolt"><instance name="b"/></plugin>
    <plugin plugin="mujoco.sdf.nut"><instance name="n"/></plugin>
    </extension>
    <asset>
    <mesh name="bm"><plugin instance="b"/></mesh>
    <mesh name="nm"><plugin instance="n"/></mesh>
    </asset>
    <worldbody>
    <body><geom type="sdf" name="bg" mesh="bm"><plugin instance="b"/></geom>
    <geom type="sdf" name="ng" mesh="nm"><plugin instance="n"/></geom></body>
    </worldbody></mujoco>"""
  m = mujoco.MjModel.from_xml_string(xml)
  kinds = {}
  for gname, kind in (("bg", KIND_BOLT), ("ng", KIND_NUT)):
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
    kinds[int(m.plugin[m.geom_plugin[g]])] = kind
  return kinds


def _plugin_attrs(mjm: mujoco.MjModel, instance: int) -> list[float]:
  """Parses the config attribute values of a plugin instance (strings -> floats)."""
  start = int(mjm.plugin_attradr[instance])
  end = int(mjm.plugin_attradr[instance + 1]) if instance + 1 < mjm.nplugin else len(mjm.plugin_attr)
  chunk, out = [], []
  for v in mjm.plugin_attr[start:end]:
    if v == 0:
      if chunk:
        out.append(float("".join(chr(int(x)) for x in chunk)))
        chunk = []
    else:
      chunk.append(v)
  return out


def _pair_material(mjm: mujoco.MjModel, pairid: int, g1: int, g2: int) -> dict:
  """Port of collision_core.contact_material_params / contact_margin_gap."""
  m = mjm

  # explicit <pair> overrides
  if pairid >= 0:
    return dict(
      condim=int(m.pair_dim[pairid]),
      friction=np.maximum(np.asarray(m.pair_friction[pairid], np.float64), MJ_MINMU),
      solref=np.asarray(m.pair_solref[pairid], np.float64),
      solimp=np.asarray(m.pair_solimp[pairid], np.float64),
      margin=float(m.pair_margin[pairid]),
    )

  # geom-level mixing by priority and solmix
  solmix1, solmix2 = float(m.geom_solmix[g1]), float(m.geom_solmix[g2])
  p1, p2 = int(m.geom_priority[g1]), int(m.geom_priority[g2])
  sr1, sr2 = m.geom_solref[g1], m.geom_solref[g2]
  si1, si2 = m.geom_solimp[g1], m.geom_solimp[g2]
  if p1 > p2:
    mix, condim, gf, solref = 1.0, int(m.geom_condim[g1]), m.geom_friction[g1], sr1
  elif p2 > p1:
    mix, condim, gf, solref = 0.0, int(m.geom_condim[g2]), m.geom_friction[g2], sr2
  else:
    mix = solmix1 / (solmix1 + solmix2) if solmix1 + solmix2 > 0 else 0.5
    mix = 0.5 if solmix1 < MJ_MINVAL and solmix2 < MJ_MINVAL else mix
    mix = 0.0 if solmix1 < MJ_MINVAL <= solmix2 else mix
    mix = 1.0 if solmix2 < MJ_MINVAL <= solmix1 else mix
    condim = max(int(m.geom_condim[g1]), int(m.geom_condim[g2]))
    gf = np.maximum(m.geom_friction[g1], m.geom_friction[g2])
    solref = mix * sr1 + (1.0 - mix) * sr2 if sr1[0] > 0 and sr2[0] > 0 else np.minimum(sr1, sr2)

  return dict(
    condim=condim,
    friction=np.maximum(np.array([gf[0], gf[0], gf[1], gf[2], gf[2]], np.float64), MJ_MINMU),
    solref=solref,
    solimp=mix * si1 + (1.0 - mix) * si2,
    margin=float(m.geom_margin[g1] + m.geom_margin[g2]),
  )


class Rig:
  """Static per-model tables for the batched MLX engine."""

  def __init__(self, mjm: mujoco.MjModel, contact_row_cap: int = 96):
    """Builds static tables; raises on unsupported model features."""
    m = mujoco_warp.put_model(mjm)
    self.mw = m

    # ---- unsupported-feature gate
    for name, cond in (
      ("tendon", mjm.ntendon > 0),
      ("equality", mjm.neq > 0),
      ("flex", mjm.nflex > 0),
      ("ball joints", bool(np.any(mjm.jnt_type == mujoco.mjtJoint.mjJNT_BALL))),
      ("elliptic cone", ConeType(mjm.opt.cone) != ConeType.PYRAMIDAL),
      ("non-euler integrator", IntegratorType(mjm.opt.integrator) != IntegratorType.EULER),
      ("actuator dynamics", bool(np.any(mjm.actuator_dyntype != int(mujoco.mjtDyn.mjDYN_NONE)))),
      ("non-joint transmissions", bool(np.any(mjm.actuator_trntype != int(mujoco.mjtTrn.mjTRN_JOINT)))),
      ("non-fixed actuator gains", bool(np.any(mjm.actuator_gaintype != int(mujoco.mjtGain.mjGAIN_FIXED)))),
      ("non-none/affine actuator bias", bool(np.any(mjm.actuator_biastype > int(mujoco.mjtBias.mjBIAS_AFFINE)))),
      ("heightfield geoms", bool(np.any(mjm.geom_type == mujoco.mjtGeom.mjGEOM_HFIELD))),
      ("body gravcomp", bool(np.any(np.asarray(mjm.body_gravcomp) != 0.0))),
      ("joint stiffness polynomial", bool(np.any(np.asarray(mjm.jnt_stiffnesspoly) != 0.0))),
      ("dof damping polynomial", bool(np.any(np.asarray(mjm.dof_dampingpoly) != 0.0))),
      (
        "actuator damping",
        bool(np.any(np.asarray(mjm.actuator_damping) != 0.0) or np.any(np.asarray(mjm.actuator_dampingpoly) != 0.0)),
      ),
      ("fluid forces", bool(np.any(np.asarray(mjm.geom_fluid) != 0.0))),
      ("geom adhesion", bool(np.any(np.asarray(mjm.geom_adhesion) != 0.0))),
      ("geom surface velocity", bool(np.any(np.asarray(mjm.geom_surfacevel) != 0.0))),
      ("sleep", bool(int(mjm.opt.enableflags) & int(mujoco_warp.EnableBit.SLEEP))),
      ("unsupported disable flags", bool(int(mjm.opt.disableflags) & _DISABLE_UNSUPPORTED)),
      ("non-newton solver", SolverType(mjm.opt.solver) != SolverType.NEWTON),
    ):
      if cond:
        raise ValueError(f"MLX engine: unsupported model feature: {name}")

    self.timestep = float(mjm.opt.timestep)
    self.gravity = np.array(mjm.opt.gravity, np.float32)
    self.impratio = float(max(mjm.opt.impratio, MJ_MINVAL))
    self.impratio_invsqrt = 1.0 / np.sqrt(self.impratio)
    self.meaninertia = float(mjm.stat.meaninertia)
    self.tolerance = float(np.asarray(m.opt.tolerance.numpy()).reshape(-1)[0])  # warp raises the f32 floor to 1e-6
    self.ls_tolerance = float(mjm.opt.ls_tolerance)
    self.iterations = int(mjm.opt.iterations)
    self.ls_iterations = int(mjm.opt.ls_iterations)
    self.disableflags = int(mjm.opt.disableflags)
    self.broadphase_filter = int(m.opt.broadphase_filter)
    self.warmstart = not bool(self.disableflags & mujoco_warp.DisableBit.WARMSTART)
    self.eulerdamp = not bool(self.disableflags & mujoco_warp.DisableBit.EULERDAMP)

    # ---- sizes
    self.nv = int(mjm.nv)
    self.nq = int(mjm.nq)
    self.nbody = int(mjm.nbody)
    self.ngeom = int(mjm.ngeom)
    self.njnt = int(mjm.njnt)
    self.nu = int(mjm.nu)

    # ---- model arrays (float32/int32 copies)
    a = np.asarray

    self.body_parentid = a(mjm.body_parentid, np.int32)
    self.body_rootid = a(mjm.body_rootid, np.int32)
    self.body_dofadr = a(mjm.body_dofadr, np.int32)
    self.body_dofnum = a(mjm.body_dofnum, np.int32)
    self.body_jntadr = a(mjm.body_jntadr, np.int32)
    self.body_jntnum = a(mjm.body_jntnum, np.int32)
    self.body_pos = a(mjm.body_pos, np.float32)
    self.body_quat = a(mjm.body_quat, np.float32)
    self.body_ipos = a(mjm.body_ipos, np.float32)
    self.body_iquat = a(mjm.body_iquat, np.float32)
    self.body_mass = a(mjm.body_mass, np.float32)
    self.body_subtreemass = a(mjm.body_subtreemass, np.float32)
    self.body_inertia = a(mjm.body_inertia, np.float32)
    self.body_invweight0 = a(mjm.body_invweight0, np.float32)

    self.jnt_type = a(mjm.jnt_type, np.int32)
    self.jnt_bodyid = a(mjm.jnt_bodyid, np.int32)
    self.jnt_dofadr = a(mjm.jnt_dofadr, np.int32)
    self.jnt_qposadr = a(mjm.jnt_qposadr, np.int32)
    self.jnt_pos = a(mjm.jnt_pos, np.float32)
    self.jnt_axis = a(mjm.jnt_axis, np.float32)
    self.jnt_range = a(mjm.jnt_range, np.float32)
    self.jnt_solref = a(mjm.jnt_solref, np.float32)
    self.jnt_solimp = a(mjm.jnt_solimp, np.float32)
    self.jnt_margin = a(mjm.jnt_margin, np.float32)
    self.jnt_stiffness = a(mjm.jnt_stiffness, np.float32)

    self.dof_bodyid = a(mjm.dof_bodyid, np.int32)
    self.dof_parentid = a(mjm.dof_parentid, np.int32)
    self.dof_damping = a(mjm.dof_damping, np.float32)
    self.dof_armature = a(mjm.dof_armature, np.float32)
    self.dof_frictionloss = a(mjm.dof_frictionloss, np.float32)
    self.dof_invweight0 = a(mjm.dof_invweight0, np.float32)
    self.dof_solref = a(mjm.dof_solref, np.float32)
    self.dof_solimp = a(mjm.dof_solimp, np.float32)

    self.geom_bodyid = a(mjm.geom_bodyid, np.int32)
    self.geom_type = a(mjm.geom_type, np.int32)
    self.geom_pos = a(mjm.geom_pos, np.float32)
    self.geom_quat = a(mjm.geom_quat, np.float32)
    self.geom_size = a(mjm.geom_size, np.float32)
    self.geom_rbound = np.asarray(m.geom_rbound.numpy(), np.float32).reshape(-1)[: int(mjm.ngeom)]
    self.geom_margin = a(mjm.geom_margin, np.float32)
    self.geom_gap = a(mjm.geom_gap, np.float32)

    self.actuator_trnid = a(mjm.actuator_trnid, np.int32)
    self.actuator_gear = a(mjm.actuator_gear, np.float32)
    self.actuator_gainprm = a(mjm.actuator_gainprm, np.float32)
    self.actuator_biasprm = a(mjm.actuator_biasprm, np.float32)
    self.actuator_ctrlrange = a(mjm.actuator_ctrlrange, np.float32)
    self.actuator_forcerange = a(mjm.actuator_forcerange, np.float32)
    self.actuator_ctrllimited = a(mjm.actuator_ctrllimited, np.int32)
    self.actuator_forcelimited = a(mjm.actuator_forcelimited, np.int32)

    self.qpos_spring = a(mjm.qpos_spring, np.float32)
    self.qpos0 = a(mjm.qpos0, np.float32)

    # dof ancestors per body: (nbody, nv) bitmap, from warp put_model
    self.body_isdofancestor = m.body_isdofancestor.numpy().astype(np.int8)[:, : self.nv].copy()

    # ---- SDF geoms: plugin kind + radius (attr[0]) for the MSL SDF helpers
    kinds = _sdf_plugin_kinds()
    self.geom_sdf_kind = np.full(self.ngeom, -1, np.int32)
    self.geom_sdf_attr = np.zeros(self.ngeom * 3, np.float32)
    for g in range(self.ngeom):
      if int(mjm.geom_type[g]) != _GEOM.mjGEOM_SDF:
        continue
      inst = int(mjm.geom_plugin[g])
      if inst == -1:
        raise ValueError(f"MLX engine: sdf geom {g} has no plugin instance")
      ptype = int(mjm.plugin[inst])
      kind = kinds.get(ptype)
      if kind is None:
        raise ValueError(f"MLX engine: unsupported SDF plugin type {ptype} on geom {g} (only bolt/nut)")
      self.geom_sdf_kind[g] = kind
      attrs = _plugin_attrs(mjm, inst)
      self.geom_sdf_attr[g * 3] = float(attrs[0]) if attrs else 0.0
    self.sdf_initpoints = max(1, int(mjm.opt.sdf_initpoints))
    self.sdf_iterations = max(1, int(mjm.opt.sdf_iterations))

    # ---- candidate static rows
    self.friction_dofs = np.nonzero(mjm.dof_frictionloss > 0.0)[0]
    self.limited_joints = m.jnt_limited_slide_hinge_adr.numpy().astype(np.int32)
    self.nfr = int(len(self.friction_dofs))
    self.nlim = int(len(self.limited_joints))
    self.nfrlim = self.nfr + self.nlim

    # ---- mesh data for plane-convex contacts (indexed by vertex/graph offsets)
    self.mesh_vert = a(mjm.mesh_vert, np.float32).reshape(-1)
    self.mesh_graph = a(mjm.mesh_graph, np.int32).reshape(-1)

    # mesh face data: the plane-convex manifold follows MuJoCo's mjc_PlaneConvex
    # (deepest vertex + the max-area quad of the incident face most anti-aligned
    # with the plane normal)

    self.mesh_polynormal = a(mjm.mesh_polynormal, np.float32).reshape(-1)
    self.mesh_polymapadr = a(mjm.mesh_polymapadr, np.int32).reshape(-1)
    self.mesh_polymapnum = a(mjm.mesh_polymapnum, np.int32).reshape(-1)
    self.mesh_polymap = a(mjm.mesh_polymap, np.int32).reshape(-1)
    self.mesh_polyadr = a(mjm.mesh_polyadr, np.int32).reshape(-1)
    self.mesh_polyvertadr = a(mjm.mesh_polyvertadr, np.int32).reshape(-1)
    self.mesh_polyvertnum = a(mjm.mesh_polyvertnum, np.int32).reshape(-1)
    self.mesh_polyvert = a(mjm.mesh_polyvert, np.int32).reshape(-1)

    # ---- contact candidate pairs (world-independent)
    gp = m.nxn_geom_pair_filtered.numpy().astype(np.int32)
    pids = m.nxn_pairid_filtered.numpy().astype(np.int32)
    ops, g1s, g2s, mats = [], [], [], []
    vads, gads, vnums, uses = [], [], [], []
    self.skipped_mesh_pairs = 0
    for k in range(len(gp)):
      if int(pids[k, 0]) < -1:
        continue
      g1, g2 = int(gp[k, 0]), int(gp[k, 1])
      lo, hi = (g1, g2) if int(mjm.geom_type[g1]) <= int(mjm.geom_type[g2]) else (g2, g1)
      types = (int(mjm.geom_type[lo]), int(mjm.geom_type[hi]))
      if _GEOM.mjGEOM_SDF in types:
        # SDF pairs: plugin SDFs (bolt/nut) vs each other or analytic partners
        if not all(t in _SDF_PARTNER_TYPES for t in types):
          raise ValueError(f"MLX engine: unsupported SDF collision pair geoms {g1}x{g2} (types {types})")
        opcode = OP_SDF
      else:
        opcode = _OPCODE_TABLE.get(types)
      if opcode is None:
        if types == (_GEOM.mjGEOM_MESH, _GEOM.mjGEOM_MESH):
          # convex-convex narrowphase is not implemented; skip (the MLX env
          # treats self-collision-only geoms as non-colliding, like the
          # legacy microduck batched engine)
          self.skipped_mesh_pairs += 1
          continue
        raise ValueError(
          f"MLX engine: unsupported collision pair geoms {g1}x{g2} (types {mjm.geom_type[lo]}x{mjm.geom_type[hi]})"
        )
      ops.append(opcode)
      g1s.append(lo)
      g2s.append(hi)
      mats.append(_pair_material(mjm, int(pids[k, 0]), g1, g2))
      if opcode == OP_PLANE_MESH:
        mid = int(mjm.geom_dataid[hi])
        vadr, vnum = int(mjm.mesh_vertadr[mid]), int(mjm.mesh_vertnum[mid])
        gadr = int(mjm.mesh_graphadr[mid])
        vads.append(vadr)
        gads.append(gadr)
        vnums.append(vnum)
        uses.append(1 if (gadr != -1 and vnum >= 10) else 0)
      else:
        vads.append(0)
        gads.append(0)
        vnums.append(0)
        uses.append(0)

    self.npairc = len(ops)
    self.pair_op = np.asarray(ops, np.int32)
    self.pair_g1 = np.asarray(g1s, np.int32)
    self.pair_g2 = np.asarray(g2s, np.int32)
    self.pair_vadr = np.asarray(vads, np.int32)
    self.pair_gadr = np.asarray(gads, np.int32)
    self.pair_vertnum = np.asarray(vnums, np.int32)
    self.pair_usegraph = np.asarray(uses, np.int32)

    # per-pair polygon base offset (mesh + polyadr), for the plane-convex face
    # manifold; -1 when the second geom carries no mesh polygon data

    self.pair_polyadr = np.asarray(
      [int(mjm.mesh_polyadr[int(mjm.geom_dataid[g2])]) if int(mjm.geom_dataid[g2]) >= 0 else -1 for g2 in g2s], np.int32
    )
    self.pair_body1 = self.geom_bodyid[self.pair_g1].astype(np.int32)
    self.pair_body2 = self.geom_bodyid[self.pair_g2].astype(np.int32)
    if self.npairc > 0:
      self.pair_margin = np.asarray([mat["margin"] for mat in mats], np.float32)
      self.pair_solref = np.asarray([mat["solref"] for mat in mats], np.float32).reshape(self.npairc, 2)
      self.pair_solimp = np.asarray([mat["solimp"] for mat in mats], np.float32).reshape(self.npairc, 5)
      self.pair_friction = np.asarray([mat["friction"] for mat in mats], np.float32).reshape(self.npairc, 5)
      self.pair_condim = np.asarray([mat["condim"] for mat in mats], np.int32)
      if not np.isin(self.pair_condim, (1, 3, 4, 6)).all():
        raise ValueError(f"MLX engine: unsupported contact condim {sorted(set(self.pair_condim.tolist()))}")
      # pyramidal rows per point: condim==1 -> 1 row, else 2*(condim-1)
      self.pair_ndim = np.where(self.pair_condim == 1, 1, 2 * (self.pair_condim - 1))
      b1w = self.body_invweight0[self.pair_body1][:, 0].astype(np.float32)
      b2w = self.body_invweight0[self.pair_body2][:, 0].astype(np.float32)
      fri0 = self.pair_friction[:, 0].astype(np.float32)
      invw_base = (b1w + b2w).astype(np.float32)
      isq2 = np.float32(self.impratio_invsqrt**2)
      invw_scaled = (invw_base + fri0 * fri0 * invw_base) * (2.0 * fri0 * fri0) * isq2
      self.pair_invw = np.where(self.pair_condim > 1, invw_scaled, invw_base).astype(np.float32)
      pts = np.asarray(POINTS_PER_OPCODE, np.int32)[self.pair_op]
      max_rows_needed = int(np.sum(self.pair_ndim * pts))
    else:
      self.pair_margin = np.zeros(0, np.float32)
      self.pair_solref = np.zeros((0, 2), np.float32)
      self.pair_solimp = np.zeros((0, 5), np.float32)
      self.pair_friction = np.zeros((0, 5), np.float32)
      self.pair_condim = np.zeros(0, np.int32)
      self.pair_ndim = np.zeros(0, np.int32)
      self.pair_invw = np.zeros(0, np.float32)
      max_rows_needed = 0
    self.contact_row_cap = min(contact_row_cap, max(1, max_rows_needed))
    self.rowcap = self.nfrlim + self.contact_row_cap

    # ---- sparse constraint-row supports: row r walks sup_dofs[meta[r] * maxsup + k],
    # k < sup_num[meta[r]], with meta[r] = r for friction/limit rows and nfrlim + pair
    # for contact rows (a pair's rows share the ancestor dofs of its two bodies)
    sup_dofs, sup_num = [], []
    for dof in self.friction_dofs:
      sup_dofs.append([int(dof)])
    for j in self.limited_joints:
      sup_dofs.append([int(self.jnt_dofadr[int(j)])])
    for p in range(self.npairc):
      b1, b2 = int(self.pair_body1[p]), int(self.pair_body2[p])
      mask = self.body_isdofancestor[b1] | self.body_isdofancestor[b2]
      sup_dofs.append([int(d) for d in np.nonzero(mask)[0]])
    for dofs in sup_dofs:
      sup_num.append(len(dofs))
    self.maxsup = int(max(1, max(sup_num) if sup_num else 1))
    self.sup_num = np.asarray(sup_num, np.int32)
    padded = np.zeros((len(sup_dofs), self.maxsup), np.int32)
    for s, dofs in enumerate(sup_dofs):
      padded[s, : len(dofs)] = dofs
    self.sup_dofs = np.ascontiguousarray(padded)

    # per-geom broadphase band (margin+gap) and local aabb (OBB filter)
    self.geom_mg = np.ascontiguousarray(self.geom_margin + self.geom_gap)
    self.geom_aabb = np.ascontiguousarray(m.geom_aabb.numpy().astype(np.float32).reshape(self.ngeom, 6))

    # ---- dof ancestor chains (`dof_pad`) and their transpose (`rev_dof`)
    # M is a tree matrix: dof i couples to j iff one is the other's ancestor, so the
    # packed layout stores, per dof, the chain [i, parent(i), ...] (`dof_pad`, stride
    # `dof_nch`); `rev_dof` maps each ancestor i to its descendants, encoding the
    # descendant dof and its chain slot as `(j << 8) | slot`
    nv = self.nv
    chains = []
    for i in range(nv):
      c = [i]
      j = int(mjm.dof_parentid[i])
      while j >= 0:
        c.append(j)
        j = int(mjm.dof_parentid[j])
      chains.append(c)
    self.dof_nch = int(max([1] + [len(c) for c in chains]))
    pad = np.full((nv, self.dof_nch), -1, np.int32)
    for i, c in enumerate(chains):
      pad[i, : len(c)] = np.asarray(c, np.int32)
    self.dof_pad = np.ascontiguousarray(pad)
    self.dof_depth = np.asarray([len(c) - 1 for c in chains], np.int32)
    # descendants of each dof (CSR): the tree factor sums over them
    desc = [[] for _ in range(nv)]
    for j, c in enumerate(chains):
      for a in c[1:]:
        desc[a].append(j)
    desc_ptr = np.zeros(nv + 1, np.int32)
    desc_idx = []
    for i, r in enumerate(desc):
      desc_idx.extend(r)
      desc_ptr[i + 1] = len(desc_idx)
    self.dof_desc_ptr = np.ascontiguousarray(desc_ptr)
    self.dof_desc_idx = np.asarray(desc_idx, np.int32)
    rev = [[] for _ in range(nv)]
    for j, c in enumerate(chains):
      for slot, a in enumerate(c):
        if a != j:
          rev[a].append((j, slot))
    self.dof_nrev = int(max([1] + [len(r) for r in rev]))
    rev_enc = np.full((nv, self.dof_nrev), -1, np.int32)
    for i, r in enumerate(rev):
      for t, (j, slot) in enumerate(r):
        rev_enc[i, t] = (j << 8) | slot
    self.rev_dof = np.ascontiguousarray(rev_enc)

    # ---- flat lower-triangle pair table for the balanced cooperative Cholesky:
    # slot t -> (ii, jj) with 1 <= jj <= ii < nv, row-major; a sub-triangle of
    # size m (m = nv - k) is exactly the prefix of (m - 1) * m / 2 slots
    pairs = [(i, j) for i in range(1, nv) for j in range(1, i + 1)]
    self.tri_pairs = np.asarray(pairs, np.int32).reshape(-1) if pairs else np.zeros(0, np.int32)
    # full lower-triangle pairs (0 <= j <= i < nv), same prefix property; a
    # support of length num uses the first num(num+1)/2 slots
    full = [(i, j) for i in range(nv) for j in range(i + 1)]
    self.tri_full = np.asarray(full, np.int32).reshape(-1) if full else np.zeros(0, np.int32)

    # ---- body depth levels + descending child CSR for SIMDgroup tree sweeps
    bdepth = np.zeros(self.nbody, np.int32)
    for b in range(1, self.nbody):
      pid = int(self.body_parentid[b])
      bdepth[b] = 0 if (pid < 0 or pid == b) else bdepth[pid] + 1
    self.nbody_lvl = int(bdepth.max()) + 1 if self.nbody > 0 else 1
    lvl_ptr = np.zeros(self.nbody_lvl + 1, np.int32)
    lvl_idx = []
    for lv in range(self.nbody_lvl):
      bs = [b for b in range(self.nbody) if int(bdepth[b]) == lv]
      lvl_idx.extend(bs)
      lvl_ptr[lv + 1] = len(lvl_idx)
    self.body_lvl_ptr = np.ascontiguousarray(lvl_ptr)
    self.body_lvl_idx = np.asarray(lvl_idx, np.int32)

    ch_lists = [[] for _ in range(self.nbody)]
    for b in range(self.nbody - 1, 0, -1):
      pid = int(self.body_parentid[b])
      if 0 <= pid < self.nbody and pid != b:
        ch_lists[pid].append(b)
    ch_ptr = np.zeros(self.nbody + 1, np.int32)
    ch_idx = []
    for b in range(self.nbody):
      ch_idx.extend(ch_lists[b])
      ch_ptr[b + 1] = len(ch_idx)
    self.body_ch_ptr = np.ascontiguousarray(ch_ptr)
    self.body_ch_idx = np.asarray(ch_idx, np.int32) if ch_idx else np.zeros(1, np.int32)

    # ---- CSR of subtree bodies per body (eliminates multi-level upward barriers)
    sub_lists = [[b] for b in range(self.nbody)]
    for b in range(self.nbody - 1, 0, -1):
      pid = int(self.body_parentid[b])
      if 0 <= pid < self.nbody and pid != b:
        sub_lists[pid].extend(sub_lists[b])
    bsub_ptr = np.zeros(self.nbody + 1, np.int32)
    bsub_idx = []
    for b in range(self.nbody):
      bsub_idx.extend(sub_lists[b])
      bsub_ptr[b + 1] = len(bsub_idx)
    self.body_sub_ptr = np.ascontiguousarray(bsub_ptr)
    self.body_sub_idx = np.asarray(bsub_idx, np.int32) if bsub_idx else np.zeros(1, np.int32)
    self.root_ids = np.asarray(sorted(set(int(x) for x in self.body_rootid.tolist())), np.int32)
    self.nroots = len(self.root_ids)

    # ---- CSR of ancestor dofs per body for single-wave spatial velocity sweeps
    banc_ptr = np.zeros(self.nbody + 1, np.int32)
    banc_idx = []
    for b in range(self.nbody):
      ds = [int(d) for d in np.nonzero(self.body_isdofancestor[b])[0]]
      banc_idx.extend(ds)
      banc_ptr[b + 1] = len(banc_idx)
    self.body_anc_ptr = np.ascontiguousarray(banc_ptr)
    self.body_anc_idx = np.asarray(banc_idx, np.int32) if banc_idx else np.zeros(1, np.int32)

    # ---- opcode specialization + contact capacity bounds for fused step_v3
    self.ops_present = frozenset(int(x) for x in self.pair_op.tolist())
    self.max_pts_per_pair = max([POINTS_PER_OPCODE[op] for op in self.ops_present], default=1)
    self.max_ndim = int(self.pair_ndim.max()) if self.npairc > 0 else 1
    min_ndim = int(self.pair_ndim.min()) if self.npairc > 0 else 1
    raw_con_cap = max(1, (self.rowcap - self.nfr) // max(1, min_ndim)) if self.npairc > 0 else 1
    cap_bound = 28 if nv <= 32 else max(40, self.contact_row_cap // 2)
    self.max_con_cap = min(raw_con_cap, cap_bound)
    self.max_root_id = int(self.body_rootid.max()) if self.nbody > 0 else 0
    act_dofs = [int(self.jnt_dofadr[int(self.actuator_trnid[u, 0])]) for u in range(self.nu)]
    self.act_unique_dofs = len(set(act_dofs)) == self.nu

    # ---- dof depth levels for parallel tree LDL^T (exact M and M + dt*damping solves)
    self.ndof_lvl = int(self.dof_depth.max()) + 1 if nv > 0 else 1
    dlvl_ptr = np.zeros(self.ndof_lvl + 1, np.int32)
    dlvl_idx = []
    for lv in range(self.ndof_lvl):
      ds = [d for d in range(nv) if int(self.dof_depth[d]) == lv]
      dlvl_idx.extend(ds)
      dlvl_ptr[lv + 1] = len(dlvl_idx)
    self.dof_lvl_ptr = np.ascontiguousarray(dlvl_ptr)
    self.dof_lvl_idx = np.asarray(dlvl_idx, np.int32) if dlvl_idx else np.zeros(1, np.int32)

    # ---- contiguous kinematic-tree blocks for multi-tree block-diagonal Cholesky
    tree_blocks = []
    if nv > 0:
      dof_roots = [int(self.body_rootid[int(self.dof_bodyid[d])]) for d in range(nv)]
      cur_r, s_d = dof_roots[0], 0
      seen = {cur_r}
      contiguous = True
      for d in range(1, nv):
        r = dof_roots[d]
        if r != cur_r:
          if r in seen:
            contiguous = False
            break
          tree_blocks.append((s_d, d - s_d, cur_r))
          seen.add(r)
          cur_r, s_d = r, d
      if contiguous:
        tree_blocks.append((s_d, nv - s_d, cur_r))
        for b0, bn, _ in tree_blocks:
          for d in range(b0, b0 + bn):
            p = int(self.dof_parentid[d])
            if p >= 0 and not (b0 <= p < b0 + bn):
              contiguous = False
              break
      if not contiguous:
        tree_blocks = [(0, nv, -1)]
    self.ntree_blocks = len(tree_blocks)
    self.max_tree_nv = max((bn for _, bn, _ in tree_blocks), default=0)
    bns = {bn for _, bn, _ in tree_blocks}
    self.uniform_tree_nv = next(iter(bns)) if len(bns) == 1 else 0
    self.tree_dof_adr = np.asarray([b0 for b0, _, _ in tree_blocks], np.int32) if tree_blocks else np.zeros(1, np.int32)
    self.tree_dof_num = np.asarray([bn for _, bn, _ in tree_blocks], np.int32) if tree_blocks else np.zeros(1, np.int32)
    root_to_tree = {r: ti for ti, (_, _, r) in enumerate(tree_blocks)} if self.ntree_blocks > 1 else {}
    pair_cross = np.zeros(max(1, self.npairc), np.int32)
    pair_off_tree = np.zeros(max(1, self.npairc), np.int32)
    if self.npairc > 0:
      for p in range(self.npairc):
        if self.ntree_blocks > 1:
          b1, b2 = int(self.pair_body1[p]), int(self.pair_body2[p])
          if b1 > 0 and b2 > 0:
            t1 = root_to_tree.get(int(self.body_rootid[b1]), -1)
            t2 = root_to_tree.get(int(self.body_rootid[b2]), -2)
            if t1 != t2:
              pair_cross[p] = 1
        meta = self.nfrlim + p
        sn = int(self.sup_num[meta])
        if sn > 1:
          dofs = self.sup_dofs[meta, :sn]
          deepest = int(dofs[-1])
          cset = {int(x) for x in self.dof_pad[deepest] if x >= 0}
          ok = all(int(d) in cset for d in dofs)
          if ok:
            for ka in range(sn):
              da = int(dofs[ka])
              for kb in range(ka + 1):
                db = int(dofs[kb])
                sl = int(self.dof_depth[da] - self.dof_depth[db])
                if sl < 0 or sl >= self.dof_nch or int(self.dof_pad[da, sl]) != db:
                  ok = False
                  break
              if not ok:
                break
          if not ok:
            pair_off_tree[p] = 1
    self.pair_cross = pair_cross
    self.pair_off_tree = pair_off_tree
    self.any_off_tree = bool(self.pair_off_tree.any())

    # ---- tree CSR, local 32-bit ancestor masks, and world-contact flags
    self.dof_cnum = (
      np.asarray([int(np.sum(self.dof_pad[d, 1:] >= 0)) for d in range(nv)], np.int32)
      if nv > 0
      else np.zeros(1, np.int32)
    )
    h_radr = np.zeros(max(1, nv), np.int32)
    cur_h = 0
    for d in range(nv):
      h_radr[d] = cur_h
      cur_h += 1 + int(self.dof_cnum[d])
    self.dof_h_rowadr = h_radr
    self.nz_tree_h = max(1, cur_h)

    dof_tid = np.zeros(max(1, nv), np.int32)
    dof_lmask = np.zeros(max(1, nv), np.int32)
    for ti, (b0, bn, _) in enumerate(tree_blocks):
      for d in range(b0, b0 + bn):
        dof_tid[d] = ti
        if bn <= 32:
          m_val = 0
          for c in range(1, self.dof_nch):
            anc = int(self.dof_pad[d, c])
            if anc < 0:
              break
            if b0 <= anc < b0 + bn:
              m_val |= 1 << (anc - b0)
          dof_lmask[d] = np.uint32(m_val).view(np.int32)
    self.dof_treeid = dof_tid
    self.dof_local_mask = dof_lmask

    all_root_to_tree = {r: ti for ti, (_, _, r) in enumerate(tree_blocks) if r >= 0}
    body_tid = np.full(max(1, self.nbody), -1, np.int32)
    body_lmask = np.zeros(max(1, self.nbody), np.int32)
    if nv > 0:
      for b in range(1, self.nbody):
        ti = all_root_to_tree.get(int(self.body_rootid[b]), 0 if len(tree_blocks) == 1 else -1)
        body_tid[b] = ti
        if ti >= 0:
          b0, bn, _ = tree_blocks[ti]
          if bn <= 32:
            m_val = 0
            for k in range(bn):
              if self.body_isdofancestor[b, b0 + k]:
                m_val |= 1 << k
            body_lmask[b] = np.uint32(m_val).view(np.int32)
    self.body_treeid = body_tid
    self.body_local_mask = body_lmask
    self.pair_is_world = (
      np.asarray(
        [1 if (int(self.pair_body1[p]) == 0 or int(self.pair_body2[p]) == 0) else 0 for p in range(self.npairc)],
        np.int32,
      )
      if self.npairc > 0
      else np.zeros(1, np.int32)
    )

    # ---- per-tree bounding spheres & cross-tree pair ordering for multi-tree broadphase culling
    self.tree_root = (
      np.asarray([r for _, _, r in tree_blocks], np.int32) if tree_blocks else np.full(1, -1, np.int32)
    )
    tg_lists = [[] for _ in range(max(1, self.ntree_blocks))]
    geom_tree_map = {}
    if self.ntree_blocks > 1:
      for g in range(self.ngeom):
        b = int(self.geom_bodyid[g])
        if b > 0 and int(self.geom_type[g]) != int(_GEOM.mjGEOM_PLANE) and float(self.geom_rbound[g]) > 0.0:
          ti = all_root_to_tree.get(int(self.body_rootid[b]), -1)
          if ti >= 0 and int(self.tree_root[ti]) > 0:
            tg_lists[ti].append(g)
            geom_tree_map[g] = ti
    tg_ptr = np.zeros(max(1, self.ntree_blocks) + 1, np.int32)
    tg_idx = []
    for ti in range(max(1, self.ntree_blocks)):
      tg_idx.extend(tg_lists[ti])
      tg_ptr[ti + 1] = len(tg_idx)
    self.tree_geom_ptr = np.ascontiguousarray(tg_ptr)
    self.tree_geom_idx = np.asarray(tg_idx, np.int32) if tg_idx else np.zeros(1, np.int32)

    pair_tree12 = np.full(max(1, self.npairc), -1, np.int32)
    if 1 < self.ntree_blocks <= 8 and (self.broadphase_filter & 2) != 0 and self.npairc > 0:
      for p in range(self.npairc):
        t1 = geom_tree_map.get(int(self.pair_g1[p]), -1)
        t2 = geom_tree_map.get(int(self.pair_g2[p]), -1)
        if t1 >= 0 and t2 >= 0 and t1 != t2:
          ta, tb = (t1, t2) if t1 < t2 else (t2, t1)
          pair_tree12[p] = tb * (tb - 1) // 2 + ta
    intra_p = [p for p in range(self.npairc) if int(pair_tree12[p]) < 0]
    cross_p = sorted(
      [p for p in range(self.npairc) if int(pair_tree12[p]) >= 0],
      key=lambda p: (int(pair_tree12[p]), p),
    )
    self.npair_intra = len(intra_p)
    self.pair_tree12 = pair_tree12
    self.pair_order = np.asarray(intra_p + cross_p, np.int32) if self.npairc > 0 else np.zeros(1, np.int32)
