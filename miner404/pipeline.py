from __future__ import annotations

import difflib
import hashlib
import io
import json
import math
import random
import re
import time
from pathlib import Path
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, Unpack, cast

from PIL import Image
from openai import APIConnectionError, APIError, APITimeoutError
from openai.types.responses import Response, ResponseInputParam
from openai.types.responses.response_create_params import ResponseCreateParamsBase
from witness_client import ExchangePending, RenderOptions, RenderRejected, RenderUnavailable, WitnessError

from . import angle, patch, prompts, lean, pitch_view
from .tiltpick import add_mid_tilt
from .powfix import fix_unary_pow
from .budget import CREDIT_LIMIT, PRICING, SAFETY, Budget, worst_case
from .fallback import fallback_module
from .images import data_url, object_closeup, object_square, photo_background, side_by_side, png_data_url, to_jpeg, view_sheet, zoomed_views

SOL = "gpt-6.2-sol"
ASTRA = "gpt-6.2-astra"
TAIL = "gpt-6.3-astra"
SELECT_EFFORT = "medium"
GATE_EFFORT = "high"
GATE_MAX_OUTPUT = 4096
GENERATE_MAX_OUTPUT = 32768
SELECT_MAX_OUTPUT = 8192
GARBAGE_PENALTY = 2.0
ASTRA_MAX_OUTPUT = 22000
TAIL_THINKING = 5500
TAIL_NEED = 17000
TAIL_FIRST = 4
FULL_STEPS = 10
TAIL_MARGIN = 15000
EFFORT_MAX_OUTPUT = {"xhigh": 36000, "max": 64000}
GRID_WEIGHT = 0.25
PARENT_MARGIN = 0.25
JOIN_ATTEMPTS = 6
RENDER_WAITS = (10,) * 18
RENDER_TIMEOUT_RETRIES = 2
RENDER_GATEWAY_WAITS = (5, 10, 15, 20)
RECHECKS = 2
FALLBACKS = 3
RENDER_THROTTLE_RETRIES = 60
CHAIN_ROOM = 24
OPTIONAL_ROOM = 12
DRAFT_ID = 1
REDRAFT_ID = 50
REWRITE_BASE = 100
REPAIR_OFFSET = 5000
SELECT_ID = 9000
FINAL_SELECT_ID = 9800
LEAN_ID = 9962
LEAN_MAX_OUTPUT = 4096
CHECK_ID = 9950
CRITIQUE_ID = 9400
TEXT_READ_ID = 9985
TEXT_CHECK_ID = 9984
JUDGE_DRAW = 0.7
CHECK_SEVERITY = 5

LEVEL_VIEW = RenderOptions(thetas=(0,), phis=(0,), img_size=384, gap=0, bg_color="ffffff", lighting="neutral")

MID_TILT_VIEW = RenderOptions(thetas=(0, 0, 0, 0, 0), phis=(0, -10, -20, -30, -40), img_size=256, gap=0, bg_color="ffffff",
                              lighting="neutral")
FRONT_JUDGE = RenderOptions(thetas=(30, 330, 0, 0), phis=(0, 0, 15, -30), img_size=1024, gap=0, bg_color="ffffff",
                            lighting="neutral")
LEAN_VIEW = replace(FRONT_JUDGE, img_size=512)
LEAN_SIZE_VIEW = RenderOptions(thetas=(0, 90), phis=(0, 0), img_size=256, cam_radius=80.0, cam_fov_deg=0.93, gap=0, bg_color="ffffff",
                               lighting="neutral")
GRID_VIEW = RenderOptions(lighting="neutral")

WRAPPER = """
function __drawCalls404(root) {
  let count = 0;
  root.traverse(function (node) { if (node.isMesh || node.isLine || node.isPoints) count += 1; });
  return count;
}

function __mergeByMaterial404(THREE, root) {
  root.updateMatrixWorld(true);
  const byMaterial = new Map();
  const groups = [];
  root.traverse(function (node) {
    if (!node.isMesh || node.isInstancedMesh || !node.visible || node.children.length || Array.isArray(node.material)) return;
    const geometry = node.geometry;
    if (!geometry || !geometry.attributes.position) return;
    if (geometry.morphAttributes && Object.keys(geometry.morphAttributes).length) return;
    const names = Object.keys(geometry.attributes).sort();
    const key = names.map(function (n) { return n + ':' + geometry.attributes[n].itemSize; }).join(',');
    if (!byMaterial.has(node.material)) byMaterial.set(node.material, new Map());
    const byLayout = byMaterial.get(node.material);
    if (!byLayout.has(key)) { const group = { names: names, meshes: [] }; byLayout.set(key, group); groups.push(group); }
    byLayout.get(key).meshes.push(node);
  });
  const vector = new THREE.Vector3();
  const normalMatrix = new THREE.Matrix3();
  const merged = [];
  for (const group of groups) {
    const meshes = group.meshes;
    if (meshes.length < 2) continue;
    let vertexCount = 0;
    let indexCount = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      vertexCount += geometry.attributes.position.count;
      indexCount += geometry.index ? geometry.index.count : geometry.attributes.position.count;
    }
    const arrays = {};
    for (const name of group.names) arrays[name] = new Float32Array(vertexCount * meshes[0].geometry.attributes[name].itemSize);
    const index = vertexCount > 65535 ? new Uint32Array(indexCount) : new Uint16Array(indexCount);
    let vertexOffset = 0;
    let indexOffset = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      const matrix = mesh.matrixWorld;
      normalMatrix.getNormalMatrix(matrix);
      const count = geometry.attributes.position.count;
      for (const name of group.names) {
        const attribute = geometry.attributes[name];
        const size = attribute.itemSize;
        const out = arrays[name];
        for (let i = 0; i < count; i++) {
          const base = (vertexOffset + i) * size;
          if (name === 'position' || name === 'normal') {
            vector.fromBufferAttribute(attribute, i);
            if (name === 'position') vector.applyMatrix4(matrix); else vector.applyNormalMatrix(normalMatrix);
            out[base] = vector.x; out[base + 1] = vector.y; out[base + 2] = vector.z;
          } else {
            out[base] = attribute.getX(i);
            if (size > 1) out[base + 1] = attribute.getY(i);
            if (size > 2) out[base + 2] = attribute.getZ(i);
            if (size > 3) out[base + 3] = attribute.getW(i);
          }
        }
      }
      const flip = matrix.determinant() < 0;
      const triangles = geometry.index ? geometry.index.count : count;
      for (let i = 0; i < triangles; i++) {
        const source = flip ? i - (i % 3) + [0, 2, 1][i % 3] : i;
        index[indexOffset + i] = (geometry.index ? geometry.index.getX(source) : source) + vertexOffset;
      }
      vertexOffset += count;
      indexOffset += triangles;
    }
    const combined = new THREE.BufferGeometry();
    for (const name of group.names) {
      combined.setAttribute(name, new THREE.BufferAttribute(arrays[name], meshes[0].geometry.attributes[name].itemSize));
    }
    combined.setIndex(new THREE.BufferAttribute(index, 1));
    for (const mesh of meshes) mesh.parent.remove(mesh);
    merged.push(new THREE.Mesh(combined, meshes[0].material));
  }
  for (const mesh of merged) root.add(mesh);
}

function __textures404(root) {
  const found = new Map();
  root.traverse(function (node) {
    const materials = node.material ? [].concat(node.material) : [];
    for (const material of materials) {
      for (const key of Object.keys(material)) {
        const value = material[key];
        if (value && value.isDataTexture && value.image && value.image.data) {
          if (!found.has(value)) found.set(value, []);
          found.get(value).push([material, key]);
        }
      }
    }
  });
  return found;
}

function __shrinkTextures404(THREE, root, limit) {
  for (let pass = 0; pass < 200; pass++) {
    const found = __textures404(root);
    let total = 0;
    let largest = null;
    for (const texture of found.keys()) {
      total += texture.image.data.byteLength;
      if (!largest || texture.image.data.byteLength > largest.image.data.byteLength) largest = texture;
    }
    if (total <= limit || !largest || largest.image.width < 16 || largest.image.height < 16) return;
    const width = largest.image.width;
    const height = largest.image.height;
    const data = largest.image.data;
    const channels = Math.round(data.length / (width * height));
    const halfWidth = Math.floor(width / 2);
    const halfHeight = Math.floor(height / 2);
    const size = halfWidth * halfHeight * channels;
    const out = data instanceof Float32Array ? new Float32Array(size)
      : data instanceof Uint16Array ? new Uint16Array(size) : new Uint8Array(size);
    for (let y = 0; y < halfHeight; y++) {
      for (let x = 0; x < halfWidth; x++) {
        for (let c = 0; c < channels; c++) {
          const a = ((2 * y) * width + 2 * x) * channels + c;
          const b = a + channels;
          const d = a + width * channels;
          out[(y * halfWidth + x) * channels + c] = (data[a] + data[b] + data[d] + data[d + channels]) / 4;
        }
      }
    }
    const smaller = new THREE.DataTexture(out, halfWidth, halfHeight, largest.format, largest.type);
    smaller.wrapS = largest.wrapS;
    smaller.wrapT = largest.wrapT;
    smaller.magFilter = largest.magFilter;
    smaller.minFilter = largest.minFilter;
    smaller.generateMipmaps = largest.generateMipmaps;
    smaller.colorSpace = largest.colorSpace;
    smaller.flipY = largest.flipY;
    smaller.repeat.copy(largest.repeat);
    smaller.offset.copy(largest.offset);
    smaller.needsUpdate = true;
    for (const [material, key] of found.get(largest)) material[key] = smaller;
  }
}

export default function generate(THREE) {
  const root = new THREE.Group();
  root.add(__asset404(THREE));
  if (__drawCalls404(root) > 200) __mergeByMaterial404(THREE, root);
  __shrinkTextures404(THREE, root, 4100000);
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const extent = Math.max(size.x, size.y, size.z);
  if (extent > 0 && Number.isFinite(extent)) {
    const center = box.getCenter(new THREE.Vector3());
    const scale = 0.95 / extent;
    root.scale.setScalar(scale);
    root.position.set(-center.x * scale, -center.y * scale, -center.z * scale);
  }
  return root;
}
"""
_FIT = "  const box = new THREE.Box3().setFromObject(root);\n"


_TILT = """  const __low = new THREE.Box3().setFromObject(root, true).getSize(new THREE.Vector3());
  if (__low.y < 0.5 * Math.max(__low.x, __low.z) && Math.min(__low.x, __low.z) >= 0.25 * Math.max(__low.x, __low.z)) root.rotation.x = 15 * Math.PI / 180;
  if (root.rotation.x > 0 && __low.y < 0.2 * Math.max(__low.x, __low.z)) root.rotation.x = Math.max(root.rotation.x, 30 * Math.PI / 180);
"""


_EXPORT_LINE = "export default function generate(THREE) {\n"
_OUTLINE_FUNCTION = """
function __bake404(THREE, root) {
  root.updateMatrixWorld(true);
  let vertices = 0;
  root.traverse(function (node) {
    if (node.geometry && node.geometry.attributes.position && !node.isInstancedMesh) vertices += node.geometry.attributes.position.count;
  });
  if (vertices > 200000) return;
  const instance = new THREE.Matrix4();
  const offset = new THREE.Matrix4();
  const places = new Map();
  const reversed = function (geometry) {
    const count = geometry.index ? geometry.index.count : geometry.attributes.position.count;
    const order = new Uint32Array(count - (count % 3));
    for (let i = 0; i < order.length; i++) {
      const corner = i - (i % 3) + [0, 2, 1][i % 3];
      order[i] = geometry.index ? geometry.index.getX(corner) : corner;
    }
    geometry.setIndex(new THREE.BufferAttribute(order, 1));
    return geometry;
  };
  root.traverse(function (node) {
    const isShape = node.isMesh || node.isLine || node.isPoints;
    if (!isShape || !node.geometry || !node.geometry.attributes.position) return;
    const place = new THREE.Vector3().setFromMatrixPosition(node.matrixWorld);
    places.set(node, place);
    offset.makeTranslation(-place.x, -place.y, -place.z);
    if (node.isInstancedMesh) {
      for (let i = 0; i < node.count; i++) {
        node.getMatrixAt(i, instance);
        node.setMatrixAt(i, instance.premultiply(node.matrixWorld).premultiply(offset));
      }
      node.instanceMatrix.needsUpdate = true;
      node.boundingBox = null;
      node.boundingSphere = null;
      if (node.matrixWorld.determinant() < 0) node.geometry = reversed(node.geometry.clone());
      return;
    }
    let geometry = node.geometry.clone();
    geometry.applyMatrix4(node.matrixWorld);
    geometry.applyMatrix4(offset);
    if (node.isMesh && node.matrixWorld.determinant() < 0) geometry = reversed(geometry);
    node.geometry = geometry;
  });
  root.traverse(function (node) {
    const place = places.get(node);
    let up = new THREE.Vector3();
    for (let p = node.parent; p && p !== root.parent; p = p.parent) {
      const q = places.get(p);
      if (q) { up = q; break; }
    }
    if (place) node.position.copy(place).sub(up); else node.position.set(0, 0, 0);
    node.quaternion.identity();
    node.scale.set(1, 1, 1);
  });
  root.updateMatrixWorld(true);
}
"""
_BAKE_RESET = "    node.scale.set(1, 1, 1);\n  });\n  root.updateMatrixWorld(true);\n}\n"
_BAKE_RESET_FIXED = "    node.scale.set(1, 1, 1);\n    node.updateMatrix();\n  });\n  root.updateMatrixWorld(true);\n}\n"


def chain_wrapper(fill: float, outline_fit: bool = False) -> str:
    wrapper = WRAPPER.replace(_FIT, _TILT + _FIT, 1).replace("0.95 / extent", f"{fill} / extent", 1)
    if outline_fit:
        bake = _OUTLINE_FUNCTION.replace(_BAKE_RESET, _BAKE_RESET_FIXED, 1)
        wrapper = wrapper.replace(_FIT, "  __bake404(THREE, root);\n" + _FIT, 1).replace(_EXPORT_LINE, bake + "\n" + _EXPORT_LINE, 1)
    return wrapper


_EXPORT = re.compile(r"export\s+default\s+function\s*(?:[A-Za-z_$][\w$]*\s*)?\(")



_WS_ARG = r"([^,()]+(?:\([^()]*\))?[^,()]*)"
_WS_FUNC = re.compile(r"function\s+(__asset\w*|generate)\s*\(\s*THREE\s*\)\s*\{")


def _ws_body(text: str, start: int) -> str:
    i = text.index("{", start)
    depth = 0
    for k in range(i, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[i:k + 1]
    return text[i:]


def _ws_writes(body: str, name: str) -> bool:
    for m in re.finditer(r"\b" + re.escape(name) + r"\.scale\.set\(\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*\)", body):
        if len({x.strip() for x in m.group(1, 2, 3)}) > 1:
            return True
    for m in re.finditer(r"\b" + re.escape(name) + r"\.scale\.[xyz]\s*\*?=\s*([^;\n]+)", body):
        try:
            if float(m.group(1).strip()) != 1.0:
                return True
        except ValueError:
            return True
    return bool(re.search(r"\b" + re.escape(name) + r"\.scale\.multiply\w*\(", body))


def stretches_whole_object(raw: str) -> bool:
    """Whether the module scales the object it returns (or the single group added to it) non-uniformly."""
    if not raw:
        return False
    funcs = [(m.group(1), m.start()) for m in _WS_FUNC.finditer(raw)]
    at = next((s for n, s in funcs if n.startswith("__asset")), None)
    if at is None:
        at = next((s for n, s in funcs if n == "generate"), None)
    if at is None:
        return False
    body = _ws_body(raw, at)
    returns = re.findall(r"\breturn\s+([A-Za-z_$][\w$]*)\s*;", body)
    if not returns:
        return False
    top = returns[-1]
    if _ws_writes(body, top):
        return True
    adds = re.findall(r"\b" + re.escape(top) + r"\.add\(\s*([A-Za-z_$][\w$]*)\s*\)", body)
    return len(adds) == 1 and _ws_writes(body, adds[0])


def _nonuniform_scales(raw: str) -> int:
    """Calls that scale an object or a geometry by different values along different axes (scale.set, .scale(...), scale.x/y/z)."""
    n = 0
    for m in re.finditer(r"\.scale(?:\.set)?\(\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*\)", raw or ""):
        n += len({x.strip() for x in m.group(1, 2, 3)}) > 1
    n += len(re.findall(r"\.scale\.[xyz]\s*\*?=", raw or ""))
    return n


class ModelCalls(Protocol):
    def create(self, *, request_id: int = 0, **params: Unpack[ResponseCreateParamsBase]) -> Response: ...


class Renderer(Protocol):
    def render(self, source: str, options: RenderOptions) -> bytes: ...


def grid_of(tiles: list[bytes], options: RenderOptions) -> bytes:
    """Single-view renders laid out as the renderer lays out a multi-view request: ceil(sqrt(n)) columns, row by row,
    views at (col * (size + gap), row * (size + gap)) on a black canvas."""
    count = len(tiles)
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    size, gap = options.img_size, options.gap
    sheet = Image.new("RGBA", (cols * size + (cols - 1) * gap, rows * size + (rows - 1) * gap), (0, 0, 0, 255))
    for index, tile in enumerate(tiles):
        image = Image.open(io.BytesIO(tile)).convert("RGBA")
        sheet.paste(image, ((index % cols) * (size + gap), (index // cols) * (size + gap)))
    buffer = io.BytesIO()
    sheet.save(buffer, "PNG")
    return buffer.getvalue()


class PatientRenderer:
    def __init__(self, renderer: Renderer) -> None:
        self._renderer = renderer
        self.gateway_codes: tuple[int, ...] = (500, 502, 504)
        self.cap = 0
        self.room = 0
        self.rendered: set[str] = set()
        self.refused = 0
        self.slow: set[str] = set()

    def render(self, source: str, options: RenderOptions, room: int = 0) -> bytes:
        return self._counted(source, options, room)

    def missed(self, source: str) -> bool:
        return _digest(source) in self.slow

    def over(self, room: int) -> bool:
        return self.cap > 0 and len(self.rendered) >= self.cap - room

    @contextmanager
    def reserving(self, room: int) -> Iterator[None]:
        saved = self.room
        self.room = max(saved, room)
        try:
            yield
        finally:
            self.room = saved

    def _counted(self, source: str, options: RenderOptions, room: int) -> bytes:
        key = hashlib.sha256(json.dumps([options.query(), source], sort_keys=True).encode()).hexdigest()
        if key not in self.rendered and self.over(max(room, self.room)):
            self.refused += 1
            raise _render_capped()
        image = self._tiled(source, options)
        self.rendered.add(key)
        return image

    def _tiled(self, source: str, options: RenderOptions) -> bytes:
        try:
            return self._patient(source, options)
        except RenderRejected as rejection:
            if len(options.thetas) < 2 or "RENDER_TIMEOUT:" not in rejection.detail_json:
                raise


        tiles = [self._patient(source, replace(options, thetas=(theta,), phis=(phi,)))
                 for theta, phi in zip(options.thetas, options.phis, strict=True)]
        return grid_of(tiles, options)

    def _patient(self, source: str, options: RenderOptions) -> bytes:
        waits = iter(RENDER_WAITS)
        timeouts = 0
        throttled = 0
        gateway = 0
        busy = 2
        while True:
            try:
                return self._renderer.render(source, options)
            except RenderRejected as rejection:
                timeouts += 1
                if "TIMEOUT_EXCEEDED" in rejection.detail_json:
                    self.slow.add(_digest(source))
                if "TIMEOUT_EXCEEDED" not in rejection.detail_json or timeouts > RENDER_TIMEOUT_RETRIES:
                    raise
            except RenderUnavailable as error:
                response = getattr(error.__cause__, "response", None)
                if getattr(response, "status_code", None) in self.gateway_codes:
                    gateway += 1
                    if gateway > len(RENDER_GATEWAY_WAITS):
                        raise _render_timeout() from error
                    time.sleep(RENDER_GATEWAY_WAITS[gateway - 1])
                    continue
                if getattr(response, "status_code", None) == 503:
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                if getattr(response, "status_code", None) == 429:
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                wait = next(waits, None)
                if wait is None:
                    raise
                time.sleep(wait)
            except (ExchangePending, WitnessError):
                raise
            except Exception as error:
                status = getattr(getattr(error, "response", None), "status_code", None)
                if status == 429:
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                if status not in self.gateway_codes:
                    raise
                gateway += 1
                if gateway > len(RENDER_GATEWAY_WAITS):
                    raise _render_timeout() from error
                time.sleep(RENDER_GATEWAY_WAITS[gateway - 1])


def _digest(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


def _render_capped() -> RenderRejected:
    return RenderRejected(json.dumps({"error": "RENDER_CAP: the per-image preview render allowance is spent."}))


def _render_timeout() -> RenderRejected:
    detail = "RENDER_TIMEOUT: the renderer could not finish this module in time. Make it lighter: "
    return RenderRejected(json.dumps({"error": detail + "fewer meshes, fewer vertices, lower segment counts."}))


OVERLOAD_WAITS = (5, 10, 15, 20)
OVERLOADED = ("Unusable provider response", "currently overloaded", "server_is_overloaded", "HTTP 429",
              "Error code: 500", "Error code: 502", "Error code: 503", "Error code: 504", "Bad Gateway", "Gateway Timeout",
              "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")
CREDENTIAL_SIGNS = ("credential", "subscription")


class CallFailed(Exception):
    pass


@dataclass
class Candidate:
    name: str
    source: str
    front: bytes
    sides: bytes
    raw: str = ""
    views: list[bytes] = field(default_factory=list)
    parent: Candidate | None = None
    fixes: list[str] = field(default_factory=list)
    notes: str = ""
    shots: list[bytes] = field(default_factory=list)
    paints: list[bytes] = field(default_factory=list)
    prefer_parent: bool = False
    from_prefix: bool = False

    def final_choice(self) -> Candidate:
        if (self.prefer_parent and self.parent is not None
                and self.raw and self.parent.raw
                and not stretches_whole_object(self.raw)
                and not stretches_whole_object(self.parent.raw)):
            return self.parent
        return self


@dataclass
class Judgement:
    score: float
    fixes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Draft:
    start: str
    model: str
    effort: str


XS_MAX = 6

@dataclass(frozen=True)
class Step:
    rewrites: tuple[tuple[str, str], ...] = ()
    focus: tuple[str, ...] = ()
    fallback: tuple[str, str] | None = None
    patch: bool = False
    info: tuple[str, ...] = ()
    nudge: str = ""
    gate_views: int = 2


@dataclass(frozen=True)
class StagePlan:
    drafts: tuple[Draft, ...]
    steps: tuple[Step, ...]
    draft_keep: int = 0
    fill: float = 0.99
    keep_dark: bool = False
    merge_call: tuple[str, str] = (SOL, "high")
    merge_others: int = 2
    merge_rounds: int = 1
    render_cap: int = 0


@dataclass
class Call:
    request_id: int
    model: str
    instructions: str
    content: list[dict[str, Any]]
    effort: str
    max_output_tokens: int
    text: dict[str, Any] | None = None
    estimate: float = 0.0
    source_padding: int = 0
    recover_blocks: bool = False


def extract_source(text: str) -> str | None:
    text = text.strip()
    blocks = [b for b in re.findall(r"```(?:javascript|js|mjs)?[^\n]*\n([\s\S]*?)```", text) if _EXPORT.search(b)]
    if blocks:
        text = blocks[-1].strip()
    return text if _EXPORT.search(text) else None


_EXP_OPERAND = r"(?:\d+(?:\.\d+)?|[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*|\[[^\[\]\n]*\])*(?:\([^()\n]*\))?|\([^()\n]*\))"
_UNARY_POW = re.compile(r"-\s*(" + _EXP_OPERAND + r")\s*\*\*\s*(-?\s*" + _EXP_OPERAND + r")")
_PREFIX_WORDS = ("return", "typeof", "case", "yield", "void", "in", "of", "else", "do")


def exponent_safe(source: str) -> str:
    """Protect unary negation before exponentiation."""
    out, last = [], 0
    for m in _UNARY_POW.finditer(source):
        before = source[:m.start()].rstrip()
        prev = before[-1:] if before else ""
        word = re.search(r"[A-Za-z_$][\w$]*$", before)
        if prev and (prev.isalnum() or prev in "_$)]}\"'`") and not (word and word.group(0) in _PREFIX_WORDS):
            continue
        out += [source[last:m.start()], f"-({m.group(1)} ** {m.group(2)})"]
        last = m.end()
    return "".join(out) + source[last:] if out else source

def pow_safe(source: str) -> str:
    """Apply both exponentiation fixes and retain the source on failure."""
    source = exponent_safe(source)
    try:
        return fix_unary_pow(source)
    except Exception:
        return source




FACTORY_JS = Path(__file__).with_name("factory.js").read_text(encoding="utf-8").strip() + "\n\n"
FACTORY_LINES = FACTORY_JS.count("\n")
_LINE_REF = re.compile(r"\bline (\d+)(?![\d.])|\((\d+)(?=:\d+\))")


def library_lines_removed(errors: str) -> str:
    """Validator errors with line numbers moved back from the library-prepended module to the model's own text."""
    def back(m: re.Match[str]) -> str:
        n = int(m.group(1) or m.group(2))
        if n <= FACTORY_LINES:
            return m.group(0)
        return f"line {n - FACTORY_LINES}" if m.group(1) else f"({n - FACTORY_LINES}"
    return _LINE_REF.sub(back, errors)


def normalize(source: str, wrapper: str = WRAPPER) -> str:
    source = pow_safe(source)
    match = _EXPORT.search(source)
    if match is None:
        return source
    inner = source[: match.start()] + "function __asset404(" + source[match.end():]
    return inner + "\n" + wrapper


class Pipeline:
    def __init__(self, image: bytes, seed: int, calls: ModelCalls, renderer: Renderer) -> None:
        self.image = image
        self.seed = seed
        self.last_opposed: Candidate | None = None
        self.history: list[tuple[int, str, bool]] = []
        self.changes: list[tuple[int, str, bool]] = []
        self.calls = calls
        self.renderer = PatientRenderer(renderer)
        self.budget = Budget()
        self.target = {"type": "input_image", "image_url": png_data_url(image), "detail": "high"}
        self.digest = hashlib.sha256(image).hexdigest()
        self.best_so_far: str | None = None
        self.wrapper = WRAPPER
        self.closeup: list[dict[str, Any]] = []
        self.instructions = prompts.GENERATE_CHAIN + prompts.FAC_DOC
        self.astra_cap = ASTRA_MAX_OUTPUT
        self.tail_cap = ASTRA_MAX_OUTPUT
        self.tail = False
        self.detail_ready = False
        self.disputed = None
        self.patch_ratios: list[float] = []
        self.rewrite_usage = {}
        self.gate_estimate = worst_case(SOL, len(prompts.JUDGE_USER), 3, GATE_MAX_OUTPUT)
        self.end_reserve = 0.0
        self.gate_notes = ""
        self.plan = StagePlan(drafts=(), steps=())
        self.salt = 0
        self.background = photo_background(image)
        self.square = object_square(image)

    def wrap(self, raw: str, wrapper: str | None = None) -> str:
        return FACTORY_JS + normalize(raw, self.wrapper if wrapper is None else wrapper)

    def merge_call(self, request_id: int, parent: Candidate, child: Candidate) -> Call:
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        return self.module_call(request_id, SOL, "high", [
            {"type": "input_text", "text": "CURRENT version: close-ups from the judge's four front cameras (30 degrees left, 30 degrees right, from slightly below, from above), then its grid:"},
            *[image(v) for v in parent.views], image(parent.sides),
            {"type": "input_text", "text": "NEW version (its latest rewrite): the same views:"},
            *[image(v) for v in child.views], image(child.sides),
            {"type": "input_text", "text": prompts.MERGE_ROUND.format(current=parent.raw, new=child.raw)}])

    def checked(self, pool: ThreadPoolExecutor, winner: Candidate) -> Candidate:
        if not winner.raw or not winner.views:
            return winner
        views = [{"type": "input_image", "image_url": data_url(view), "detail": "high"} for view in winner.views]
        call = Call(CHECK_ID, SOL, prompts.CHECK_SYSTEM, [self.target, *views, {"type": "input_text", "text": prompts.CHECK_USER}],
                    SELECT_EFFORT, SELECT_MAX_OUTPUT, text=prompts.check_schema())
        reply = self.run_stage(pool, [call])[0]
        try:
            found = json.loads(reply.output_text) if reply is not None else {}
            faults, severity = [str(f) for f in found.get("faults", [])][:6], int(found.get("severity", 0))
        except (ValueError, TypeError, AttributeError):
            return winner
        if not faults or severity < CHECK_SEVERITY:
            return winner
        note = prompts.CHECK_NOTE.format(faults="\n".join(f"- {fault}" for fault in faults))
        child = self.modules(pool, [self.rewrite_call(CHECK_ID + 10, SOL, "high", winner, "", note)], ["checked"])[0]
        if child is None:
            return winner
        return self.select(pool, [child, winner], {winner.name}, 1, CHECK_ID + 20)[0]

    def merged_pick(self, pool: ThreadPoolExecutor, drafts: list[Candidate], picked: Candidate, offset: int = 0) -> Candidate:
        if len(drafts) < 2:
            return picked
        labels = [chr(65 + i) for i in range(len(drafts))]
        by = dict(zip(labels, drafts, strict=True))
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        content: list[dict[str, Any]] = [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup]
        for label, draft in by.items():
            content += [{"type": "input_text", "text": f"CANDIDATE {label} FRONT VIEWS:"}, image(draft.front),
                        {"type": "input_text", "text": f"CANDIDATE {label} GRID:"}, image(draft.sides)]
        content.append({"type": "input_text", "text": prompts.CRITIQUE_USER})
        reply = self.run_stage(pool, [Call(CRITIQUE_ID + offset, SOL, prompts.CRITIQUE_SYSTEM, content, "high", 16384,
                                           text=prompts.critique_schema(labels))])[0]
        try:
            critique = json.loads(reply.output_text) if reply is not None else None
            notes = {entry["label"]: entry for entry in critique["candidates"] if entry.get("label") in by}
            base = critique["base"] if critique.get("base") in by else labels[drafts.index(picked)]
        except (ValueError, TypeError, KeyError, AttributeError):
            return picked
        others = sorted((label for label in labels if label != base),
                        key=lambda label: -len(notes.get(label, {}).get("strengths", [])))[:self.plan.merge_others]
        notes.update(self.draft_notes_each(pool, by, [base, *others], offset))

        def block(label: str, role: str) -> str:
            note = notes.get(label, {})
            return (f"{role} MODULE (candidate {label})\nStrengths: " + "; ".join(note.get("strengths", [])) + "\nWeaknesses: "
                    + "; ".join(note.get("weaknesses", [])) + f"\n```javascript\n{by[label].raw}\n```")

        text = prompts.MERGE_PICK + "\n\n" + block(base, "BASE") + "".join("\n\n" + block(label, "OTHER") for label in others)
        model, effort = self.plan.merge_call
        cap = self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
        views: list[dict[str, Any]] = []
        for label, role in ((base, "BASE"), *((label, "OTHER") for label in others)):
            views += [{"type": "input_text", "text": f"{role} MODULE (candidate {label}) FRONT VIEWS:"}, image(by[label].front),
                      {"type": "input_text", "text": f"{role} MODULE (candidate {label}) GRID:"}, image(by[label].sides)]
        call = Call(CRITIQUE_ID + 10 + offset, model, self.instructions,
                    [{"type": "input_text", "text": text}, self.target, *self.closeup, *views], effort, cap)
        merged = self.modules(pool, [call], ["dm" if not offset else f"dm{offset // 20 + 1}"])[0]
        return merged if merged is not None else picked

    def tail_room(self, module: Candidate, spend: float = 0.0) -> tuple[int, int]:
        """(output cap the credits still allow for one edit by TAIL after `spend` more credits, output cap such an edit needs)."""
        from .budget import CHARS_PER_TOKEN, TOKENS_PER_IMAGE
        weights = PRICING["models"][TAIL]
        text = len(self.instructions) + len(module.raw) + len(prompts.REWRITE_PATCH) + 400
        left = (CREDIT_LIMIT * (1 - SAFETY) - self.end_reserve - self.budget.credits - spend
                - (text / CHARS_PER_TOKEN + 7 * TOKENS_PER_IMAGE) * weights["input_credits_per_token"])
        tilt = worst_case(SOL, len(lean.SYSTEM) + 4000, 5, LEAN_MAX_OUTPUT)
        after = max(2 * worst_case(SOL, len(prompts.JUDGE_USER), 3, GATE_MAX_OUTPUT), 2 * self.gate_estimate + tilt)
        cap = int((left - max(TAIL_MARGIN, after - 2000 * weights["output_credits_per_token"])) // weights["output_credits_per_token"])
        need = min(TAIL_NEED, int(len(module.raw) / MODULE_CHARS_PER_TOKEN) + TAIL_THINKING)
        return min(ASTRA_MAX_OUTPUT, cap), need

    def fit_rest(self, base: list[Step], index: int, module: Candidate) -> list[Step]:
        """The full rewrites left, then edits by TAIL. A full rewrite runs only while the credits of one such edit stay free after it.
        Where no such edit fits any more and none was made, the full rewrites go on as if there were no edits."""
        first = next((i for i, step in enumerate(base) if step.rewrites and step.rewrites[0][0] == TAIL), None)
        if first is None:
            return self.fit_full(base, index, module)
        if index == 5 and self.detail_ready and not self.tail:
            cap, need = self.tail_room(module)
            if cap >= need:
                self.tail = True
        if index < first and not self.tail:
            rest = self.fit_full(base[:first], index, module)
            if rest[0].rewrites:
                if index < TAIL_FIRST:
                    return rest + base[first:]
                from .budget import CHARS_PER_TOKEN, TOKENS_PER_IMAGE, call_credits
                model, effort = rest[0].rewrites[0]
                size = len(module.raw) / MODULE_CHARS_PER_TOKEN
                text = len(self.instructions) + len(module.raw) + len(prompts.REWRITE_PATCH) + 400
                reasoning = self.rewrite_usage.get((model, effort), EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT) // 8)
                spend = call_credits(model, int(text / CHARS_PER_TOKEN) + 7 * TOKENS_PER_IMAGE, int(reasoning + size)) + 2 * self.gate_estimate
                cap, need = self.tail_room(module, spend)
                if cap >= need:
                    return rest + base[first:]
        cap, need = self.tail_room(module)
        if cap < need and not self.tail:
            whole = list(base[:first]) + [replace(base[first - 1])] * (FULL_STEPS - first)
            rest = self.fit_full(whole, index, module) if index < FULL_STEPS else []
            return rest + [replace(x, rewrites=()) for x in base[max(index, FULL_STEPS):]]
        self.tail = True
        self.tail_cap = cap
        step = base[max(index, first)]
        return [step if cap >= need else replace(step, rewrites=()), *(replace(x, rewrites=()) for x in base[index + 1:])]

    def fit_full(self, base: list[Step], index: int, module: Candidate) -> list[Step]:
        rest = list(base[index:])
        chars = len(module.raw) * (1 + (MODULE_GROWTH - 1) * len(rest) / 9)
        size = chars / MODULE_CHARS_PER_TOKEN
        ratio = min(1.0, max(PATCH_FLOOR, sum(self.patch_ratios) / len(self.patch_ratios))) if self.patch_ratios else PATCH_PRIOR
        usable = CREDIT_LIMIT * (1 - SAFETY) - self.end_reserve
        text = int(len(self.instructions) + chars + len(prompts.REWRITE_PATCH) + 400)
        judge = worst_case(SOL, 4000, 9, SELECT_MAX_OUTPUT)

        def rewrite_cost(step: Step) -> float:
            model, effort = step.rewrites[0]
            from .budget import CHARS_PER_TOKEN, TOKENS_PER_IMAGE
            cap = self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
            reasoning = self.rewrite_usage.get((model, effort), cap // 4)
            other = (text - chars) / CHARS_PER_TOKEN + 7 * TOKENS_PER_IMAGE
            weights = PRICING["models"][model]
            return (weights["input_credits_per_token"] * (other + size)
                    + weights["output_credits_per_token"] * (reasoning + size * (ratio if step.patch else 1.0)))


        def fits() -> bool:
            spent = self.budget.credits
            for step in rest:
                if not step.rewrites:
                    continue
                model, effort = step.rewrites[0]
                cap = self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
                if spent + worst_case(model, text, 7, cap) > usable:
                    return False
                spent += rewrite_cost(step)
                if spent + 2 * judge > usable:
                    return False
                spent += 2 * self.gate_estimate
            return True

        xhigh = [i for i in range(len(rest) - 1, -1, -1) if rest[i].rewrites and rest[i].rewrites[0] == (SOL, "xhigh")]
        astra = [i for i in range(len(rest) - 1, -1, -1) if rest[i].rewrites and rest[i].rewrites[0][0] == ASTRA]

        for i in astra:
            if fits():
                return rest
            rest[i] = replace(rest[i], rewrites=((SOL, "xhigh"),))
        for i in range(len(rest) - 1, -1, -1):
            if fits():
                break
            rest[i] = replace(rest[i], rewrites=())
        return rest

    def draft_notes_each(self, pool: ThreadPoolExecutor, by: dict[str, Candidate], chosen: list[str], offset: int) -> dict[str, dict]:
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        calls = [Call(CRITIQUE_ID + offset + 1 + k, SOL, prompts.DRAFT_NOTES_SYSTEM,
                      [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup,
                       {"type": "input_text", "text": "CANDIDATE FRONT VIEWS:"}, image(by[label].front),
                       {"type": "input_text", "text": "CANDIDATE GRID:"}, image(by[label].sides),
                       {"type": "input_text", "text": prompts.DRAFT_NOTES_USER}],
                      "medium", SELECT_MAX_OUTPUT, text=prompts.DRAFT_NOTES_SCHEMA)
                 for k, label in enumerate(chosen)]
        found = {}
        for label, reply in zip(chosen, self.run_stage(pool, calls), strict=True):
            try:
                answer = json.loads(reply.output_text) if reply is not None else None
                found[label] = {"label": label, "strengths": [str(x) for x in answer["strengths"]][:6],
                                "weaknesses": [str(x) for x in answer["weaknesses"]][:6]}
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
        return found

    def judge_pick(self, pool: ThreadPoolExecutor, parent: Candidate, child: Candidate, request_id: int, index: int = 0,
                   views: int = 2) -> bool:
        if len(parent.shots) < 2 or len(child.shots) < 2:
            return False
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        asks = ((parent.shots[0], child.shots[0], "slightly left of the front", True),
                (child.shots[1], parent.shots[1], "slightly right of the front", False))[:views]
        calls = [Call(request_id + offset, SOL, prompts.JUDGE_SYSTEM, [
            {"type": "input_text", "text": "Reference image (target object):"}, self.target,
            {"type": "input_text", "text": "3D model 1:"}, image(first),
            {"type": "input_text", "text": "3D model 2:"}, image(second),
            {"type": "input_text", "text": prompts.JUDGE_USER.format(angle_desc=angle)}], GATE_EFFORT, GATE_MAX_OUTPUT,
            text=prompts.judge_schema()) for offset, (first, second, angle, _) in enumerate(asks)]
        if child.from_prefix:
            if len(calls) != 2 or self.renderer.over(CHAIN_ROOM + OPTIONAL_ROOM):
                return False
            # Preserve the entire tilt choice for either model. Skip optional edits on these modules.
            try:
                with self.renderer.reserving(CHAIN_ROOM + OPTIONAL_ROOM):
                    for item in (parent, child):
                        if not item.raw or stretches_whole_object(item.raw):
                            return False
                        wrapped = self.wrap(item.raw, chain_wrapper(self.plan.fill, True))
                        level = lean.at_angle(wrapped, 0)
                        if level is None or lean.angles(self.renderer.render(level, LEAN_SIZE_VIEW)):
                            return False
            except RenderRejected:
                return False
            for cap in (GATE_MAX_OUTPUT, 2048):
                estimates = [worst_case(c.model, len(c.instructions) + sum(len(t.get("text", "")) for t in c.content),
                                        sum(t["type"] == "input_image" for t in c.content), cap) for c in calls]
                if self.budget.allows(estimates):
                    calls = [replace(c, max_output_tokens=cap) for c in calls]
                    break
            else:
                return False
        gaps = []
        penalties = []
        notes = []
        for (_, _, angle, parent_first), reply in zip(asks, self.run_stage(pool, calls), strict=True):
            try:
                answer = json.loads(reply.output_text) if reply is not None else None
                one, two = float(answer["penalty_1"]), float(answer["penalty_2"])
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            penalties.append((one, two) if parent_first else (two, one))
            gaps.append(one - two if parent_first else two - one)
            notes.append((f"from {angle}", parent_first, str(answer.get("issues", ""))))
        if child.from_prefix:
            return len(gaps) == 2 and all(math.isfinite(v) and 0 <= v <= 10 for pair in penalties for v in pair) and min(gaps) >= 0 and sum(gaps) > 0
        if not self.tail and len(gaps) == 2 and all(math.isfinite(v) for v in gaps):
            choices = [(v > 0) - (v < 0) for v in gaps]
            self.disputed = request_id if choices[0] != choices[1] else None
        late = index >= (len(self.plan.steps) if self.tail else FULL_STEPS)
        kept = bool(gaps) and sum(gaps) / len(gaps) >= (0.0 if late else -JUDGE_DRAW)
        if late and len(gaps) == 2 and min(gaps) < -0.5:
            kept = False
        if (late and not kept and len(gaps) == 2
                and sum(gaps) == 0 and min(gaps) < 0):
            self.last_opposed = child
        if index == 4 and not self.tail and len(penalties) == 2:
            # Change to local edits if both views show only small faults and one is better.
            scores = [pair[int(kept)] for pair in penalties]
            self.detail_ready = all(0 <= x <= 3 for x in scores) and sum(scores) < 6
        child.prefer_parent = kept and index >= 5 and sum(gaps) < 0
        self.gate_notes = gate_notes(notes, kept)
        return kept

    def fits(self, call: Call) -> bool:
        text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
        images = sum(1 for c in call.content if c["type"] == "input_image")
        if call.request_id == LEAN_ID:
            images = max(images, 1 + len(lean.MID_ANGLES), 1 + len(lean.LOW_ANGLES))
        return self.budget.allows([worst_case(call.model, text_chars, images, call.max_output_tokens)])

    def run_stage(self, pool: ThreadPoolExecutor, calls: list[Call]) -> list[Response | None]:
        admitted: list[Call | None] = []
        for call in calls:
            text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
            images = sum(1 for c in call.content if c["type"] == "input_image")
            if call.request_id == LEAN_ID:
                images = max(images, 1 + len(lean.MID_ANGLES), 1 + len(lean.LOW_ANGLES))
            text_chars += call.source_padding
            call.estimate = worst_case(call.model, text_chars, images, call.max_output_tokens)
            from .budget import RESERVE_OUTPUT, CHARS_PER_TOKEN, TOKENS_PER_IMAGE, call_credits
            cap = call.max_output_tokens
            planned = RESERVE_OUTPUT.get((call.model, cap), cap)
            tokens = int(text_chars / CHARS_PER_TOKEN) + images * TOKENS_PER_IMAGE
            full = call_credits(call.model, tokens, cap)
            if self.budget.reserve(full):
                call.estimate = full
            elif planned < cap and self.budget.reserve(call.estimate):
                call.max_output_tokens = planned
            else:
                admitted.append(None)
                continue
            if REWRITE_BASE <= call.request_id < REPAIR_OFFSET:
                self.last_opposed = None
            admitted.append(call)
        futures = [pool.submit(self._dispatch, call) if call is not None else None for call in admitted]
        replies = [future.result() if future is not None else None for future in futures]
        for call, reply in zip(admitted, replies, strict=True):
            if call is not None and reply is not None and reply.status == "completed":
                self.track_usage(call, reply.usage)
        return replies

    def track_usage(self, call: Call, usage: object) -> None:
        from .budget import call_credits
        inp = getattr(usage, "input_tokens", 0)
        out = getattr(usage, "output_tokens", 0)
        if not inp or not out:
            return
        if SELECT_ID <= call.request_id < CRITIQUE_ID:
            self.gate_estimate = call_credits(call.model, inp, out)
        elif REWRITE_BASE <= call.request_id < REPAIR_OFFSET:
            reasoning = getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", 0) or 0
            self.rewrite_usage[call.model, call.effort] = reasoning

    def _dispatch(self, call: Call) -> Response | None:
        usage = None
        params: dict[str, Any] = {
            "model": call.model,
            "store": False,
            "service_tier": "default",
            "reasoning": {"effort": call.effort},
            "max_output_tokens": call.max_output_tokens,
            "instructions": call.instructions,
            "input": cast(ResponseInputParam, [{"role": "user", "content": call.content}]),
        }
        if call.text is not None:
            params["text"] = call.text
        try:
            result = self._create(call.request_id, params)
            usage = result.usage
            if usage is None:
                raise CallFailed(f"call {call.request_id}: reply without usage")
            if result.status == "completed":
                return result
            if (call.recover_blocks and result.status == "incomplete"
                    and getattr(result.incomplete_details, "reason", None) == "max_output_tokens"
                    and usage.output_tokens == call.max_output_tokens):
                return result
            return None
        except APIConnectionError as error:
            if getattr(error.__cause__, "code", None) == "capture_failed":
                return None
            raise
        except APIError as error:
            raise CallFailed(f"call {call.request_id}: {error}") from error
        except ValueError as error:
            if not any(sign in str(error).lower() for sign in CREDENTIAL_SIGNS):
                raise
            raise CallFailed(f"call {call.request_id}: {error}") from error
        finally:
            self.budget.settle(call.estimate, call.model, usage)

    def _create(self, request_id: int, params: dict[str, Any]) -> Response:
        waits = iter(OVERLOAD_WAITS)
        for attempt in range(JOIN_ATTEMPTS + len(OVERLOAD_WAITS)):
            try:
                return self.calls.create(request_id=request_id + self.salt, **params)
            except APITimeoutError:
                if attempt == JOIN_ATTEMPTS - 1:
                    raise
            except APIError as error:
                wait = next(waits, None)
                if wait is None or not any(sign in str(error) for sign in OVERLOADED):
                    raise
                time.sleep(wait)
        raise AssertionError("unreachable")

    def module_call(self, request_id: int, model: str, effort: str, extra: list[dict[str, Any]],
                    start: str = "plain") -> Call:
        target = prompts.TARGET_INVENTORY if start == "inventory" else prompts.TARGET_PROPORTIONS if start == "proportions" else prompts.TARGET
        content = [{"type": "input_text", "text": target}, self.target, *self.closeup, *extra]
        cap = (self.tail_cap if model == TAIL else self.astra_cap if model == ASTRA
               else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT))
        return Call(request_id, model, self.instructions, content, effort, cap)

    def rewrite_call(self, request_id: int, model: str, effort: str, parent: Candidate, focus: str = "", extra: str = "",
                     patch_edit: bool = False) -> Call:
        painted = len(parent.paints) == len(parent.views) and bool(parent.paints)
        shown = parent.paints if painted else parent.views
        try:
            shown = [side_by_side(self.square, view) for view in shown]
            paired = True
        except Exception:
            paired = False
        views = [{"type": "input_image", "image_url": data_url(view), "detail": "high"} for view in shown]
        note = (" These four close-ups are drawn on the photo's own background colour so that tones and pale parts compare "
                "directly with the photo; the judge's first stage shows the same views on white.") if painted else ""
        call = self.module_call(request_id, model, effort, [
            {"type": "input_text", "text": "Current module, in order: 30 degrees left, 30 degrees right, from slightly below, from above; then the second-stage grid." + note
             + (" In each of the four close-ups the target photo, cropped to the object, is on the left and the module from that camera is on "
                "the right at the same size, so compare them part by part." if paired else "")},
            *views,
            {"type": "input_image", "image_url": data_url(parent.sides), "detail": "high"},
            {"type": "input_text", "text": prompts.rewrite_template("patch" if patch_edit else "full", self.plan.keep_dark).format(
                source=parent.raw, focus=prompts.REWRITE_FOCUS[focus] + extra)},
        ])
        if patch_edit:
            call.instructions = prompts.patch_instructions(self.instructions)
            call.recover_blocks = model == TAIL
            if model == TAIL and not getattr(self, "insets_seen", False):
                self.insets_seen = True
                if self.disputed != SELECT_ID + request_id // 10 - 10:
                    return call
                try:
                    from .images import texture_regions
                    if self.renderer.over(CHAIN_ROOM + OPTIONAL_ROOM):
                        return call
                    level = lean.at_angle(self.wrap(parent.raw, chain_wrapper(self.plan.fill, True)), 0)
                    if level is None:
                        return call
                    with self.renderer.reserving(CHAIN_ROOM + OPTIONAL_ROOM):
                        if lean.angles(self.renderer.render(level, LEAN_SIZE_VIEW)):
                            return call
                    regions = texture_regions(self.square)
                    if regions is not None:
                        inset, centres = regions
                        hint = ("Magnified reference details, left to right, centred at " + centres +
                                " in the square reference crop. Compare these areas with the full views. "
                                "If a distinctive feature has been simplified, recover its exact contours, spacing, "
                                "and attachment to the surface. Preserve details that already match. "
                                "Ignore crop edges, cast shadows and reflections. Prioritize visible shape errors first.")
                        more = [{"type": "input_text", "text": hint},
                                {"type": "input_image", "image_url": data_url(inset), "detail": "high"}]
                        candidate = replace(call, content=[*call.content[:-1], *more, call.content[-1]])
                        extra_cost = worst_case(TAIL, len(hint), 1, 0)
                        if self.fits(candidate) and self.tail_room(parent, extra_cost)[0] >= self.tail_room(parent)[1]:
                            return candidate
                except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable):
                    raise
                except Exception:
                    pass
        return call

    def render_module(self, name: str, source: str, raw: str = "") -> Candidate | tuple[str, str]:
        try:
            front = self.renderer.render(source, FRONT_JUDGE)
            views = zoomed_views(front)
            grid = to_jpeg(self.renderer.render(source, GRID_VIEW))
        except RenderRejected as rejection:
            return source, rejection.detail_json
        candidate = Candidate(name, source, view_sheet(views), grid, raw, views)
        if self.background and not self.renderer.over(CHAIN_ROOM + 6):
            try:
                painted = self.renderer.render(source, replace(FRONT_JUDGE, bg_color=self.background))
                candidate.paints = zoomed_views(front, paint=painted)
            except Exception:
                candidate.paints = []
        candidate.shots = judge_shots(front)[:2]
        return candidate

    def modules(self, pool: ThreadPoolExecutor, calls: list[Call], names: list[str],
                bases: dict[int, str] | None = None) -> list[Candidate | None]:
        results: list[Candidate | None] = [None] * len(calls)
        rejected: list[tuple[int, str, str]] = []
        visible: dict[int, int] = {}
        for index, reply in enumerate(self.run_stage(pool, calls)):
            partial = reply is not None and reply.status == "incomplete"
            if partial and (bases is None or index not in bases or not calls[index].recover_blocks):
                continue
            if reply is not None and bases is not None and index in bases:
                if partial:
                    if not patch.blocks(reply.output_text) or self.renderer.over(CHAIN_ROOM + OPTIONAL_ROOM):
                        continue
                applied = patch.apply(bases[index], reply.output_text, extract_source)
                if partial and (applied.skipped or applied.full or not applied.applied or applied.code == bases[index]):
                    continue
                raw = applied.code if applied.code is not None and _EXPORT.search(applied.code) else None
                if raw is not None:
                    self.patch_ratios.append(1.0 if applied.full else _visible_tokens(reply) / max(1.0, len(bases[index]) / MODULE_CHARS_PER_TOKEN))
            else:
                raw = extract_source(reply.output_text) if reply is not None else None
            if raw is None:
                continue
            outcome = self.render_module(names[index], self.wrap(raw), raw)
            if isinstance(outcome, Candidate):
                outcome.from_prefix = partial
                outcome.notes = "" if partial else reply.output_text.split("```")[0].strip()[:2000]
                results[index] = outcome
            elif not partial:
                rejected.append((index, raw, outcome[1]))
                visible[index] = _visible_tokens(reply)
        if self.renderer.over(CHAIN_ROOM):
            rejected = []
        repairs = [
            self.module_call(calls[index].request_id + REPAIR_OFFSET, SOL, calls[index].effort, [
                {"type": "input_text", "text": prompts.REPAIR.format(errors=library_lines_removed(errors), source=raw)}])
            for index, raw, errors in rejected
        ]
        for (index, raw, _), repair in zip(rejected, repairs, strict=True):
            repair.source_padding = max(0, int(visible[index] * MODULE_CHARS_PER_TOKEN) - len(raw))
        for (index, _, _), reply in zip(rejected, self.run_stage(pool, repairs), strict=True):
            raw = extract_source(reply.output_text) if reply is not None else None
            if raw is not None:
                outcome = self.render_module(names[index], self.wrap(raw), raw)
                if isinstance(outcome, Candidate):
                    results[index] = outcome
        return results

    @staticmethod
    def parse_judgement(labels: dict[str, Candidate], replies: list[Response | None]) -> dict[str, Judgement]:
        scores: dict[str, list[float]] = {}
        fixes: dict[str, list[str]] = {}
        for reply in replies:
            if reply is None:
                continue
            try:
                entries = json.loads(reply.output_text)["candidates"]
            except (ValueError, KeyError, TypeError):
                continue
            seen = set()
            for entry in entries:
                label = entry.get("label")
                if label not in labels or label in seen:
                    continue
                seen.add(label)
                penalties = [entry[k] for k in ("front_left", "front_right", "front_below", "front_above")]
                score = sum(min(10, max(0, int(p))) for p in penalties) / 4
                if int(entry["garbage_sides"]) >= 3:
                    score += GARBAGE_PENALTY
                if "grid" in entry:
                    score += GRID_WEIGHT * min(10, max(0, int(entry["grid"])))
                scores.setdefault(label, []).append(score)
                fixes.setdefault(label, []).extend(str(f) for f in entry.get("fixes", [])[:6])
        return {
            labels[label].name: Judgement(sum(values) / len(values), list(dict.fromkeys(fixes[label]))[:8])
            for label, values in scores.items()
        }

    def scores(self, pool: ThreadPoolExecutor, candidates: list[Candidate], request_id: int,
               instructions: str = prompts.SELECT_CLOSE) -> dict[str, Judgement]:
        ordered = candidates.copy()
        random.Random(f"{self.seed}:{self.digest}:{request_id}").shuffle(ordered)
        labels = {chr(65 + i): candidate for i, candidate in enumerate(ordered)}
        maps = [labels, labels]
        sequences = [list(labels), list(reversed(labels))]
        calls = []
        for offset, (labels, order) in enumerate(zip(maps, sequences, strict=True)):
            content: list[dict[str, Any]] = [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup]
            for label in order:
                content += [
                    {"type": "input_text", "text": f"CANDIDATE {label} FRONT VIEWS:"},
                    {"type": "input_image", "image_url": data_url(labels[label].front), "detail": "high"},
                    {"type": "input_text", "text": f"CANDIDATE {label} GRID:"},
                    {"type": "input_image", "image_url": data_url(labels[label].sides), "detail": "high"},
                ]
            calls.append(Call(request_id + offset, SOL, instructions, content, SELECT_EFFORT, SELECT_MAX_OUTPUT,
                              text=prompts.select_close_schema(list(labels))))
        replies = self.run_stage(pool, calls)
        judgements = self.parse_judgement(maps[0], replies)
        for candidate in candidates:
            if candidate.name in judgements:
                candidate.fixes = judgements[candidate.name].fixes
        return judgements

    def select(self, pool: ThreadPoolExecutor, candidates: list[Candidate], parents: set[str], keep: int,
               request_id: int) -> list[Candidate]:
        if len(candidates) <= keep:
            return candidates
        judgements = self.scores(pool, candidates, request_id)
        if not judgements and parents:
            return ([c for c in candidates if c.name in parents] + [c for c in candidates if c.name not in parents])[:keep]

        def rank(item: tuple[int, Candidate]) -> tuple[float, int]:
            index, candidate = item
            judgement = judgements.get(candidate.name)
            score = judgement.score if judgement else 99.0
            return (score + (PARENT_MARGIN if candidate.name in parents else 0.0), index)

        return [candidate for _, candidate in sorted(enumerate(candidates), key=rank)[:keep]]


    def read_text(self, pool: ThreadPoolExecutor) -> str:
        """Text read-out: one Sol call that transcribes the photo's visible text; the block appended to the module-writing
        system text, or "" when there is none or the reply cannot be read."""
        content = [{"type": "input_text", "text": prompts.TR_USER}, self.target, *self.closeup]
        call = Call(TEXT_READ_ID, SOL, prompts.TR_SYSTEM, content, "high", 16384, text=prompts.tr_schema())
        try:
            reply = self.run_stage(pool, [call])[0]
            items = json.loads(reply.output_text)["texts"] if reply is not None else []
        except (ValueError, TypeError, KeyError, AttributeError):
            return ""
        agreed = None
        if any(readable(item.get("text", "")) for item in items[:12]):
            check = Call(TEXT_CHECK_ID, SOL, prompts.TR_SYSTEM, content, "max", 16384, text=prompts.tr_schema())
            try:
                second = self.run_stage(pool, [check])[0]
                agreed = {text_key(c.get("text", "")) for c in json.loads(second.output_text)["texts"]} if second is not None else None
            except (ValueError, TypeError, KeyError, AttributeError):
                agreed = None
        lines = []
        for item in items[:12]:
            text = str(item.get("text", "")).strip()
            if agreed is not None and text_key(text) not in agreed:
                continue
            if readable(text):
                lines.append(f'- "{text}" on {item.get("where", "")}; colour: {item.get("colour", "")}; style: '
                             f'{item.get("style", "")}; size: {item.get("size", "")}')
        if not lines:
            return ""
        return ("\n\nVISIBLE TEXT IN THE PHOTO (read once from the photo, letter by letter): reproduce every item below exactly as "
                "written here, letter by letter (keep unusual spellings), in the same place, colour, style and size, and keep all "
                "of it in every version of the module; never drop text that another version had.\n" + "\n".join(lines))

    def run_stages(self, plan: StagePlan) -> str:
        self.plan = plan
        self.renderer.cap = plan.render_cap
        self.wrapper = chain_wrapper(plan.fill)
        self.end_reserve = 0.0
        closeup = object_closeup(self.image)
        if closeup is not None:
            self.closeup = [{"type": "input_image", "image_url": data_url(closeup), "detail": "high"}]
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="miner404") as pool:
            block = self.read_text(pool)
            if block:
                self.instructions = self.instructions + block
            routed = list(plan.steps)
            calls = [self.module_call(DRAFT_ID + i, draft.model, draft.effort, [], draft.start)
                     for i, draft in enumerate(plan.drafts)]
            names = [f"d{i}" for i in range(len(calls))]
            survivors = [c for c in self.modules(pool, calls, names) if c is not None]
            if not survivors:
                calls = [self.module_call(REDRAFT_ID + i, SOL, "high", [], draft.start)
                         for i, draft in enumerate([*plan.drafts, *(replace(plan.drafts[0], start=s) for s in ("plain", "proportions"))][:3])]
                survivors = [c for c in self.modules(pool, calls, [f"e{i}" for i in range(len(calls))]) if c is not None]
            if not survivors:
                return fallback_module(self.image)
            self.best_so_far = survivors[0].source
            drafts = survivors
            survivors = self.drafts_kept(pool, survivors, plan)
            survivors = [self.merged_pick(pool, drafts, survivors[0]), *survivors[1:]]
            for round_index in range(1, plan.merge_rounds):
                merged = survivors[0]
                survivors[0] = self.merged_pick(pool, [merged, *drafts], merged, 20 * round_index)
            self.best_so_far = survivors[0].source
            steps = list(routed)
            survivors = self.run_steps(pool, survivors, routed, steps, 0, len(steps))
            from .budget import CALL_LIMIT as _XS_CALLS
            for _k in range(0 if self.tail else XS_MAX):
                if self.renderer.over(CHAIN_ROOM) or self.budget.calls + 6 > _XS_CALLS:
                    break
                _x = replace(routed[-1], rewrites=((SOL, "high"),), fallback=None, patch=False)
                if self.fit_rest([_x], 0, survivors[0])[0].rewrites != ((SOL, "high"),):
                    break
                survivors = self.advance(pool, survivors, _x, FULL_STEPS + _k)
                self.best_so_far = survivors[0].source
            original = survivors[0]
            survivors = [self.terminal_choice(candidate, plan) for candidate in survivors]
            if len(survivors) == 1 and survivors[0] is original and not original.prefer_parent:
                survivors[0] = self.optional_choice(original, plan)
            self.best_so_far = survivors[0].source
            winner = self.select(pool, survivors, set(), 1, FINAL_SELECT_ID)[0]
            winner = self.unstretched(pool, winner)
            self.best_so_far = winner.source
            return self.shipped(winner, plan)

    def run_steps(self, pool: ThreadPoolExecutor, survivors: list[Candidate], routed: list[Step], steps: list[Step],
                  start: int, stop: int) -> list[Candidate]:
        plan = self.plan
        for index in range(start, stop):
            if self.renderer.over(CHAIN_ROOM):
                break
            if index:
                steps[index:] = self.fit_rest(list(routed), index, survivors[0])
            step = steps[index]
            if not step.rewrites:
                break
            survivors = self.advance(pool, survivors, step, index)
            self.best_so_far = survivors[0].source
        return survivors

    def unstretched(self, pool: ThreadPoolExecutor, winner: Candidate) -> Candidate:
        """The chosen module without a non-uniform scale on the whole object, its look unchanged: up to two rewrites that move
        the proportions into the numbers defining the parts, else the latest module of its lineage without one."""
        if not stretches_whole_object(winner.raw):
            return winner
        for request_id, text in ((9790, 'In this step change only how the proportions are made. The module scales the whole object, or the group that holds it, by different amounts along different axes. Remove that scale and build the same proportions into the parts by changing the numbers that define them: the size arguments of each geometry (widths, heights, depths, radii, lengths), the points of profiles, shapes and paths, and the positions of the parts. Do not move the stretch into another scale: no scale.set, scale.x, scale.y, scale.z or geometry.scale with different values along different axes for this. Keep every other part, color and material as it is.'), (9791, "This step has one job. The module stretches the whole object, or the group that holds all of it, with a scale that differs between the axes (a scale.set with unequal values, or a scale.x, scale.y or scale.z set on that object). Remove that scale and give the object the same final proportions through the parts themselves:\n1. Work out the factor the stretch applies along X, along Y and along Z.\n2. Change every part's own size parameters by those factors: widths, heights and depths, radii and lengths, profile and path points, extrusion depths.\n3. Move every part by the same factors: multiply each position along X, Y and Z, nested groups and instances included.\n4. For a rotated part, apply the factors along the object's axes, not along the part's own axes.\n5. Use no scale call with different values along different axes for this, on any object or geometry.\nThen check the renders against the target: the overall width, height and depth must match it as before. Keep every color, material, texture, count and detail, and the structure of the code, exactly as they are; change only the numbers this needs.")):
            call = self.rewrite_call(request_id, SOL, "xhigh", winner, "", " " + text)
            text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
            images = sum(1 for c in call.content if c["type"] == "input_image")
            if not self.budget.allows([worst_case(call.model, text_chars, images, call.max_output_tokens)], keep_calls=2):
                break
            fixed = self.modules(pool, [call], [f"fx{request_id}"])[0]
            if fixed is not None and not stretches_whole_object(fixed.raw) and _nonuniform_scales(fixed.raw) <= _nonuniform_scales(winner.raw):
                fixed.parent = winner.parent
                return fixed
        clean = winner.parent
        while clean is not None and stretches_whole_object(clean.raw):
            clean = clean.parent
        return clean if clean is not None else winner

    def optional_choice(self, winner: Candidate, plan: StagePlan) -> Candidate:
        other = self.last_opposed
        if other is None or other.parent is not winner or self.renderer.over(CHAIN_ROOM):
            return winner
        try:
            if any(not x.raw or stretches_whole_object(x.raw) or len(x.shots) < 2 for x in (winner, other)):
                return winner
            wrapper = chain_wrapper(plan.fill, True)
            with self.renderer.reserving(OPTIONAL_ROOM):
                for candidate in (winner, other):
                    level = lean.at_angle(self.wrap(candidate.raw, wrapper), 0)
                    if level is None or lean.angles(self.renderer.render(level, LEAN_SIZE_VIEW)):
                        return winner
            return other
        except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable):
            raise
        except Exception:
            return winner

    def terminal_choice(self, winner: Candidate, plan: StagePlan) -> Candidate:
        parent = winner.final_choice()
        if parent is winner or self.renderer.over(CHAIN_ROOM):
            return winner
        try:
            wrapper = chain_wrapper(plan.fill, True)
            with self.renderer.reserving(OPTIONAL_ROOM):
                for candidate in (winner, parent):
                    level = lean.at_angle(self.wrap(candidate.raw, wrapper), 0)
                    if level is None or lean.angles(self.renderer.render(level, LEAN_SIZE_VIEW)):
                        return winner
        except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable):
            raise
        except Exception:
            return winner
        return parent

    def quick(self, winner: Candidate) -> Candidate | None:
        """The latest module of the winner's lineage that never missed the 5,000 ms execution limit (the official render
        rejects such a module) and does not stretch the whole object unless the winner does; None when there is none."""
        stretched = stretches_whole_object(winner.raw)
        candidate: Candidate | None = winner
        while candidate is not None and (self.renderer.missed(candidate.source)
                                         or (not stretched and stretches_whole_object(candidate.raw))):
            candidate = candidate.parent
        return candidate

    def timed(self, source: str) -> bool:
        """True when the source passes RECHECKS more front renders without missing the execution limit."""
        for _ in range(RECHECKS):
            if self.renderer.missed(source):
                return False
            try:
                with self.renderer.reserving(OPTIONAL_ROOM):
                    self.renderer.render(source, FRONT_JUDGE)
            except RenderRejected:
                pass
            except Exception:
                break
        return not self.renderer.missed(source)

    def shipped(self, winner: Candidate, plan: StagePlan) -> str:
        """The module to ship: the fitted form of the latest module of the winner's lineage that never missed the
        5,000 ms execution limit, checked with extra front renders (a module near the limit is retried and passes during the
        chain, then fails the official render). At most FALLBACKS earlier modules are tried; the winner when none passes."""
        candidate = self.quick(winner)
        for _ in range(FALLBACKS):
            if candidate is None:
                break
            self.best_so_far = candidate.source
            with self.renderer.reserving(OPTIONAL_ROOM):
                source = self.fitted_last(candidate, plan)
            if self.timed(source):
                return self.angled(source)
            if source != candidate.source and self.timed(candidate.source):
                return candidate.source
            candidate = self.quick(candidate.parent) if candidate.parent is not None else None
        self.best_so_far = winner.source
        with self.renderer.reserving(OPTIONAL_ROOM):
            return self.fitted_last(winner, plan)

    def angled(self, source: str) -> str:
        """A low object at the tilt whose level front outline matches the photo best (15, 22 or 30 degrees); the
        source as it is when 15 stays best, the photo outline is unusable, or the turned module fails a render."""
        try:
            with self.renderer.reserving(OPTIONAL_ROOM):
                best, _ = angle.best_angle(self.image, source, lambda s: self.renderer.render(s, LEVEL_VIEW))
            if best == angle.DEFAULT:
                return source
            turned = angle.with_angle(source, best)
            return turned if self.timed(turned) else source
        except (ExchangePending, WitnessError, RenderUnavailable):
            raise
        except Exception:
            return source

    def fitted_last(self, winner: Candidate, plan: StagePlan) -> str:
        if not winner.raw:
            return winner.source
        wrapper = chain_wrapper(plan.fill, True)
        source = self.wrap(winner.raw, wrapper)
        try:
            self.renderer.render(source, FRONT_JUDGE)
        except RenderRejected:
            return winner.source
        return source

    def drafts_kept(self, pool: ThreadPoolExecutor, drafts: list[Candidate], plan: StagePlan) -> list[Candidate]:
        ordered = self.select(pool, drafts, set(), len(drafts) - 1 if len(drafts) > plan.draft_keep else plan.draft_keep, SELECT_ID)
        if len(drafts) <= plan.draft_keep:
            return ordered
        kept, starts = [], set()


        named = [draft.start for draft in plan.drafts] + ["plain", "proportions"]
        for draft in ordered:
            number = int(draft.name[1:])
            start = named[number] if number < len(named) else draft.name
            if start not in starts:
                starts.add(start)
                kept.append(draft)
        kept += [draft for draft in ordered if draft not in kept]
        return kept[:plan.draft_keep]

    def advance(self, pool: ThreadPoolExecutor, survivors: list[Candidate], step: Step, index: int) -> list[Candidate]:
        select_id = SELECT_ID + 10 * (index + 1)
        calls, names, owners = [], [], []
        bases: dict[int, str] = {}
        for position, parent in enumerate(survivors):
            focus = step.focus[position % len(step.focus)] if step.focus else ""
            for number, (model, effort) in enumerate(step.rewrites):
                request_id = REWRITE_BASE * (index + 1) + 10 * position + number
                extra = (self.gate_notes if "gate" in step.info else "") + step.nudge
                call = self.rewrite_call(request_id, model, effort, parent, focus, extra, step.patch)
                if step.fallback and not self.fits(call):
                    if step.fallback == (SOL, "high"):
                        continue
                    call = self.rewrite_call(request_id, *step.fallback, parent, focus, extra, step.patch)
                if step.patch:
                    bases[len(calls)] = parent.raw
                calls.append(call)
                names.append(f"r{index}.{position}.{number}")
                owners.append(position)
        children = self.modules(pool, calls, names, bases if step.patch else None)
        for owner, child in zip(owners, children, strict=True):
            if child is not None:
                child.parent = survivors[owner]
        kept = list(survivors)
        for owner, child in zip(owners, children, strict=True):
            if child is not None:
                if self.judge_pick(pool, survivors[owner], child, select_id + 2 * owner, index, step.gate_views):
                    kept[owner] = child
                self.history.append((index, child.notes, kept[owner] is child))
                self.changes.append((index, code_changes(survivors[owner].raw, child.raw), kept[owner] is child))
        return kept

    @staticmethod
    def best(candidates: list[Candidate], judgements: dict[str, Judgement]) -> Candidate:
        def key(item: tuple[int, Candidate]) -> tuple[float, int]:
            index, candidate = item
            judgement = judgements.get(candidate.name)
            return (judgement.score if judgement else 99.0, index)

        return min(enumerate(candidates), key=key)[1]


def lean_pick(pipeline: Pipeline, source: str | None, image: bytes) -> str | None:
    """lp: a low or mid-height object at the tilt one model call finds closest to the photo (lean.py); the module as it is when the
    object is flat, tall or long and thin, the call does not fit, or anything fails."""
    try:
        level = lean.at_angle(source, 0) if source else None
        if level is None:
            return source
        options = lean.angles(pipeline.renderer.render(level, LEAN_SIZE_VIEW))
        if not options:
            return source
        if pipeline.renderer.over(len(options) + int(0 in options)):
            return source
        options = lean.order(source, options)
        modules = {a: lean.at_angle(source, a) for a in options}
        sheets = [pipeline.renderer.render(modules[a], LEAN_VIEW) for a in options]

        top = 15 if 0 in options and lean.same(pipeline.renderer.render(source, LEAN_VIEW), sheets[options.index(0)]) else 30
        ask = Call(LEAN_ID, SOL, lean.SYSTEM, lean.content(image, sheets), "high", LEAN_MAX_OUTPUT, text=lean.schema(len(options)))
        if not pipeline.fits(ask):
            ask = replace(ask, max_output_tokens=2048)
            if not pipeline.fits(ask):
                return source
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="miner404") as pool:
            reply = pipeline.run_stage(pool, [ask])[0]
        if reply is None:
            return source
        picked = modules[pitch_view.choose(lean, reply.output_text, options, top)]
        pipeline.renderer.render(picked, FRONT_JUDGE)
        return picked
    except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable):
        raise
    except Exception:
        return source


def run(image: bytes, seed: int, calls: ModelCalls, renderer: Renderer, plan: StagePlan) -> str | None:
    pipeline = Pipeline(image, seed, calls, renderer)
    try:
        source = pipeline.run_stages(plan)
    except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable):
        raise
    except Exception:
        return pipeline.best_so_far or fallback_module(image)
    source = add_mid_tilt(source, image, lambda untilted: pipeline.renderer.render(untilted, MID_TILT_VIEW),
                        (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable))
    return lean_pick(pipeline, source, image)


MODULE_GROWTH = 1.15


from .budget import CHARS_PER_TOKEN as MODULE_CHARS_PER_TOKEN
PATCH_FLOOR = 0.4
PATCH_PRIOR = 0.6


def judge_shots(front: bytes) -> list[bytes]:
    image = Image.open(io.BytesIO(front)).convert("RGB")
    width, height = image.size
    shots = []
    for x, y in ((0, 0), (width // 2, 0), (0, height // 2), (width // 2, height // 2)):
        buffer = io.BytesIO()
        image.crop((x, y, x + width // 2, y + height // 2)).save(buffer, "PNG")
        shots.append(buffer.getvalue())
    return shots


def gate_notes(asks: list[tuple[str, bool, str]], kept_child: bool) -> str:
    other = "the version before it" if kept_child else "a rewrite the judge rejected"
    lines = []
    for where, parent_first, issues in asks:
        issues = issues.strip()
        if not issues:
            continue
        current = 1 if parent_first != kept_child else 2
        lines.append(f"- {where}: Model {current} is the current module, Model {3 - current} is {other}. {issues[:900]}")
    return prompts.GATE_NOTES.format(notes="\n".join(lines)) if lines else ""


def _visible_tokens(reply: object) -> int:
    usage = getattr(reply, "usage", None)
    if usage is None:
        return 0
    get = (lambda obj, key: obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None))
    out = get(usage, "output_tokens") or 0
    details = get(usage, "output_tokens_details")
    reasoning = (get(details, "reasoning_tokens") or 0) if details is not None else 0
    return max(0, int(out) - int(reasoning))


def code_changes(old: str, new: str, limit: int = 10) -> str:
    lines = [line for line in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
             if line[:1] in "+-" and not line.startswith(("+++", "---")) and line[1:].strip()]
    shown = [f"  {line[0]} {line[1:].strip()[:110]}" for line in lines[:limit]]
    if len(lines) > limit:
        shown.append(f"  ... and {len(lines) - limit} more changed lines")
    return "\n".join(shown) if shown else "  (no code change)"

def readable(text: object) -> bool:
    """A read text the block would pass on (the shipped filter: not empty, not marked illegible, not a [bracketed] note)."""
    text = str(text).strip()
    return bool(text) and "illegible" not in text.lower() and not (text.startswith("[") and text.endswith("]"))


def text_key(text: object) -> str:
    """Case- and spacing-insensitive form of a read text, for comparing two reads."""
    return "".join(str(text).split()).casefold()
