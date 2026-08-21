export const OUTPUT_SIZE = 720;

export function uploadLimitForHostname(hostname) {
  return ["localhost", "127.0.0.1", "::1"].includes(hostname) ? Infinity : 100;
}

export function similarityFromEyes(leftEye, rightEye, targetLeft, targetRight) {
  const sourceDx = rightEye.x - leftEye.x;
  const sourceDy = rightEye.y - leftEye.y;
  const targetDx = targetRight.x - targetLeft.x;
  const targetDy = targetRight.y - targetLeft.y;
  const sourceDistance = Math.hypot(sourceDx, sourceDy);
  const targetDistance = Math.hypot(targetDx, targetDy);
  if (sourceDistance < 1) throw new Error("眼睛关键点距离异常");

  const scale = targetDistance / sourceDistance;
  const angle = Math.atan2(targetDy, targetDx) - Math.atan2(sourceDy, sourceDx);
  const cos = Math.cos(angle) * scale;
  const sin = Math.sin(angle) * scale;
  const sourceMid = { x: (leftEye.x + rightEye.x) / 2, y: (leftEye.y + rightEye.y) / 2 };
  const targetMid = { x: (targetLeft.x + targetRight.x) / 2, y: (targetLeft.y + targetRight.y) / 2 };

  return {
    a: cos,
    b: sin,
    c: -sin,
    d: cos,
    e: targetMid.x - cos * sourceMid.x + sin * sourceMid.y,
    f: targetMid.y - sin * sourceMid.x - cos * sourceMid.y,
  };
}

export function transformPoint(point, matrix) {
  return {
    x: matrix.a * point.x + matrix.c * point.y + matrix.e,
    y: matrix.b * point.x + matrix.d * point.y + matrix.f,
  };
}

export function averagePointSets(pointSets) {
  if (!pointSets.length) return [];
  return pointSets[0].map((_, index) => {
    const sum = pointSets.reduce((acc, points) => ({ x: acc.x + points[index].x, y: acc.y + points[index].y }), { x: 0, y: 0 });
    return { x: sum.x / pointSets.length, y: sum.y / pointSets.length };
  });
}

function circumcircleContains(point, a, b, c) {
  const ax = a.x - point.x;
  const ay = a.y - point.y;
  const bx = b.x - point.x;
  const by = b.y - point.y;
  const cx = c.x - point.x;
  const cy = c.y - point.y;
  const determinant =
    (ax * ax + ay * ay) * (bx * cy - cx * by) -
    (bx * bx + by * by) * (ax * cy - cx * ay) +
    (cx * cx + cy * cy) * (ax * by - bx * ay);
  const orientation = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  return orientation > 0 ? determinant > 0 : determinant < 0;
}

export function delaunay(points) {
  if (points.length < 3) return [];
  const extent = points.reduce((box, p) => ({
    minX: Math.min(box.minX, p.x), minY: Math.min(box.minY, p.y),
    maxX: Math.max(box.maxX, p.x), maxY: Math.max(box.maxY, p.y),
  }), { minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity });
  const delta = Math.max(extent.maxX - extent.minX, extent.maxY - extent.minY) || 1;
  const midX = (extent.minX + extent.maxX) / 2;
  const midY = (extent.minY + extent.maxY) / 2;
  const vertices = [...points,
    { x: midX - 20 * delta, y: midY - delta },
    { x: midX, y: midY + 20 * delta },
    { x: midX + 20 * delta, y: midY - delta },
  ];
  const superStart = points.length;
  let triangles = [[superStart, superStart + 1, superStart + 2]];

  for (let pointIndex = 0; pointIndex < points.length; pointIndex += 1) {
    const bad = triangles.filter(([a, b, c]) => circumcircleContains(vertices[pointIndex], vertices[a], vertices[b], vertices[c]));
    const edgeCounts = new Map();
    for (const triangle of bad) {
      for (const edge of [[triangle[0], triangle[1]], [triangle[1], triangle[2]], [triangle[2], triangle[0]]]) {
        const key = edge[0] < edge[1] ? `${edge[0]}:${edge[1]}` : `${edge[1]}:${edge[0]}`;
        const existing = edgeCounts.get(key);
        if (existing) existing.count += 1;
        else edgeCounts.set(key, { edge, count: 1 });
      }
    }
    const badSet = new Set(bad);
    triangles = triangles.filter((triangle) => !badSet.has(triangle));
    const boundaryEdges = [...edgeCounts.values()].filter(({ count }) => count === 1).map(({ edge }) => edge);
    triangles.push(...boundaryEdges.map(([a, b]) => [a, b, pointIndex]));
  }
  return triangles.filter((triangle) => triangle.every((index) => index < points.length));
}

export function affineFromTriangles(source, target) {
  const [s0, s1, s2] = source;
  const [t0, t1, t2] = target;
  const denominator = s0.x * (s1.y - s2.y) + s1.x * (s2.y - s0.y) + s2.x * (s0.y - s1.y);
  if (Math.abs(denominator) < 1e-5) return null;
  const a = (t0.x * (s1.y - s2.y) + t1.x * (s2.y - s0.y) + t2.x * (s0.y - s1.y)) / denominator;
  const c = (t0.x * (s2.x - s1.x) + t1.x * (s0.x - s2.x) + t2.x * (s1.x - s0.x)) / denominator;
  const e = (t0.x * (s1.x * s2.y - s2.x * s1.y) + t1.x * (s2.x * s0.y - s0.x * s2.y) + t2.x * (s0.x * s1.y - s1.x * s0.y)) / denominator;
  const b = (t0.y * (s1.y - s2.y) + t1.y * (s2.y - s0.y) + t2.y * (s0.y - s1.y)) / denominator;
  const d = (t0.y * (s2.x - s1.x) + t1.y * (s0.x - s2.x) + t2.y * (s1.x - s0.x)) / denominator;
  const f = (t0.y * (s1.x * s2.y - s2.x * s1.y) + t1.y * (s2.x * s0.y - s0.x * s2.y) + t2.y * (s0.x * s1.y - s1.x * s0.y)) / denominator;
  return { a, b, c, d, e, f };
}
