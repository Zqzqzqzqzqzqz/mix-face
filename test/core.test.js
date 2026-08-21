import test from "node:test";
import assert from "node:assert/strict";
import { affineFromTriangles, averagePointSets, delaunay, similarityFromEyes, transformPoint, uploadLimitForHostname } from "../core.js";

test("uses an unlimited local upload limit and 100 on hosted sites", () => {
  assert.equal(uploadLimitForHostname("localhost"), Infinity);
  assert.equal(uploadLimitForHostname("127.0.0.1"), Infinity);
  assert.equal(uploadLimitForHostname("zqzqzqzqzqzqz.github.io"), 100);
});

test("similarity transform maps both eye anchors", () => {
  const matrix = similarityFromEyes({ x: 10, y: 20 }, { x: 30, y: 20 }, { x: 100, y: 120 }, { x: 180, y: 120 });
  assert.deepEqual(transformPoint({ x: 10, y: 20 }, matrix), { x: 100, y: 120 });
  assert.deepEqual(transformPoint({ x: 30, y: 20 }, matrix), { x: 180, y: 120 });
});

test("averages matching point sets", () => {
  assert.deepEqual(averagePointSets([[{ x: 0, y: 2 }], [{ x: 4, y: 6 }]]), [{ x: 2, y: 4 }]);
});

test("triangulates a square without super-triangle vertices", () => {
  const triangles = delaunay([{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 10, y: 10 }, { x: 0, y: 10 }]);
  assert.equal(triangles.length, 2);
  assert.ok(triangles.flat().every((index) => index >= 0 && index < 4));
  const unique = new Set(triangles.map((triangle) => [...triangle].sort((a, b) => a - b).join(":")));
  assert.equal(unique.size, triangles.length);
});

test("triangulation does not duplicate triangles for a dense point set", () => {
  const points = Array.from({ length: 8 }, (_, y) => Array.from({ length: 8 }, (_, x) => ({
    x: x * 10 + (y % 2) * 2,
    y: y * 10,
  }))).flat();
  const triangles = delaunay(points);
  const unique = new Set(triangles.map((triangle) => [...triangle].sort((a, b) => a - b).join(":")));
  assert.equal(unique.size, triangles.length);
  assert.ok(triangles.length > 90 && triangles.length < 130);
});

test("affine transform maps triangle vertices", () => {
  const source = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 0, y: 10 }];
  const target = [{ x: 5, y: 7 }, { x: 25, y: 7 }, { x: 5, y: 37 }];
  const matrix = affineFromTriangles(source, target);
  target.forEach((point, index) => {
    const actual = transformPoint(source[index], matrix);
    assert.ok(Math.abs(actual.x - point.x) < 1e-9);
    assert.ok(Math.abs(actual.y - point.y) < 1e-9);
  });
});
