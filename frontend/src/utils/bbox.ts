/** Bounding box utility functions */

export interface BBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export function bboxCenter(b: BBox): { x: number; y: number } {
  return { x: b.x + b.w / 2, y: b.y + b.h / 2 };
}

export function distanceBetweenBoxes(a: BBox, b: BBox): number {
  const ac = bboxCenter(a);
  const bc = bboxCenter(b);
  return Math.hypot(ac.x - bc.x, ac.y - bc.y);
}

export function bboxIntersects(a: BBox, b: BBox): boolean {
  return !(a.x + a.w < b.x || b.x + b.w < a.x || a.y + a.h < b.y || b.y + b.h < a.y);
}

export function scaleBBox(b: BBox, scale: number): BBox {
  return {
    x: b.x * scale,
    y: b.y * scale,
    w: b.w * scale,
    h: b.h * scale,
  };
}
