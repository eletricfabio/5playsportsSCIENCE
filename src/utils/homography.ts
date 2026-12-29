export type PresetMedidaKey = 'grande_area' | 'meio_campo' | 'personalizado';

export interface PresetMedidaConfig {
  key: PresetMedidaKey;
  label: string;
  larguraM: number;
  alturaM: number;
}

export const PRESETS_MEDIDAS_CAMPO: Record<PresetMedidaKey, PresetMedidaConfig> = {
  grande_area: {
    key: 'grande_area',
    label: 'Grande Área (40,3m × 16,5m)',
    larguraM: 40.3,
    alturaM: 16.5,
  },
  meio_campo: {
    key: 'meio_campo',
    label: 'Meio-Campo Oficial (52,5m × 68,0m)',
    larguraM: 52.5,
    alturaM: 68.0,
  },
  personalizado: {
    key: 'personalizado',
    label: 'Campo Reduzido / Personalizado',
    larguraM: 30.0,
    alturaM: 50.0,
  },
};

export type Point2D = [number, number];

export const DEFAULT_FALLBACK_POINTS_800x450: Point2D[] = [
  [160, 158],
  [640, 158],
  [736, 383],
  [64, 383],
];

/**
 * Solves an 8x8 linear system Ax = b via Gaussian elimination with partial pivoting
 * to compute the 3x3 planar homography matrix H mapping srcPts -> dstPts.
 */
export function computeHomographyMatrix(
  srcPts: Point2D[],
  dstPts: Point2D[]
): number[][] | null {
  if (srcPts.length !== 4 || dstPts.length !== 4) return null;

  const A: number[][] = [];
  const b: number[] = [];

  for (let i = 0; i < 4; i++) {
    const [x, y] = srcPts[i];
    const [u, v] = dstPts[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }

  const n = 8;
  const aug = A.map((row, idx) => [...row, b[idx]]);

  for (let col = 0; col < n; col++) {
    let maxRow = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(aug[row][col]) > Math.abs(aug[maxRow][col])) {
        maxRow = row;
      }
    }
    if (Math.abs(aug[maxRow][col]) < 1e-10) {
      return null;
    }
    [aug[col], aug[maxRow]] = [aug[maxRow], aug[col]];

    const pivot = aug[col][col];
    for (let j = col; j <= n; j++) {
      aug[col][j] /= pivot;
    }

    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = aug[row][col];
      for (let j = col; j <= n; j++) {
        aug[row][j] -= factor * aug[col][j];
      }
    }
  }

  const h = aug.map((row) => row[n]);
  return [
    [h[0], h[1], h[2]],
    [h[3], h[4], h[5]],
    [h[6], h[7], 1],
  ];
}

export function projectPixelToMeters(
  pt: Point2D,
  matrix: number[][] | null
): Point2D | null {
  if (!matrix) return null;
  const [x, y] = pt;
  const w = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2];
  if (Math.abs(w) < 1e-9) return null;
  const mx = (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / w;
  const my = (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / w;
  if (!Number.isFinite(mx) || !Number.isFinite(my)) return null;
  return [mx, my];
}
