import client from './client';
import type { ImageWithAnnotations } from '../types/image';

export async function getImageWithAnnotations(
  projectId: string,
  filename: string,
): Promise<ImageWithAnnotations> {
  const res = await client.get(`/images/${projectId}/${filename}`);
  return res.data;
}

export function getImageUrl(projectId: string, filename: string): string {
  return `/api/images/${projectId}/${filename}/file`;
}

export function getThumbnailUrl(projectId: string, filename: string): string {
  return `/api/images/${projectId}/${filename}/thumbnail`;
}
