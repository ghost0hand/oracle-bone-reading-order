import client from './client';
import type {
  AnnotationData,
  AnnotationSaveRequest,
} from '../types/annotation';

export async function getAnnotations(
  projectId: string,
  filename: string,
): Promise<AnnotationData> {
  const res = await client.get(`/images/${projectId}/${filename}/annotations`);
  return res.data;
}

export async function saveAnnotations(
  projectId: string,
  filename: string,
  data: AnnotationSaveRequest,
): Promise<{ status: string; version: number }> {
  const res = await client.put(`/images/${projectId}/${filename}/annotations`, data);
  return res.data;
}

export async function startPreannotation(
  projectId: string,
  options?: {
    image_ids?: string[];
    model_name?: string;
    det_conf?: number;
  },
): Promise<{ task_id: string }> {
  const res = await client.post(`/projects/${projectId}/preannotate`, options || {});
  return res.data;
}

export async function pollPreannotationTask(
  taskId: string,
): Promise<{
  task_id: string;
  status: string;
  total_images: number;
  completed: number;
  errors: { filename: string; error: string }[];
}> {
  const res = await client.get(`/tasks/${taskId}`);
  return res.data;
}
