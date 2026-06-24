import client from './client';
import type { ProjectSummary, ImageInfo } from '../types/project';

export async function listProjects(): Promise<ProjectSummary[]> {
  const res = await client.get('/projects');
  return res.data.projects;
}

export async function createProject(
  name: string,
  files: File[],
): Promise<{ project_id: string; project_name: string; created_at: string; image_count: number }> {
  const form = new FormData();
  form.append('project_name', name);
  files.forEach((f) => form.append('files', f));
  const res = await client.post('/projects', form);
  return res.data;
}

export async function deleteProject(projectId: string): Promise<void> {
  await client.delete(`/projects/${projectId}`);
}

export async function getProjectImages(projectId: string): Promise<ImageInfo[]> {
  const res = await client.get(`/projects/${projectId}/images`);
  return res.data.images;
}
