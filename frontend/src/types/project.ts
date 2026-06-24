export interface ProjectSummary {
  project_id: string;
  project_name: string;
  created_at: string;
  image_count: number;
  last_modified_at: string | null;
}

export interface ImageInfo {
  id: string;
  filename: string;
  thumbnail_url: string;
  pre_annotated: boolean;
  user_modified: boolean;
  char_count: number;
}
