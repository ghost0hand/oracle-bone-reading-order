export interface Character {
  id: number;
  bbox: number[]; // [x, y, w, h]
  category: string;
  confidence: number;
  chain_id: number;
  order_in_chain: number;
  is_head: boolean;
}

export interface AnnotationData {
  pre_annotated: boolean;
  user_modified: boolean;
  characters: Character[];
  edges: [number, number][];
  chains: number[][];
}

export interface AnnotationSaveRequest {
  characters: Character[];
  edges: [number, number][];
  chains: number[][];
}

export type CanvasMode = 'select' | 'add_edge' | 'add_box' | 'delete';

export interface TaskStatus {
  task_id: string;
  project_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  total_images: number;
  completed: number;
  errors: { filename: string; error: string }[];
}

export interface CharacterResult {
  id: string;
  codepoint: string;
  lidings: string[];
}
