export interface ImageMetadata {
  id: string;
  filename: string;
  width: number;
  height: number;
  url: string;
  thumbnail_url: string;
}

export interface ImageWithAnnotations {
  image: ImageMetadata;
  annotations: AnnotationData | null;
}
