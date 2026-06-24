import { useRef, useState, useCallback, useEffect } from 'react';
import { Stage, Layer, Image as KonvaImage, Rect, Text, Arrow, Group, Circle, Line } from 'react-konva';
import type { Character, CanvasMode } from '../../types/annotation';
import { getChainColor } from '../../utils/color';
import { bboxCenter } from '../../utils/bbox';
import Konva from 'konva';

const RESIZE_HANDLE_R = 5;
const MIN_BOX_SIZE = 8;

// Store refs to Konva nodes for live resize
interface BoxRefs {
  group: Konva.Group | null;
  rect: Konva.Rect | null;
  handles: { tl: Konva.Circle | null; tr: Konva.Circle | null; bl: Konva.Circle | null; br: Konva.Circle | null };
}
const boxRefs = new Map<number, BoxRefs>();

function getBoxRefs(id: number): BoxRefs {
  let r = boxRefs.get(id);
  if (!r) { r = { group: null, rect: null, handles: { tl: null, tr: null, bl: null, br: null } }; boxRefs.set(id, r); }
  return r;
}

interface Props {
  imageUrl: string;
  imgWidth: number;
  imgHeight: number;
  characters: Character[];
  edges: [number, number][];
  chains: number[][];
  resolved: Record<string, string>;
  selectedCharId: number | null;
  selectedEdge: [number, number] | null;
  canvasMode: CanvasMode;
  sourceCharId: number | null;
  onSelectChar: (id: number | null) => void;
  onSelectEdge: (edge: [number, number] | null) => void;
  onClearSelection: () => void;
  onUpdateCharacter: (id: number, updates: Partial<Character>) => void;
  onAddEdge: (source: number, target: number) => void;
  onRemoveEdge: (source: number, target: number) => void;
  onDeleteCharacter: (id: number) => void;
  onSetSourceChar: (id: number | null) => void;
  onModeChange: (mode: CanvasMode) => void;
  onAddCharacter: (bbox: [number, number, number, number]) => void;
}

export default function AnnotationCanvas({
  imageUrl, imgWidth, imgHeight,
  characters, edges, chains, resolved,
  selectedCharId, selectedEdge, canvasMode, sourceCharId,
  onSelectChar, onSelectEdge, onClearSelection,
  onUpdateCharacter, onAddEdge, onRemoveEdge, onDeleteCharacter,
  onSetSourceChar, onModeChange, onAddCharacter,
}: Props) {

  /** Check if a character is a chain head (no incoming edge). */
  function isHead(id: number): boolean {
    return !edges.some(([, v]) => v === id);
  }

  /** Resolve a category string to display glyph */
  function toGlyph(cat: string): string {
    const key = cat?.trim() || '';
    if (!key || key === '?') return '□';
    return resolved[key] || cat;
  }
  const containerRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Konva.Stage>(null);
  const isPanning = useRef(false);
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [stageSize, setStageSize] = useState({ w: 800, h: 600 });
  const [initScale, setInitScale] = useState(1);
  const [initOff, setInitOff] = useState({ x: 0, y: 0 });

  // Load image
  useEffect(() => {
    const img = new window.Image();
    img.crossOrigin = 'anonymous';
    img.src = imageUrl;
    img.onload = () => setImage(img);
  }, [imageUrl]);

  // Fit stage to container
  useEffect(() => {
    const updateSize = () => {
      if (containerRef.current) {
        const { clientWidth, clientHeight } = containerRef.current;
        setStageSize({ w: clientWidth, h: clientHeight });
        const s = Math.min(clientWidth / imgWidth, clientHeight / imgHeight, 1);
        setInitScale(s);
        setInitOff({ x: (clientWidth - imgWidth * s) / 2, y: (clientHeight - imgHeight * s) / 2 });
      }
    };
    updateSize();
    window.addEventListener('resize', updateSize);
    return () => window.removeEventListener('resize', updateSize);
  }, [imgWidth, imgHeight]);

  // Box drawing state
  const [drawStart, setDrawStart] = useState<{ x: number; y: number } | null>(null);
  const [drawCur, setDrawCur] = useState<{ x: number; y: number } | null>(null);

  // ---- add_box mode: mouse handlers ----
  const handleStageMouseDown = useCallback((e: Konva.KonvaEventObject<MouseEvent>) => {
    // Panning (middle/right click, or left on bg)
    const clickedBg = e.target === e.target.getStage() || e.target.name() === 'bg-image';
    const shouldPan = e.evt.button === 1 || e.evt.button === 2 || (e.evt.button === 0 && clickedBg && canvasMode !== 'add_box');

    if (shouldPan) {
      e.evt.preventDefault();
      isPanning.current = true;
      const stage = stageRef.current;
      if (stage) stage.setAttr('_panStart', { x: e.evt.clientX - stage.x(), y: e.evt.clientY - stage.y() });
      return;
    }

    // add_box mode: start drawing
    if (canvasMode === 'add_box' && clickedBg && e.evt.button === 0) {
      const stage = stageRef.current;
      if (!stage) return;
      const rect = stage.container().getBoundingClientRect();
      const sx = (e.evt.clientX - rect.left - stage.x()) / stage.scaleX();
      const sy = (e.evt.clientY - rect.top - stage.y()) / stage.scaleY();
      setDrawStart({ x: sx, y: sy });
    }
  }, [canvasMode]);

  const handleStageMouseMove = useCallback((e: Konva.KonvaEventObject<MouseEvent>) => {
    // Panning
    if (isPanning.current) {
      const stage = stageRef.current;
      if (!stage) return;
      const start = stage.getAttr('_panStart') as { x: number; y: number } | undefined;
      if (start) { stage.x(e.evt.clientX - start.x); stage.y(e.evt.clientY - start.y); stage.batchDraw(); }
      return;
    }
    // Drawing
    if (drawStart) {
      const stage = stageRef.current;
      if (!stage) return;
      const rect = stage.container().getBoundingClientRect();
      const sx = (e.evt.clientX - rect.left - stage.x()) / stage.scaleX();
      const sy = (e.evt.clientY - rect.top - stage.y()) / stage.scaleY();
      setDrawCur({ x: sx, y: sy });
    }
  }, [drawStart]);

  const handleStageMouseUp = useCallback(() => {
    isPanning.current = false;
    // Commit drawing
    if (drawStart && drawCur) {
      const x = Math.min(drawStart.x, drawCur.x);
      const y = Math.min(drawStart.y, drawCur.y);
      const w = Math.abs(drawCur.x - drawStart.x);
      const h = Math.abs(drawCur.y - drawStart.y);
      if (w > 3 && h > 3) {
        onAddCharacter([Math.round(x), Math.round(y), Math.round(w), Math.round(h)]);
      }
      setDrawStart(null);
      setDrawCur(null);
    }
  }, [drawStart, drawCur, onAddCharacter]);

  // Remove old separate handlers (we now use the combined ones above)
  // Wheel zoom
  const handleWheel = useCallback((e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault();
    const stage = stageRef.current;
    if (!stage) return;
    const oldScale = stage.scaleX();
    const pointer = stage.getPointerPosition();
    if (!pointer) return;
    const newScale = Math.max(0.05, Math.min(10, oldScale * (e.evt.deltaY > 0 ? 0.9 : 1.1)));
    const mousePointTo = { x: (pointer.x - stage.x()) / oldScale, y: (pointer.y - stage.y()) / oldScale };
    stage.scale({ x: newScale, y: newScale });
    stage.position({ x: pointer.x - mousePointTo.x * newScale, y: pointer.y - mousePointTo.y * newScale });
  }, []);

  // (mouse handlers now defined above in add_box section)
  const handleContextMenu = useCallback((e: Konva.KonvaEventObject<PointerEvent>) => {
    e.evt.preventDefault();
  }, []);

  // Stage click → deselect
  const handleStageClick = useCallback((e: Konva.KonvaEventObject<MouseEvent>) => {
    const clickedOnStage = e.target === e.target.getStage();
    const clickedOnBg = e.target.name() === 'bg-image';
    if (clickedOnStage || clickedOnBg) {
      onClearSelection?.();
      if (canvasMode === 'add_edge') onSetSourceChar?.(null);
    }
  }, [canvasMode, onClearSelection, onSetSourceChar]);

  // Keyboard
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === 'Escape') { onClearSelection(); onModeChange('select'); }
      if (e.key === 'Delete' || e.key === 'Backspace') {
        if (selectedEdge) { onRemoveEdge(selectedEdge[0], selectedEdge[1]); return; }
        if (selectedCharId !== null) { onDeleteCharacter(selectedCharId); }
      }
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [selectedEdge, selectedCharId, onClearSelection, onRemoveEdge, onDeleteCharacter, onModeChange]);

  // ---- Build chain colors ----
  const chainColors = new Map<number, string>();
  const visited = new Set<number>();
  const adj = new Map<number, number[]>();
  for (const [u, v] of edges) { if (!adj.has(u)) adj.set(u, []); adj.get(u)!.push(v); }
  let cIdx = 0;
  for (const c of characters) {
    if (visited.has(c.id)) continue;
    const stack = [c.id]; const comp: number[] = [];
    while (stack.length) {
      const n = stack.pop()!; if (visited.has(n)) continue;
      visited.add(n); comp.push(n);
      for (const nb of (adj.get(n) || [])) stack.push(nb);
      for (const [u, v] of edges) { if (v === n && !visited.has(u)) stack.push(u); }
    }
    for (const n of comp) chainColors.set(n, getChainColor(cIdx));
    cIdx++;
  }

  const charMap = new Map(characters.map(c => [c.id, c]));

  // ---- Resize: live update via refs ----
  const handleResizeDragStart = useCallback((charId: number, e: Konva.KonvaEventObject<DragEvent>) => {
    e.cancelBubble = true;
    const ch = charMap.get(charId);
    if (!ch) return;
    const [x, y, w, hgt] = ch.bbox;
    // Store initial bbox on the handle for delta computation
    const hnd = e.target as Konva.Circle;
    hnd.setAttr('_ix', x); hnd.setAttr('_iy', y); hnd.setAttr('_iw', w); hnd.setAttr('_ih', hgt);
    // Store handle's initial screen position
    hnd.setAttr('_sx', hnd.getAbsolutePosition().x);
    hnd.setAttr('_sy', hnd.getAbsolutePosition().y);
  }, [charMap]);

  const handleResizeDragMove = useCallback((charId: number, corner: string, e: Konva.KonvaEventObject<DragEvent>) => {
    e.cancelBubble = true;
    const refs = getBoxRefs(charId);
    const g = refs.group; const r = refs.rect;
    if (!g || !r) return;
    const hnd = e.target as Konva.Circle;

    // Get initial bbox and screen position
    const ix: number = hnd.getAttr('_ix'), iy: number = hnd.getAttr('_iy');
    const iw: number = hnd.getAttr('_iw'), ih: number = hnd.getAttr('_ih');
    const sx: number = hnd.getAttr('_sx'), sy: number = hnd.getAttr('_sy');

    // Convert screen-space drag delta to stage-space
    const stage = stageRef.current;
    const scale = stage ? stage.scaleX() : 1;
    const absPos = hnd.getAbsolutePosition();
    const dx = (absPos.x - sx) / scale;
    const dy = (absPos.y - sy) / scale;

    let nx = ix, ny = iy, nw = iw, nh = ih;
    if (corner === 'tl') { nx = ix + dx; ny = iy + dy; nw = iw - dx; nh = ih - dy; }
    if (corner === 'tr') { nx = ix;      ny = iy + dy; nw = iw + dx; nh = ih - dy; }
    if (corner === 'bl') { nx = ix + dx; ny = iy;      nw = iw - dx; nh = ih + dy; }
    if (corner === 'br') { nx = ix;      ny = iy;      nw = iw + dx; nh = ih + dy; }

    // Clamp minimum size
    if (nw < MIN_BOX_SIZE) { nw = MIN_BOX_SIZE; nx = ix; }
    if (nh < MIN_BOX_SIZE) { nh = MIN_BOX_SIZE; ny = iy; }

    g.x(nx); g.y(ny);
    r.width(nw); r.height(nh);
    // Snap handles to corners
    refs.handles.tl?.position({ x: 0, y: 0 });
    refs.handles.tr?.position({ x: nw, y: 0 });
    refs.handles.bl?.position({ x: 0, y: nh });
    refs.handles.br?.position({ x: nw, y: nh });
    g.getLayer()?.batchDraw();
  }, [charMap]);

  const handleResizeDragEnd = useCallback((charId: number, e: Konva.KonvaEventObject<DragEvent>) => {
    e.cancelBubble = true;
    const refs = getBoxRefs(charId);
    const g = refs.group; const r = refs.rect;
    if (g && r) {
      const nx = Math.round(g.x()), ny = Math.round(g.y());
      const nw = Math.round(r.width()), nh = Math.round(r.height());
      onUpdateCharacter(charId, { bbox: [nx, ny, nw, nh] });
    }
  }, [onUpdateCharacter]);

  // ---- Box drag handler ----
  const handleBoxDragEnd = useCallback((charId: number, e: Konva.KonvaEventObject<DragEvent>) => {
    const nx = e.target.x();
    const ny = e.target.y();
    onUpdateCharacter(charId, { bbox: [Math.round(nx), Math.round(ny), charMap.get(charId)!.bbox[2], charMap.get(charId)!.bbox[3]] });
  }, [charMap, onUpdateCharacter]);

  // ---- Edge delete handler ----
  const handleEdgeDelete = useCallback((u: number, v: number, e: any) => {
    e.cancelBubble = true;
    onRemoveEdge(u, v);
  }, [onRemoveEdge]);

  // ---- Forward arrows ----
  const forwardArrows = edges.map(([u, v]) => {
    const a = charMap.get(u); const b = charMap.get(v);
    if (!a || !b) return null;
    const ac = bboxCenter({ x: a.bbox[0], y: a.bbox[1], w: a.bbox[2], h: a.bbox[3] });
    const bc = bboxCenter({ x: b.bbox[0], y: b.bbox[1], w: b.bbox[2], h: b.bbox[3] });
    const color = chainColors.get(u) || '#32ff64';
    const isSel = selectedEdge && selectedEdge[0] === u && selectedEdge[1] === v;
    const handleEdgeClick = () => {
      if (canvasMode === 'delete') { onRemoveEdge(u, v); }
      else { onSelectEdge([u, v]); }
    };
    return (
      <Group key={`fw-${u}-${v}`}>
        <Line points={[ac.x, ac.y, bc.x, bc.y]} stroke="transparent" strokeWidth={14} onClick={handleEdgeClick} />
        <Arrow points={[ac.x, ac.y, bc.x, bc.y]} pointerLength={10} pointerWidth={8}
          fill={isSel ? '#ff9500' : color} stroke={isSel ? '#ff9500' : color}
          strokeWidth={isSel ? 3 : 2.5} opacity={0.9}
          onClick={handleEdgeClick} />
        {isSel && canvasMode !== 'delete' && (
          <>
            <Circle x={(ac.x + bc.x) / 2} y={(ac.y + bc.y) / 2} radius={8} fill="white" stroke="red" strokeWidth={2}
              onClick={(e: any) => { e.cancelBubble = true; onRemoveEdge(u, v); }} />
            <Text x={(ac.x + bc.x) / 2 - 3} y={(ac.y + bc.y) / 2 - 5} text="✕" fontSize={9} fill="red" listening={false} />
          </>
        )}
      </Group>
    );
  });

  // ---- Boxes ----
  const boxElements = characters.map((ch) => {
    const [x, y, w, h] = ch.bbox;
    const color = chainColors.get(ch.id) || '#00c8ff';
    const isSel = selectedCharId === ch.id;
    const isSrc = sourceCharId === ch.id;
    const draggable = canvasMode === 'select';
    const showHandles = isSel && canvasMode === 'select';
    const r = RESIZE_HANDLE_R;

    const refs = getBoxRefs(ch.id);
    return (
      <Group key={`box-${ch.id}`} x={x} y={y}
        ref={(node) => { refs.group = node; }}
        draggable={draggable}
        onDragEnd={(e) => handleBoxDragEnd(ch.id, e)}
        onClick={() => {
          if (canvasMode === 'delete') { onDeleteCharacter(ch.id); return; }
          if (canvasMode === 'add_edge') {
            if (sourceCharId !== null && sourceCharId !== ch.id) { onAddEdge(sourceCharId, ch.id); }
            else { onSetSourceChar(ch.id); }
            return;
          }
          onSelectChar(ch.id);
        }}
        onTap={() => {
          if (canvasMode === 'delete') { onDeleteCharacter(ch.id); return; }
          if (canvasMode === 'add_edge') {
            if (sourceCharId !== null && sourceCharId !== ch.id) { onAddEdge(sourceCharId, ch.id); }
            else { onSetSourceChar(ch.id); }
            return;
          }
          onSelectChar(ch.id);
        }}
      >
        {/* Main rectangle */}
        <Rect x={0} y={0} width={w} height={h}
          ref={(node) => { refs.rect = node; }}
          stroke={isSrc ? '#ff9500' : color}
          strokeWidth={isSel ? 3 : isHead(ch.id) ? 2.5 : 1.2}
          fill={isSel ? 'rgba(255,200,0,0.12)' : 'transparent'}
          strokeScaleEnabled={false}
        />
        {/* Label — show Chinese glyph */}
        <Text x={w / 2} y={h / 2 - 8} text={toGlyph(ch.category)}
          fontSize={Math.max(10, Math.min(24, h * 0.55, w * 0.45))}
          fill={color} listening={false}
          align="center" verticalAlign="middle" width={w} height={h}
          fontStyle="bold" />
        <Text x={1} y={1} text={`#${ch.id}`} fontSize={9} fill="rgba(128,128,128,0.7)" listening={false} />

        {/* Resize handles on selected box */}
        {showHandles && (
          <>
            <Circle x={0} y={0} radius={r} fill="white" stroke="#2196F3" strokeWidth={2}
              ref={(node) => { refs.handles.tl = node; }}
              draggable
              onDragMove={(e: any) => handleResizeDragMove(ch.id, 'tl', e)}
              onDragStart={(e: any) => handleResizeDragStart(ch.id, e)}
              onDragEnd={(e: any) => handleResizeDragEnd(ch.id, e)} />
            <Circle x={w} y={0} radius={r} fill="white" stroke="#2196F3" strokeWidth={2}
              ref={(node) => { refs.handles.tr = node; }}
              draggable
              onDragMove={(e: any) => handleResizeDragMove(ch.id, 'tr', e)}
              onDragStart={(e: any) => handleResizeDragStart(ch.id, e)}
              onDragEnd={(e: any) => handleResizeDragEnd(ch.id, e)} />
            <Circle x={0} y={h} radius={r} fill="white" stroke="#2196F3" strokeWidth={2}
              ref={(node) => { refs.handles.bl = node; }}
              draggable
              onDragMove={(e: any) => handleResizeDragMove(ch.id, 'bl', e)}
              onDragStart={(e: any) => handleResizeDragStart(ch.id, e)}
              onDragEnd={(e: any) => handleResizeDragEnd(ch.id, e)} />
            <Circle x={w} y={h} radius={r} fill="white" stroke="#2196F3" strokeWidth={2}
              ref={(node) => { refs.handles.br = node; }}
              draggable
              onDragMove={(e: any) => handleResizeDragMove(ch.id, 'br', e)}
              onDragStart={(e: any) => handleResizeDragStart(ch.id, e)}
              onDragEnd={(e: any) => handleResizeDragEnd(ch.id, e)} />
            {/* Delete button on selected */}
            <Circle x={w / 2} y={-18} radius={8} fill="#ff4444"
              onClick={(e) => { e.cancelBubble = true; onDeleteCharacter(ch.id); }} />
            <Text x={w / 2 - 3} y={-22} text="✕" fontSize={8} fill="white" listening={false} />
          </>
        )}
        {/* Source highlight */}
        {isSrc && (
          <Rect x={-2} y={-2} width={w + 4} height={h + 4} stroke="#ff9500" strokeWidth={2.5} dash={[4, 4]} listening={false} />
        )}
      </Group>
    );
  });

  // Preview arrow
  let previewArrow = null;
  if (canvasMode === 'add_edge' && sourceCharId !== null) {
    const src = charMap.get(sourceCharId);
    if (src) {
      const sc = bboxCenter({ x: src.bbox[0], y: src.bbox[1], w: src.bbox[2], h: src.bbox[3] });
      previewArrow = (
        <Arrow points={[sc.x, sc.y, sc.x, sc.y]} pointerLength={10} pointerWidth={8}
          fill="#ff9500" stroke="#ff9500" strokeWidth={2} dash={[6, 4]} opacity={0.6} listening={false} />
      );
    }
  }

  // Drawing preview box (add_box mode)
  let drawPreview = null;
  if (drawStart && drawCur) {
    const x = Math.min(drawStart.x, drawCur.x);
    const y = Math.min(drawStart.y, drawCur.y);
    const w = Math.abs(drawCur.x - drawStart.x);
    const h = Math.abs(drawCur.y - drawStart.y);
    drawPreview = (
      <Rect x={x} y={y} width={w} height={h}
        stroke="#ff9500" strokeWidth={2} dash={[6, 4]} fill="rgba(255,149,0,0.1)" listening={false} />
    );
  }

  const cursorStyle = canvasMode === 'add_box' ? 'crosshair' : canvasMode === 'add_edge' ? 'crosshair' : canvasMode === 'delete' ? 'not-allowed' : 'default';

  return (
    <div ref={containerRef} className="w-full h-full" style={{ cursor: cursorStyle }}>
      <Stage ref={stageRef} width={stageSize.w} height={stageSize.h}
        scaleX={initScale} scaleY={initScale} x={initOff.x} y={initOff.y}
        onWheel={handleWheel}
        onMouseDown={handleStageMouseDown} onMouseMove={handleStageMouseMove} onMouseUp={handleStageMouseUp}
        onContextMenu={handleContextMenu}
        onClick={handleStageClick} onTap={handleStageClick}>
        <Layer name="bg-layer">
          {image && <KonvaImage name="bg-image" image={image} width={imgWidth} height={imgHeight} />}
        </Layer>
        <Layer name="boxes-layer">{boxElements}</Layer>
        <Layer name="arrows-layer">
          {forwardArrows}
        </Layer>
        <Layer name="interaction-layer">
          {previewArrow}
          {drawPreview}
        </Layer>
      </Stage>

      <div className="absolute bottom-3 left-3 bg-white/85 px-3 py-1 rounded text-xs text-gray-600 border border-gray-200 pointer-events-none">
        {canvasMode === 'select' && '🖱 Select — drag to move, drag corners to resize'}
        {canvasMode === 'add_edge' && `🔗 Add Edge — click source${sourceCharId !== null ? ` (set #${sourceCharId})` : ''} then target`}
        {canvasMode === 'add_box' && '📦 Add Box — drag on empty area to create new box'}
        {canvasMode === 'delete' && '🗑 Delete — click any box to remove'}
      </div>
    </div>
  );
}

/** Clamp font size to range based on box width */
function clampFont(boxW: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, boxW / 5));
}
