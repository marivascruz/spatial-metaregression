import React, { useEffect, useRef, useState } from 'react'
import { RotateCcw, Play, Pause, ZoomIn, ZoomOut, Layers } from 'lucide-react'

export interface Pocket3D {
  rank: number
  center: [number, number, number]
  vol_A3: number
  mean_psp: number
  apolar_frac: number
  mean_plddt: number
  druggability: number
  lining_res_seq: number[]
  is_top: boolean
}

export interface Variant3D {
  aa_change: string
  aa_pos: number
  coord: [number, number, number]
  am: number
  direction: number // +1 risk/tall, -1 protective/short
  magnitude: number // log-odds or |Z|
  label: string     // e.g. "6:0" or "+1.16 SD (Z=+2.6)"
  in_top_pocket: boolean
}

export interface Structure3DData {
  gene_name: string
  trait: string
  pdb_filename: string
  uniprot_id: string
  protein_name: string
  function_summary: string
  diseases: string
  drugbank_drugs: string
  top_pocket_rank: number
  top_center_aa: number
  L: number
  stride: number
  res_seq: number[]
  coords: [number, number, number][]
  plddt: number[]
  pocket_prox: number[]
  pockets: Pocket3D[]
  active_sites: { start: number; end: number; label: string }[]
  binding_sites: { start: number; end: number; label: string }[]
  domains: { type: string; start: number; end: number; label: string }[]
  variants: Variant3D[]
}

interface Protein3DViewerProps {
  data: Structure3DData | null
  loading?: boolean
  isQuantitative?: boolean
}

export const Protein3DViewer: React.FC<Protein3DViewerProps> = ({
  data,
  loading = false,
  isQuantitative = false,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [rot, setRot] = useState({ yaw: 0.55, pitch: 0.32 })
  const [zoom, setZoom] = useState(1.0)
  const [autoSpin, setAutoSpin] = useState(true)
  const [showAllPockets, setShowAllPockets] = useState(false)
  const [hoveredVar, setHoveredVar] = useState<{ v: Variant3D; x: number; y: number } | null>(null)
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({ active: false, x: 0, y: 0 })
  const projVarsRef = useRef<{ v: Variant3D; sx: number; sy: number; r: number }[]>([])

  // Reset camera on protein change
  useEffect(() => {
    setRot({ yaw: 0.55, pitch: 0.32 })
    setZoom(1.0)
    setHoveredVar(null)
  }, [data?.gene_name, data?.trait])

  // Smooth orbital auto-spin
  useEffect(() => {
    if (!autoSpin || !data) return
    let raf = 0
    let last = performance.now()
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000)
      last = now
      if (!dragRef.current.active) {
        setRot((r) => ({ ...r, yaw: r.yaw + dt * 0.34 }))
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [autoSpin, data])

  // Render HiDPI Z-sorted 3D projection
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !data) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const cssW = canvas.clientWidth || 640
    const cssH = canvas.clientHeight || 420
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr)
      canvas.height = Math.round(cssH * dpr)
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    // Background radial glow
    const bgGrad = ctx.createRadialGradient(cssW * 0.5, cssH * 0.48, 20, cssW * 0.5, cssH * 0.5, cssW * 0.65)
    bgGrad.addColorStop(0, '#0f1a2e')
    bgGrad.addColorStop(1, '#050811')
    ctx.fillStyle = bgGrad
    ctx.fillRect(0, 0, cssW, cssH)

    // Compute bounding radius of folded coordinates
    let maxR = 12
    for (let i = 0; i < data.coords.length; i++) {
      if (data.plddt[i] < 45) continue
      const [x, y, z] = data.coords[i]
      const r = Math.hypot(x, y, z)
      if (r > maxR) maxR = r
    }

    const cy = Math.cos(rot.yaw)
    const sy = Math.sin(rot.yaw)
    const cp = Math.cos(rot.pitch)
    const sp = Math.sin(rot.pitch)
    const fov = 3.2 * maxR
    const scale = (Math.min(cssW, cssH) * 0.42 * zoom) / maxR

    const project = (pt: [number, number, number]) => {
      const x1 = pt[0] * cy - pt[2] * sy
      const z1 = pt[0] * sy + pt[2] * cy
      const y2 = pt[1] * cp - z1 * sp
      const z2 = pt[1] * sp + z1 * cp
      const persp = fov / (fov - z2 + 0.001)
      return {
        sx: cssW * 0.5 + x1 * scale * persp,
        sy: cssH * 0.5 - y2 * scale * persp,
        z: z2,
        persp,
      }
    }

    // Build set of top-pocket lining residues
    const topPocket = data.pockets.find((p) => p.is_top) || data.pockets[0]
    const topLiningSet = new Set<number>(topPocket ? topPocket.lining_res_seq : [])
    const activeSet = new Set<number>()
    for (const s of [...data.active_sites, ...data.binding_sites]) {
      for (let p = s.start; p <= s.end; p++) activeSet.add(p)
    }

    // Project backbone points
    const n = data.coords.length
    const proj = new Array(n)
    for (let i = 0; i < n; i++) {
      proj[i] = project(data.coords[i])
    }

    // Collect drawable primitives for Z-painter's algorithm
    type DrawItem = { z: number; draw: () => void }
    const items: DrawItem[] = []

    // 1. Backbone segments
    for (let i = 0; i < n - 1; i++) {
      const p0 = proj[i]
      const p1 = proj[i + 1]
      const res0 = data.res_seq[i]
      const pld0 = data.plddt[i]
      if (pld0 < 45 && data.plddt[i + 1] < 45) continue
      const inTop = topLiningSet.has(res0)
      const isAct = activeSet.has(res0)
      const zMid = 0.5 * (p0.z + p1.z)
      const depthAlpha = Math.max(0.18, Math.min(0.95, 0.55 + (zMid / (2.2 * maxR))))

      items.push({
        z: zMid,
        draw: () => {
          ctx.beginPath()
          ctx.moveTo(p0.sx, p0.sy)
          ctx.lineTo(p1.sx, p1.sy)
          if (inTop) {
            ctx.strokeStyle = `rgba(45, 212, 191, ${Math.min(1, depthAlpha + 0.15)})`
            ctx.lineWidth = 3.2 * p0.persp
          } else if (isAct) {
            ctx.strokeStyle = `rgba(250, 204, 21, ${Math.min(1, depthAlpha + 0.1)})`
            ctx.lineWidth = 2.8 * p0.persp
          } else if (pld0 >= 70) {
            ctx.strokeStyle = `rgba(100, 148, 214, ${depthAlpha * 0.65})`
            ctx.lineWidth = 1.8 * p0.persp
          } else {
            ctx.strokeStyle = `rgba(100, 116, 139, ${depthAlpha * 0.25})`
            ctx.lineWidth = 1.1 * p0.persp
          }
          ctx.lineCap = 'round'
          ctx.stroke()
        },
      })
    }

    // 2. Translucent geometric pocket clouds
    const pocketsToShow = showAllPockets ? data.pockets : (topPocket ? [topPocket] : [])
    for (const pk of pocketsToShow) {
      const pc = project(pk.center)
      const radAng = Math.max(4.5, Math.min(13.0, Math.cbrt((3 * pk.vol_A3) / (4 * Math.PI)) * 1.15))
      const radPx = radAng * scale * pc.persp
      items.push({
        z: pc.z - 0.5,
        draw: () => {
          const g = ctx.createRadialGradient(pc.sx - radPx * 0.2, pc.sy - radPx * 0.2, radPx * 0.08, pc.sx, pc.sy, radPx)
          if (pk.is_top) {
            g.addColorStop(0, 'rgba(45, 212, 191, 0.42)')
            g.addColorStop(0.65, 'rgba(20, 184, 166, 0.18)')
            g.addColorStop(1, 'rgba(20, 184, 166, 0.0)')
          } else {
            g.addColorStop(0, 'rgba(192, 132, 252, 0.26)')
            g.addColorStop(0.7, 'rgba(168, 85, 247, 0.09)')
            g.addColorStop(1, 'rgba(168, 85, 247, 0.0)')
          }
          ctx.beginPath()
          ctx.arc(pc.sx, pc.sy, radPx, 0, Math.PI * 2)
          ctx.fillStyle = g
          ctx.fill()
          if (pk.is_top) {
            ctx.setLineDash([4, 4])
            ctx.strokeStyle = 'rgba(45, 212, 191, 0.55)'
            ctx.lineWidth = 1.2
            ctx.stroke()
            ctx.setLineDash([])
          }
        },
      })
    }

    // 3. Enriched / depleted rare variant spheres
    const nextProjVars: { v: Variant3D; sx: number; sy: number; r: number }[] = []
    for (const v of data.variants) {
      const pv = project(v.coord)
      const baseR = v.in_top_pocket ? 6.0 : 4.0
      const rPx = Math.min(11.5, baseR + Math.min(4.0, v.magnitude * 0.55)) * pv.persp
      nextProjVars.push({ v, sx: pv.sx, sy: pv.sy, r: rPx })

      items.push({
        z: pv.z + 1.2,
        draw: () => {
          const isPos = v.direction >= 0
          // Risk(+) / Height-Increasing(+) = coral/amber; Protective(-) / Height-Decreasing(-) = sky/indigo
          const coreCol = isQuantitative
            ? (isPos ? '#34d399' : '#fb7185')
            : (isPos ? '#fb7185' : '#38bdf8')
          const glowCol = isQuantitative
            ? (isPos ? 'rgba(52, 211, 153, 0.45)' : 'rgba(251, 113, 133, 0.45)')
            : (isPos ? 'rgba(251, 113, 133, 0.48)' : 'rgba(56, 189, 248, 0.48)')

          if (v.in_top_pocket) {
            ctx.beginPath()
            ctx.arc(pv.sx, pv.sy, rPx * 1.7, 0, Math.PI * 2)
            ctx.fillStyle = glowCol
            ctx.fill()
          }
          ctx.beginPath()
          ctx.arc(pv.sx, pv.sy, rPx, 0, Math.PI * 2)
          ctx.fillStyle = coreCol
          ctx.fill()
          ctx.strokeStyle = v.in_top_pocket ? '#ffffff' : 'rgba(15, 23, 42, 0.85)'
          ctx.lineWidth = v.in_top_pocket ? 1.5 : 0.9
          ctx.stroke()
        },
      })
    }

    items.sort((a, b) => a.z - b.z)
    for (let i = 0; i < items.length; i++) items[i].draw()
    projVarsRef.current = nextProjVars
  }, [data, rot, zoom, showAllPockets])

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const mx = e.clientX - rect.left
    const my = e.clientY - rect.top
    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.x
      const dy = e.clientY - dragRef.current.y
      dragRef.current.x = e.clientX
      dragRef.current.y = e.clientY
      setRot((r) => ({
        yaw: r.yaw + dx * 0.009,
        pitch: Math.max(-1.45, Math.min(1.45, r.pitch + dy * 0.009)),
      }))
      return
    }
    let best: { v: Variant3D; x: number; y: number } | null = null
    let bestD = 16
    for (const pv of projVarsRef.current) {
      const d = Math.hypot(mx - pv.sx, my - pv.sy)
      if (d < Math.max(10, pv.r + 4) && d < bestD) {
        bestD = d
        best = { v: pv.v, x: pv.sx, y: pv.sy }
      }
    }
    setHoveredVar(best)
  }

  return (
    <div className="relative rounded-2xl border border-slate-800/90 bg-[#050811] overflow-hidden shadow-2xl">
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-slate-800/80 bg-slate-950/70">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex h-2.5 w-2.5 rounded-full bg-teal-400 shadow-[0_0_10px_#2dd4bf]" />
          <span className="font-mono text-sm font-semibold text-white">
            {data ? `${data.gene_name} (${data.uniprot_id})` : 'Select a protein'}
          </span>
          {data && (
            <span className="text-xs text-slate-400 truncate max-w-[300px] hidden sm:inline">
              {data.protein_name}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => setShowAllPockets((s) => !s)}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-medium border transition ${
              showAllPockets
                ? 'bg-purple-500/20 text-purple-200 border-purple-500/40'
                : 'bg-slate-900 text-slate-300 border-slate-700 hover:border-slate-500'
            }`}
            title="Toggle all detected AlphaFold v6 geometric pockets"
          >
            <Layers className="w-3.5 h-3.5" />
            {showAllPockets ? 'All Pockets' : 'Top Pocket'}
          </button>
          <button
            onClick={() => setAutoSpin((s) => !s)}
            className="p-1.5 rounded-lg bg-slate-900 text-slate-300 border border-slate-700 hover:border-slate-500"
            title={autoSpin ? 'Pause orbit' : 'Resume orbit'}
          >
            {autoSpin ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          </button>
          <button
            onClick={() => setZoom((z) => Math.min(2.4, z * 1.18))}
            className="p-1.5 rounded-lg bg-slate-900 text-slate-300 border border-slate-700 hover:border-slate-500"
            title="Zoom in"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => setZoom((z) => Math.max(0.55, z / 1.18))}
            className="p-1.5 rounded-lg bg-slate-900 text-slate-300 border border-slate-700 hover:border-slate-500"
            title="Zoom out"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => { setRot({ yaw: 0.55, pitch: 0.32 }); setZoom(1.0) }}
            className="p-1.5 rounded-lg bg-slate-900 text-slate-300 border border-slate-700 hover:border-slate-500"
            title="Reset camera"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div className="relative h-[410px] w-full select-none">
        {loading && (
          <div className="absolute inset-0 z-10 flex items-center justify-center bg-[#050811]/80 text-sm text-teal-300 font-mono">
            Loading AlphaFold v6 3D coordinates &amp; pocket geometry...
          </div>
        )}
        <canvas
          ref={canvasRef}
          className="w-full h-full cursor-grab active:cursor-grabbing"
          onMouseDown={(e) => {
            dragRef.current = { active: true, x: e.clientX, y: e.clientY }
          }}
          onMouseUp={() => { dragRef.current.active = false }}
          onMouseLeave={() => { dragRef.current.active = false; setHoveredVar(null) }}
          onMouseMove={handleMouseMove}
          onWheel={(e) => {
            e.preventDefault()
            setZoom((z) => Math.max(0.55, Math.min(2.6, z * (e.deltaY < 0 ? 1.08 : 0.92))))
          }}
        />

        {hoveredVar && (
          <div
            className="pointer-events-none absolute z-20 rounded-xl border border-teal-400/50 bg-slate-950/95 px-3 py-2 text-xs shadow-xl backdrop-blur"
            style={{
              left: Math.min(hoveredVar.x + 14, 420),
              top: Math.max(10, hoveredVar.y - 36),
            }}
          >
            <div className="font-mono font-bold text-white">
              p.{hoveredVar.v.aa_change}
              {hoveredVar.v.in_top_pocket && (
                <span className="ml-1.5 rounded bg-teal-500/20 px-1.5 py-0.5 text-[10px] text-teal-300">
                  TOP POCKET
                </span>
              )}
            </div>
            <div className="mt-0.5 text-slate-300 font-mono">{hoveredVar.v.label}</div>
            <div className="text-slate-400">AlphaMissense: {hoveredVar.v.am.toFixed(3)}</div>
          </div>
        )}

        {/* Bottom HUD legend */}
        <div className="pointer-events-none absolute bottom-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-300">
          <div className="flex flex-wrap items-center gap-3 rounded-lg bg-slate-950/85 border border-slate-800 px-3 py-1.5 backdrop-blur">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-teal-400" /> Enriched Pocket Lining
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className={`h-2.5 w-2.5 rounded-full ${isQuantitative ? 'bg-emerald-400' : 'bg-rose-400'}`} />
              {isQuantitative ? 'Height-Increasing (+)' : 'Case-Enriched Risk (+)'}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className={`h-2.5 w-2.5 rounded-full ${isQuantitative ? 'bg-rose-400' : 'bg-sky-400'}`} />
              {isQuantitative ? 'Height-Decreasing (−)' : 'Control-Enriched Protective (−)'}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-amber-400" /> UniProt Active/Binding Site
            </span>
          </div>
          <div className="rounded-lg bg-slate-950/85 border border-slate-800 px-2.5 py-1 text-slate-400 font-mono">
            Drag to rotate • Scroll to zoom
          </div>
        </div>
      </div>
    </div>
  )
}
