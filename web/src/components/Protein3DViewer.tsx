import React, { useEffect, useMemo, useRef, useState } from 'react'
import { RotateCcw, Play, Pause, ZoomIn, ZoomOut, Layers, Crosshair, Tag } from 'lucide-react'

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
  y?: number
  c?: number
  beta?: number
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
  metrics?: {
    has_opposing_pockets?: boolean
  }
}

interface Protein3DViewerProps {
  data: Structure3DData | null
  loading?: boolean
  isQuantitative?: boolean
}

function drawStar(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  outerR: number,
  innerR: number,
  fill: string,
  stroke: string
) {
  ctx.beginPath()
  for (let i = 0; i < 10; i++) {
    const r = i % 2 === 0 ? outerR : innerR
    const ang = -Math.PI / 2 + (i * Math.PI) / 5
    const x = cx + Math.cos(ang) * r
    const y = cy + Math.sin(ang) * r
    if (i === 0) ctx.moveTo(x, y)
    else ctx.lineTo(x, y)
  }
  ctx.closePath()
  ctx.fillStyle = fill
  ctx.fill()
  ctx.strokeStyle = stroke
  ctx.lineWidth = 1.1
  ctx.stroke()
}

export const Protein3DViewer: React.FC<Protein3DViewerProps> = ({
  data,
  loading = false,
  isQuantitative = false,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [rot, setRot] = useState({ yaw: 0.45, pitch: 0.24 })
  const [zoom, setZoom] = useState(1.0)
  const [autoSpin, setAutoSpin] = useState(true)
  const [pocketFocus, setPocketFocus] = useState(true)
  const [showLabels, setShowLabels] = useState(true)
  const [showAllPockets, setShowAllPockets] = useState(false)
  const [hoveredVar, setHoveredVar] = useState<{ v: Variant3D; x: number; y: number } | null>(null)
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({ active: false, x: 0, y: 0 })
  const projVarsRef = useRef<{ v: Variant3D; sx: number; sy: number; r: number }[]>([])

  // Reset camera & smart default focus (zoom to pocket on large proteins; show opposing domains on FGFR3)
  useEffect(() => {
    setRot({ yaw: 0.45, pitch: 0.24 })
    setZoom(1.0)
    setHoveredVar(null)
    if (data) {
      const isOpp = Boolean(data.metrics?.has_opposing_pockets && data.gene_name === 'FGFR3')
      setPocketFocus(!isOpp && data.L > 380)
    }
  }, [data?.gene_name, data?.trait])

  // Gentle orbital spin (slower so labels stay super readable)
  useEffect(() => {
    if (!autoSpin || !data) return
    let raf = 0
    let last = performance.now()
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000)
      last = now
      if (!dragRef.current.active) {
        setRot((r) => ({ ...r, yaw: r.yaw + dt * 0.20 }))
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [autoSpin, data])

  // Precompute smoothed backbone & pocket-centered frame
  const geom = useMemo(() => {
    if (!data) return null
    const n = data.coords.length
    const sm: [number, number, number][] = data.coords.map((c) => [c[0], c[1], c[2]])
    for (let i = 1; i < n - 1; i++) {
      if (data.res_seq[i] - data.res_seq[i - 1] <= 3 && data.res_seq[i + 1] - data.res_seq[i] <= 3) {
        sm[i] = [
          0.22 * data.coords[i - 1][0] + 0.56 * data.coords[i][0] + 0.22 * data.coords[i + 1][0],
          0.22 * data.coords[i - 1][1] + 0.56 * data.coords[i][1] + 0.22 * data.coords[i + 1][1],
          0.22 * data.coords[i - 1][2] + 0.56 * data.coords[i][2] + 0.22 * data.coords[i + 1][2],
        ]
      }
    }
    const topPocket = data.pockets.find((p) => p.is_top) || data.pockets[0] || null
    const topLiningSet = new Set<number>(topPocket ? topPocket.lining_res_seq : [])
    const activeSet = new Set<number>()
    for (const s of [...data.active_sites, ...data.binding_sites]) {
      for (let p = s.start; p <= s.end; p++) activeSet.add(p)
    }
    const pCenter: [number, number, number] = topPocket ? topPocket.center : [0, 0, 0]

    // Pick top 4 unique driving pocket alleles (balancing opposing poles when present!) for crisp on-canvas labels & mutation table
    const inPockVars = data.variants.filter((v) => v.in_top_pocket)
    const oppExtra = data.metrics?.has_opposing_pockets
      ? data.variants.filter((v) => !v.in_top_pocket && v.direction > 0 && v.magnitude >= 2.0)
      : []
    const scoreVar = (v: Variant3D) => {
      if (isQuantitative) return v.magnitude + (v.am >= 0.45 ? 1.5 : 0)
      const yc = (v.y ?? 0) + (v.c ?? 0)
      return (v.am >= 0.45 ? 10 : 0) + v.magnitude + Math.min(4, yc * 0.4)
    }
    const labelVars: Variant3D[] = []
    const seen = new Set<string>()
    const addUnique = (arr: Variant3D[], limit: number) => {
      for (const v of arr) {
        if (!seen.has(v.aa_change)) {
          labelVars.push(v)
          seen.add(v.aa_change)
        }
        if (labelVars.length >= limit) break
      }
    }
    if (data.metrics?.has_opposing_pockets && isQuantitative) {
      const negs = [...inPockVars, ...oppExtra].filter((v) => v.direction < 0).sort((a, b) => scoreVar(b) - scoreVar(a))
      const poss = [...inPockVars, ...oppExtra].filter((v) => v.direction > 0).sort((a, b) => scoreVar(b) - scoreVar(a))
      addUnique(negs, 2)
      addUnique(poss, 4)
    } else {
      const sorted = [...inPockVars].sort((a, b) => scoreVar(b) - scoreVar(a))
      addUnique(sorted, 4)
    }
    const topDrivingVars: Variant3D[] = [...labelVars]
    const allCand = [...inPockVars, ...oppExtra].sort((a, b) => scoreVar(b) - scoreVar(a))
    for (const v of allCand) {
      if (!seen.has(v.aa_change)) {
        topDrivingVars.push(v)
        seen.add(v.aa_change)
      }
      if (topDrivingVars.length >= 6) break
    }
    const labelSet = new Set(labelVars)
    return { sm, topPocket, topLiningSet, activeSet, pCenter, labelSet, topDrivingVars }
  }, [data, isQuantitative])

  // Render HiDPI Z-sorted 3D projection
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !data || !geom) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const cssW = canvas.clientWidth || 640
    const cssH = canvas.clientHeight || 440
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr)
      canvas.height = Math.round(cssH * dpr)
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    // Clean deep-slate studio backdrop with subtle focal halo
    const bgGrad = ctx.createRadialGradient(cssW * 0.5, cssH * 0.46, 25, cssW * 0.5, cssH * 0.5, cssW * 0.65)
    bgGrad.addColorStop(0, '#13223a')
    bgGrad.addColorStop(0.6, '#0b1324')
    bgGrad.addColorStop(1, '#060a14')
    ctx.fillStyle = bgGrad
    ctx.fillRect(0, 0, cssW, cssH)

    const { sm, topPocket, topLiningSet, activeSet, pCenter, labelSet } = geom
    const n = sm.length

    // Center & zoom radius: pocket domain (30 Å) vs full folded protein
    const centerPt: [number, number, number] = pocketFocus && topPocket ? pCenter : [0, 0, 0]
    const zoomRadius = 31.0

    const inView = new Uint8Array(n)
    let maxR = 14
    for (let i = 0; i < n; i++) {
      const pld = data.plddt[i]
      if (pld < 52) continue // hide messy disordered loops!
      const dx = sm[i][0] - centerPt[0]
      const dy = sm[i][1] - centerPt[1]
      const dz = sm[i][2] - centerPt[2]
      const d = Math.hypot(dx, dy, dz)
      if (!pocketFocus || d <= zoomRadius) {
        inView[i] = 1
        if (d > maxR) maxR = d
      }
    }
    // Fallback if pocket is sparse
    if (maxR <= 14.1) {
      for (let i = 0; i < n; i++) {
        if (data.plddt[i] < 45) continue
        inView[i] = 1
        const d = Math.hypot(sm[i][0] - centerPt[0], sm[i][1] - centerPt[1], sm[i][2] - centerPt[2])
        if (d > maxR) maxR = d
      }
    }
    if (pocketFocus) maxR = Math.min(maxR, zoomRadius)

    const cy = Math.cos(rot.yaw)
    const sy = Math.sin(rot.yaw)
    const cp = Math.cos(rot.pitch)
    const sp = Math.sin(rot.pitch)
    const fov = 3.8 * maxR
    const scale = (Math.min(cssW, cssH) * 0.40 * zoom) / maxR

    const project = (pt: [number, number, number]) => {
      const px = pt[0] - centerPt[0]
      const py = pt[1] - centerPt[1]
      const pz = pt[2] - centerPt[2]
      const x1 = px * cy - pz * sy
      const z1 = px * sy + pz * cy
      const y2 = py * cp - z1 * sp
      const z2 = py * sp + z1 * cp
      const persp = fov / (fov - z2 + 0.001)
      return {
        sx: cssW * 0.5 + x1 * scale * persp,
        sy: cssH * 0.48 - y2 * scale * persp,
        z: z2,
        persp,
      }
    }

    const proj = new Array(n)
    for (let i = 0; i < n; i++) {
      if (inView[i]) proj[i] = project(sm[i])
    }

    type DrawItem = { z: number; draw: () => void }
    const items: DrawItem[] = []

    // 1. Two-pass smooth cartoon-style backbone segments (clean folded helices/sheets only)
    for (let i = 0; i < n - 1; i++) {
      if (!inView[i] || !inView[i + 1]) continue
      if (data.res_seq[i + 1] - data.res_seq[i] > 4) continue
      const jump = Math.hypot(
        sm[i + 1][0] - sm[i][0],
        sm[i + 1][1] - sm[i][1],
        sm[i + 1][2] - sm[i][2]
      )
      if (jump > 12) continue

      const p0 = proj[i]
      const p1 = proj[i + 1]
      const inTop = topLiningSet.has(data.res_seq[i]) || topLiningSet.has(data.res_seq[i + 1])
      const zMid = 0.5 * (p0.z + p1.z)
      const depth = Math.max(0.15, Math.min(1.0, 0.55 + zMid / (2.2 * maxR)))

      items.push({
        z: zMid,
        draw: () => {
          ctx.lineCap = 'round'
          if (inTop) {
            // Outer casing + glowing emerald-teal pocket ribbon
            ctx.beginPath()
            ctx.moveTo(p0.sx, p0.sy)
            ctx.lineTo(p1.sx, p1.sy)
            ctx.strokeStyle = `rgba(13, 74, 72, ${depth * 0.85})`
            ctx.lineWidth = 6.2 * p0.persp
            ctx.stroke()

            ctx.beginPath()
            ctx.moveTo(p0.sx, p0.sy)
            ctx.lineTo(p1.sx, p1.sy)
            ctx.strokeStyle = `rgba(45, 212, 191, ${Math.min(1, depth + 0.12)})`
            ctx.lineWidth = 3.4 * p0.persp
            ctx.stroke()
          } else {
            // Clean depth-cued steel-blue ribbon
            ctx.beginPath()
            ctx.moveTo(p0.sx, p0.sy)
            ctx.lineTo(p1.sx, p1.sy)
            ctx.strokeStyle = `rgba(30, 50, 82, ${depth * 0.55})`
            ctx.lineWidth = 4.2 * p0.persp
            ctx.stroke()

            ctx.beginPath()
            ctx.moveTo(p0.sx, p0.sy)
            ctx.lineTo(p1.sx, p1.sy)
            ctx.strokeStyle = `rgba(148, 184, 232, ${depth * 0.58})`
            ctx.lineWidth = 2.0 * p0.persp
            ctx.stroke()
          }
        },
      })
    }

    // 2. Translucent geometric pocket cavity cloud
    const pocketsToShow = showAllPockets ? data.pockets : topPocket ? [topPocket] : []
    for (const pk of pocketsToShow) {
      const pc = project(pk.center)
      const radAng = Math.max(5.5, Math.min(13.5, Math.cbrt((3 * Math.max(220, pk.vol_A3)) / (4 * Math.PI)) * 1.18))
      const radPx = radAng * scale * pc.persp
      items.push({
        z: pc.z - 1.0,
        draw: () => {
          const g = ctx.createRadialGradient(pc.sx - radPx * 0.18, pc.sy - radPx * 0.18, radPx * 0.08, pc.sx, pc.sy, radPx)
          if (pk.is_top) {
            g.addColorStop(0, 'rgba(45, 212, 191, 0.36)')
            g.addColorStop(0.65, 'rgba(20, 184, 166, 0.16)')
            g.addColorStop(1, 'rgba(20, 184, 166, 0.0)')
          } else {
            g.addColorStop(0, 'rgba(192, 132, 252, 0.24)')
            g.addColorStop(0.7, 'rgba(168, 85, 247, 0.08)')
            g.addColorStop(1, 'rgba(168, 85, 247, 0.0)')
          }
          ctx.beginPath()
          ctx.arc(pc.sx, pc.sy, radPx, 0, Math.PI * 2)
          ctx.fillStyle = g
          ctx.fill()
          if (pk.is_top) {
            ctx.setLineDash([5, 4])
            ctx.strokeStyle = 'rgba(94, 234, 212, 0.65)'
            ctx.lineWidth = 1.4
            ctx.stroke()
            ctx.setLineDash([])
          }
        },
      })
    }

    // 3. UniProt Active / Binding-Site Gold Stars
    for (let i = 0; i < n; i++) {
      if (!inView[i] || !activeSet.has(data.res_seq[i])) continue
      const pa = proj[i]
      items.push({
        z: pa.z + 2.0,
        draw: () => {
          drawStar(ctx, pa.sx, pa.sy, 8.2 * pa.persp, 3.8 * pa.persp, '#facc15', '#78350f')
        },
      })
    }

    // 4. Signal-first 3D-shaded variant spheres (muted outside, glowing specular inside pocket)
    const nextProjVars: { v: Variant3D; sx: number; sy: number; r: number }[] = []
    const labelAnchors: { v: Variant3D; sx: number; sy: number; col: string }[] = []
    let outCount = 0

    for (const v of data.variants) {
      const d = Math.hypot(v.coord[0] - centerPt[0], v.coord[1] - centerPt[1], v.coord[2] - centerPt[2])
      if (pocketFocus && d > zoomRadius * 1.15) continue
      const isHero = v.in_top_pocket || (Boolean(data.metrics?.has_opposing_pockets) && v.direction > 0 && v.magnitude >= 2.2)
      if (!isHero) {
        if (outCount >= 40) continue
        outCount++
      }

      const pv = project(v.coord)
      const rPx = isHero
        ? Math.min(11.5, 6.2 + Math.min(4.0, v.magnitude * 0.55)) * pv.persp
        : 3.4 * pv.persp
      nextProjVars.push({ v, sx: pv.sx, sy: pv.sy, r: Math.max(6, rPx) })

      const isPos = v.direction >= 0
      const coreCol = isQuantitative
        ? isPos ? '#10b981' : '#f43f5e'
        : isPos ? '#f43f5e' : '#38bdf8'
      const glowCol = isQuantitative
        ? isPos ? 'rgba(16, 185, 129, 0.42)' : 'rgba(244, 63, 94, 0.42)'
        : isPos ? 'rgba(244, 63, 94, 0.44)' : 'rgba(56, 189, 248, 0.44)'

      if (showLabels && labelSet.has(v)) {
        labelAnchors.push({ v, sx: pv.sx, sy: pv.sy, col: coreCol })
      }

      items.push({
        z: pv.z + (isHero ? 1.6 : 0.4),
        draw: () => {
          if (isHero) {
            ctx.beginPath()
            ctx.arc(pv.sx, pv.sy, rPx * 1.75, 0, Math.PI * 2)
            ctx.fillStyle = glowCol
            ctx.fill()

            ctx.beginPath()
            ctx.arc(pv.sx, pv.sy, rPx, 0, Math.PI * 2)
            ctx.fillStyle = coreCol
            ctx.fill()
            ctx.strokeStyle = '#ffffff'
            ctx.lineWidth = 1.4
            ctx.stroke()

            // Specular highlight glint for true 3D ball look
            ctx.beginPath()
            ctx.arc(pv.sx - rPx * 0.30, pv.sy - rPx * 0.30, Math.max(1.4, rPx * 0.26), 0, Math.PI * 2)
            ctx.fillStyle = 'rgba(255,255,255,0.75)'
            ctx.fill()
          } else {
            ctx.beginPath()
            ctx.arc(pv.sx, pv.sy, rPx, 0, Math.PI * 2)
            ctx.fillStyle = 'rgba(148, 163, 184, 0.38)'
            ctx.fill()
          }
        },
      })
    }

    items.sort((a, b) => a.z - b.z)
    for (let i = 0; i < items.length; i++) items[i].draw()

    // 5. Crisp floating labels for top 4 driving mutations (counts or sBGMR beta + Z, anti-collided)
    if (showLabels && labelAnchors.length > 0) {
      const placedLeftY: number[] = []
      const placedRightY: number[] = []
      ctx.font = '700 10.5px "JetBrains Mono", ui-monospace, monospace'
      for (const la of labelAnchors) {
        let shortTxt = la.v.aa_change
        if (isQuantitative && la.v.beta !== undefined) {
          const zSigned = (la.v.direction >= 0 ? '+' : '−') + la.v.magnitude.toFixed(1)
          const bSigned = (la.v.beta >= 0 ? '+' : '−') + Math.abs(la.v.beta).toFixed(2)
          shortTxt = `${la.v.aa_change} · β=${bSigned} SD (Z=${zSigned})`
        } else if (la.v.y !== undefined && la.v.c !== undefined) {
          shortTxt = `${la.v.aa_change} · ${la.v.y}:${la.v.c} (case:ctrl)`
        }
        const tw = ctx.measureText(shortTxt).width + 12
        const th = 20
        const onRight = la.sx >= cssW * 0.5
        const bucket = onRight ? placedRightY : placedLeftY
        let lx = onRight ? Math.min(cssW - tw - 10, la.sx + 18) : Math.max(10, la.sx - tw - 18)
        let ly = Math.max(16, Math.min(cssH - 72, la.sy - 10))
        for (const py of bucket) {
          if (Math.abs(ly - py) < 24) ly = py + (ly >= py ? 25 : -25)
        }
        ly = Math.max(14, Math.min(cssH - 72, ly))
        bucket.push(ly)

        // Leader line
        ctx.beginPath()
        ctx.moveTo(la.sx, la.sy)
        ctx.lineTo(onRight ? lx : lx + tw, ly + th * 0.5)
        ctx.strokeStyle = la.col
        ctx.lineWidth = 1.25
        ctx.stroke()

        // Pill background
        ctx.fillStyle = 'rgba(6, 10, 20, 0.92)'
        ctx.strokeStyle = la.col
        ctx.lineWidth = 1.15
        ctx.beginPath()
        ctx.roundRect(lx, ly, tw, th, 6)
        ctx.fill()
        ctx.stroke()

        ctx.fillStyle = '#f8fafc'
        ctx.textBaseline = 'middle'
        ctx.fillText(shortTxt, lx + 6, ly + th * 0.5 + 0.5)
      }
    }

    projVarsRef.current = nextProjVars
  }, [data, geom, rot, zoom, pocketFocus, showLabels, showAllPockets, isQuantitative])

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
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-slate-800/80 bg-slate-950/80">
        <div className="flex items-center gap-2">
          <span className="inline-flex h-2.5 w-2.5 rounded-full bg-teal-400 shadow-[0_0_10px_#2dd4bf]" />
          <span className="font-mono text-sm font-bold text-white">
            {data ? `${data.gene_name}` : 'Select a protein'}
          </span>
          {data?.uniprot_id && (
            <span className="font-mono text-[11px] text-slate-400">({data.uniprot_id})</span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            onClick={() => setPocketFocus((s) => !s)}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-bold border transition ${
              pocketFocus
                ? 'bg-teal-500/20 text-teal-200 border-teal-400/50'
                : 'bg-slate-900 text-slate-300 border-slate-700 hover:border-slate-500'
            }`}
            title="Zoom directly onto the 30 Å druggable pocket domain vs. full folded structure"
          >
            <Crosshair className="w-3.5 h-3.5" />
            {pocketFocus ? 'Pocket Zoom' : 'Full Fold'}
          </button>
          <button
            onClick={() => setShowLabels((s) => !s)}
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] font-bold border transition ${
              showLabels
                ? 'bg-sky-500/20 text-sky-200 border-sky-400/50'
                : 'bg-slate-900 text-slate-400 border-slate-700 hover:border-slate-500'
            }`}
            title="Show or hide top pocket allele labels"
          >
            <Tag className="w-3 h-3" />
            Labels
          </button>
          <button
            onClick={() => setShowAllPockets((s) => !s)}
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] font-medium border transition ${
              showAllPockets
                ? 'bg-purple-500/20 text-purple-200 border-purple-500/40'
                : 'bg-slate-900 text-slate-300 border-slate-700 hover:border-slate-500'
            }`}
            title="Toggle all detected AlphaFold v6 cavities"
          >
            <Layers className="w-3 h-3" />
            {showAllPockets ? 'All' : 'Top'}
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
            onClick={() => { setRot({ yaw: 0.45, pitch: 0.24 }); setZoom(1.0) }}
            className="p-1.5 rounded-lg bg-slate-900 text-slate-300 border border-slate-700 hover:border-slate-500"
            title="Reset camera"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div className="relative h-[440px] w-full select-none">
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
              left: Math.min(hoveredVar.x + 14, 380),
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
            <div className="mt-0.5 text-slate-200 font-mono">{hoveredVar.v.label}</div>
            <div className="text-slate-400">AlphaMissense: {hoveredVar.v.am.toFixed(3)}</div>
          </div>
        )}

        {/* Clear bottom visual legend */}
        <div className="pointer-events-none absolute bottom-2.5 left-3 right-3 flex flex-wrap items-center justify-between gap-2 text-[10.5px] text-slate-300">
          <div className="flex flex-wrap items-center gap-3 rounded-lg bg-slate-950/88 border border-slate-800 px-3 py-1.5 backdrop-blur">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-teal-400" /> Pocket Cavity
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className={`h-2.5 w-2.5 rounded-full ${isQuantitative ? 'bg-emerald-400' : 'bg-rose-500'}`} />
              {isQuantitative ? 'Tall (+SD)' : 'Case Risk (+)'}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className={`h-2.5 w-2.5 rounded-full ${isQuantitative ? 'bg-rose-500' : 'bg-sky-400'}`} />
              {isQuantitative ? 'Short (−SD)' : 'Protective (−)'}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="text-amber-400 font-bold leading-none">★</span> Active Site
            </span>
            <span className="inline-flex items-center gap-1.5 text-slate-400">
              <span className="h-1.5 w-1.5 rounded-full bg-slate-400/70" /> Outside
            </span>
          </div>
          <div className="rounded-lg bg-slate-950/88 border border-slate-800 px-2.5 py-1 text-slate-400 font-mono">
            Drag to rotate • Hover spheres
          </div>
        </div>
      </div>

      {/* Driving Pocket Mutations Roster Strip */}
      {geom && geom.topDrivingVars.length > 0 && (
        <div className="border-t border-slate-800/80 bg-[#080e1d] px-4 py-3">
          <div className="flex flex-wrap items-center justify-between gap-1 mb-2">
            <span className="font-mono text-[10.5px] font-bold uppercase tracking-wider text-teal-400">
              Top Mutations Driving 3D Signal ({isQuantitative ? 'sBGMR Effect β in SD & Z' : 'sBBMR Case : Control Counts'})
            </span>
            {geom.topPocket && geom.topPocket.vol_A3 > 0 && (
              <span className="font-mono text-[10.5px] text-slate-400">
                Cavity: {Math.round(geom.topPocket.vol_A3).toLocaleString()} Å³ (~{(2 * Math.cbrt((3 * geom.topPocket.vol_A3) / (4 * Math.PI))).toFixed(1)} Å diam.)
              </span>
            )}
          </div>
          <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2 lg:grid-cols-3">
            {geom.topDrivingVars.map((v, idx) => {
              const isPos = v.direction >= 0
              const chipTone = isQuantitative
                ? isPos
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200'
                  : 'border-rose-500/40 bg-rose-500/10 text-rose-200'
                : isPos
                  ? 'border-rose-500/40 bg-rose-500/10 text-rose-200'
                  : 'border-sky-500/40 bg-sky-500/10 text-sky-200'
              const statText = isQuantitative && v.beta !== undefined
                ? `β=${v.beta >= 0 ? '+' : '−'}${Math.abs(v.beta).toFixed(2)} SD (Z=${v.direction >= 0 ? '+' : '−'}${v.magnitude.toFixed(1)})`
                : v.y !== undefined && v.c !== undefined
                  ? `${v.y} cases : ${v.c} ctrls`
                  : v.label
              return (
                <div
                  key={`${v.aa_change}-${idx}`}
                  className={`flex items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 font-mono text-[11px] ${chipTone}`}
                >
                  <span className="font-bold text-white shrink-0">p.{v.aa_change}</span>
                  <span className="truncate text-[10.5px]">{statText}</span>
                  <span className="text-[9.5px] opacity-75 shrink-0">AM {v.am.toFixed(2)}</span>
                </div>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
