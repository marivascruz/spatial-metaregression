import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  Atom,
  BookOpen,
  CheckCircle2,
  Download,
  ExternalLink,
  FileText,
  Filter,
  FlaskConical,
  Layers,
  Maximize2,
  PlayCircle,
  Search,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react'
import { MathTex } from './components/MathTex'
import { Protein3DViewer, Structure3DData } from './components/Protein3DViewer'

type TraitKey = 'bipolar' | 'epilepsy' | 'ibd' | 'height'

interface StructureIndexItem {
  id: string
  file: string
  gene_name: string
  trait: TraitKey
  group: string
  highlight_tag: string
  protein_name: string
  uniprot_id: string
  n_variants_3d_plotted: number
  metrics: {
    log10_BF_nonspatial: number
    log10_BF_unified_3D: number
    log10_BF_spatial_pocket: number
    log10_BF_pocket_sev: number
    log10_BF_spatial_cond: number
    log10_BF_global_pocket_sev: number
    log10_BF_global_pocket_sev_cond: number
    log10_BF_spatial_GP: number
    top_pocket_BF: number
    top_pocket_BF_lovo: number | null
    top_pocket_druggability: number
    top_pocket_vol_A3: number
    top_pocket_plddt: number
    top_pocket_span: string
    top_pocket_max_seq_sep: number
    has_opposing_pockets: boolean
    spatial_discovery_rescued: boolean
    n_var_total: number
    n_var_3d: number
    binder_tier: string
    binder_tractability_class: string
    chembl_max_phase: number
    chembl_n_potent_ligands: number
    drugbank_drugs: string
    pocket_uniprot_sites: string
    pocket_uniprot_domains: string
  }
}

interface CatalogRow {
  trait: string
  gene_name: string
  group: string
  scan_tag: string
  nonspatial: number
  unified_3D: number
  spatial_pocket: number
  pocket_sev: number
  spatial_cond: number
  global_pocket_sev: number
  global_pocket_sev_cond: number
  spatial_GP: number
  top_pocket_BF: number
  lovo: number | null
  druggability: number
  vol_A3: number
  plddt: number
  max_seq_sep: number
  span: string
  opposing_pockets: boolean
  rescued: boolean
  binder_tier: string
  tractability: string
  chembl_max_phase: number
  chembl_n_potent_ligands: number
  drugbank_drugs: string
  uniprot_sites: string
  protein_name: string
}

interface PortalData {
  atlas: {
    n_pdbs_processed: number
    n_unique_genes: number
    n_total_pockets: number
    n_pockets_D_ge_055: number
    n_pockets_D_ge_070: number
    median_pocket_vol_A3: number
    median_pocket_druggability: number
    median_pocket_plddt: number
    uniprot_validation: {
      n_uniprot_benchmark_proteins: number
      n_curated_site_residues: number
      recall_exact_pocket_lining: number
      recall_within_6A_of_pocket: number
      recall_within_6A_of_top3_pockets: number
      fold_enrichment_druggable_pocket: number
      residue_auroc_pocket_prox: number
    }
  }
  tractability_by_trait: Record<
    TraitKey,
    {
      n_unique_genes: number
      approved_drug: number
      clinical_probe: number
      white_space_prime: number
      moderate_allosteric: number
      cryptic_ppi: number
    }
  >
  structures_index: StructureIndexItem[]
  catalogs: Record<TraitKey, CatalogRow[]>
}

interface VideoChaptersData {
  total_duration_sec: number
  total_duration_label: string
  size_mb: number
  chapters: {
    id: number
    title: string
    start_sec: number
    start_label: string
    duration_sec: number
  }[]
}

const TRAIT_META: Record<
  TraitKey,
  {
    label: string
    short: string
    cohort: string
    engine: string
    accent: string
    pillBg: string
    summary: string
  }
> = {
  bipolar: {
    label: 'Bipolar Disorder',
    short: 'Bipolar (BipEx v2)',
    cohort: '64,435 cases / 168,101 controls • 6.66M LD-pruned sites',
    engine: 'sBBMR (Beta-Binomial Laplace)',
    accent: 'text-teal-300',
    pillBg: 'bg-teal-500/15 border-teal-500/40 text-teal-300',
    summary:
      'Top 6 exome-wide druggable-pocket × AM hits are ALL canonical synaptic/AIS/Ca²⁺/metalloprotease loci — rescuing SPTBN4 (ANK3 partner), ADAM10 (catalytic Zn²⁺), and nitisinone target HPD while resolving SHANK1’s 1,016 Å³ cavity.',
  },
  epilepsy: {
    label: 'Epilepsy',
    short: 'Epilepsy (Epi25)',
    cohort: 'EPI / DEE / GGE / NAFE • Ultra-rare AF ≤ 10⁻⁴ & AF ≤ 10⁻³',
    engine: 'sBBMR (Beta-Binomial Laplace)',
    accent: 'text-purple-300',
    pillBg: 'bg-purple-500/15 border-purple-500/40 text-purple-300',
    summary:
      'Rescues 7 ClinGen Mendelian epilepsy genes missed by BOTH Epi25 portal & non-spatial models (GRIN1 Gly688/732, IRF2BPL, KCNT1, SCN8A, SCN2A, SETD1B, RHOBTB2) and uncovers novel white-space K48 DUB MINDY2 (Cys266/His448).',
  },
  ibd: {
    label: 'Inflammatory Bowel Disease',
    short: 'IBD (CD / UC)',
    cohort: 'IBD / Crohn’s (CD) / Ulcerative Colitis (UC) • 3.24M sites',
    engine: 'sBBMR (Beta-Binomial Laplace)',
    accent: 'text-rose-300',
    pillBg: 'bg-rose-500/15 border-rose-500/40 text-rose-300',
    summary:
      'Rescues Paneth-cell ERAD adaptor SEL1L (CD, LOVO +2.40), autophagy regulator WDR81 (UC, cond +2.49), mucosal AGMAT, and protective 3D clusters at CYP3A5 heme Cys441 & SF3B1 (H3B-8800), while mapping NOD2 Walker-A ADP & PLCG1.',
  },
  height: {
    label: 'Standing Height',
    short: 'Height (826k WES)',
    cohort: '826,066 exomes • 11.92M LD-pruned coding variants (50.5 s)',
    engine: 'sBGMR-RE (Random-Effects Closed-Form Gaussian)',
    accent: 'text-emerald-300',
    pillBg: 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300',
    summary:
      'Random-effects sBGMR-RE (Perm FPR = 0.0002) rescues 17–22 height genes led by #1 exome conditional gain PCSK5 (2,056 Å³, 15.8 Å Ø, LOVO +8.71), ASH1L, LOX, UHRF1, NOG, DOT1L, and PTCH1 — and resolves 10 opposing-polarity landscapes headed by PTPN11 (LOVO +15.31), vosoritide target NPR2 (LOVO +11.03), and FBN1, alongside FGFR3.',
  },
}

const FIGURES = [
  {
    id: 'fig1',
    file: './figures/fig1_atlas_and_validation.png',
    title: 'Figure 1 • AlphaFold v6 Proteome Pocket Atlas & UniProt 200-Protein Validation',
    caption:
      '163,171 geometric cavities across 21,686 AlphaFold v6 structures (92,636 prime druggable D ≥ 0.70; median 192 Å³ = 7.2 Å linear diameter) achieving 96.6% recall within 6 Å and 85.2% exact pocket-lining recall on 2,375 curated UniProt active/binding sites (AUROC = 0.768).',
  },
  {
    id: 'fig2',
    file: './figures/fig2_calibration_and_perm_null.png',
    title: 'Figure 2 • Exome-Wide Calibration, 3D Permutation Null & LOVO Convergence',
    caption:
      'Flat length-invariant conditional 3D calibration across all four cohorts, zero giant-gene false positives (TTN < 0), 0.0000 conditional permutation FPR across 51,711 case-control pairs, 0.0002 (4/18,912, max +2.76) under random-effects sBGMR-RE in Standing Height, and multi-allele LOVO separation.',
  },
  {
    id: 'fig3',
    file: './figures/fig3_bipolar_spatial_discoveries.png',
    title: 'Figure 3 • Bipolar Disorder (BipEx v2) 3D Discoveries & Driving-Mutation Pockets',
    caption:
      'Top 6 exome-wide Pocket×AM hits are all canonical synaptic/AIS/Ca²⁺/metalloprotease loci, with 3D AlphaFold renders labeled with driving case:control counts and pocket diameters for SPTBN4 (1,400 Å³, 13.9 Å Ø), SHANK1 (1,016 Å³, 12.5 Å Ø, 191-aa convergence), and ADAM10 (Zn²⁺ active site).',
  },
  {
    id: 'fig4',
    file: './figures/fig4_epilepsy_and_ibd_spatial.png',
    title: 'Figure 4 • Epilepsy (Epi25) & Inflammatory Bowel Disease 3D Pocket Rescues',
    caption:
      'Rescuing 7 ClinGen Mendelian epilepsy genes (GRIN1 1,496 Å³, 14.2 Å Ø Gly688/516) plus novel white-space K48 DUB MINDY2 (472 Å³, 9.7 Å Ø, Cys266/His448), alongside IBD rescues SEL1L (Paneth ERAD), WDR81, AGMAT, CYP3A5 heme, and canonical NOD2 ADP (2,008 Å³, 15.7 Å Ø).',
  },
  {
    id: 'fig5',
    file: './figures/fig5_standing_height_sbgmr.png',
    title: 'Figure 5 • Standing Height Random-Effects sBGMR-RE & Opposing-Polarity Pockets',
    caption:
      '17 primary (22 total) rescued height genes led by #1 exome conditional gain PCSK5 (2,056 Å³, 15.8 Å Ø, +4.29 cond, LOVO +8.71) and 10 opposing-polarity pocket landscapes led by PTPN11 (LOVO +15.31) and vosoritide target NPR2 (784 Å³, 11.4 Å Ø, LOVO +11.03), with driving β (SD) & Z callouts.',
  },
  {
    id: 'fig6',
    file: './figures/fig6_binder_opportunity_atlas.png',
    title: 'Figure 6 • Cross-Trait Small-Molecule Binder & White-Space Druggable Pocket Atlas',
    caption:
      'Integrated UniProt, DrugBank, and ChEMBL tractability map across 206 unique spotlight genes distinguishing 10 approved repurposing targets, 41 clinical/probe targets, and 87 unliganded white-space prime druggable pockets.',
  },
]

function fmtSigned(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return `${v >= 0 ? '+' : ''}${v.toFixed(digits)}`
}

function tractBadge(cls: string) {
  if (cls.includes('Approved')) return 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
  if (cls.includes('Clinical') || cls.includes('Probe')) return 'bg-amber-500/15 text-amber-300 border-amber-500/40'
  if (cls.includes('White-Space')) return 'bg-teal-500/15 text-teal-300 border-teal-500/40'
  if (cls.includes('Moderate')) return 'bg-sky-500/15 text-sky-300 border-sky-500/40'
  return 'bg-slate-700/40 text-slate-300 border-slate-600/50'
}

function shortTract(cls: string) {
  if (cls.includes('Approved')) return 'Approved Drug'
  if (cls.includes('Clinical') || cls.includes('Probe')) return 'Clinical / Probe'
  if (cls.includes('White-Space')) return 'White-Space Prime'
  if (cls.includes('Moderate')) return 'Moderate / Allosteric'
  return 'Cryptic / Structural'
}

export default function App() {
  const [portal, setPortal] = useState<PortalData | null>(null)
  const [chapters, setChapters] = useState<VideoChaptersData | null>(null)
  const [activeTrait, setActiveTrait] = useState<TraitKey>('bipolar')
  const [selectedStructId, setSelectedStructId] = useState<string>('bipolar_SPTBN4')
  const [structCache, setStructCache] = useState<Record<string, Structure3DData>>({})
  const [loadingStruct, setLoadingStruct] = useState(false)

  // Table state
  const [tableTrait, setTableTrait] = useState<TraitKey | 'all'>('all')
  const [searchQ, setSearchQ] = useState('')
  const [onlyRescued, setOnlyRescued] = useState(false)
  const [onlyLovo, setOnlyLovo] = useState(false)
  const [onlyPrimeD, setOnlyPrimeD] = useState(false)
  const [onlyOpposing, setOnlyOpposing] = useState(false)

  // Video & Lightbox
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const [videoTime, setVideoTime] = useState(0)
  const [lightboxFig, setLightboxFig] = useState<(typeof FIGURES)[0] | null>(null)

  useEffect(() => {
    fetch('./data/spatial_portal_data.json')
      .then((r) => r.json())
      .then((d: PortalData) => {
        setPortal(d)
        const first = d.structures_index.find((s) => s.trait === 'bipolar')
        if (first) setSelectedStructId(first.id)
      })
      .catch(console.error)

    fetch('./data/video_chapters.json')
      .then((r) => r.json())
      .then((c: VideoChaptersData) => setChapters(c))
      .catch(console.error)
  }, [])

  // Load selected 3D structure JSON on demand
  useEffect(() => {
    if (!portal || !selectedStructId) return
    if (structCache[selectedStructId]) return
    const item = portal.structures_index.find((s) => s.id === selectedStructId)
    if (!item) return
    setLoadingStruct(true)
    fetch(`./${item.file}`)
      .then((r) => r.json())
      .then((data: Structure3DData) => {
        setStructCache((prev) => ({ ...prev, [selectedStructId]: data }))
      })
      .catch(console.error)
      .finally(() => setLoadingStruct(false))
  }, [portal, selectedStructId, structCache])

  const traitStructs = useMemo(() => {
    if (!portal) return []
    return portal.structures_index.filter((s) => s.trait === activeTrait)
  }, [portal, activeTrait])

  const selectedMeta = useMemo(() => {
    if (!portal) return null
    return portal.structures_index.find((s) => s.id === selectedStructId) || traitStructs[0] || null
  }, [portal, selectedStructId, traitStructs])

  const selectedStructData = selectedMeta ? structCache[selectedMeta.id] || null : null

  const structIdByGeneTrait = useMemo(() => {
    const map = new Map<string, StructureIndexItem>()
    if (portal) {
      for (const s of portal.structures_index) {
        map.set(`${s.trait}:${s.gene_name}`, s)
      }
    }
    return map
  }, [portal])

  const handleTraitSwitch = (tr: TraitKey) => {
    setActiveTrait(tr)
    if (portal) {
      const first = portal.structures_index.find((s) => s.trait === tr)
      if (first) setSelectedStructId(first.id)
    }
  }

  const jumpTo3D = (tr: TraitKey, gene: string) => {
    const item = structIdByGeneTrait.get(`${tr}:${gene}`)
    if (!item) return
    setActiveTrait(tr)
    setSelectedStructId(item.id)
    document.getElementById('explorer-3d')?.scrollIntoView({ behavior: 'smooth' })
  }

  // Filtered discovery table
  const filteredCatalog = useMemo(() => {
    if (!portal) return []
    const allRows: (CatalogRow & { traitKey: TraitKey })[] = []
    const keys: TraitKey[] = tableTrait === 'all' ? ['bipolar', 'epilepsy', 'ibd', 'height'] : [tableTrait]
    for (const k of keys) {
      for (const r of portal.catalogs[k] || []) {
        allRows.push({ ...r, traitKey: k })
      }
    }
    const q = searchQ.trim().toLowerCase()
    return allRows
      .filter((r) => {
        if (onlyRescued && !r.rescued) return false
        if (onlyLovo && (r.lovo === null || r.lovo < 1.5)) return false
        if (onlyPrimeD && r.druggability < 0.7) return false
        if (onlyOpposing && !r.opposing_pockets) return false
        if (q) {
          const hay = `${r.gene_name} ${r.group} ${r.protein_name} ${r.uniprot_sites} ${r.drugbank_drugs} ${r.tractability}`.toLowerCase()
          if (!hay.includes(q)) return false
        }
        return true
      })
      .slice(0, 140)
  }, [portal, tableTrait, searchQ, onlyRescued, onlyLovo, onlyPrimeD, onlyOpposing])

  const jumpVideo = (sec: number) => {
    if (videoRef.current) {
      videoRef.current.currentTime = sec
      videoRef.current.play().catch(() => {})
    }
  }

  return (
    <div className="min-h-screen bg-[#060913] text-slate-100">
      {/* Top Sticky Nav */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#060913]/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <a
              href="https://marivascruz.github.io/"
              className="flex h-9 w-9 overflow-hidden rounded-lg border border-teal-500/40 bg-[#070b18] hover:border-teal-400 transition"
              title="Back to marivascruz.github.io"
            >
              <img src="./img/sbmr_logo.png" alt="sbmr emblem" className="h-full w-full object-cover" />
            </a>
            <div>
              <div className="text-sm font-bold leading-tight text-white">sbmr • 3D Spatial Meta-Regression</div>
              <div className="font-mono text-[11px] text-slate-400">Rivas Lab @ Stanford • AlphaFold v6</div>
            </div>
          </div>

          <nav className="hidden items-center gap-5 text-xs font-semibold text-slate-300 md:flex">
            <a href="#explorer-3d" className="hover:text-teal-300 transition">3D Explorer</a>
            <a href="#video" className="hover:text-teal-300 transition">3B1B Video</a>
            <a href="#math" className="hover:text-teal-300 transition">Methods &amp; Null</a>
            <a href="#catalog" className="hover:text-teal-300 transition">Missed Signals</a>
            <a href="#binders" className="hover:text-teal-300 transition">Binder Atlas</a>
            <a href="#figures" className="hover:text-teal-300 transition">Figures &amp; Paper</a>
          </nav>

          <div className="flex items-center gap-2">
            <a
              href="./docs/spatial_metaregression_manuscript.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-teal-500/40 bg-teal-500/15 px-3 py-1.5 text-xs font-bold text-teal-200 hover:bg-teal-500/25 transition"
            >
              <FileText className="h-3.5 w-3.5" />
              PDF Paper
            </a>
            <a
              href="https://marivascruz.github.io/"
              className="hidden sm:inline-flex items-center gap-1 rounded-lg border border-slate-700/80 bg-slate-900/70 px-2.5 py-1.5 text-xs font-semibold text-slate-300 hover:border-slate-500 hover:text-white transition"
            >
              Lab Home
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>
        </div>
      </header>

      {/* Hero Section */}
      <section className="relative overflow-hidden border-b border-slate-800/80 bg-blackboard-grid py-14 sm:py-18">
        <div
          className="pointer-events-none absolute -top-28 left-1/2 h-80 w-[780px] -translate-x-1/2 rounded-full opacity-50 blur-3xl"
          style={{
            background:
              'radial-gradient(circle, rgba(45,212,191,0.22) 0%, rgba(56,189,248,0.14) 50%, transparent 75%)',
          }}
        />
        <div className="relative mx-auto max-w-7xl px-4 sm:px-6">
          <div className="flex flex-wrap items-center gap-2 mb-5">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-500/40 bg-teal-500/10 px-3 py-1 font-mono text-[11px] font-semibold text-teal-300">
              <Atom className="h-3.5 w-3.5" />
              21,686 AlphaFold v6 Structures • 163,171 Pockets
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-500/40 bg-sky-500/10 px-3 py-1 font-mono text-[11px] font-semibold text-sky-300">
              sBBMR (Case–Control) &amp; sBGMR (Exact Gaussian)
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/10 px-3 py-1 font-mono text-[11px] font-semibold text-emerald-300">
              <ShieldCheck className="h-3.5 w-3.5" />
              0.0000 Conditional 3D Permutation FPR
            </span>
          </div>

          <h1 className="max-w-4xl text-3xl font-extrabold tracking-tight text-white sm:text-5xl leading-[1.12]">
            Three-Dimensional Spatial Bayesian Meta-Regression on{' '}
            <span className="bg-gradient-to-r from-teal-300 via-sky-300 to-emerald-300 bg-clip-text text-transparent">
              AlphaFold Structures Uncovers Missed Disease Signals
            </span>
          </h1>
          <p className="mt-4 max-w-3xl text-base text-slate-300 sm:text-lg leading-relaxed">
            Uncovering missed rare-variant risk loci, opposing-polarity pocket architectures, and
            genetically validated small-molecule binding cavities across{' '}
            <strong className="text-white">Bipolar Disorder (BipEx v2)</strong>,{' '}
            <strong className="text-white">Epilepsy (Epi25)</strong>,{' '}
            <strong className="text-white">Inflammatory Bowel Disease</strong>, and{' '}
            <strong className="text-white">Standing Height (826,066 WES)</strong>.
          </p>

          <div className="mt-7 flex flex-wrap gap-3">
            <a
              href="#explorer-3d"
              className="inline-flex items-center gap-2 rounded-xl bg-teal-400 px-5 py-2.5 text-sm font-extrabold text-slate-950 shadow-lg shadow-teal-500/20 hover:bg-teal-300 transition"
            >
              <Atom className="h-4 w-4" />
              Explore 44 Live 3D Pockets
            </a>
            <a
              href="#video"
              className="inline-flex items-center gap-2 rounded-xl border border-sky-500/50 bg-sky-500/15 px-5 py-2.5 text-sm font-bold text-sky-200 hover:bg-sky-500/25 transition"
            >
              <PlayCircle className="h-4 w-4" />
              Watch 3Blue1Brown Video (6:36)
            </a>
            <a
              href="./docs/spatial_metaregression_manuscript.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/80 px-5 py-2.5 text-sm font-bold text-slate-200 hover:border-slate-500 hover:text-white transition"
            >
              <BookOpen className="h-4 w-4" />
              Research Manuscript (PDF)
            </a>
          </div>

          {/* KPI Stat Cards */}
          <div className="mt-10 grid grid-cols-2 gap-3.5 lg:grid-cols-4">
            <div className="rounded-2xl border border-slate-800 bg-[#0b1120]/90 p-4">
              <div className="font-mono text-[11px] uppercase tracking-wider text-teal-400">AlphaFold v6 Atlas</div>
              <div className="mt-1 text-2xl font-extrabold text-white">163,171</div>
              <div className="mt-0.5 text-xs text-slate-400">
                Geometric cavities across 21,686 PDBs (92,636 prime D ≥ 0.70)
              </div>
            </div>
            <div className="rounded-2xl border border-slate-800 bg-[#0b1120]/90 p-4">
              <div className="font-mono text-[11px] uppercase tracking-wider text-sky-400">UniProt Validation</div>
              <div className="mt-1 text-2xl font-extrabold text-white">96.6%</div>
              <div className="mt-0.5 text-xs text-slate-400">
                Recall within 6 Å across 2,375 active/binding sites (85.2% exact lining)
              </div>
            </div>
            <div className="rounded-2xl border border-slate-800 bg-[#0b1120]/90 p-4">
              <div className="font-mono text-[11px] uppercase tracking-wider text-emerald-400">3D Permutation Null</div>
              <div className="mt-1 text-2xl font-extrabold text-white">0 / 51,711</div>
              <div className="mt-0.5 text-xs text-slate-400">
                0.0000 conditional FPR &amp; 0 giant-gene FPs across Bipolar, Epilepsy &amp; IBD
              </div>
            </div>
            <div className="rounded-2xl border border-slate-800 bg-[#0b1120]/90 p-4">
              <div className="font-mono text-[11px] uppercase tracking-wider text-amber-400">Binder Opportunities</div>
              <div className="mt-1 text-2xl font-extrabold text-white">87 White-Space</div>
              <div className="mt-0.5 text-xs text-slate-400">
                Unliganded prime pockets + 12 approved drugs &amp; 43 clinical/probe targets
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 1: Interactive 3D AlphaFold Pocket Explorer */}
      <section id="explorer-3d" className="mx-auto max-w-7xl px-4 py-14 sm:px-6">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <div className="font-mono text-xs font-bold uppercase tracking-wider text-teal-400">
              Interactive 3D Structural Discovery Atlas
            </div>
            <h2 className="mt-1 text-2xl font-extrabold text-white sm:text-3xl">
              44 Flagship AlphaFold v6 Pockets &amp; Rare Variant Landscapes
            </h2>
          </div>
          <div className="flex flex-wrap gap-2">
            {(['bipolar', 'epilepsy', 'ibd', 'height'] as TraitKey[]).map((tk) => (
              <button
                key={tk}
                onClick={() => handleTraitSwitch(tk)}
                className={`rounded-xl border px-3.5 py-2 text-xs font-bold transition ${
                  activeTrait === tk
                    ? 'border-teal-400 bg-teal-500/20 text-white shadow-sm shadow-teal-500/20'
                    : 'border-slate-800 bg-slate-900/70 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                }`}
              >
                {TRAIT_META[tk].short}
              </button>
            ))}
          </div>
        </div>

        {/* Trait Banner */}
        <div className="mt-4 rounded-2xl border border-slate-800 bg-[#0b1222] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <span className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-bold ${TRAIT_META[activeTrait].pillBg}`}>
                {TRAIT_META[activeTrait].engine}
              </span>
              <span className="font-mono text-xs text-slate-400">{TRAIT_META[activeTrait].cohort}</span>
            </div>
          </div>
          <p className="mt-2 text-sm text-slate-300">{TRAIT_META[activeTrait].summary}</p>
        </div>

        {/* 3-Column Interactive Studio: Gene List | Live 3D Canvas | Structural & Binder HUD */}
        <div className="mt-5 grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Left: 11 Spotlight Genes Selector */}
          <div className="lg:col-span-3 flex flex-col gap-1.5 max-h-[540px] overflow-y-auto pr-1">
            {traitStructs.map((s) => {
              const active = selectedMeta?.id === s.id
              const bestSp = Math.max(
                s.metrics.log10_BF_spatial_pocket,
                s.metrics.log10_BF_pocket_sev,
                s.metrics.log10_BF_spatial_cond,
                s.metrics.log10_BF_global_pocket_sev,
                s.metrics.log10_BF_spatial_GP
              )
              const isRescued = s.metrics.log10_BF_nonspatial < 2.0 && bestSp >= 2.0
              return (
                <button
                  key={s.id}
                  onClick={() => setSelectedStructId(s.id)}
                  className={`w-full rounded-xl border p-3 text-left transition ${
                    active
                      ? 'border-teal-400/80 bg-teal-950/35 shadow-md shadow-teal-500/10'
                      : 'border-slate-800/90 bg-[#0b1120] hover:border-slate-700 hover:bg-slate-900/70'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono text-sm font-extrabold italic text-white">{s.gene_name}</span>
                    <div className="flex items-center gap-1">
                      {isRescued && (
                        <span className="rounded bg-teal-500/20 px-1.5 py-0.5 font-mono text-[9px] font-bold text-teal-300">
                          RESCUED
                        </span>
                      )}
                      {s.metrics.has_opposing_pockets && (
                        <span className="rounded bg-amber-500/20 px-1.5 py-0.5 font-mono text-[9px] font-bold text-amber-300">
                          OPPOSING
                        </span>
                      )}
                      {s.metrics.chembl_max_phase >= 4 && (
                        <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 font-mono text-[9px] font-bold text-emerald-300">
                          FDA
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="mt-1 line-clamp-1 text-[11px] text-slate-400">{s.highlight_tag}</div>
                  <div className="mt-1.5 flex items-center justify-between font-mono text-[10px] text-slate-400">
                    <span>Non-sp {fmtSigned(s.metrics.log10_BF_nonspatial)}</span>
                    <span className="text-teal-300 font-bold">3D {fmtSigned(bestSp)}</span>
                    <span>D={s.metrics.top_pocket_druggability.toFixed(2)}</span>
                  </div>
                </button>
              )
            })}
          </div>

          {/* Center: Live Rotatable 3D AlphaFold Canvas */}
          <div className="lg:col-span-6">
            <Protein3DViewer
              data={selectedStructData}
              loading={loadingStruct || !selectedStructData}
              isQuantitative={activeTrait === 'height'}
            />
          </div>

          {/* Right: 5-Axis Telemetry & Binder HUD */}
          <div className="lg:col-span-3 flex flex-col gap-3 rounded-2xl border border-slate-800 bg-[#0b1120] p-4">
            {selectedMeta ? (
              <>
                <div>
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-lg font-extrabold italic text-white">
                      {selectedMeta.gene_name}
                    </span>
                    <span className="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                      {selectedMeta.group}
                    </span>
                  </div>
                  <div className="mt-0.5 text-xs text-slate-300 line-clamp-2">
                    {selectedMeta.protein_name || selectedMeta.highlight_tag}
                  </div>
                  {selectedMeta.uniprot_id && (
                    <a
                      href={`https://www.uniprot.org/uniprotkb/${selectedMeta.uniprot_id}`}
                      target="_blank"
                      rel="noreferrer"
                      className="mt-1 inline-flex items-center gap-1 font-mono text-[11px] text-sky-400 hover:underline"
                    >
                      UniProt {selectedMeta.uniprot_id}
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  )}
                </div>

                {/* Tractability badge */}
                {selectedMeta.metrics.binder_tractability_class && (
                  <div
                    className={`rounded-xl border px-3 py-2 text-xs font-bold ${tractBadge(
                      selectedMeta.metrics.binder_tractability_class
                    )}`}
                  >
                    <div className="flex items-center gap-1.5">
                      <FlaskConical className="h-3.5 w-3.5 shrink-0" />
                      <span>{shortTract(selectedMeta.metrics.binder_tractability_class)}</span>
                    </div>
                    {selectedMeta.metrics.chembl_n_potent_ligands > 0 && (
                      <div className="mt-0.5 font-mono text-[10px] opacity-85">
                        {selectedMeta.metrics.chembl_n_potent_ligands.toLocaleString()} ChEMBL ligands (pChEMBL ≥ 6)
                      </div>
                    )}
                  </div>
                )}

                {/* 5-Axis Evidence Telemetry */}
                <div className="space-y-1.5 rounded-xl border border-slate-800/90 bg-slate-950/60 p-3 font-mono text-[11px]">
                  <div className="mb-1 text-[10px] font-bold uppercase tracking-wider text-slate-400">
                    Evidence Telemetry (log₁₀ BF)
                  </div>
                  {[
                    ['Non-Spatial (M1–M7)', selectedMeta.metrics.log10_BF_nonspatial, 'text-slate-200'],
                    ['Unified 3D Joint', selectedMeta.metrics.log10_BF_unified_3D, 'text-sky-300'],
                    ['3D Pocket BMA', selectedMeta.metrics.log10_BF_spatial_pocket, 'text-teal-300'],
                    ['Conditional 3D Gain', selectedMeta.metrics.log10_BF_spatial_cond, 'text-amber-300'],
                    ['Global Pocket × AM', selectedMeta.metrics.log10_BF_global_pocket_sev, 'text-emerald-300'],
                    ['3D RBF GP Field', selectedMeta.metrics.log10_BF_spatial_GP, 'text-purple-300'],
                    ['Multi-Allele LOVO', selectedMeta.metrics.top_pocket_BF_lovo, 'text-rose-300'],
                  ].map(([lbl, val, col]) => (
                    <div key={String(lbl)} className="flex items-center justify-between">
                      <span className="text-slate-400">{lbl}</span>
                      <span className={`font-bold ${col}`}>{fmtSigned(val as number | null)}</span>
                    </div>
                  ))}
                </div>

                {/* Pocket Geometry */}
                <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                  <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-2">
                    <div className="text-[10px] text-slate-400">Druggability</div>
                    <div className="font-bold text-teal-300">
                      D = {selectedMeta.metrics.top_pocket_druggability.toFixed(2)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-2">
                    <div className="text-[10px] text-slate-400">Cavity Vol (Eq. Ø)</div>
                    <div className="font-bold text-white">
                      {selectedMeta.metrics.top_pocket_vol_A3 > 0
                        ? `${Math.round(selectedMeta.metrics.top_pocket_vol_A3).toLocaleString()} Å³ (${(
                            2 * Math.cbrt((3 * selectedMeta.metrics.top_pocket_vol_A3) / (4 * Math.PI))
                          ).toFixed(1)} Å)`
                        : '3D Patch'}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-2">
                    <div className="text-[10px] text-slate-400">1D Seq Span</div>
                    <div className="font-bold text-amber-300">
                      {selectedMeta.metrics.top_pocket_max_seq_sep} aa
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-2">
                    <div className="text-[10px] text-slate-400">Pocket pLDDT</div>
                    <div className="font-bold text-sky-300">
                      {selectedMeta.metrics.top_pocket_plddt.toFixed(1)}
                    </div>
                  </div>
                </div>

                {/* UniProt Active Sites / DrugBank */}
                {selectedMeta.metrics.pocket_uniprot_sites && (
                  <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-2.5 text-[11px]">
                    <div className="font-mono text-[10px] font-bold uppercase text-amber-300">
                      UniProt Active / Binding Site Overlap
                    </div>
                    <div className="mt-0.5 text-slate-200 leading-snug">
                      {selectedMeta.metrics.pocket_uniprot_sites}
                    </div>
                  </div>
                )}
                {selectedMeta.metrics.drugbank_drugs && (
                  <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-2.5 text-[11px]">
                    <div className="font-mono text-[10px] font-bold uppercase text-emerald-300">
                      DrugBank / Known Modulators
                    </div>
                    <div className="mt-0.5 text-slate-200 leading-snug line-clamp-2">
                      {selectedMeta.metrics.drugbank_drugs}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="text-xs text-slate-400">Loading structural catalog...</div>
            )}
          </div>
        </div>
      </section>

      {/* SECTION 2: 3Blue1Brown-Style Explainer Video */}
      <section id="video" className="border-y border-slate-800/80 bg-[#080d1a] py-14">
        <div className="mx-auto max-w-7xl px-4 sm:px-6">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <div className="font-mono text-xs font-bold uppercase tracking-wider text-sky-400">
                3Blue1Brown-Style Mathematical &amp; Structural Walkthrough
              </div>
              <h2 className="mt-1 text-2xl font-extrabold text-white sm:text-3xl">
                Animated Video Explainer ({chapters?.total_duration_label || '6:36'}, 1080p)
              </h2>
            </div>
            <a
              href="./video/spatial_metaregression_3b1b_explainer.mp4"
              download
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-300 hover:border-sky-400 hover:text-white transition"
            >
              <Download className="h-3.5 w-3.5" />
              Download MP4 ({chapters ? `${chapters.size_mb} MB` : '25 MB'})
            </a>
          </div>

          <div className="mt-6 grid grid-cols-1 gap-5 lg:grid-cols-12">
            <div className="lg:col-span-8">
              <div className="overflow-hidden rounded-2xl border border-slate-800 bg-black shadow-2xl">
                <video
                  ref={videoRef}
                  controls
                  preload="metadata"
                  onTimeUpdate={(e) => setVideoTime(e.currentTarget.currentTime)}
                  className="aspect-video w-full"
                  src="./video/spatial_metaregression_3b1b_explainer.mp4"
                />
              </div>
            </div>

            <div className="lg:col-span-4 flex flex-col gap-1.5 rounded-2xl border border-slate-800 bg-[#0b1120] p-4">
              <div className="mb-1 flex items-center justify-between">
                <span className="font-mono text-xs font-bold uppercase tracking-wider text-teal-400">
                  Interactive Chapters
                </span>
                <span className="font-mono text-[11px] text-slate-400">Click to jump</span>
              </div>
              {(chapters?.chapters || []).map((ch, idx) => {
                const nextStart = chapters?.chapters[idx + 1]?.start_sec ?? 99999
                const isCur = videoTime >= ch.start_sec && videoTime < nextStart
                return (
                  <button
                    key={ch.id}
                    onClick={() => jumpVideo(ch.start_sec)}
                    className={`flex items-center justify-between gap-3 rounded-xl border px-3 py-2.5 text-left transition ${
                      isCur
                        ? 'border-teal-400/70 bg-teal-500/15 text-white'
                        : 'border-slate-800/80 bg-slate-950/40 text-slate-300 hover:border-slate-700 hover:text-white'
                    }`}
                  >
                    <div className="flex items-center gap-2.5">
                      <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-slate-800 font-mono text-[11px] font-bold text-teal-300">
                        {ch.id}
                      </span>
                      <span className="text-xs font-semibold leading-snug">{ch.title}</span>
                    </div>
                    <span className="font-mono text-[11px] text-slate-400 shrink-0">{ch.start_label}</span>
                  </button>
                )
              })}
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 3: Mathematical Framework & Calibration Null Audit */}
      <section id="math" className="mx-auto max-w-7xl px-4 py-14 sm:px-6">
        <div className="font-mono text-xs font-bold uppercase tracking-wider text-teal-400">
          Dual-Channel Statistical Architecture
        </div>
        <h2 className="mt-1 text-2xl font-extrabold text-white sm:text-3xl">
          Pseudocount-Free sBBMR, Exact Closed-Form sBGMR &amp; Calibration Audits
        </h2>

        <div className="mt-6 grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="rounded-2xl border border-sky-500/30 bg-[#0b1120] p-5">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-sky-300">Binary Case–Control Exomes (sBBMR)</h3>
              <span className="font-mono text-[11px] text-slate-400">Bipolar • Epilepsy • IBD</span>
            </div>
            <div className="mt-3 overflow-x-auto text-slate-100">
              <MathTex
                display
                tex="y_i \mid m_i, p_i \sim \mathrm{BetaBinomial}\!\left(m_i,\;\phi_g p_i,\;\phi_g(1-p_i)\right)"
              />
              <MathTex
                display
                tex="\mathrm{logit}(p_i) = \eta_{0,s(i)} + \alpha_g + \mathbf{x}_i^\top\boldsymbol{\beta}_g + \gamma_k\,\psi_{i,k}^{\mathrm{3D}}\cdot x_{\mathrm{AM},i}"
              />
            </div>
            <p className="mt-2 text-xs text-slate-400 leading-relaxed">
              Exact Bernoulli likelihood on singletons (<MathTex tex="m_i=1" />), empirical-Bayes coverage-stratum
              offsets <MathTex tex="\eta_{0,s(i)}" />, and cohort overdispersion <MathTex tex="\hat{\phi}_c" />.
              Interacting 3D pocket proximity with AlphaMissense lets benign variants inside the very same pocket
              serve as local coverage and stratification controls.
            </p>
          </div>

          <div className="rounded-2xl border border-emerald-500/30 bg-[#0b1120] p-5">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-emerald-300">Quantitative Traits (Random-Effects sBGMR-RE)</h3>
              <span className="font-mono text-[11px] text-slate-400">Standing Height (826k WES)</span>
            </div>
            <div className="mt-3 overflow-x-auto text-slate-100">
              <MathTex
                display
                tex="\tilde{\beta}_i \mid \mathbf{x}_i, \psi_{i,k} \sim \mathcal{N}\!\left(\mu_0 + \alpha_g + \mathbf{x}_i^\top\boldsymbol{\beta}_g + \gamma_k\,\psi_{i,k},\;\hat{\lambda}\,\mathrm{SE}_i^2 + \hat{\tau}_{\mathrm{var},g}^2\right)"
              />
              <MathTex
                display
                tex="\ln\mathrm{BF}_k = \frac{1}{2}\left[\mathbf{b}_k^\top \mathbf{H}_k^{-1}\mathbf{b}_k - \ln\left|\mathbf{I} + \mathbf{\Sigma}_0\mathbf{X}_k^\top\mathbf{W}_{\mathrm{RE}}\mathbf{X}_k\right|\right]"
              />
            </div>
            <p className="mt-2 text-xs text-slate-400 leading-relaxed">
              Exact closed-form DerSimonian–Laird random-effects variance (τ²<sub>var,g</sub>) plus standardized
              residual Winsorization (|z<sub>RE</sub>| ≤ 3.5) scans 19,009 autosomal genes and 11.92M LD-pruned coding
              sites in 50.5 s at 0.0002 permutation FPR (4/18,912) while resolving 10 opposing-polarity pocket
              architectures.
            </p>
          </div>
        </div>

        {/* Calibration & Permutation Null Table */}
        <div className="mt-6 overflow-hidden rounded-2xl border border-slate-800 bg-[#0b1120]">
          <div className="border-b border-slate-800 px-5 py-3.5 flex items-center justify-between">
            <span className="text-sm font-bold text-white">
              Exome-Wide Calibration &amp; Full-Exome 3D Coordinate-Permutation Null Audit
            </span>
            <span className="font-mono text-xs text-emerald-300">LD-Pruned |r| ≤ 0.05 • IGLL5 Excluded</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-950/60 font-mono text-[11px] text-slate-400">
                <tr>
                  <th className="px-4 py-3">Cohort (Primary)</th>
                  <th className="px-3 py-3">Engine</th>
                  <th className="px-3 py-3 text-right">LD-Pruned Sites</th>
                  <th className="px-3 py-3 text-right">3D Genes</th>
                  <th className="px-3 py-3 text-right">Med Cond BF</th>
                  <th className="px-3 py-3 text-right">Giants ≥ 2</th>
                  <th className="px-3 py-3 text-right">Perm Cond ≥ 2</th>
                  <th className="px-3 py-3 text-right">Perm FPR</th>
                  <th className="px-3 py-3 text-right">3D Rescued</th>
                  <th className="px-4 py-3 text-right">LOVO ≥ 1.5</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                {[
                  ['Bipolar Disorder (BipEx v2)', 'sBBMR', '6,657,621', '17,869', '−0.038', '0 / 291', '0 / 17,869', '0.0000', '18', '5'],
                  ['Epilepsy (Epi25 EPI/DEE/GGE/NAFE)', 'sBBMR', '2,903,177*', '16,933*', '−0.020', '0 / 24*', '0 / 16,933', '0.0000', '25 (29†)', '7 (9†)'],
                  ['IBD (Combined / CD / UC)', 'sBBMR', '3,237,947*', '16,909*', '−0.049', '0 / 35*', '0 / 16,909', '0.0000', '26', '6'],
                  ['Standing Height (826k WES)', 'sBGMR-RE', '11,917,677', '18,912', '−0.286', 'TTN −0.32', '4 / 18,912‡', '0.0002', '17 (22)', '10 (12)'],
                ].map((row) => (
                  <tr key={row[0]} className="hover:bg-slate-900/50">
                    <td className="px-4 py-3 font-sans font-semibold text-white">{row[0]}</td>
                    <td className="px-3 py-3 text-sky-300">{row[1]}</td>
                    <td className="px-3 py-3 text-right text-slate-300">{row[2]}</td>
                    <td className="px-3 py-3 text-right text-slate-300">{row[3]}</td>
                    <td className="px-3 py-3 text-right text-slate-300">{row[4]}</td>
                    <td className="px-3 py-3 text-right font-bold text-emerald-300">{row[5]}</td>
                    <td className="px-3 py-3 text-right font-bold text-emerald-300">{row[6]}</td>
                    <td className="px-3 py-3 text-right font-bold text-teal-300">{row[7]}</td>
                    <td className="px-3 py-3 text-right font-bold text-amber-300">{row[8]}</td>
                    <td className="px-4 py-3 text-right font-bold text-white">{row[9]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="border-t border-slate-800 px-5 py-2.5 text-[11px] text-slate-400">
            *Flagship combined group counts shown (0 giant FPs across every subtype). †AF ≤ 10⁻³ sensitivity. ‡Full-exome 3D coordinate permutation under calibrated random-effects sBGMR-RE (99th percentile +0.47, max +2.76 across all 18,912 genes).
          </div>
        </div>
      </section>

      {/* SECTION 4: Searchable Missed-Opportunity & 3D Discovery Explorer */}
      <section id="catalog" className="border-y border-slate-800/80 bg-[#080d1a] py-14">
        <div className="mx-auto max-w-7xl px-4 sm:px-6">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <div className="font-mono text-xs font-bold uppercase tracking-wider text-amber-400">
                Interactive Exome-Wide Discovery Browser
              </div>
              <h2 className="mt-1 text-2xl font-extrabold text-white sm:text-3xl">
                Missed Opportunities, Rescued Pockets &amp; Opposing-Polarity Loci
              </h2>
            </div>
            <div className="font-mono text-xs text-slate-400">
              Showing {filteredCatalog.length} loci • Click any <span className="text-teal-300">3D View</span> badge to inspect structure
            </div>
          </div>

          {/* Filter Toolbar */}
          <div className="mt-5 flex flex-wrap items-center gap-2.5 rounded-2xl border border-slate-800 bg-[#0b1120] p-3.5">
            <div className="relative flex-1 min-w-[210px]">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" />
              <input
                type="text"
                value={searchQ}
                onChange={(e) => setSearchQ(e.target.value)}
                placeholder="Filter gene, drug (sildenafil, nitisinone), or site (Cys266, Zn)..."
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950 py-2 pl-9 pr-3 text-xs text-white placeholder-slate-500 focus:border-teal-400 focus:outline-none"
              />
            </div>

            <select
              value={tableTrait}
              onChange={(e) => setTableTrait(e.target.value as TraitKey | 'all')}
              className="rounded-xl border border-slate-700/80 bg-slate-950 px-3 py-2 text-xs font-semibold text-slate-200 focus:border-teal-400 focus:outline-none"
            >
              <option value="all">All 4 Traits</option>
              <option value="bipolar">Bipolar Disorder</option>
              <option value="epilepsy">Epilepsy (Epi25)</option>
              <option value="ibd">IBD (CD / UC)</option>
              <option value="height">Standing Height</option>
            </select>

            {[
              ['Rescued Only', onlyRescued, setOnlyRescued],
              ['LOVO ≥ 1.5', onlyLovo, setOnlyLovo],
              ['Prime D ≥ 0.70', onlyPrimeD, setOnlyPrimeD],
              ['Opposing Pockets', onlyOpposing, setOnlyOpposing],
            ].map(([lbl, active, setter]) => (
              <button
                key={String(lbl)}
                onClick={() => (setter as React.Dispatch<React.SetStateAction<boolean>>)((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-bold transition ${
                  active
                    ? 'border-teal-400 bg-teal-500/20 text-teal-200'
                    : 'border-slate-700/80 bg-slate-950 text-slate-400 hover:text-slate-200'
                }`}
              >
                <Filter className="h-3 w-3" />
                {String(lbl)}
              </button>
            ))}
          </div>

          {/* Results Table */}
          <div className="mt-4 overflow-hidden rounded-2xl border border-slate-800 bg-[#0b1120]">
            <div className="max-h-[520px] overflow-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 z-10 border-b border-slate-800 bg-slate-950 font-mono text-[10.5px] uppercase text-slate-400">
                  <tr>
                    <th className="px-4 py-3">Gene</th>
                    <th className="px-3 py-3">Trait / Group</th>
                    <th className="px-2.5 py-3 text-right">Non-Sp</th>
                    <th className="px-2.5 py-3 text-right">3D Pocket</th>
                    <th className="px-2.5 py-3 text-right">Cond 3D</th>
                    <th className="px-2.5 py-3 text-right">GlobPock</th>
                    <th className="px-2.5 py-3 text-right">LOVO</th>
                    <th className="px-2.5 py-3 text-right">D / Vol</th>
                    <th className="px-3 py-3">Binder Tractability &amp; Site</th>
                    <th className="px-3 py-3 text-right">3D</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {filteredCatalog.map((r, i) => {
                    const has3D = structIdByGeneTrait.has(`${r.traitKey}:${r.gene_name}`)
                    return (
                      <tr key={`${r.traitKey}-${r.gene_name}-${r.group}-${i}`} className="hover:bg-slate-900/60">
                        <td className="px-4 py-2.5">
                          <div className="flex items-center gap-1.5">
                            <span className="font-mono text-xs font-extrabold italic text-white">{r.gene_name}</span>
                            {r.rescued && (
                              <span className="rounded bg-teal-500/20 px-1.5 py-0.5 font-mono text-[9px] font-bold text-teal-300">
                                RESCUED
                              </span>
                            )}
                            {r.opposing_pockets && (
                              <span className="rounded bg-amber-500/20 px-1.5 py-0.5 font-mono text-[9px] font-bold text-amber-300">
                                OPP
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="px-3 py-2.5 text-[11px] text-slate-300">
                          <span className="font-semibold">{r.trait}</span>{' '}
                          <span className="font-mono text-slate-500">({r.group})</span>
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono text-slate-300">
                          {fmtSigned(r.nonspatial)}
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono font-bold text-teal-300">
                          {fmtSigned(Math.max(r.spatial_pocket, r.pocket_sev))}
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono font-bold text-amber-300">
                          {fmtSigned(r.spatial_cond)}
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono text-emerald-300">
                          {fmtSigned(r.global_pocket_sev)}
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono font-bold text-rose-300">
                          {fmtSigned(r.lovo)}
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono text-[11px] text-slate-300">
                          {r.druggability.toFixed(2)}
                          <span className="text-slate-500">
                            {r.vol_A3 > 0 ? ` (${Math.round(r.vol_A3)})` : ''}
                          </span>
                        </td>
                        <td className="px-3 py-2.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            {r.tractability && (
                              <span
                                className={`rounded-md border px-1.5 py-0.5 font-mono text-[9.5px] font-bold ${tractBadge(
                                  r.tractability
                                )}`}
                              >
                                {shortTract(r.tractability)}
                              </span>
                            )}
                            {r.uniprot_sites && (
                              <span className="text-[10.5px] text-slate-400 line-clamp-1 max-w-[230px]">
                                {r.uniprot_sites}
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="px-3 py-2.5 text-right">
                          {has3D ? (
                            <button
                              onClick={() => jumpTo3D(r.traitKey, r.gene_name)}
                              className="rounded-lg border border-teal-500/40 bg-teal-500/15 px-2 py-1 font-mono text-[10px] font-bold text-teal-200 hover:bg-teal-500/30 transition"
                            >
                              3D View
                            </button>
                          ) : (
                            <span className="font-mono text-[10px] text-slate-600">—</span>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 5: Small-Molecule Binder Discovery Roadmap */}
      <section id="binders" className="mx-auto max-w-7xl px-4 py-14 sm:px-6">
        <div className="font-mono text-xs font-bold uppercase tracking-wider text-emerald-400">
          Translational Drug Discovery Roadmap
        </div>
        <h2 className="mt-1 text-2xl font-extrabold text-white sm:text-3xl">
          Small-Molecule Binder Opportunities Across 206 Unique Spotlight Genes
        </h2>

        <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-3">
          <div className="rounded-2xl border border-emerald-500/35 bg-gradient-to-b from-emerald-950/30 to-[#0b1120] p-5">
            <div className="flex items-center justify-between">
              <span className="rounded-full bg-emerald-500/20 px-2.5 py-0.5 font-mono text-[11px] font-bold text-emerald-300">
                Tier 1 • Precision Repurposing
              </span>
              <span className="font-mono text-xl font-extrabold text-emerald-300">10</span>
            </div>
            <h3 className="mt-3 text-base font-bold text-white">Approved Drug Targets</h3>
            <p className="mt-1.5 text-xs text-slate-300 leading-relaxed">
              Genetically enriched 3D cavities directly bound by FDA-approved therapeutics — revealing immediate
              precision repurposing and pharmacological directionality:
            </p>
            <div className="mt-3 flex flex-wrap gap-1.5 font-mono text-[11px]">
              {[
                ['height', 'NPR2', 'Vosoritide'],
                ['height', 'FGFR3', 'Erdafitinib'],
                ['bipolar', 'HPD', 'Nitisinone'],
                ['epilepsy', 'GRIN1', 'Acamprosate'],
                ['epilepsy', 'SLC6A1', 'Tiagabine'],
                ['ibd', 'NOD2', 'Mifamurtide'],
              ].map(([tr, gn, dr]) => (
                <button
                  key={gn}
                  onClick={() => jumpTo3D(tr as TraitKey, gn)}
                  className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-2 py-1 text-emerald-200 hover:bg-emerald-500/25 transition"
                >
                  <em>{gn}</em> ({dr})
                </button>
              ))}
            </div>
          </div>

          <div className="rounded-2xl border border-amber-500/35 bg-gradient-to-b from-amber-950/30 to-[#0b1120] p-5">
            <div className="flex items-center justify-between">
              <span className="rounded-full bg-amber-500/20 px-2.5 py-0.5 font-mono text-[11px] font-bold text-amber-300">
                Tier 2 • Chemical Probes
              </span>
              <span className="font-mono text-xl font-extrabold text-amber-300">41</span>
            </div>
            <h3 className="mt-3 text-base font-bold text-white">Clinical &amp; Potent ChEMBL Scaffolds</h3>
            <p className="mt-1.5 text-xs text-slate-300 leading-relaxed">
              Enriched cavities carrying clinical-phase compounds or potent tool molecules (pChEMBL ≥ 6) ready for
              pocket-guided lead optimization:
            </p>
            <div className="mt-3 flex flex-wrap gap-1.5 font-mono text-[11px]">
              {[
                ['bipolar', 'ADAM10', 'Aderbasib'],
                ['bipolar', 'CTSS', '2,386 ligs'],
                ['epilepsy', 'KCNT1', 'Quinidine'],
                ['ibd', 'SF3B1', 'H3B-8800'],
                ['height', 'PTPN11', 'SHP099'],
                ['height', 'DOT1L', 'Pinometostat'],
              ].map(([tr, gn, dr]) => (
                <button
                  key={gn}
                  onClick={() => jumpTo3D(tr as TraitKey, gn)}
                  className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-2 py-1 text-amber-200 hover:bg-amber-500/25 transition"
                >
                  <em>{gn}</em> ({dr})
                </button>
              ))}
            </div>
          </div>

          <div className="rounded-2xl border border-teal-500/35 bg-gradient-to-b from-teal-950/35 to-[#0b1120] p-5">
            <div className="flex items-center justify-between">
              <span className="rounded-full bg-teal-500/20 px-2.5 py-0.5 font-mono text-[11px] font-bold text-teal-300">
                Tier 3 • First-in-Class Binders
              </span>
              <span className="font-mono text-xl font-extrabold text-teal-300">87</span>
            </div>
            <h3 className="mt-3 text-base font-bold text-white">Unliganded White-Space Prime Pockets</h3>
            <p className="mt-1.5 text-xs text-slate-300 leading-relaxed">
              Deep, high-confidence cavities (D ≥ 0.70, pLDDT ≥ 75) with &lt;5 potent ChEMBL ligands — human-genetics
              blueprints for virtual screening &amp; DEL campaigns:
            </p>
            <div className="mt-3 flex flex-wrap gap-1.5 font-mono text-[11px]">
              {[
                ['bipolar', 'SPTBN4', '1,400 Å³ (13.9 Å Ø)'],
                ['bipolar', 'SHANK1', '1,016 Å³ (12.5 Å Ø)'],
                ['epilepsy', 'MINDY2', 'Cys266 (9.7 Å Ø)'],
                ['epilepsy', 'STXBP1', '1,712 Å³ (14.8 Å Ø)'],
                ['ibd', 'PLCG1', 'His335/380'],
                ['height', 'UHRF1', '728 Å³ (11.1 Å Ø)'],
              ].map(([tr, gn, dr]) => (
                <button
                  key={gn}
                  onClick={() => jumpTo3D(tr as TraitKey, gn)}
                  className="rounded-lg border border-teal-500/35 bg-teal-500/10 px-2 py-1 text-teal-200 hover:bg-teal-500/25 transition"
                >
                  <em>{gn}</em> ({dr})
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 6: Publication Figure Gallery & Research Manuscript */}
      <section id="figures" className="border-t border-slate-800/80 bg-[#080d1a] py-14">
        <div className="mx-auto max-w-7xl px-4 sm:px-6">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="font-mono text-xs font-bold uppercase tracking-wider text-sky-400">
                Research Manuscript &amp; Vector Figures
              </div>
              <h2 className="mt-1 text-2xl font-extrabold text-white sm:text-3xl">
                Publication Figures &amp; Complete Study Writeup
              </h2>
            </div>
            <a
              href="./docs/spatial_metaregression_manuscript.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2.5 text-xs font-extrabold text-slate-950 hover:bg-sky-400 transition"
            >
              <Download className="h-4 w-4" />
              Open Full 13-Page Manuscript PDF
            </a>
          </div>

          <div className="mt-6 grid grid-cols-1 gap-5 md:grid-cols-2">
            {FIGURES.map((fg) => (
              <div
                key={fg.id}
                className="group overflow-hidden rounded-2xl border border-slate-800 bg-[#0b1120] transition hover:border-teal-500/50"
              >
                <div
                  onClick={() => setLightboxFig(fg)}
                  className="relative cursor-zoom-in overflow-hidden bg-white p-2"
                >
                  <img src={fg.file} alt={fg.title} className="w-full rounded-lg object-contain" loading="lazy" />
                  <div className="absolute right-3 top-3 rounded-lg bg-slate-950/80 p-1.5 text-white opacity-0 transition group-hover:opacity-100">
                    <Maximize2 className="h-4 w-4" />
                  </div>
                </div>
                <div className="p-4">
                  <div className="text-sm font-bold text-white">{fg.title}</div>
                  <p className="mt-1 text-xs text-slate-400 leading-relaxed">{fg.caption}</p>
                </div>
              </div>
            ))}
          </div>

          {/* Use of Artificial Intelligence Disclosure */}
          <div className="mt-8 rounded-2xl border border-slate-800 bg-[#0b1222] p-5">
            <div className="font-mono text-xs font-bold uppercase tracking-wider text-teal-400">
              Transparency &amp; Use of Artificial Intelligence
            </div>
            <p className="mt-2 text-xs leading-relaxed text-slate-300">
              This study distinguishes between (i) fixed, pre-trained scientific deep-learning annotations used as deterministic input features (<strong className="text-slate-100">AlphaFold DB v6</strong> 3D protein structures and <strong className="text-slate-100">AlphaMissense</strong> pathogenicity scores) and (ii) agentic generative AI assistance via <strong className="text-slate-100">Google Antigravity</strong> powered by the <strong className="text-slate-100">Neon</strong> foundation model. Under continuous human direction and review by Manuel A. Rivas, the AI assistant and Neon model were used to implement and unit-test the Numba pocket detector, <code className="text-teal-300">sBBMR</code>/<code className="text-teal-300">sBGMR</code> engines, and the standalone <code className="text-teal-300">sbmr</code> Python package; orchestrate the 21,686-structure pocket scan, UniProt benchmark, exome-wide scans, 51,711-pair 3D coordinate-permutation null audits, LOVO checks, and UniProt/DrugBank/ChEMBL queries; and produce the publication figures, interactive 3D web portal, 3Blue1Brown-style explainer video, and LaTeX manuscript drafts. All scientific conceptualization, modeling choices, critical review, and final verification were performed by the author; all empirical results were computed deterministically from public exome summary statistics and reference databases with no AI-fabricated data or statistics.
            </p>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-slate-800/80 bg-[#050811] py-8">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-3 px-4 text-xs text-slate-400 sm:flex-row sm:px-6">
          <div>
            <strong className="text-slate-200">Manuel A. Rivas</strong> • Department of Biomedical Data Science, Stanford University
          </div>
          <div className="flex flex-wrap items-center gap-4 font-mono">
            <a href="https://marivascruz.github.io/" className="hover:text-teal-300 transition">
              marivascruz.github.io
            </a>
            <a
              href="https://github.com/marivascruz/sbmr"
              target="_blank"
              rel="noreferrer"
              className="hover:text-teal-300 transition"
            >
              sbmr Package
            </a>
            <a
              href="https://github.com/marivascruz/spatial-metaregression"
              target="_blank"
              rel="noreferrer"
              className="hover:text-teal-300 transition"
            >
              Study Repo
            </a>
            <a
              href="./docs/spatial_metaregression_manuscript.pdf"
              target="_blank"
              rel="noreferrer"
              className="hover:text-teal-300 transition"
            >
              Manuscript PDF
            </a>
          </div>
        </div>
      </footer>

      {/* Figure Lightbox Modal */}
      {lightboxFig && (
        <div
          onClick={() => setLightboxFig(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-sm"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="relative max-h-[92vh] max-w-6xl overflow-auto rounded-2xl border border-slate-700 bg-[#0b1120] p-4 shadow-2xl"
          >
            <button
              onClick={() => setLightboxFig(null)}
              className="absolute right-4 top-4 rounded-lg bg-slate-900 p-2 text-slate-300 hover:bg-slate-800 hover:text-white"
            >
              <X className="h-5 w-5" />
            </button>
            <div className="pr-10 text-base font-bold text-white">{lightboxFig.title}</div>
            <p className="mt-1 text-xs text-slate-400">{lightboxFig.caption}</p>
            <div className="mt-3 rounded-xl bg-white p-2">
              <img src={lightboxFig.file} alt={lightboxFig.title} className="w-full object-contain" />
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
