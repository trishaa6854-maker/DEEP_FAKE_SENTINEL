export type Verdict = 'no_indicators' | 'suspicious' | 'inconclusive'

export interface DetectorResult {
  id: string
  name: string
  task: 'ai_generated' | 'face_manipulation' | 'audio_spoof' | 'tampering_ela'
  modelVersion: string
  score: number | null // raw model score, NOT a calibrated probability
  calibrated: boolean
  finding: Verdict
  note?: string
  threshold?: number
}

// Positions are fractions of the image (0 to 1), so they work at any display size
export interface FaceBox {
  id: string
  x: number
  y: number
  width: number
  height: number
}

export interface HeatRegion {
  x: number // centre
  y: number // centre
  radius: number
  intensity: number // 0 to 1
}

export interface FrameTimelinePoint {
  frameIndex: number
  timestampSec: number
  rawScore: number
  heatmapUrl?: string
}
export interface Report {
  analysisId: string
  source: 'fixture' | 'backend'
  createdAt: string
  media: {
    fileName: string
    sizeBytes: number
    width: number
    height: number
    durationSeconds?: number
    frameRate?: number
    sampleRateHz?: number
    channels?: number
    sha256: string
  }
  verdict: Verdict
  verdictSummary: string
  agreement: 'agree' | 'disagree'
    faces: FaceBox[]
  heatmapRegions: HeatRegion[]
  frameTimeline?: FrameTimelinePoint[]
  detectors: DetectorResult[]
  limitations: string[]
}