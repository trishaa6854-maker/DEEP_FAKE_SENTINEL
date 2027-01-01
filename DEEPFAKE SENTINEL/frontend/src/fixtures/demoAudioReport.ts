import type { Report } from '../types/report'

export const demoAudioReport: Report = {
  analysisId: 'DEMO-AUDIO-0001',
  source: 'fixture',
  createdAt: '2026-12-14T10:00:00Z',
  media: {
    fileName: 'sample-interview.wav',
    sizeBytes: 6356992,
    width: 0,
    height: 0,
    durationSeconds: 34.8,
    sampleRateHz: 44100,
    channels: 2,
    sha256: 'demo-audio-value-not-a-real-hash',
  },
  verdict: 'inconclusive',
  verdictSummary: 'The sample voice checks disagree. This illustrative report cannot establish whether the recording is authentic.',
  agreement: 'disagree',
  faces: [],
  heatmapRegions: [],
  detectors: [
    {
      id: 'audio-synthetic-speech',
      name: 'Synthetic speech detector',
      task: 'ai_generated',
      modelVersion: 'demo-v0',
      score: 0.67,
      calibrated: false,
      finding: 'suspicious',
      note: 'Illustrative demo score. No audio model has been run.',
    },
    {
      id: 'audio-voice-consistency',
      name: 'Voice consistency detector',
      task: 'face_manipulation',
      modelVersion: 'demo-v0',
      score: 0.29,
      calibrated: false,
      finding: 'no_indicators',
      note: 'Illustrative demo score. No audio model has been run.',
    },
  ],
  limitations: [
    'This sample uses illustrative scores and waveform marks. No audio model has been run.',
    'Noise reduction, compression and recording conditions can affect voice checks.',
    'Automated audio checks cannot verify a speaker’s identity or establish consent.',
  ],
}