import { BrowserRouter, Routes, Route } from 'react-router-dom'
import Layout from './components/layout'
import PagePlaceholder from './pages/PagePlaceholder'
import ImageAnalysis from './pages/ImageAnalysis'
import Results from './pages/Results'
import VideoAnalysis from './pages/VideoAnalysis'
import Models from './pages/Models'
import Reports from './pages/Reports'
import Dashboard from './pages/Dashboard'
import Blog from './pages/Blog'
import AudioAnalysis from './pages/AudioAnalysis'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/results/demo" element={<Results />} />
          <Route path="/results/backend" element={<Results />} />
          <Route path="/" element={<Dashboard />} />
          <Route path="/image" element={<ImageAnalysis />} />
          <Route path="/video" element={<VideoAnalysis />} />
          <Route path="/audio" element={<AudioAnalysis />} />
          <Route path="/reports" element={<Reports />} />
          <Route path="/models" element={<Models />} />
          <Route path="/blog" element={<Blog />} />
          <Route path="/about" element={<PagePlaceholder title="Methodology" />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
