import { useState } from 'react'
import './Blog.css'

const articles = [
  {
    id: 'project',
    category: 'About the project',
    readTime: 'Sentinel',
    title: 'A workspace for examining digital media',
    summary: 'Sentinel brings media uploads, detector findings, and reviewable reports together in one place.',
    body: 'Sentinel is a media-forensics project for exploring whether images and videos may contain signs of AI generation or manipulation. The workspace accepts source media, runs supported detectors, and presents their findings alongside available visual evidence and report details. Its goal is to make technical outputs easier to inspect—not to replace careful human judgment.',
  },
  {
    id: 'workflow',
    category: 'How it works',
    readTime: 'Image + video',
    title: 'From a media upload to reviewable evidence',
    summary: 'Follow how Sentinel organizes an analysis and the evidence that accompanies its results.',
    body: 'For images, upload a JPG, PNG, or WebP file to run an analysis. Video uploads are submitted as background jobs, with progress and results returned when processing completes. Reports can include detector scores, confidence notes, media details, and visual evidence such as Grad-CAM overlays or sampled video frames when available. Audio files can currently be previewed locally; automated audio analysis is not available yet.',
  },
  {
    id: 'interpretation',
    category: 'Responsible review',
    readTime: 'Important',
    title: 'Why an analysis should start a review, not end it',
    summary: 'Detector scores and visualizations are signals to examine—not proof of who created a file.',
    body: 'Automated systems can make mistakes. Compression, edits, and unfamiliar content may affect their outputs, and a highlighted region does not identify exactly what was changed. Compare findings with the source media, consider the report limitations, and seek independent context before reaching a conclusion. Preserve the original file whenever possible.',
  },
]

const team = [
  { name: 'Hardik', role: 'Frontend developer', contribution: 'Builds the Sentinel interface for uploading media and reviewing analysis results.' },
  { name: 'Vaibhav', role: 'ML developer', contribution: 'Develops the machine-learning components that inspect media for manipulation signals.' },
  { name: 'Trisha', role: 'Backend developer', contribution: 'Builds the services that process analysis requests and deliver reports to the workspace.' },
]

export default function Blog() {
  const [openArticle, setOpenArticle] = useState<string | null>(null)
  const [featuredOpen, setFeaturedOpen] = useState(false)

  return (
    <div className="blog-page">
      <section className="blog-hero">
        <div className="blog-hero-copy">
          <p className="blog-kicker"><span /> The Sentinel project</p>
          <h2>Tools for a closer look at digital media.</h2>
          <p>Meet our media-forensics workspace and the team building it to make detector results easier to review.</p>
        </div>
        <div className="blog-hero-art" aria-hidden="true">
          <span className="blog-orbit blog-orbit-one" />
          <span className="blog-orbit blog-orbit-two" />
          <span className="blog-orbit blog-orbit-three" />
          <span className="blog-orbit-core">S / 01</span>
        </div>
      </section>

      <section className="blog-featured">
        <div className="blog-featured-art" aria-hidden="true"><span>FIELD<br />NOTES</span><i /></div>
        <div className="blog-featured-copy">
          <p className="blog-kicker">Project overview <span className="blog-kicker-rule" /></p>
          <h3>One workspace for media analysis and review.</h3>
          <p>Sentinel combines image and video analysis with detector findings, visual evidence, and reports—so results can be examined in context.</p>
          <button type="button" className="blog-read-link" onClick={() => setFeaturedOpen((open) => !open)}>
            {featuredOpen ? 'Close overview' : 'Read the overview'} <span aria-hidden="true">→</span>
          </button>
          {featuredOpen && <p className="blog-expanded-copy">{articles[0].body}</p>}
        </div>
      </section>

      <section className="blog-library" aria-labelledby="blog-library-title">
        <div className="blog-section-heading">
          <div><p className="blog-kicker">Explore Sentinel</p><h3 id="blog-library-title">What the workspace does</h3></div>
          <span>Capabilities, workflow, and responsible use</span>
        </div>
        <div className="blog-card-grid">
          {articles.map((article, index) => (
            <article className={`blog-card blog-card-${index + 1}`} key={article.id}>
              <div className="blog-card-topline"><span>{article.category}</span><span>{article.readTime}</span></div>
              <div className="blog-card-mark" aria-hidden="true"><i /><i /><i /></div>
              <h4>{article.title}</h4>
              <p className="blog-card-summary">{article.summary}</p>
              {openArticle === article.id && <p className="blog-expanded-copy">{article.body}</p>}
              <button type="button" className="blog-read-link" onClick={() => setOpenArticle(openArticle === article.id ? null : article.id)}>
                {openArticle === article.id ? 'Close article' : 'Read article'} <span aria-hidden="true">→</span>
              </button>
            </article>
          ))}
        </div>
      </section>

      <section className="blog-library" aria-labelledby="blog-team-title">
        <div className="blog-section-heading">
          <div><p className="blog-kicker">The people behind Sentinel</p><h3 id="blog-team-title">Meet the team</h3></div>
          <span>Three roles, one shared project</span>
        </div>
        <div className="blog-card-grid">
          {team.map((member, index) => (
            <article className={`blog-card blog-card-${index + 1}`} key={member.name}>
              <div className="blog-card-topline"><span>Project team</span><span>{member.role}</span></div>
              <div className="blog-card-mark" aria-hidden="true"><i /><i /><i /></div>
              <h4>{member.name}</h4>
              <p className="blog-card-summary">{member.contribution}</p>
            </article>
          ))}
        </div>
      </section>

      <p className="blog-note">Automated findings can be wrong. Review the available evidence and limitations; audio analysis is not available yet.</p>
    </div>
  )
}
