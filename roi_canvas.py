"""Streamlit Components v2 canvas for drawing and labeling spatial ROIs."""

from collections.abc import Callable, Mapping
from dataclasses import asdict

import streamlit as st
from streamlit.components.v2.types import ComponentRenderer

from config import (
    BACKGROUND_COLOR,
    CHANNEL_COLORS,
    STANDARD_BACKGROUND_ROIS,
    AnalysisConfig,
    is_background_roi,
    roi_assignment,
    roi_sort_key,
)
from io_handler import CanvasDrawing


def register_roi_canvas() -> ComponentRenderer:
    return st.components.v2.component(
        "oscillome_roi_canvas",
        html="""
<div class="tools">
  <label>Drawing tool
    <select class="tool-select"><option value="polygon">Polygon</option><option value="freehand">Freehand</option>
      <option value="circle">Circle</option></select>
  </label>
  <label>ROI label <input class="roi-label" type="text" placeholder="1A, 1B, BG1, BG2" maxlength="32"></label>
  <button type="button" class="save">Save ROI</button>
  <button type="button" class="clear">Clear draft</button>
</div>
<div class="player" hidden>
  <button type="button" class="play-btn">▶ Play</button>
  <button type="button" class="step-prev" title="Previous frame (←)">◀</button>
  <button type="button" class="step-next" title="Next frame (→)">▶</button>
  <input type="range" class="scrubber" min="0" max="0" value="0" aria-label="Movie frame">
  <span class="frame-readout">Loading…</span>
  <label class="inline">FPS
    <select class="fps-select">
      <option value="2">2</option>
      <option value="5">5</option>
      <option value="10" selected>10</option>
      <option value="15">15</option>
      <option value="20">20</option>
      <option value="30">30</option>
    </select>
  </label>
  <label class="inline"><input type="checkbox" class="loop-toggle" checked> Loop</label>
  <label class="inline">Gain <input type="range" class="gain-slider" min="1" max="4" step="0.2" value="1"><span class="gain-readout">1.0×</span></label>
</div>
<p class="hint" aria-live="polite"></p>
<canvas aria-label="ROI drawing canvas"></canvas>
<div class="saved" aria-label="Saved ROIs"></div>
""",
        css="""
.tools, .saved, .player { display: flex; align-items: end; gap: .55rem; flex-wrap: wrap; }
.player { align-items: center; margin-top: .5rem; padding: .4rem .6rem;
  border: 1px solid var(--st-border-color, #888); border-radius: var(--st-base-radius, .4rem);
  background: var(--st-secondary-background-color); font-size: .85rem; }
.player[hidden] { display: none; }
.player .scrubber { flex: 1 1 160px; min-width: 120px; width: auto; padding: 0; border: none; }
.player .gain-slider { width: 4.5rem; padding: 0; border: none; }
.player .frame-readout { font-variant-numeric: tabular-nums; min-width: 9.5rem; }
.player .gain-readout { font-variant-numeric: tabular-nums; min-width: 2.2rem; }
.player label.inline { display: inline-flex; align-items: center; gap: .3rem; font-size: .85rem; }
.player input[type="checkbox"] { width: auto; }
.tools label { display: grid; gap: .25rem; font-size: .9rem; }
input, select, button {
  font: inherit; color: var(--st-text-color); background: var(--st-secondary-background-color);
  padding: .4rem .65rem; border: 1px solid var(--st-border-color, #888);
  border-radius: var(--st-base-radius, .4rem);
}
input.roi-label { width: 8rem; }
button { cursor: pointer; }
canvas {
  display: block; max-width: 100%; max-height: 66vh; touch-action: none;
  background: #161616; cursor: crosshair;
}
.hint { margin: .4rem 0; font-size: .85rem; min-height: 1.2em; }
.saved { margin-top: .55rem; }
""",
        js="""
const draftKey = Symbol.for("oscillome.roi-draft")
const playerKey = Symbol.for("oscillome.movie-player")

function parseMovie(buffer) {
  const view = new DataView(buffer)
  if (buffer.byteLength < 16) throw new Error("Empty movie payload")
  const magic = String.fromCharCode(
    view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3)
  )
  if (magic !== "LSMV") throw new Error("Invalid movie header")
  const count = view.getUint32(4, true)
  const lengthsOffset = 16
  let offset = lengthsOffset + count * 4
  if (offset > buffer.byteLength) throw new Error("Truncated movie header")
  const frames = new Array(count)
  for (let i = 0; i < count; i++) {
    const len = view.getUint32(lengthsOffset + i * 4, true)
    frames[i] = new Blob([new Uint8Array(buffer, offset, len)], { type: "image/jpeg" })
    offset += len
  }
  return frames
}

function decodeBase64ToBuffer(b64) {
  const binary = atob(b64)
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i)
  return bytes.buffer
}

export default function ({ parentElement, data, setTriggerValue }) {
  const canvas = parentElement.querySelector("canvas")
  const ctx = canvas.getContext("2d")
  const tool = parentElement.querySelector(".tool-select")
  const label = parentElement.querySelector(".roi-label")
  const hint = parentElement.querySelector(".hint")
  const save = parentElement.querySelector(".save")
  const clear = parentElement.querySelector(".clear")
  const saved = parentElement.querySelector(".saved")
  const playerBar = parentElement.querySelector(".player")
  const playBtn = parentElement.querySelector(".play-btn")
  const stepPrev = parentElement.querySelector(".step-prev")
  const stepNext = parentElement.querySelector(".step-next")
  const scrubber = parentElement.querySelector(".scrubber")
  const frameReadout = parentElement.querySelector(".frame-readout")
  const fpsSelect = parentElement.querySelector(".fps-select")
  const loopToggle = parentElement.querySelector(".loop-toggle")
  const gainSlider = parentElement.querySelector(".gain-slider")
  const gainReadout = parentElement.querySelector(".gain-readout")
  const image = new Image()
  const scale = Math.min(880 / data.width, 600 / data.height)
  canvas.width = Math.max(1, Math.round(data.width * scale))
  canvas.height = Math.max(1, Math.round(data.height * scale))
  const sx = canvas.width / data.width
  const sy = canvas.height / data.height

  // A background update can re-run the renderer while the user is typing.
  const draft = parentElement[draftKey] ??= { points: [], tool: "polygon", label: "", revision: data.revision }
  if (draft.revision !== data.revision) {
    draft.revision = data.revision
    if (!data.editError) {
      draft.points = []
      draft.label = ""
    }
  }
  const player = parentElement[playerKey] ??= {
    movieId: null,
    frames: [],
    bitmaps: new Map(),
    inflight: new Map(),
    currentFrame: 0,
    playing: false,
    fps: data.defaultFps || 10,
    loop: true,
    gain: 1.0,
    loaded: false,
  }

  tool.value = draft.tool
  label.value = draft.label
  let pointerId = null
  let imageReady = false
  let activeBitmap = null
  let pending = false
  let destroyed = false
  let rafId = null
  let lastTick = 0
  let fetchController = null
  const MAX_CACHED_BITMAPS = 24
  const messages = {
    polygon: "Click vertices, then select Save ROI to close and save the polygon.",
    freehand: "Drag around the region, release, then select Save ROI.",
    circle: "Drag from the center to the edge, then select Save ROI."
  }
  const backgroundSet = new Set(data.backgroundRois || [])
  const colorFor = roi => {
    const name = roi.trim().toUpperCase()
    if (backgroundSet.has(name)) return data.bgColor
    const channel = data.roiChannels[name] ?? (/^[1-9][0-9]*B$/.test(name) ? "CH1" : "CH2")
    return channel === "CH1" ? data.green : data.red
  }

  function outline(kind, vertices, color, name) {
    if (!vertices.length) return
    const [x, y] = vertices[0]
    ctx.beginPath()
    if (kind === "circle" && vertices.length === 2) {
      const radius = Math.hypot(vertices[1][0] - x, vertices[1][1] - y)
      ctx.ellipse(x * sx, y * sy, radius * sx, radius * sy, 0, 0, 2 * Math.PI)
    } else {
      ctx.moveTo(x * sx, y * sy)
      for (const [px, py] of vertices.slice(1)) ctx.lineTo(px * sx, py * sy)
      if (vertices.length >= 3) ctx.closePath()
      if (vertices.length === 1) ctx.arc(x * sx, y * sy, 2.5, 0, 2 * Math.PI)
    }
    ctx.strokeStyle = color
    ctx.lineWidth = 2
    ctx.stroke()
    if (name) {
      ctx.font = "bold 14px sans-serif"
      ctx.lineWidth = 3
      ctx.strokeStyle = "#151515"
      ctx.strokeText(name, x * sx + 4, y * sy + 14)
      ctx.fillStyle = color
      ctx.fillText(name, x * sx + 4, y * sy + 14)
    }
  }

  function repaint() {
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    ctx.imageSmoothingEnabled = false
    const frameSource = data.movieMode && activeBitmap ? activeBitmap : (imageReady ? image : null)
    if (frameSource) {
      ctx.filter = data.movieMode && player.gain > 1.01 ? `brightness(${player.gain.toFixed(1)})` : "none"
      ctx.drawImage(frameSource, 0, 0, canvas.width, canvas.height)
      ctx.filter = "none"
    }
    for (const roi of data.drawings) outline(roi.tool, roi.points, roi.color, roi.roi)
    outline(tool.value, draft.points, colorFor(label.value))
  }

  function clearBitmaps() {
    for (const bm of player.bitmaps.values()) {
      if (bm && typeof bm.close === "function") bm.close()
    }
    player.bitmaps.clear()
    player.inflight.clear()
    activeBitmap = null
  }

  function decodeFrame(index) {
    if (!player.frames.length) return Promise.resolve(null)
    const idx = ((index % player.frames.length) + player.frames.length) % player.frames.length
    if (player.bitmaps.has(idx)) {
      const bm = player.bitmaps.get(idx)
      player.bitmaps.delete(idx)
      player.bitmaps.set(idx, bm)
      return Promise.resolve(bm)
    }
    if (player.inflight.has(idx)) return player.inflight.get(idx)
    const promise = createImageBitmap(player.frames[idx]).then(bm => {
      player.inflight.delete(idx)
      if (player.movieId !== data.movieId) {
        if (typeof bm.close === "function") bm.close()
        return null
      }
      player.bitmaps.set(idx, bm)
      while (player.bitmaps.size > MAX_CACHED_BITMAPS) {
        const oldestKey = player.bitmaps.keys().next().value
        if (oldestKey === player.currentFrame) break
        const oldest = player.bitmaps.get(oldestKey)
        player.bitmaps.delete(oldestKey)
        if (oldest && oldest !== activeBitmap && typeof oldest.close === "function") oldest.close()
      }
      return bm
    }).catch(() => {
      player.inflight.delete(idx)
      return null
    })
    player.inflight.set(idx, promise)
    return promise
  }

  function updateReadout() {
    const total = player.frames.length || data.frameCount || 1
    const idx = Math.max(0, Math.min(total - 1, player.currentFrame))
    scrubber.max = String(Math.max(0, total - 1))
    scrubber.value = String(idx)
    const dt = Number(data.frameIntervalS)
    const timeSuffix = Number.isFinite(dt) && dt > 0 ? ` (${(idx * dt).toFixed(1)} s)` : ""
    frameReadout.textContent = player.loaded
      ? `Frame ${idx + 1} / ${total}${timeSuffix}`
      : "Loading movie…"
    playBtn.textContent = player.playing ? "⏸ Pause" : "▶ Play"
    gainReadout.textContent = `${player.gain.toFixed(1)}×`
  }

  function showMovieFrame(index) {
    if (!player.frames.length) return
    const total = player.frames.length
    player.currentFrame = ((index % total) + total) % total
    updateReadout()
    const target = player.currentFrame
    decodeFrame(target).then(bm => {
      if (destroyed || !data.movieMode || target !== player.currentFrame || !bm) return
      activeBitmap = bm
      imageReady = true
      repaint()
    })
    // Prefetch next two frames so 10-30 fps playback stays smooth
    if (total > 1) decodeFrame((target + 1) % total)
    if (total > 2) decodeFrame((target + 2) % total)
  }

  function tick(now) {
    if (destroyed || !data.movieMode || !player.playing || !player.loaded) {
      rafId = null
      return
    }
    const intervalMs = 1000 / Math.max(1, player.fps)
    if (lastTick === 0) lastTick = now
    const elapsed = now - lastTick
    if (elapsed >= intervalMs) {
      const steps = Math.max(1, Math.floor(elapsed / intervalMs))
      lastTick = now - (elapsed % intervalMs)
      const next = player.currentFrame + steps
      if (next >= player.frames.length) {
        if (player.loop) {
          showMovieFrame(next % player.frames.length)
        } else {
          showMovieFrame(player.frames.length - 1)
          setPlaying(false)
          return
        }
      } else {
        showMovieFrame(next)
      }
    }
    rafId = requestAnimationFrame(tick)
  }

  function setPlaying(shouldPlay) {
    player.playing = Boolean(shouldPlay && player.loaded && player.frames.length > 1)
    updateReadout()
    if (player.playing) {
      lastTick = 0
      if (rafId === null) rafId = requestAnimationFrame(tick)
    } else if (rafId !== null) {
      cancelAnimationFrame(rafId)
      rafId = null
    }
  }

  function imagePoint(event) {
    const rect = canvas.getBoundingClientRect()
    const fraction = v => Math.max(0, Math.min(1, v))
    return [fraction((event.clientX - rect.left) / rect.width) * data.width,
            fraction((event.clientY - rect.top) / rect.height) * data.height]
  }

  function extend(point) {
    if (tool.value === "circle") draft.points[1] = point
    else if (draft.points.length < 4096) {
      const last = draft.points.at(-1)
      if (Math.hypot(point[0] - last[0], point[1] - last[1]) >= 0.5) draft.points.push(point)
    }
  }

  function reset() {
    if (pointerId !== null && canvas.hasPointerCapture(pointerId)) {
      canvas.releasePointerCapture(pointerId)
    }
    draft.points = []
    pointerId = null
    hint.textContent = messages[tool.value]
    repaint()
  }

  canvas.onpointerdown = event => {
    if (!imageReady || pending || event.button !== 0 || pointerId !== null) return
    if (data.movieMode && player.playing) setPlaying(false)
    const point = imagePoint(event)
    if (tool.value === "polygon") {
      if (draft.points.length < 4096) draft.points.push(point)
    } else {
      draft.points = [point]
      pointerId = event.pointerId
      canvas.setPointerCapture(pointerId)
    }
    repaint()
  }
  canvas.onpointermove = event => {
    if (event.pointerId !== pointerId) return
    extend(imagePoint(event))
    repaint()
  }
  canvas.onpointerup = event => {
    if (event.pointerId !== pointerId) return
    extend(imagePoint(event))
    pointerId = null
    repaint()
  }
  canvas.onpointercancel = reset
  clear.onclick = reset
  tool.onchange = () => { draft.tool = tool.value; reset() }
  label.oninput = () => { draft.label = label.value; repaint() }

  playBtn.onclick = () => setPlaying(!player.playing)
  stepPrev.onclick = () => { setPlaying(false); showMovieFrame(player.currentFrame - 1) }
  stepNext.onclick = () => { setPlaying(false); showMovieFrame(player.currentFrame + 1) }
  scrubber.oninput = () => { setPlaying(false); showMovieFrame(Number(scrubber.value)) }
  fpsSelect.onchange = () => { player.fps = Number(fpsSelect.value) || 10; lastTick = 0 }
  loopToggle.onchange = () => { player.loop = loopToggle.checked }
  gainSlider.oninput = () => { player.gain = Number(gainSlider.value) || 1.0; updateReadout(); repaint() }

  const onKeyDown = event => {
    if (!data.movieMode || !player.loaded) return
    const target = event.target
    if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT")) {
      return
    }
    if (event.code === "Space") {
      event.preventDefault()
      setPlaying(!player.playing)
    } else if (event.code === "ArrowLeft") {
      event.preventDefault()
      setPlaying(false)
      showMovieFrame(player.currentFrame - 1)
    } else if (event.code === "ArrowRight") {
      event.preventDefault()
      setPlaying(false)
      showMovieFrame(player.currentFrame + 1)
    }
  }
  window.addEventListener("keydown", onKeyDown)

  function send(action) {
    if (pending) return
    pending = true
    setTriggerValue("edit", action)
  }
  save.onclick = () => {
    const roi = label.value.trim().toUpperCase()
    if (!/^[1-9][0-9]*[AB]$/.test(roi) && !(roi in data.roiChannels) && !backgroundSet.has(roi)) {
      hint.textContent = "Use 1A/2A… (CH2), 1B/2B… (CH1), BG/BG1/BG2 (background), or an ROI channel override."
      return
    }
    if (data.drawings.some(item => item.roi === roi)) {
      hint.textContent = "That label already exists. Remove its saved shape to redraw it."
      return
    }
    if (pointerId !== null || draft.points.length < (tool.value === "circle" ? 2 : 3)) {
      hint.textContent = "Complete the shape before saving."
      return
    }
    send({ action: "save", roi, tool: tool.value, points: draft.points })
  }
  label.onkeydown = event => {
    if (event.key === "Enter") save.click()
  }

  // Rebuild the saved list from authoritative Python state on every render.
  saved.replaceChildren()
  for (const roi of data.drawings) {
    const remove = document.createElement("button")
    remove.type = "button"
    remove.textContent = `Remove ${roi.roi}`
    remove.style.color = roi.color
    remove.onclick = () => send({ action: "remove", roi: roi.roi })
    saved.append(remove)
  }
  hint.textContent = messages[tool.value]
  image.onload = () => { imageReady = true; repaint() }
  image.onerror = () => { hint.textContent = "Could not display the TIFF image." }
  image.src = data.image

  if (data.movieMode) {
    playerBar.hidden = false
    fpsSelect.value = String(player.fps || 10)
    loopToggle.checked = Boolean(player.loop)
    gainSlider.value = String(player.gain || 1.0)
    updateReadout()
    if (player.movieId === data.movieId && player.loaded && player.frames.length) {
      showMovieFrame(player.currentFrame)
      if (player.playing) setPlaying(true)
    } else {
      clearBitmaps()
      player.movieId = data.movieId
      player.frames = []
      player.loaded = false
      player.currentFrame = 0
      player.playing = false
      updateReadout()
      const loadBuffer = data.movieUrl
        ? (() => {
            fetchController = new AbortController()
            return fetch(data.movieUrl, { signal: fetchController.signal }).then(resp => {
              if (!resp.ok) throw new Error(`HTTP ${resp.status}`)
              return resp.arrayBuffer()
            })
          })()
        : (data.movieB64 ? Promise.resolve(decodeBase64ToBuffer(data.movieB64)) : Promise.reject(new Error("Movie stream unavailable")))
      loadBuffer.then(buf => {
        if (destroyed || player.movieId !== data.movieId) return
        player.frames = parseMovie(buf)
        player.loaded = true
        player.currentFrame = 0
        showMovieFrame(0)
        setPlaying(true)
      }).catch(err => {
        if (destroyed || err?.name === "AbortError") return
        frameReadout.textContent = "Movie unavailable"
      })
    }
  } else {
    playerBar.hidden = true
    player.playing = false
  }

  return () => {
    destroyed = true
    if (rafId !== null) cancelAnimationFrame(rafId)
    if (fetchController) fetchController.abort()
    window.removeEventListener("keydown", onKeyDown)
    image.onload = image.onerror = null
    canvas.onpointerdown = canvas.onpointermove = canvas.onpointerup = canvas.onpointercancel = null
    tool.onchange = clear.onclick = label.oninput = label.onkeydown = save.onclick = null
    playBtn.onclick = stepPrev.onclick = stepNext.onclick = scrubber.oninput = null
    fpsSelect.onchange = loopToggle.onchange = gainSlider.oninput = null
    saved.replaceChildren()
  }
}
""",
    )


def mount_roi_canvas(
    canvas: ComponentRenderer,
    image: str,
    shape: tuple[int, int],
    drawings: Mapping[str, CanvasDrawing],
    *,
    key: str,
    revision: int,
    edit_error: bool,
    on_edit: Callable[[], None],
    config: AnalysisConfig | None = None,
    movie_mode: bool = False,
    movie_url: str | None = None,
    movie_b64: str | None = None,
    movie_id: str | None = None,
    frame_count: int = 1,
    frame_interval_s: float | None = None,
    default_fps: int = 10,
) -> None:
    height, width = shape
    canvas(
        key=key,
        data={
            "image": image,
            "width": width,
            "height": height,
            "revision": revision,
            "editError": edit_error,
            "green": CHANNEL_COLORS["CH1"],
            "red": CHANNEL_COLORS["CH2"],
            "bgColor": BACKGROUND_COLOR,
            "backgroundRois": sorted(
                set(STANDARD_BACKGROUND_ROIS)
                | (
                    {config.background_roi}
                    if config is not None and config.background_roi
                    else set()
                )
            ),
            "roiChannels": config.roi_channels if config is not None else {},
            "movieMode": movie_mode,
            "movieUrl": movie_url,
            "movieB64": movie_b64,
            "movieId": movie_id,
            "frameCount": frame_count,
            "frameIntervalS": frame_interval_s,
            "defaultFps": default_fps,
            "drawings": [
                dict(
                    roi=roi,
                    color=(
                        BACKGROUND_COLOR
                        if is_background_roi(roi, config)
                        else CHANNEL_COLORS[roi_assignment(roi, config)[1]]
                    ),
                    **asdict(drawings[roi]),
                )
                for roi in sorted(drawings, key=roi_sort_key)
            ],
        },
        on_edit_change=on_edit,
    )
