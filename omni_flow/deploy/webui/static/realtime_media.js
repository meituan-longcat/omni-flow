// Browser-side realtime transport shaping only. Model-facing temporal
// sampling, VAD segmentation, and frame selection remain authoritative in the
// Entry backend under omni_flow/compute_flow/realtime/.

export function encodeRealtimeVideoFrame(video, canvas, config = {}) {
  if (!video?.videoWidth || !video?.videoHeight) return null;
  let sourceX = 0;
  let sourceY = 0;
  let sourceWidth = video.videoWidth;
  let sourceHeight = video.videoHeight;
  if (config.portrait_crop === true) {
    const portraitAspect = 9 / 16;
    const sourceAspect = sourceWidth / sourceHeight;
    if (sourceAspect > portraitAspect) {
      const croppedWidth = sourceHeight * portraitAspect;
      sourceX = (sourceWidth - croppedWidth) / 2;
      sourceWidth = croppedWidth;
    } else if (sourceAspect < portraitAspect) {
      const croppedHeight = sourceWidth / portraitAspect;
      sourceY = (sourceHeight - croppedHeight) / 2;
      sourceHeight = croppedHeight;
    }
  }
  const maxEdge = Math.max(160, Number(config.max_edge || 960));
  const scale = Math.min(
    1,
    maxEdge / Math.max(sourceWidth, sourceHeight),
  );
  canvas.width = Math.max(1, Math.round(sourceWidth * scale));
  canvas.height = Math.max(1, Math.round(sourceHeight * scale));
  const context = canvas.getContext("2d");
  if (!context) return null;
  context.drawImage(
    video,
    sourceX,
    sourceY,
    sourceWidth,
    sourceHeight,
    0,
    0,
    canvas.width,
    canvas.height,
  );
  const quality = Math.min(
    0.95,
    Math.max(0.35, Number(config.jpeg_quality || 0.72)),
  );
  return canvas.toDataURL("image/jpeg", quality).split(",", 2)[1] || null;
}
