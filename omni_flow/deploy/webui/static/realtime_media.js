// Browser transport preprocessing runs before the deployment media component
// and prepared Entry. The server still owns VAD and bounded temporal selection.

export function encodeRealtimeVideoFrame(video, canvas, config = {}) {
  if (!video?.videoWidth || !video?.videoHeight) return null;
  const sourceWidth = video.videoWidth;
  const sourceHeight = video.videoHeight;
  const configuredEdge = Number(config.max_edge || 960);
  const maxEdge = Number.isFinite(configuredEdge) ? Math.min(4096, Math.max(160, configuredEdge)) : 960;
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
    0,
    0,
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

// Optional versioned feature for deployment-side deduplication. This uses
// browser canvas RGBA/luma before JPEG encoding; it is a new numerical contract,
// distinct from the retired server OpenCV JPEG-decode/AREA feature.
export function realtimeVideoSignature(canvas, featureCanvas) {
  if (!canvas || !featureCanvas || !Number.isInteger(canvas.width) || !Number.isInteger(canvas.height)
      || canvas.width < 1 || canvas.height < 1 || canvas.width > 4096 || canvas.height > 4096) return null;
  featureCanvas.width = 32;
  featureCanvas.height = 18;
  const context = featureCanvas.getContext("2d", { willReadFrequently: true });
  if (!context) return null;
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  let rgba;
  try {
    context.drawImage(canvas, 0, 0, 32, 18);
    rgba = context.getImageData(0, 0, 32, 18).data;
  } catch {
    return null; // Explicit optional-feature failure; JPEG transport still works.
  }
  const values = Array.from({ length: 576 }, (_, index) => {
    const offset = index * 4;
    return Math.round(0.299 * rgba[offset] + 0.587 * rgba[offset + 1] + 0.114 * rgba[offset + 2]);
  });
  return { version: "canvas_rgba_luma_v1", width: 32, height: 18, values };
}
