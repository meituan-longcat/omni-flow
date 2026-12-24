//! Python SDK views of shared native realtime state. No second buffer owner.
use crate::pcm::{Buffer, Format, Frame};
use pyo3::{
    exceptions::{PyBufferError, PyValueError},
    prelude::*,
    types::PyBytes,
};
fn format(value: &str) -> PyResult<Format> {
    match value {
        "pcm_s16le" => Ok(Format::S16le),
        "pcm_f32le" => Ok(Format::F32le),
        _ => Err(PyValueError::new_err(format!(
            "unsupported PCM format {value:?}"
        ))),
    }
}
fn error(error: crate::Error) -> PyErr {
    let message = error.to_string();
    if message.contains("PCM buffer limit exceeded") {
        PyBufferError::new_err(message)
    } else {
        PyValueError::new_err(message)
    }
}
#[pyclass(name = "PcmFrame", frozen)]
struct PythonFrame {
    frame: Frame,
    #[pyo3(get)]
    format: String,
    #[pyo3(get)]
    sample_rate_hz: usize,
}
#[pymethods]
impl PythonFrame {
    #[getter]
    fn sequence_no(&self) -> u64 {
        self.frame.sequence
    }
    #[getter]
    fn data<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.frame.data)
    }
    #[getter]
    fn valid_samples(&self) -> usize {
        self.frame.valid_samples
    }
    #[getter]
    fn padded_samples(&self) -> usize {
        self.frame.padded_samples
    }
    #[getter]
    fn samples(&self) -> usize {
        self.frame.valid_samples + self.frame.padded_samples
    }
}
#[pyclass(name = "PcmFrameBuffer")]
struct PythonBuffer {
    buffer: Buffer,
    #[pyo3(get)]
    format: String,
    #[pyo3(get)]
    sample_rate_hz: usize,
    #[pyo3(get)]
    frame_samples: usize,
    #[pyo3(get)]
    max_buffered_frames: usize,
    #[pyo3(get)]
    sample_width: usize,
    #[pyo3(get)]
    frame_bytes: usize,
}
impl PythonBuffer {
    fn frames(&self, frames: Vec<Frame>) -> Vec<PythonFrame> {
        frames
            .into_iter()
            .map(|frame| PythonFrame {
                frame,
                format: self.format.clone(),
                sample_rate_hz: self.sample_rate_hz,
            })
            .collect()
    }
}
#[pymethods]
impl PythonBuffer {
    #[new]
    #[pyo3(signature=(*,format,sample_rate_hz,frame_samples,max_buffered_frames=8))]
    fn new(
        format: String,
        sample_rate_hz: usize,
        frame_samples: usize,
        max_buffered_frames: usize,
    ) -> PyResult<Self> {
        let f = self::format(&format)?;
        if sample_rate_hz == 0 {
            return Err(PyValueError::new_err("PCM sample rate must be positive"));
        }
        let buffer = Buffer::new(f, frame_samples, max_buffered_frames).map_err(error)?;
        Ok(Self {
            buffer,
            format,
            sample_rate_hz,
            frame_samples,
            max_buffered_frames,
            sample_width: f.width(),
            frame_bytes: frame_samples * f.width(),
        })
    }
    #[getter]
    fn buffered_samples(&self) -> usize {
        self.buffer.buffered_samples()
    }
    #[getter]
    fn next_sequence_no(&self) -> u64 {
        self.buffer.next_sequence_no()
    }
    fn append(&mut self, py: Python<'_>, raw: &[u8]) -> PyResult<Vec<PythonFrame>> {
        let frames = py
            .allow_threads(|| self.buffer.append(raw))
            .map_err(error)?;
        Ok(self.frames(frames))
    }
    #[pyo3(signature=(*,pad=true))]
    fn flush(&mut self, py: Python<'_>, pad: bool) -> PyResult<Vec<PythonFrame>> {
        let frames = py.allow_threads(|| self.buffer.flush(pad)).map_err(error)?;
        Ok(self.frames(frames))
    }
    #[pyo3(signature=(*,reset_sequence=true))]
    fn reset(&mut self, reset_sequence: bool) {
        self.buffer.reset(reset_sequence);
    }
}
#[pyfunction]
#[pyo3(signature=(value,*,fmt))]
fn decode_base64_pcm<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    fmt: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let format = format(fmt)?;
    let value = value
        .extract::<String>()
        .map_err(|_| PyValueError::new_err("audio must be base64 encoded PCM"))?;
    let raw = py.allow_threads(|| format.decode(&value)).map_err(error)?;
    Ok(PyBytes::new(py, &raw))
}
#[pyclass(name = "VadSegmenter")]
struct PythonVad {
    state: crate::vad::Segmenter,
}
impl PythonVad {
    fn events(
        &self,
        py: Python<'_>,
        events: Vec<crate::vad::Event>,
    ) -> Vec<(String, f64, Option<Py<PyBytes>>)> {
        events
            .into_iter()
            .map(|e| {
                (
                    if e.started {
                        "speech_started"
                    } else {
                        "speech_stopped"
                    }
                    .into(),
                    e.probability,
                    e.audio.map(|data| PyBytes::new(py, &data).unbind()),
                )
            })
            .collect()
    }
}
#[pymethods]
impl PythonVad {
    #[new]
    fn new(
        sample_rate: usize,
        frame_samples: usize,
        threshold: f64,
        negative: f64,
        min_speech: f64,
        min_silence: f64,
        pre_roll: f64,
        max_segment: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            state: crate::vad::Segmenter::new(
                crate::vad::Options {
                    sample_rate,
                    frame_samples,
                    threshold,
                    negative,
                    min_speech,
                    min_silence,
                    pre_roll,
                    max_segment,
                },
            )
            .map_err(error)?,
        })
    }
    fn append(&mut self, py: Python<'_>, data: &[u8]) -> PyResult<()> {
        py.allow_threads(|| self.state.append(data)).map_err(error)
    }
    fn next_frame(&mut self, py: Python<'_>) -> Option<Py<PyBytes>> {
        py.allow_threads(|| self.state.next_frame())
            .map(|v| PyBytes::new(py, &v).unbind())
    }
    fn flush_frame(&mut self, py: Python<'_>) -> Option<Py<PyBytes>> {
        py.allow_threads(|| self.state.flush_frame())
            .map(|v| PyBytes::new(py, &v).unbind())
    }
    fn feed(
        &mut self,
        py: Python<'_>,
        frame: &[u8],
        probability: f64,
    ) -> PyResult<Vec<(String, f64, Option<Py<PyBytes>>)>> {
        let events = py
            .allow_threads(|| self.state.feed(frame, probability))
            .map_err(error)?;
        Ok(self.events(py, events))
    }
    fn flush(&mut self, py: Python<'_>) -> Vec<(String, f64, Option<Py<PyBytes>>)> {
        let events = py.allow_threads(|| self.state.flush());
        self.events(py, events)
    }
    fn current_audio(&self, py: Python<'_>) -> Py<PyBytes> {
        let data = py.allow_threads(|| self.state.current_audio());
        PyBytes::new(py, &data).unbind()
    }
    fn reset(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.state.reset());
    }
}
#[pyclass(name = "VideoFrameSampler")]
struct PythonVideo {
    state: crate::video::Sampler,
}
#[pymethods]
impl PythonVideo {
    #[new]
    fn new(
        fps: f64,
        capacity: usize,
        per_turn: usize,
        pre_roll: i64,
        threshold: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            state: crate::video::Sampler::new(
                fps, capacity, per_turn, pre_roll, threshold,
            )
            .map_err(error)?,
        })
    }
    fn accepts(&self, timestamp: i64) -> bool {
        self.state.accepts(timestamp)
    }
    #[pyo3(signature=(jpeg,timestamp,signature=None))]
    fn push(
        &mut self,
        py: Python<'_>,
        jpeg: &[u8],
        timestamp: i64,
        signature: Option<&[u8]>,
    ) -> PyResult<bool> {
        py.allow_threads(|| {
            let signature = signature
                .map(|bytes| {
                    if bytes.len() != 576 * 4 {
                        return Err(crate::Error::Protocol(
                            "video signature must contain 576 finite values".into(),
                        ));
                    }
                    Ok(bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .collect())
                })
                .transpose()?;
            self.state.push(jpeg, timestamp, signature)
        })
        .map_err(error)
    }
    fn take_for_turn(&self, py: Python<'_>, start: i64, stop: i64) -> Vec<Py<PyBytes>> {
        py.allow_threads(|| self.state.take(start, stop))
            .into_iter()
            .map(|v| PyBytes::new(py, &v).unbind())
            .collect()
    }
    fn reset(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.state.reset());
    }
}
#[pyfunction]
#[pyo3(signature=(value,*,max_bytes=4194304))]
fn decode_base64_jpeg<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    max_bytes: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let value = value
        .extract::<String>()
        .map_err(|_| PyValueError::new_err("realtime video frame must be base64 encoded JPEG"))?;
    let data = py
        .allow_threads(|| crate::video::decode_jpeg(&value, max_bytes))
        .map_err(error)?;
    Ok(PyBytes::new(py, &data))
}
#[pyfunction]
fn audio_wav_bytes<'py>(
    py: Python<'py>,
    pcm: &[u8],
    sample_rate: u32,
) -> PyResult<Bound<'py, PyBytes>> {
    let wav = py
        .allow_threads(|| crate::http_audio::wav_bytes(pcm, sample_rate, 1))
        .map_err(error)?;
    Ok(PyBytes::new(py, &wav))
}
#[pyfunction]
fn realtime_media(
    py: Python<'_>,
    pcm: &[u8],
    sample_rate: u32,
    images: Vec<Bound<'_, PyBytes>>,
) -> PyResult<Py<PyAny>> {
    let images: Vec<&[u8]> = images.iter().map(|b| b.as_bytes()).collect();
    let value = py
        .allow_threads(|| {
            crate::http_audio::realtime_media(pcm, sample_rate, &images)
        })
        .map_err(error)?;
    let result = pyo3::types::PyDict::new(py);
    result.set_item(
        "audio",
        super::media::media_part(py, &value["audio"])?,
    )?;
    let images = pyo3::types::PyList::empty(py);
    for image in value["images"].as_array().expect("native images") {
        images.append(super::media::media_part(py, image)?)?;
    }
    result.set_item("images", images)?;
    Ok(result.into_any().unbind())
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(decode_base64_jpeg, module)?)?;
    module.add_function(wrap_pyfunction!(audio_wav_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(realtime_media, module)?)?;
    module.add_class::<PythonVideo>()?;
    module.add_class::<PythonVad>()?;
    module.add_class::<PythonFrame>()?;
    module.add_class::<PythonBuffer>()?;
    module.add_function(wrap_pyfunction!(decode_base64_pcm, module)?)?;
    Ok(())
}
