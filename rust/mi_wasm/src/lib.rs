//! Thin WebAssembly wrapper around `mi_core::Decoder` for the browser demo.
//!
//! All decoding logic lives in `mi_core`; this crate only converts types.

use js_sys::{Array, Object, Reflect};
use mi_core::{Decision, Decoder, Model};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct WasmDecoder {
    inner: Decoder,
}

#[wasm_bindgen]
impl WasmDecoder {
    #[wasm_bindgen(constructor)]
    pub fn new(model_json: &str) -> Result<WasmDecoder, JsError> {
        let model = Model::from_json(model_json).map_err(|e| JsError::new(&e.to_string()))?;
        Ok(WasmDecoder {
            inner: Decoder::new(model),
        })
    }

    /// Feed one sample of 8 channel values plus the stim code.
    /// Returns null when there is no decision, else a plain object
    /// `{sample, trial, true_label, label, score, features, pinned}`.
    pub fn push(&mut self, sample: &[f64], stim: f64) -> Result<JsValue, JsError> {
        let row: [f64; 8] = sample
            .try_into()
            .map_err(|_| JsError::new(&format!("sample needs 8 values, got {}", sample.len())))?;
        match self
            .inner
            .push(&row, stim)
            .map_err(|e| JsError::new(&e.to_string()))?
        {
            Some(d) => decision_object(&d),
            None => Ok(JsValue::NULL),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn samples_seen(&self) -> usize {
        self.inner.samples_seen()
    }
}

/// Decode a whole recording inside WebAssembly, for timing in the browser: `samples` is
/// n x 8 channel values interleaved, `stim` one code per sample. Returns how many decisions
/// were made; nothing crosses into JavaScript per sample, so the caller's clock measures the
/// decoder and not the call overhead. Run it with and without the cues (all-zero `stim`) to
/// separate the cost of a decision from the cost of filtering an ordinary sample.
#[wasm_bindgen]
pub fn decode_run(model_json: &str, samples: &[i16], stim: &[i32]) -> Result<u32, JsError> {
    let model = Model::from_json(model_json).map_err(|e| JsError::new(&e.to_string()))?;
    if samples.len() != stim.len() * 8 {
        return Err(JsError::new(&format!(
            "samples has {} values, expected 8 per stim code ({})",
            samples.len(),
            stim.len() * 8
        )));
    }
    let mut decoder = Decoder::new(model);
    let mut row = [0.0_f64; 8];
    let mut decisions = 0_u32;
    for (i, &code) in stim.iter().enumerate() {
        for (c, value) in row.iter_mut().enumerate() {
            *value = f64::from(samples[i * 8 + c]);
        }
        if decoder
            .push(&row, f64::from(code))
            .map_err(|e| JsError::new(&e.to_string()))?
            .is_some()
        {
            decisions += 1;
        }
    }
    Ok(decisions)
}

fn set(obj: &Object, key: &str, value: &JsValue) -> Result<(), JsError> {
    Reflect::set(obj, &JsValue::from_str(key), value)
        .map(|_| ())
        .map_err(|_| JsError::new("could not build decision object"))
}

fn decision_object(d: &Decision) -> Result<JsValue, JsError> {
    let obj = Object::new();
    set(&obj, "sample", &JsValue::from_f64(d.sample as f64))?;
    set(&obj, "trial", &JsValue::from_f64(f64::from(d.trial)))?;
    set(&obj, "true_label", &JsValue::from_f64(f64::from(d.true_label)))?;
    set(&obj, "label", &JsValue::from_f64(f64::from(d.label)))?;
    set(&obj, "score", &JsValue::from_f64(d.score))?;
    let features = Array::new();
    for &f in &d.features {
        features.push(&JsValue::from_f64(f));
    }
    set(&obj, "features", &features)?;
    let pinned = Array::new();
    for &c in &d.pinned {
        pinned.push(&JsValue::from_f64(c as f64));
    }
    set(&obj, "pinned", &pinned)?;
    Ok(obj.into())
}
