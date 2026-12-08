//! Pre-allocated hybrid KV + Gated DeltaNet cache arena with exact O(1)/snapshot rollback.

use crate::OpsError;

/// Static head-major KV cache `[num_kv_heads, max_seq, head_dim]` for one full-attention layer.
#[derive(Debug, Clone, PartialEq)]
pub struct KvLayerState {
    pub num_kv_heads: usize,
    pub max_seq: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl KvLayerState {
    pub fn new(num_kv_heads: usize, max_seq: usize, head_dim: usize) -> Self {
        let cap = num_kv_heads * max_seq * head_dim;
        Self {
            num_kv_heads,
            max_seq,
            head_dim,
            seq_len: 0,
            k: vec![0.0; cap],
            v: vec![0.0; cap],
        }
    }

    /// Append `[new_len, num_kv_heads, head_dim]` tokens into the head-major KV cache.
    pub fn append(&mut self, k_new: &[f32], v_new: &[f32], new_len: usize) -> Result<(), OpsError> {
        let expected = new_len * self.num_kv_heads * self.head_dim;
        if k_new.len() != expected || v_new.len() != expected {
            return Err(OpsError::Shape("kv_cache append length mismatch".into()));
        }
        if self.seq_len + new_len > self.max_seq {
            return Err(OpsError::OutOfBounds(format!(
                "kv cache overflow: {} + {} > max_seq {}",
                self.seq_len, new_len, self.max_seq
            )));
        }
        for t in 0..new_len {
            let dst_t = self.seq_len + t;
            for h in 0..self.num_kv_heads {
                let src_base = (t * self.num_kv_heads + h) * self.head_dim;
                let dst_base = (h * self.max_seq + dst_t) * self.head_dim;
                self.k[dst_base..dst_base + self.head_dim]
                    .copy_from_slice(&k_new[src_base..src_base + self.head_dim]);
                self.v[dst_base..dst_base + self.head_dim]
                    .copy_from_slice(&v_new[src_base..src_base + self.head_dim]);
            }
        }
        self.seq_len += new_len;
        Ok(())
    }

    /// Exact O(1) rollback for KV cache: simply truncate `seq_len`.
    pub fn truncate(&mut self, new_len: usize) -> Result<(), OpsError> {
        if new_len > self.seq_len {
            return Err(OpsError::OutOfBounds(format!(
                "cannot truncate kv cache from {} to {}",
                self.seq_len, new_len
            )));
        }
        self.seq_len = new_len;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }
}

/// Static recurrent state + rolling conv1d window for one Gated DeltaNet layer.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnLayerState {
    pub conv_dim: usize,
    pub conv_kernel: usize,
    pub hv: usize,
    pub dv: usize,
    pub dk: usize,
    /// Rolling conv1d window `[conv_kernel - 1, conv_dim]`.
    pub conv_state: Vec<f32>,
    /// Recurrent memory `[hv, dv, dk]` in `f32`.
    pub recurrent: Vec<f32>,
}

impl GdnLayerState {
    pub fn new(conv_dim: usize, conv_kernel: usize, hv: usize, dv: usize, dk: usize) -> Self {
        Self {
            conv_dim,
            conv_kernel,
            hv,
            dv,
            dk,
            conv_state: vec![0.0; conv_kernel.saturating_sub(1) * conv_dim],
            recurrent: vec![0.0; hv * dv * dk],
        }
    }

    pub fn reset(&mut self) {
        self.conv_state.fill(0.0);
        self.recurrent.fill(0.0);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum LayerCache {
    Linear(GdnLayerState),
    Full(KvLayerState),
}

/// Snapshot enabling exact speculative rollback across both KV and GDN layers.
#[derive(Debug, Clone)]
pub struct HybridCacheSnapshot {
    pub position: usize,
    kv_lengths: Vec<(usize, usize)>,
    gdn_states: Vec<(usize, Vec<f32>, Vec<f32>)>,
}

/// Full hybrid cache across all layers of a Qwen3.5 model.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridCache {
    pub position: usize,
    pub layers: Vec<LayerCache>,
}

impl HybridCache {
    pub fn new(layers: Vec<LayerCache>) -> Self {
        Self {
            position: 0,
            layers,
        }
    }

    pub fn reset(&mut self) {
        self.position = 0;
        for layer in &mut self.layers {
            match layer {
                LayerCache::Linear(s) => s.reset(),
                LayerCache::Full(s) => s.reset(),
            }
        }
    }

    pub fn snapshot(&self) -> HybridCacheSnapshot {
        let mut kv_lengths = Vec::new();
        let mut gdn_states = Vec::new();
        for (idx, layer) in self.layers.iter().enumerate() {
            match layer {
                LayerCache::Full(kv) => kv_lengths.push((idx, kv.seq_len)),
                LayerCache::Linear(gdn) => {
                    gdn_states.push((idx, gdn.conv_state.clone(), gdn.recurrent.clone()));
                }
            }
        }
        HybridCacheSnapshot {
            position: self.position,
            kv_lengths,
            gdn_states,
        }
    }

    pub fn restore(&mut self, snap: &HybridCacheSnapshot) -> Result<(), OpsError> {
        self.position = snap.position;
        for &(idx, len) in &snap.kv_lengths {
            match self.layers.get_mut(idx) {
                Some(LayerCache::Full(kv)) => kv.truncate(len)?,
                _ => {
                    return Err(OpsError::Shape(format!(
                        "snapshot mismatch at KV layer {idx}"
                    )));
                }
            }
        }
        for (idx, conv, rec) in &snap.gdn_states {
            match self.layers.get_mut(*idx) {
                Some(LayerCache::Linear(gdn)) => {
                    gdn.conv_state.copy_from_slice(conv);
                    gdn.recurrent.copy_from_slice(rec);
                }
                _ => {
                    return Err(OpsError::Shape(format!(
                        "snapshot mismatch at GDN layer {idx}"
                    )));
                }
            }
        }
        Ok(())
    }
}
